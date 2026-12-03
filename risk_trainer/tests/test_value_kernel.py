"""The compiled encoder and network must agree with the Python ones, and the
trainer's playouts must use them as described."""
import numpy as np
import pytest

from risk_trainer.bots import PRESETS, PersonaBot, random_persona
from risk_trainer.bots import persona_kernel as pk
from risk_trainer.bots.persona import bot_rng
from risk_trainer.engine import Move, Ruleset, play_game
from risk_trainer.engine import kernel as k
from risk_trainer.learn import Encoder
from risk_trainer.learn.value import Value
from risk_trainer.search import MonteCarloBot
from risk_trainer.search import mc_kernel as mk
from risk_trainer.search import value_kernel as vk

STEADY = PRESETS["steady"].dials


def random_value(version: int, hidden=(24, 16), seed=0) -> Value:
    """A network with random weights for layout version 1, 2 or 3: enough to
    check the arithmetic."""
    rng = np.random.default_rng(seed)
    sizes = [Encoder.version_of(version).size, *hidden, 6]
    weights = [(rng.normal(0, 0.3, (sizes[i + 1], sizes[i])).astype(np.float32),
                rng.normal(0, 0.3, sizes[i + 1]).astype(np.float32))
               for i in range(len(sizes) - 1)]
    return Value(weights)


def positions(players: int, seed: int, every: int = 7):
    """Positions from all through a persona game, in every phase."""
    rules = Ruleset.classic(players=players,
                            card_mode="escalating" if seed % 2 else "fixed")
    rng = np.random.default_rng(seed)
    bots = [PersonaBot(random_persona(rng), seed=seed * 10 + p) for p in range(players)]
    state = rules.new_game(seed)
    step = 0
    while not state.is_over and step < 4000:
        if step % every == 0:
            yield rules, state.copy()
        state.apply(bots[state.current_player].choose(state))
        step += 1


def test_the_compiled_encoder_matches_the_python_one_for_every_table_size():
    checked = phases = 0
    seen_dead = False
    for players in range(2, 7):
        for seed in (1, 2):
            draw = np.random.default_rng(seed)
            dials = draw.random((6, pk.N_DIALS))
            given = np.full((6, pk.N_DIALS), np.nan)
            given[:players] = dials[:players]
            thinks = (draw.random(6) < 0.5).astype(np.float64)       # who looks ahead (version 3)
            encoders = {}
            for rules, state in positions(players, seed):
                if not encoders:
                    encoders = {v: Encoder.version_of(v, rules) for v in (1, 2, 3)}
                phases |= 1 << state.phase
                for me in range(players):
                    seen_dead |= not state.is_alive(me)
                    for version in (1, 2, 3):
                        want = encoders[version].encode(
                            state.s, players, me, given if version >= 2 else None,
                            thinks if version >= 3 else None)[0]
                        got = np.full(encoders[3].size + 3, 9.0, np.float32)
                        size = vk.encode(rules.table, state.s, me, dials, thinks, version, got)
                        assert size == encoders[version].size \
                            == vk.feature_count(rules.table, version)
                        assert vk.version_of(rules.table, size) == version
                        assert np.allclose(got[:size], want, atol=1e-6), (players, seed, me)
                        assert np.all(got[size:] == 9.0)             # nothing written past the row
                        checked += 1
    assert checked > 3000 and phases == 0b1111 and seen_dead
    table = Ruleset.classic().table
    assert [vk.feature_count(table, v) for v in (1, 2, 3)] == [405, 447, 453]
    assert vk.version_of(table, 400) == 0
    assert vk.readable(Ruleset.classic(), random_value(3))


def test_the_compiled_network_matches_the_python_one():
    for version in (1, 2, 3):
        value = random_value(version, seed=3 + version)
        assert value.version == version
        net, shape = vk.pack(value.weights)
        assert shape.tolist() == [3, Encoder.version_of(version).size, 24, 16, 6]
        worst = 0.0
        for players in (3, 5, 6):
            draw = np.random.default_rng(players)
            dials = draw.random((6, pk.N_DIALS))
            given = np.full((6, pk.N_DIALS), np.nan)
            given[:players] = dials[:players]
            thinks = (draw.random(6) < 0.5).astype(np.float64)
            for rules, state in positions(players, 4, every=11):
                x, a, b, out = vk.scratch(rules.table, shape)
                encoder = Encoder.version_of(version, rules)
                for me in range(players):
                    if not state.is_alive(me):
                        continue
                    want = value.chances(encoder.encode(
                        state.s, players, me, given if version >= 2 else None,
                        thinks if version >= 3 else None))[0]
                    mine = vk.chances(rules.table, state.s, me, dials, thinks, net, shape,
                                      x, a, b, out)
                    worst = max(worst, float(np.abs(out - want).max()))
                    assert mine == out[0] and abs(out.sum() - 1.0) < 1e-6
                    alive = [state.is_alive((me + r) % players) for r in range(players)]
                    assert np.all((out[:players] > 0) == alive) and np.all(out[players:] == 0)
        assert worst < 1e-4


def run(state, C, halt, n, seed, horizon, value, opponents):
    net, shape = vk.pack(value.weights) if value is not None else vk.no_network()
    players = state.rules.settings.players
    sums, gaps = np.zeros(len(C)), np.zeros(len(C))
    mk.evaluate(state.rules.table, state.s, state.mem, state.current_player, C, halt,
                np.arange(len(C), dtype=np.int32), np.tile(STEADY, (len(C), 1)),
                opponents, opponents, np.zeros((players, 1, pk.N_DIALS)),
                np.zeros(players, np.int64), seed, n, 600, mk.OBJ_WIN, horizon, net, shape,
                np.zeros(players), sums, gaps)
    return sums


def test_playouts_stop_at_the_horizon_and_ask_the_network():
    rules = Ruleset.classic(players=3)
    state = rules.new_game(8)
    table, me = rules.table, state.current_player
    C = np.zeros((mk.MAX_CANDIDATES, 4), np.int32)
    W = np.zeros(pk.workspace_size(table), np.int32)
    k_ = mk.candidates(table, state.s, bot_rng(0), STEADY, state.mem, W, C)
    C = C[:min(k_, 3)].copy()
    halt = np.zeros(len(C), np.int32)
    value = random_value(2, seed=9)
    opponents = np.tile(PRESETS["turtle"].dials, (3, 1))
    n, horizon = 25, 4

    plain = run(state, C, halt, n, 40, 0, None, opponents)
    assert np.array_equal(run(state, C, halt, n, 40, 0, value, opponents), plain)     # horizon 0
    assert np.array_equal(run(state, C, halt, n, 40, horizon, None, opponents), plain)  # no network
    asked = run(state, C, halt, n, 40, horizon, value, opponents)
    assert not np.array_equal(asked, plain)

    dials = opponents.copy()
    dials[me] = STEADY
    given = np.full((6, pk.N_DIALS), np.nan)
    given[:3] = dials
    encoder = Encoder(rules, styles=True)
    mv = np.zeros(4, np.int32)
    by_hand = np.zeros(len(C))
    cut = state.turn + horizon
    for j in range(len(C)):
        for i in range(n):
            trial = state.copy(seed=40 + i)
            trial.mem[:] = state.mem
            brng = bot_rng(40 + i)
            trial.apply(Move(*C[j].tolist()))
            while not trial.is_over and trial.is_alive(me) and trial.turn <= cut:
                pk.persona_move(table, trial.s, brng, dials[trial.current_player], trial.mem, W, mv)
                trial.apply(Move(*mv.tolist()))
            if trial.is_over or not trial.is_alive(me):
                by_hand[j] += trial.winner == me
            else:
                assert trial.turn == cut + 1 and trial.phase == k.PH_REINFORCE   # a turn start
                by_hand[j] += value.chances(encoder.encode(trial.s, 3, me, given))[0, 0]
    assert np.allclose(asked, by_hand, atol=1e-3)


def test_a_trainer_with_a_network_plays_a_whole_game():
    rules = Ruleset.classic(players=4)
    value = random_value(2, seed=5)
    trainer = MonteCarloBot(playouts=80, time_limit=5.0, seed=2, value=value, horizon=4)
    assert trainer.horizon == 4
    assert MonteCarloBot(horizon=4).horizon == 0             # no network: nothing to ask
    bots = [trainer] + [PersonaBot(PRESETS[n], seed=i)
                        for i, n in enumerate(("turtle", "aggressor", "steady"))]
    result = play_game(rules, bots, seed=6, max_turns=400, check=True)
    assert result.turns > 10 and trainer.stats.searched > 20
    scores = trainer.last.scores[trainer.last.playouts > 0]
    assert np.all((scores >= 0) & (scores <= 1))
    trainer.close()
