"""Opponent reading: working out how a player plays from their moves, and the
trainer using that when it looks ahead."""
import numpy as np
import pytest

from risk_trainer.bots import PRESETS, PersonaBot
from risk_trainer.bots import persona_kernel as pk
from risk_trainer.bots.persona import bot_rng
from risk_trainer.engine import Move, Ruleset, play_game
from risk_trainer.engine import kernel as k
from risk_trainer.play import PracticeGame
from risk_trainer.search import MonteCarloBot, OpponentModel, style_table
from risk_trainer.search import mc_kernel as mk
from risk_trainer.search import reading_kernel as rk
from risk_trainer.search import value_kernel as vk

THINKS_NOBODY = np.zeros(6)        # no seat flagged as looking ahead

STEADY = PRESETS["steady"].dials
SEATS = ["aggressor", "turtle", "continent_grabber", "spiteful", "opportunist"]


def watch(seed, turns=60, seats=SEATS):
    """Play preset personas for a while with a model looking on."""
    rules = Ruleset.classic(players=len(seats))
    state = rules.new_game(seed)
    bots = [PersonaBot(PRESETS[name], seed=100 * seed + i) for i, name in enumerate(seats)]
    model = OpponentModel(len(seats), seed=seed)
    while not state.is_over and state.turn <= turns:
        move = bots[state.current_player].choose(state)
        model.observe(state, move)
        state.apply(move)
    return model


def test_a_style_scores_best_on_its_own_moves():
    rules = Ruleset.classic(players=3)
    state = rules.new_game(11)
    styles = np.array([PRESETS["aggressor"].dials, PRESETS["turtle"].dials])
    bots = [PersonaBot(PRESETS["aggressor"], seed=i) for i in range(3)]
    totals, matches, mv = np.zeros(2), np.zeros(2), np.zeros(4, np.int32)
    counted = skipped = 0
    for i in range(150):
        if state.is_over:
            break
        move = bots[state.current_player].choose(state)
        mv[:] = move
        used = rk.score_styles(rules.table, state.s, state.mem, mv, styles, 50 + i, 3,
                               totals, matches)
        counted += used
        skipped += not used
        assert used == (state.phase != k.PH_OCCUPY)          # moving in is not scored
        state.apply(move)
    assert counted > 60 and skipped > 0
    assert totals[0] > totals[1] + 20                        # the aggressor's own style wins clearly
    assert matches[0] / counted > 0.8 > matches[1] / counted
    assert np.all(matches <= counted + 1e-9)


def test_presets_are_recognised_from_their_play():
    errors, guesses = [], []
    for seed in range(4):
        model = watch(seed)
        for q, name in enumerate(SEATS):
            true = PRESETS[name].dials
            if model.seen[q] >= 40:
                errors.append(np.abs(model.estimate(q) - true).mean())
                guesses.append(np.abs(0.5 - true).mean())
                assert model.agreement(q) > 0.75
    assert len(errors) >= 12
    assert np.mean(errors) < 0.12 < np.mean(guesses)          # far better than assuming "average"
    assert max(errors) < 0.22


def test_beliefs_start_open_and_draws_follow_them():
    model = OpponentModel(4)
    assert not model.known(1) and model.describe(1).startswith("too few")
    flat = model.weights(1)
    assert np.allclose(flat, 1 / len(flat))
    assert np.array_equal(model.styles, style_table())        # the same table every time
    assert np.allclose(model.styles[: len(PRESETS)], [p.dials for p in PRESETS.values()])

    model = watch(1)
    turtle = SEATS.index("turtle")
    assert model.known(turtle) and "caution" in model.describe(turtle)
    drawn = model.draw(turtle, 400, np.random.default_rng(0))
    assert drawn.shape == (400, pk.N_DIALS) and drawn.min() >= 0 and drawn.max() <= 1
    assert drawn[:, pk.D_CAUTION].mean() > 0.7 > drawn[:, pk.D_AGGRESSION].mean() + 0.3
    assert np.isclose(model.weights(turtle).sum(), 1.0)
    assert model.weights(turtle).min() > 0                    # never fully certain


def test_a_player_no_style_predicts_keeps_a_broad_belief():
    """Moves chosen at random fit no style, so the belief must not narrow much."""
    rules = Ruleset.classic(players=3)
    state = rules.new_game(5)
    rng = np.random.default_rng(5)
    model = OpponentModel(3)
    for _ in range(400):
        if state.is_over:
            break
        legal = state.legal_moves()
        move = legal[int(rng.integers(len(legal)))].move()
        model.observe(state, move)
        state.apply(move)
    read = watch(2, seats=SEATS[:3])
    for q in range(3):
        if model.seen[q] >= 40:
            assert model.agreement(q) < 0.6
            assert model.weights(q).max() < 0.5 * read.weights(1).max() + 0.05


def test_playouts_draw_opponents_from_the_pool(classic):
    """A one-row pool is the same as fixing that opponent's dials outright."""
    rules = Ruleset.classic(players=3)
    state = rules.new_game(8)
    table, me = rules.table, state.current_player
    C = np.zeros((mk.MAX_CANDIDATES, 4), np.int32)
    W = np.zeros(pk.workspace_size(table), np.int32)
    n = mk.candidates(table, state.s, bot_rng(0), STEADY, state.mem, W, C)
    C, active, halt = C[:n], np.arange(n, dtype=np.int32), np.zeros(n, np.int32)
    style = PRESETS["aggressor"].dials

    def run(lo, hi, pool, rows):
        sums, gaps = np.zeros(n), np.zeros(n)
        mk.evaluate(table, state.s, state.mem, me, C, halt, active, np.tile(STEADY, (n, 1)),
                    lo, hi, pool,
                    rows, 300, 40, 600, mk.OBJ_WIN, 0, *vk.no_network(), THINKS_NOBODY, sums, gaps)
        return sums

    fixed = np.tile(style, (3, 1))
    by_range = run(fixed, fixed, np.zeros((3, 1, pk.N_DIALS)), np.zeros(3, np.int64))
    pool = np.tile(style, (3, 1, 1))
    by_pool = run(np.zeros((3, pk.N_DIALS)), np.ones((3, pk.N_DIALS)), pool, np.ones(3, np.int64))
    assert np.array_equal(by_range, by_pool) and 0 < by_pool.sum() < 40 * n


def test_an_attack_can_be_scored_as_attack_then_stop():
    """halt = 1: the trainer makes the attack, moves in, and attacks no more
    that turn; the playout then carries on as usual."""
    rules = Ruleset.classic(players=3)
    state = rules.new_game(8)
    table, me = rules.table, state.current_player
    bot = PersonaBot(PRESETS["aggressor"], seed=1)
    while state.phase != k.PH_ATTACK:                         # place the armies first
        state.apply(bot.choose(state))
    attack = next(m.move() for m in state.legal_moves() if m.kind == k.MV_BLITZ)
    C = np.array([Move.end_attack(), attack, attack], np.int32)
    halt = np.array([0, 0, 1], np.int32)
    fixed = np.tile(PRESETS["turtle"].dials, (3, 1))
    n = 30
    sums, gaps = np.zeros(3), np.zeros(3)
    mk.evaluate(table, state.s, state.mem, me, C, halt, np.arange(3, dtype=np.int32),
                np.tile(STEADY, (3, 1)),
                fixed, fixed, np.zeros((3, 1, pk.N_DIALS)), np.zeros(3, np.int64),
                700, n, 600, mk.OBJ_WIN, 0, *vk.no_network(), THINKS_NOBODY, sums, gaps)

    dials = fixed.copy()
    dials[me] = STEADY
    work = np.zeros(pk.workspace_size(table), np.int32)
    mv = np.zeros(4, np.int32)
    wins = 0
    for i in range(n):
        trial = state.copy(seed=700 + i)
        trial.mem[:] = state.mem
        brng = bot_rng(700 + i)
        trial.apply(attack)
        while trial.current_player == me and trial.turn == state.turn and not trial.is_over \
                and trial.phase != k.PH_FORTIFY:
            if trial.phase == k.PH_ATTACK:
                trial.apply(Move.end_attack())
            else:                                            # moving in: the base style decides
                pk.persona_move(table, trial.s, brng, STEADY, trial.mem, work, mv)
                trial.apply(Move(*mv.tolist()))
        pk.play_personas(table, trial.s, trial.rng, brng, dials, trial.mem, work, 10_000, False,
                         np.zeros((0, pk.N_STATS), np.int32))
        wins += trial.winner == me
    assert sums[2] == wins
    assert gaps[0] == 0.0 and 0 <= sums[1] <= n


def test_the_trainer_watches_the_others_and_uses_what_it_learns():
    rules = Ruleset.classic(players=3)
    trainer = MonteCarloBot(playouts=60, time_limit=5.0, seed=3)
    blind = MonteCarloBot(playouts=60, time_limit=5.0, seed=3, read_opponents=False)
    bots = [trainer, PersonaBot(PRESETS["turtle"], seed=1), PersonaBot(PRESETS["aggressor"], seed=2)]
    play_game(rules, bots, seed=4, max_turns=45)
    model = trainer.model
    assert model is not None and model.seen[0] == 0          # it does not study its own moves
    assert model.seen[1] > 10 and model.seen[2] > 10
    assert model.estimate(1)[pk.D_CAUTION] > model.estimate(2)[pk.D_CAUTION] + 0.2
    assert model.estimate(2)[pk.D_AGGRESSION] > model.estimate(1)[pk.D_AGGRESSION] + 0.2
    decision = trainer.last
    assert len(decision.halts) == len(decision.moves) == len(decision.scores)
    assert all(decision.moves[i].kind in (k.MV_BLITZ, k.MV_ATTACK)
               for i in np.flatnonzero(decision.halts))

    play_game(rules, [blind, bots[1], bots[2]], seed=4, max_turns=12)
    assert blind.model is None
    trainer.close()
    blind.close()


def test_trainers_on_the_practice_board_watch_every_other_seat():
    game = PracticeGame(players=3, opponents=["trainer", "turtle", "aggressor"], human_seat=None,
                        seed=6, think_seconds=0.2, playouts=40, threads=1)
    for _ in range(120):
        if not game.step():
            break
    model = game.bots[0].model
    assert model is not None and model.seen[0] == 0
    assert model.seen[1] > 5 and model.seen[2] > 5
    game.close()


def test_playouts_can_carry_on_in_a_different_style_per_move():
    """styles[k]: the same move scored twice, once playing on as Steady and
    once as Aggressor, matches doing each by hand."""
    rules = Ruleset.classic(players=3)
    state = rules.new_game(8)
    table, me = rules.table, state.current_player
    C = np.zeros((mk.MAX_CANDIDATES, 4), np.int32)
    W = np.zeros(pk.workspace_size(table), np.int32)
    mk.candidates(table, state.s, bot_rng(0), STEADY, state.mem, W, C)
    C = np.array([C[0], C[0]], np.int32)
    aggressor = PRESETS["aggressor"].dials
    styles = np.array([STEADY, aggressor])
    fixed = np.tile(PRESETS["turtle"].dials, (3, 1))
    n = 40
    sums, gaps = np.zeros(2), np.zeros(2)
    mk.evaluate(table, state.s, state.mem, me, C, np.zeros(2, np.int32),
                np.arange(2, dtype=np.int32), styles, fixed, fixed,
                np.zeros((3, 1, pk.N_DIALS)), np.zeros(3, np.int64), 900, n, 600, mk.OBJ_WIN,
                0, *vk.no_network(), THINKS_NOBODY, sums, gaps)
    by_hand = np.zeros(2)
    for j, mine in enumerate((STEADY, aggressor)):
        dials = fixed.copy()
        dials[me] = mine
        for i in range(n):
            trial = state.copy(seed=900 + i)
            trial.mem[:] = state.mem
            trial.apply(Move(*C[0].tolist()))
            pk.play_personas(table, trial.s, trial.rng, bot_rng(900 + i), dials, trial.mem, W,
                             10_000, False, np.zeros((0, pk.N_STATS), np.int32))
            by_hand[j] += trial.winner == me
    assert np.array_equal(sums, by_hand) and sums[0] != sums[1]


def test_a_trainer_with_advisors_can_change_its_style_mid_game():
    rules = Ruleset.classic(players=3)
    others = [PersonaBot(PRESETS["turtle"], seed=1), PersonaBot(PRESETS["turtle"], seed=2)]
    plain = MonteCarloBot(playouts=80, time_limit=5.0, seed=3)
    play_game(rules, [plain] + others, seed=4, max_turns=20)
    assert plain.switches == 0 and plain.style == PRESETS["steady"]
    assert plain.last.voices == ("",) * len(plain.last.moves) and plain.last.switched == ""
    plain.close()

    advised = MonteCarloBot(playouts=160, time_limit=5.0, seed=3, confidence=0.5,
                            advisors=["aggressor", "turtle", "steady", "opportunist"])
    state = rules.new_game(4)
    bots = [advised] + others
    voices_seen, styles_seen = set(), []
    while not state.is_over and state.turn <= 60:
        mover = bots[state.current_player]
        before = advised.style
        move = mover.choose(state)
        if mover is advised:
            decision = advised.last
            assert len(decision.voices) == len(decision.moves) == len(decision.scores)
            voices_seen.update(decision.voices)
            if decision.switched:                    # the move was that style's, and it is now ours
                assert decision.voices[decision.chosen] == decision.switched
                assert advised.style.name == decision.switched != before.name
                styles_seen.append(decision.switched)
            else:
                assert advised.style == before
            assert before.name not in decision.voices            # its own style is not an advisor
        state.apply(move)
    assert {"aggressor", "turtle"} & voices_seen
    assert advised.switches == len(styles_seen) > 0
    advised.close()
