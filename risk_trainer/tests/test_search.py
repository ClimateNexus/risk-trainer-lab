"""Monte Carlo trainer: candidate moves, playouts and the bot itself."""
import time

import numpy as np
import pytest

from risk_trainer.bots import PRESETS, PersonaBot, bot_rng, random_persona
from risk_trainer.bots import persona_kernel as pk
from risk_trainer.engine import Move, Ruleset, play_game
from risk_trainer.engine import kernel as k
from risk_trainer.engine import memory
from risk_trainer.search import MonteCarloBot, trainer_style
from risk_trainer.search import mc_kernel as mk
from risk_trainer.search import value_kernel as vk

from .conftest import cards, classic_position

THINKS_NOBODY = np.zeros(6)        # no seat flagged as looking ahead

STEADY = PRESETS["steady"].dials


def list_candidates(state, seed=0, dials=STEADY):
    table = state.rules.table
    C = np.zeros((mk.MAX_CANDIDATES, 4), np.int32)
    W = np.zeros(pk.workspace_size(table), np.int32)
    n = mk.candidates(table, state.s, bot_rng(seed), dials, state.mem, W, C)
    return [Move(*row) for row in C[:n].tolist()]


def run_evaluate(state, moves, n, seed=0, dials=STEADY, objective=mk.OBJ_WIN, lo=None, hi=None):
    players = state.rules.settings.players
    C = np.array(moves, np.int32).reshape(-1, 4)
    sums = np.zeros(len(C))
    gaps = np.zeros(len(C))
    lo = np.zeros((players, pk.N_DIALS)) if lo is None else lo
    hi = np.ones((players, pk.N_DIALS)) if hi is None else hi
    mk.evaluate(state.rules.table, state.s, state.mem, state.current_player, C,
                np.zeros(len(C), np.int32), np.arange(len(C), dtype=np.int32),
                np.tile(dials, (len(C), 1)), lo, hi,
                np.zeros((players, 1, pk.N_DIALS)), np.zeros(players, np.int64),
                seed, n, 600, objective, 0, *vk.no_network(), THINKS_NOBODY, sums, gaps)
    return sums, gaps


# --- candidate moves -------------------------------------------------------

def test_candidates_are_legal_distinct_and_start_with_the_styles_own_move(classic):
    """Sampled from real games, in every phase."""
    phases = set()
    checked = 0
    sampler = np.random.default_rng(4)
    for seed in range(6):
        state = classic.new_game(seed)
        bots = [PersonaBot(random_persona(sampler), seed=seed * 10 + p) for p in range(5)]
        while not state.is_over:
            if sampler.random() < 0.15:
                moves = list_candidates(state, seed=checked)
                expected = PersonaBot("steady", rng=bot_rng(checked)).choose(state)
                assert moves[0] == expected
                assert 1 <= len(moves) <= mk.MAX_CANDIDATES and len(set(moves)) == len(moves)
                for move in moves:
                    trial = state.copy()
                    trial.apply(move)               # raises if not legal
                    trial.check()
                phases.add(state.phase_name)
                checked += 1
            state.apply(bots[state.current_player].choose(state))
    assert checked > 300 and phases == {"reinforce", "attack", "occupy", "fortify"}


def test_candidates_cover_the_obvious_alternatives(classic):
    b = classic.board
    attack = classic_position(classic, {
        "Western United States": (0, 6), "Alberta": (2, 2), "Central America": (1, 1),
    }, default=(1, 3), phase="attack")
    moves = list_candidates(attack)
    assert Move.end_attack() in moves
    assert Move.blitz(b.tid("Western United States"), b.tid("Alberta"), 1) in moves
    assert Move.blitz(b.tid("Western United States"), b.tid("Central America"), 1) in moves
    assert all(m.kind in (k.MV_BLITZ, k.MV_END_ATTACK) for m in moves)

    # No hopeless attacks: one army short of a chance is not offered.
    hopeless = classic_position(classic, {"Western United States": (0, 2)}, default=(1, 9),
                                phase="attack")
    assert list_candidates(hopeless) == [Move.end_attack()]

    fortify = classic_position(classic, {
        "Eastern Australia": (0, 9), "Western Australia": (0, 1), "New Guinea": (0, 1),
        "Indonesia": (0, 2),
    }, default=(1, 3), phase="fortify")
    moves = list_candidates(fortify)
    assert Move.end_turn() in moves
    assert Move.fortify(b.tid("Eastern Australia"), b.tid("Indonesia"), 8) in moves


def test_reinforcement_candidates(classic):
    b = classic.board
    hand = cards(classic, "Siam", "New Guinea", "Mongolia")
    state = classic_position(classic, {"Japan": (0, 3), "Ural": (0, 2), "Brazil": (0, 4)},
                             default=(1, 3), hands=[hand], pending=7)
    moves = list_candidates(state)
    assert sum(m.kind == k.MV_TRADE for m in moves) == 1           # trading is one of the options
    places = [m for m in moves if m.kind == k.MV_PLACE]
    assert {m.a for m in places} == {b.tid("Japan"), b.tid("Ural"), b.tid("Brazil")}
    assert {m.c for m in places[1:]} == {4}                       # 7 armies go down in two halves
    small = classic_position(classic, {"Japan": (0, 3)}, default=(1, 3), pending=3)
    assert list_candidates(small) == [Move.place(b.tid("Japan"), 3)]

    forced = classic_position(classic, {"Japan": (0, 3)}, default=(1, 3),
                              hands=[hand + cards(classic, "Peru", "Madagascar")])
    moves = list_candidates(forced)
    assert len(moves) == 1 and moves[0].kind == k.MV_TRADE


# --- playouts --------------------------------------------------------------

def test_redeal_hides_other_hands_but_keeps_the_counts(classic):
    hands = [cards(classic, "Siam", "Peru"), cards(classic, "Japan", "Ural", "wild1"),
             cards(classic, "Alaska", "Egypt", "India", "Quebec")]
    state = classic_position(classic, {"Japan": (0, 3), "Ural": (2, 3)}, default=(1, 3),
                             hands=hands, discards=cards(classic, "Brazil", "China", "wild2"))
    me = 0
    before = state.card_location.copy()
    moved = 0
    for seed in range(20):
        s = state.s.copy()
        prng = np.zeros(1, np.uint64)
        k.seed_rng(prng, seed)
        mk.redeal_hidden(classic.table, s, me, prng, np.zeros(44, np.int32), np.zeros(44, np.int32))
        after = s[k.S_OWNER + 84:]
        assert np.array_equal(after == me, before == me)           # my own hand is untouched
        assert sorted(after.tolist()) == sorted(before.tolist())   # same number everywhere
        assert k.check_state(classic.table, s) == 0
        moved += int(np.count_nonzero(after != before))
    assert moved > 100                                             # the rest really is shuffled


def test_evaluate_matches_playing_each_playout_by_hand(classic):
    """A fresh game has no hidden cards to shuffle, so every playout can be
    reproduced exactly with the persona game loop."""
    rules = Ruleset.classic(players=3)
    state = rules.new_game(8)
    me = state.current_player
    moves = list_candidates(state)[:3]
    n = 40
    fixed = np.tile(PRESETS["aggressor"].dials, (3, 1))
    sums, gaps = run_evaluate(state, moves, n, seed=500, lo=fixed, hi=fixed)
    dials = fixed.copy()
    dials[me] = STEADY
    work = np.zeros(pk.workspace_size(rules.table), np.int32)
    by_hand = np.zeros((len(moves), n))
    for j, move in enumerate(moves):
        for i in range(n):
            trial = state.copy(seed=500 + i)
            trial.mem[:] = state.mem
            trial.apply(move)
            pk.play_personas(rules.table, trial.s, trial.rng, bot_rng(500 + i), dials, trial.mem,
                             work, 10_000, False, np.zeros((0, pk.N_STATS), np.int32))
            by_hand[j, i] = trial.winner == me
    assert np.array_equal(sums, by_hand.sum(axis=1))
    assert 0 < sums.sum() < n * len(moves)                         # some wins, some losses
    assert gaps[0] == 0.0
    assert np.array_equal(gaps[1:], ((by_hand[1:] - by_hand[0]) ** 2).sum(axis=1))


def test_evaluate_is_paired_repeatable_and_additive(classic):
    state = classic.new_game(2)
    moves = list_candidates(state)
    twice = [moves[0], moves[1], moves[0]]
    sums, gaps = run_evaluate(state, twice, 60, seed=7)
    assert sums[0] == sums[2] and gaps[2] == 0.0                   # same move, same playouts
    again, _ = run_evaluate(state, twice, 60, seed=7)
    assert np.array_equal(sums, again)
    first, _ = run_evaluate(state, twice, 25, seed=7)
    rest, _ = run_evaluate(state, twice, 35, seed=32)
    assert np.array_equal(sums, first + rest)                      # seeds 7..31 then 32..66
    other, _ = run_evaluate(state, twice, 60, seed=1000)
    assert not np.array_equal(sums, other)
    assert np.all((0 <= sums) & (sums <= 60))


def test_evaluate_scores_by_placing_and_rejects_illegal_moves(classic):
    state = classic.new_game(2)
    moves = list_candidates(state)[:2]
    wins, _ = run_evaluate(state, moves, 80, seed=3)
    places, _ = run_evaluate(state, moves, 80, seed=3, objective=mk.OBJ_PLACE)
    assert np.all(places >= wins)                  # a win scores 1 either way; other places score more
    assert np.all(places <= 80) and places[0] != wins[0]
    bad, _ = run_evaluate(state, [moves[0], Move.end_turn()], 5, seed=3)
    assert bad[1] < -1e8 and bad[0] >= 0


def test_playout_score():
    rules = Ruleset.classic(players=3)
    won = rules.make_state([0] * 42, [3] * 42, phase="game_over")
    assert mk.playout_score(rules.table, won.s, 0, mk.OBJ_WIN) == 1.0
    assert mk.playout_score(rules.table, won.s, 1, mk.OBJ_WIN) == 0.0
    assert mk.playout_score(rules.table, won.s, 0, mk.OBJ_PLACE) == 1.0
    # make_state ranks players with no territories from last place upwards
    assert sorted(mk.playout_score(rules.table, won.s, p, mk.OBJ_PLACE) for p in (1, 2)) == [0.0, 0.5]
    going = rules.make_state([0] * 21 + [1] * 14 + [2] * 7, [3] * 42)
    assert mk.playout_score(rules.table, going.s, 0, mk.OBJ_WIN) == 0.5      # share of the map
    assert mk.playout_score(rules.table, going.s, 2, mk.OBJ_PLACE) == 0.5    # middle of three


# --- the bot ---------------------------------------------------------------

def test_trainer_plays_a_whole_legal_game_and_keeps_count(classic):
    trainer = MonteCarloBot(playouts=60, time_limit=30.0, seed=4)
    sampler = np.random.default_rng(9)
    bots = [PersonaBot(random_persona(sampler), seed=p) for p in range(5)]
    bots[1] = trainer
    result = play_game(classic, bots, seed=21, check=True)
    assert result.finished
    st = trainer.stats
    assert st.decisions > 20 and 0 < st.searched <= st.decisions
    assert st.playouts > st.searched * 16
    assert st.turns > 3 and st.seconds == pytest.approx(sum(st.turn_seconds.values()))
    assert st.slowest < 30.0
    last = trainer.last
    assert last.player == 1 and last.move == last.moves[last.chosen]
    assert "playouts" in last.describe(classic.board)


def test_trainer_is_repeatable_and_threads_do_not_change_its_choice(classic):
    state = classic.new_game(12)
    for _ in range(3):                              # get past the first placements
        state.apply(PersonaBot("steady").choose(state))
    picks = []
    for threads in (1, 1, 3):
        bot = MonteCarloBot(playouts=300, time_limit=60.0, threads=threads, seed=5)
        picks.append((bot.choose(state), bot.last.scores.tolist(), bot.last.playouts.tolist()))
        bot.close()
    assert picks[0] == picks[1] == picks[2]
    assert max(picks[0][2]) > min(picks[0][2])      # halving spent more on the better moves
    assert picks[0][2][0] == max(picks[0][2])       # the base style's move is never dropped


def test_trainer_only_overrules_its_style_on_clear_evidence(classic):
    state = classic.new_game(12)
    never = MonteCarloBot(playouts=200, time_limit=60.0, confidence=1e9, seed=1)
    always = MonteCarloBot(playouts=200, time_limit=60.0, confidence=0.0, seed=1)
    for _ in range(12):
        move = never.choose(state)
        assert never.last.chosen == 0
        always.choose(state)
        best = always.last
        if best.chosen != 0:
            assert best.scores[best.chosen] > best.scores[0]
        state.apply(move)


def test_trainer_takes_a_game_winning_capture(classic):
    """Two players left; the enemy's last stack can be taken now, or it will
    be reinforced.  The base style would rather build up first."""
    rules = Ruleset.classic(players=2)
    b = rules.board
    owner = [0] * 42
    armies = [1] * 42
    owner[b.tid("Eastern Australia")] = 1
    armies[b.tid("Eastern Australia")] = 6
    armies[b.tid("Western Australia")] = 9
    armies[b.tid("New Guinea")] = 9
    state = rules.make_state(owner, armies, phase="attack")
    bot = MonteCarloBot(playouts=400, time_limit=60.0, seed=3)
    move = bot.choose(state)
    assert move.kind == k.MV_BLITZ and move.b == b.tid("Eastern Australia")
    assert bot.last.scores[bot.last.chosen] > 0.8


def test_time_limit_cuts_the_search_short(classic):
    state = classic.new_game(3)
    bot = MonteCarloBot(playouts=10_000_000, time_limit=0.05, seed=2)
    bot.choose(state)                               # first call may include start-up costs
    started = time.perf_counter()
    move = bot.choose(state)
    assert time.perf_counter() - started < 1.0
    state.copy().apply(move)
    assert bot.last.playouts.sum() < 1_000_000


def test_settings_are_checked():
    assert trainer_style() is PRESETS["steady"]
    assert MonteCarloBot(style="turtle").style is PRESETS["turtle"]
    with pytest.raises(ValueError):
        MonteCarloBot(objective="fun")
    with pytest.raises(ValueError):
        MonteCarloBot(playouts=0)
    with pytest.raises(KeyError):
        MonteCarloBot(style="pirate")
    assert memory.MEM_SIZE == 36
