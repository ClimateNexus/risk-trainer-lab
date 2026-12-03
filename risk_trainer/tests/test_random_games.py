"""Whole random games: nothing illegal ever happens, and every listed move works."""
import numpy as np
import pytest

from risk_trainer.bots import RandomBot
from risk_trainer.engine import Ruleset, play_game, random_games
from risk_trainer.engine import kernel as k


def test_1000_five_player_games_finish_cleanly(classic):
    """Phase 1 check: the position is verified after every single move."""
    winners, turns, moves = random_games(classic, 1000, first_seed=0, check=True)
    assert np.all(moves > 0), "a move was rejected or left a bad position"
    assert np.all(winners >= 0), "a game hit the turn limit"
    assert set(winners.tolist()) == set(range(5))
    assert np.bincount(winners).min() > 140          # no seat is badly favoured (expected 200)
    assert turns.max() < 5000


@pytest.mark.parametrize("settings", [
    dict(players=2), dict(players=3), dict(players=4), dict(players=6),
    dict(fortify="adjacent"), dict(fixed_flat=10), dict(territory_bonus_max_cards=3),
    dict(elimination_trade_at=5), dict(players=6, starting_armies=40),
    dict(players=4, random_first_player=False, min_reinforcements=1),
])
def test_other_settings_finish_cleanly(settings):
    winners, turns, moves = random_games(Ruleset.classic(**settings), 150, first_seed=7, check=True)
    assert np.all(moves > 0) and np.all(winners >= 0)


def test_escalating_cards_stay_legal():
    """Random bots rarely finish with escalating cards (armies snowball), so
    this only checks legality up to a turn limit."""
    rules = Ruleset.classic(card_mode="escalating")
    winners, turns, moves = random_games(rules, 100, first_seed=3, max_turns=400, check=True)
    assert np.all(moves > 0)
    assert np.all((winners >= 0) | (turns == 401))


def test_python_random_bot_games(classic):
    for seed in range(15):
        result = play_game(classic, [RandomBot(seed=1000 * seed + p) for p in range(5)],
                           seed=seed, check=True)
        assert result.finished and result.ranks[result.winner] == 1
        assert sorted(result.ranks) == [1, 2, 3, 4, 5]
        assert result.state.territory_counts[result.winner] == 42


def test_python_bot_matches_compiled_playout(classic):
    """RandomBot through the Python API, sharing the game's generator, must
    play exactly the game the compiled playout plays."""
    for seed in (2, 13, 77):
        state = classic.new_game(seed)
        result = play_game(classic, [RandomBot(rng=state.rng)] * 5, state=state)
        compiled = classic.new_game(seed)
        moves = compiled.play_random()
        assert moves == result.moves
        assert np.array_equal(compiled.s, result.state.s)


def test_threads_do_not_change_results(classic):
    one = random_games(classic, 200, first_seed=50, threads=1)
    four = random_games(classic, 200, first_seed=50, threads=4)
    for a, b in zip(one, four):
        assert np.array_equal(a, b)


def test_bulk_games_are_the_same_games_as_single_ones(classic):
    winners, turns, moves = random_games(classic, 12, first_seed=300)
    for i in range(12):
        state = classic.new_game(300 + i)
        assert state.play_random() == moves[i]
        assert (state.winner, state.turn) == (winners[i], turns[i])


def test_turn_limit(classic):
    winners, turns, moves = random_games(classic, 20, max_turns=10)
    assert np.all(winners == -1) and np.all(turns == 11)
    result = play_game(classic, [RandomBot(seed=p) for p in range(5)], seed=0, max_turns=10)
    assert not result.finished and result.winner == -1 and result.turns == 11


def brute_force_legal(rules, state):
    """Every (kind, a, b) that apply_move accepts with some count, found by trying them all."""
    table, n, cards_n = rules.table, rules.board.n_territories, rules.board.n_cards
    hand = state.hand(state.current_player)

    def ok(kind, a, b, c):
        return k.apply_move(table, state.s.copy(), state.rng.copy(), kind, a, b, c) == k.OK

    found = set()
    for t in range(n):
        if ok(k.MV_PLACE, t, 0, 1):
            found.add((k.MV_PLACE, t, 0))
        for u in range(n):
            for kind in (k.MV_ATTACK, k.MV_BLITZ, k.MV_FORTIFY):
                if ok(kind, t, u, 1):
                    found.add((kind, t, u))
    for i, c1 in enumerate(hand):
        for j, c2 in enumerate(hand[i + 1:], i + 1):
            for c3 in hand[j + 1:]:
                if ok(k.MV_TRADE, c1, c2, c3):
                    found.add((k.MV_TRADE, c1, c2, c3))
    for kind in (k.MV_END_ATTACK, k.MV_END_TURN):
        if ok(kind, 0, 0, 0):
            found.add((kind, 0, 0))
    if any(ok(k.MV_OCCUPY, 0, 0, c) for c in range(1, 200)):
        found.add((k.MV_OCCUPY,))
    return found


@pytest.mark.parametrize("settings", [dict(), dict(fortify="adjacent", players=3)])
def test_legal_move_list_is_exactly_what_apply_accepts(settings):
    rules = Ruleset.classic(**settings)
    bots = [RandomBot(seed=p) for p in range(rules.settings.players)]
    sampler = np.random.default_rng(1)
    checked = 0
    phases = set()
    for seed in range(4):
        state = rules.new_game(seed)
        while not state.is_over and state.turn < 400:
            if sampler.random() < 0.02:
                listed = set()
                for m in state.legal_moves():
                    for count in {m.lo, m.hi, (m.lo + m.hi) // 2}:
                        trial = state.copy()
                        trial.apply(m.move(count))       # every listed move is accepted...
                        trial.check()
                    if m.kind == k.MV_TRADE:
                        listed.add((m.kind, m.a, m.b, m.c))
                    elif m.kind == k.MV_OCCUPY:
                        listed.add((m.kind,))
                        # ...and counts just outside the range are not
                        for count in (m.lo - 1, m.hi + 1):
                            assert k.apply_move(rules.table, state.s.copy(), state.rng.copy(),
                                                m.kind, 0, 0, count) != k.OK
                    else:
                        listed.add((m.kind, m.a, m.b))
                        for count in (m.lo - 1, m.hi + 1):
                            if m.kind in (k.MV_ATTACK, k.MV_BLITZ) and count == 0:
                                continue                 # 0 means "the default" for these
                            if m.kind in (k.MV_END_ATTACK, k.MV_END_TURN):
                                continue
                            assert k.apply_move(rules.table, state.s.copy(), state.rng.copy(),
                                                m.kind, m.a, m.b, count) != k.OK
                assert listed == brute_force_legal(rules, state)   # and nothing else is
                checked += 1
                phases.add(state.phase_name)
            state.apply(bots[state.current_player].choose(state))
    assert checked > 100
    assert phases == {"reinforce", "attack", "occupy", "fortify"}
