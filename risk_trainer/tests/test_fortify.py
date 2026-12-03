import numpy as np
import pytest

from risk_trainer.engine import IllegalMove, Move, Ruleset
from risk_trainer.engine import kernel as k

from .conftest import classic_position, mini_rules


def fortify_pairs(state):
    return {(m.a, m.b): (m.lo, m.hi) for m in state.legal_moves() if m.kind == k.MV_FORTIFY}


def test_connected_fortify_follows_a_path_through_own_territories():
    rules = mini_rules(players=2)                       # A - B - C - D - E
    state = rules.make_state([0, 0, 0, 1, 0], [5, 1, 3, 2, 4], phase="fortify")
    assert fortify_pairs(state) == {
        (0, 1): (1, 4), (0, 2): (1, 4),                 # A can reach B and C (through B)
        (2, 0): (1, 2), (2, 1): (1, 2),                 # B has one army: it cannot send any
    }                                                   # E is cut off by the enemy on D
    with pytest.raises(IllegalMove) as err:
        state.apply(Move.fortify(0, 4, 1))
    assert err.value.code == k.E_NO_PATH
    state.apply(Move.fortify(0, 2, 4))
    assert state.armies.tolist() == [1, 1, 7, 2, 4]


def test_adjacent_only_fortify():
    rules = mini_rules(players=2, fortify="adjacent")
    state = rules.make_state([0, 0, 0, 1, 0], [5, 1, 3, 2, 4], phase="fortify")
    assert fortify_pairs(state) == {(0, 1): (1, 4), (2, 1): (1, 2)}
    with pytest.raises(IllegalMove) as err:
        state.apply(Move.fortify(0, 2, 1))
    assert err.value.code == k.E_ADJACENT
    state.apply(Move.fortify(0, 1, 2))
    assert state.armies.tolist() == [3, 3, 3, 2, 4]


def test_fortify_limits():
    rules = mini_rules(players=2)
    state = rules.make_state([0, 0, 0, 1, 0], [5, 1, 3, 2, 4], phase="fortify")
    before = state.s.copy()
    cases = [
        (Move.fortify(0, 1, 5), k.E_ARMIES),            # must leave one behind
        (Move.fortify(0, 1, 0), k.E_ARMIES),
        (Move.fortify(1, 0, 1), k.E_ARMIES),            # only one army there
        (Move.fortify(0, 3, 1), k.E_OWNER),             # enemy territory
        (Move.fortify(3, 2, 1), k.E_OWNER),
        (Move.fortify(0, 0, 1), k.E_RANGE),
        (Move.attack(2, 3), k.E_PHASE),                 # too late to attack
    ]
    for move, code in cases:
        with pytest.raises(IllegalMove) as err:
            state.apply(move)
        assert err.value.code == code, move
        assert np.array_equal(state.s, before)


def test_one_fortify_per_turn():
    rules = mini_rules(players=2)
    state = rules.make_state([0, 0, 0, 1, 1], [5, 1, 3, 2, 4], phase="fortify")
    state.apply(Move.fortify(0, 1, 1))
    assert state.current_player == 1 and state.phase_name == "reinforce"   # the turn is over
    with pytest.raises(IllegalMove):
        state.apply(Move.fortify(0, 1, 1))


def test_fortify_can_be_skipped_and_is_not_allowed_earlier():
    rules = mini_rules(players=2)
    state = rules.make_state([0, 0, 0, 1, 1], [5, 1, 3, 2, 4], phase="attack")
    with pytest.raises(IllegalMove):
        state.apply(Move.fortify(0, 1, 1))
    state.apply(Move.end_attack())
    state.apply(Move.end_turn())
    assert state.current_player == 1 and state.armies.tolist() == [5, 1, 3, 2, 4]


def reachable(board, owner, src):
    seen, todo = {src}, [src]
    while todo:
        for n in board.neighbours[todo.pop()]:
            if n not in seen and owner[n] == owner[src]:
                seen.add(n)
                todo.append(n)
    return seen - {src}


@pytest.mark.parametrize("mode", ["connected", "adjacent"])
def test_fortify_list_on_random_classic_positions(mode):
    rules = Ruleset.classic(fortify=mode)
    board = rules.board
    rng = np.random.default_rng(3)
    for _ in range(60):
        owner = rng.integers(0, 3, size=42).tolist()
        armies = rng.integers(1, 5, size=42).tolist()
        owner[0] = 0
        state = rules.make_state(owner, armies, phase="fortify")
        expected = {}
        for t in range(42):
            if owner[t] != 0 or armies[t] < 2:
                continue
            if mode == "connected":
                targets = reachable(board, owner, t)
            else:
                targets = {n for n in board.neighbours[t] if owner[n] == 0}
            for u in targets:
                expected[t, u] = (1, armies[t] - 1)
        assert fortify_pairs(state) == expected
        # and apply agrees with the list for every pair of territories
        for t in range(42):
            for u in range(42):
                code = k.apply_move(rules.table, state.s.copy(), state.rng, k.MV_FORTIFY, t, u, 1)
                assert (code == k.OK) == ((t, u) in expected)


def test_long_path_on_the_classic_map(classic):
    chain = ["Alaska", "Kamchatka", "Mongolia", "China", "Siam", "Indonesia"]
    state = classic_position(classic, {n: (0, 2) for n in chain}, phase="fortify")
    a, i = classic.board.tid("Alaska"), classic.board.tid("Indonesia")
    assert (a, i) in fortify_pairs(state)
    state.apply(Move.fortify(a, i, 1))
    assert state.armies[i] == 3 and state.armies[a] == 1
