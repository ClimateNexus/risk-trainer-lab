"""The grudge record: who has hurt whom, kept up to date by GameState.apply."""
import numpy as np
import pytest

from risk_trainer.engine import IllegalMove, Move, memory

from .conftest import mini_rules

# Mini map: A(0) - B(1) - C(2) - D(3) - E(4).  West = A, B (bonus 2); East = C, D, E (bonus 3).


def test_a_new_game_has_no_grudges(classic):
    state = classic.new_game(1)
    assert state.mem.shape == (memory.MEM_SIZE,) and not state.mem.any()
    assert state.grudge(0, 1) == 0.0


def test_capture_adds_armies_lost_plus_territory():
    rules = mini_rules(players=3)
    # Player 1 holds C and D but not all of East, so no continent bonus is at stake.
    state = rules.make_state([0, 0, 1, 1, 2], [1, 50, 3, 4, 4], phase="attack")
    state.apply(Move.blitz(1, 2))
    assert state.owner[2] == 0
    assert state.grudge(1, 0) == 3 + memory.CAPTURE_HARM
    assert state.grudge(0, 1) == 0.0 and state.grudge(2, 0) == 0.0


def test_breaking_a_held_continent_adds_its_bonus():
    rules = mini_rules(players=2)
    state = rules.make_state([0, 0, 1, 1, 1], [1, 50, 1, 4, 4], phase="attack")
    state.apply(Move.blitz(1, 2))
    assert state.owner[2] == 0
    assert state.grudge(1, 0) == 1 + memory.CAPTURE_HARM + memory.BONUS_HARM * 3


def test_a_single_roll_counts_only_the_armies_lost():
    rules = mini_rules(players=2)
    state = rules.make_state([0, 0, 1, 1, 1], [1, 9, 9, 4, 4], phase="attack", seed=3)
    state.apply(Move.attack(1, 2))
    assert state.owner[2] == 1
    assert state.grudge(1, 0) == state.last_losses[1]
    assert state.grudge(0, 1) == 0.0          # losing your own attackers is not the defender's doing


def test_hitting_back_pays_a_grudge_down():
    rules = mini_rules(players=3)
    state = rules.make_state([0, 0, 1, 1, 2], [1, 50, 2, 4, 4], phase="attack")
    state.mem[0 * 6 + 1] = 3.0                 # player 0 already holds 3 against player 1
    state.apply(Move.blitz(1, 2))              # harm dealt: 2 armies + the territory = 4
    assert state.grudge(0, 1) == 0.0           # paid off in full, never negative
    assert state.grudge(1, 0) == 4.0


def test_grudges_fade_at_the_start_of_the_holders_turn():
    rules = mini_rules(players=3)
    state = rules.make_state([0, 0, 1, 1, 2], [3, 3, 3, 3, 3], phase="fortify")
    state.mem[1 * 6 + 0] = 10.0
    state.mem[2 * 6 + 0] = 10.0
    state.apply(Move.end_turn())
    assert state.current_player == 1
    assert state.grudge(1, 0) == pytest.approx(10.0 * memory.DECAY)
    assert state.grudge(2, 0) == 10.0          # not player 2's turn yet


def test_an_eliminated_player_is_forgotten():
    rules = mini_rules(players=3)
    state = rules.make_state([0, 0, 1, 2, 2], [1, 50, 1, 4, 4], phase="attack")
    state.mem[1 * 6 + 2] = 5.0
    state.mem[2 * 6 + 1] = 7.0
    state.apply(Move.blitz(1, 2))
    assert not state.is_alive(1)
    assert state.grudge(1, 0) == 0.0 and state.grudge(1, 2) == 0.0 and state.grudge(2, 1) == 0.0


def test_copies_are_independent_and_illegal_moves_change_nothing():
    rules = mini_rules(players=3)
    state = rules.make_state([0, 0, 1, 1, 2], [1, 50, 3, 4, 4], phase="attack")
    state.mem[2 * 6 + 0] = 4.0
    twin = state.copy()
    twin.apply(Move.blitz(1, 2))
    assert twin.grudge(1, 0) > 0 and state.grudge(1, 0) == 0.0
    before = state.mem.copy()
    with pytest.raises(IllegalMove):
        state.apply(Move.blitz(0, 2))          # A is not next to C
    assert np.array_equal(state.mem, before)
