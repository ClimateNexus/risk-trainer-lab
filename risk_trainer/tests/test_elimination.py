import numpy as np
import pytest

from risk_trainer.engine import IllegalMove, Move
from risk_trainer.engine import kernel as k

from .conftest import mini_rules

# Mini map: A(0) - B(1) - C(2) - D(3) - E(4).  Cards: 0 inf, 1 cav, 2 art, 3 inf, 4 cav, 5 & 6 wild.


def knock_out(state, src, dst):
    """Blitz with a huge stack; follow in with the minimum."""
    state.apply(Move.blitz(src, dst))
    if state.phase_name == "occupy":
        state.apply(Move.occupy(state.pending_occupy[2]))
    assert state.owner[dst] == state.owner[src]


def test_elimination_transfers_cards_and_sets_placing():
    rules = mini_rules(players=3)
    state = rules.make_state([0, 0, 1, 2, 2], [1, 50, 1, 4, 4], phase="attack",
                             hands=[[0], [1, 3], [5]])
    knock_out(state, 1, 2)
    assert state.territory_counts == [3, 0, 2]
    assert not state.is_alive(1) and state.ranks == [0, 3, 0]         # first out of three = third
    assert state.hand(0) == [0, 1, 3] and state.hand(1) == [] and state.hand(2) == [5]
    assert state.hand_sizes == [3, 0, 1]
    assert state.phase_name == "attack" and not state.is_over        # three cards: no forced trade
    state.check()
    state.apply(Move.end_attack())
    state.apply(Move.end_turn())
    assert state.current_player == 2                                 # player 1 is skipped
    assert state.hand_sizes[0] == 4                                  # plus the card for capturing
    state.apply(Move.place(3, state.pending))
    state.apply(Move.end_attack())
    state.apply(Move.end_turn())
    assert state.current_player == 0


def test_forced_trade_straight_after_an_elimination():
    rules = mini_rules(players=3)
    state = rules.make_state([0, 0, 1, 2, 2], [1, 50, 1, 4, 4], phase="attack",
                             hands=[[0, 1], [2, 3, 4, 6], [5]])
    knock_out(state, 1, 2)
    assert state.hand_sizes[0] == 6                      # "over 5": back to the draft
    assert state.phase_name == "reinforce" and state.must_trade() and state.pending == 0
    legal = state.legal_moves()
    assert legal and all(m.kind == k.MV_TRADE for m in legal)
    with pytest.raises(IllegalMove):
        state.apply(Move.end_attack())
    armies_before = int(state.armies.sum())
    state.apply(Move.trade(0, 1, 2))            # one of each: 10, plus 2 on A (the first card I own)
    assert state.pending == 10 and int(state.armies.sum()) == armies_before + 2
    assert state.hand_sizes[0] == 3 and state.phase_name == "reinforce"
    state.apply(Move.place(2, 10))
    assert state.phase_name == "attack" and state.current_player == 0     # the attack carries on
    state.check()
    state.apply(Move.attack(2, 3))                                        # legal again


def test_no_optional_trade_in_the_middle_of_a_turn():
    rules = mini_rules(players=3)
    state = rules.make_state([0, 0, 1, 2, 2], [1, 60, 1, 4, 4], phase="attack",
                             hands=[[0, 1, 2, 5], [3, 4, 6], []])
    knock_out(state, 1, 2)
    assert state.hand_sizes[0] == 7 and state.must_trade()
    state.apply(Move.trade(0, 1, 2))
    assert state.hand_sizes[0] == 4 and not state.must_trade()
    # Four cards including a set, but below the limit: only placing is allowed now.
    assert all(m.kind == k.MV_PLACE for m in state.legal_moves())
    with pytest.raises(IllegalMove) as err:
        state.apply(Move.trade(3, 4, 5))
    assert err.value.code == k.E_NO_TRADE
    state.apply(Move.place(0, state.pending))
    assert state.phase_name == "attack"


def test_five_cards_after_an_elimination_wait_for_the_next_turn():
    hands = [[0, 1], [2, 3, 4], [5]]
    strict = mini_rules(players=3, elimination_trade_at=5)    # setting: trade at five straight away
    state = strict.make_state([0, 0, 1, 2, 2], [1, 50, 1, 4, 4], phase="attack", hands=hands)
    knock_out(state, 1, 2)
    assert state.hand_sizes[0] == 5 and state.phase_name == "reinforce" and state.must_trade()

    rules = mini_rules(players=3)                             # default: only when over five
    state = rules.make_state([0, 0, 1, 2, 2], [1, 50, 1, 4, 4], phase="attack", hands=hands)
    knock_out(state, 1, 2)
    assert state.hand_sizes[0] == 5 and state.phase_name == "attack"
    state.apply(Move.end_attack())
    state.apply(Move.end_turn())
    state.apply(Move.place(3, state.pending))
    state.apply(Move.end_attack())
    state.apply(Move.end_turn())
    assert state.current_player == 0 and state.must_trade()   # forced at the start of the next turn


def test_last_player_standing_wins():
    rules = mini_rules(players=3)
    state = rules.make_state([0, 0, 1, 2, 2], [1, 90, 1, 1, 1], phase="attack",
                             hands=[[0, 1], [2, 3, 4, 6], [5]])
    state.apply(Move.blitz(1, 2))
    state.apply(Move.occupy(state.armies[1] - 1))
    assert state.must_trade()
    state.apply(Move.trade(0, 1, 2))
    state.apply(Move.place(2, state.pending))
    state.apply(Move.blitz(2, 3))
    state.apply(Move.occupy(state.armies[2] - 1))
    assert not state.is_over and state.winner == -1
    state.apply(Move.blitz(3, 4))
    assert state.is_over and state.winner == 0 and state.phase_name == "game_over"
    assert state.ranks == [1, 3, 2]
    assert state.territory_counts == [5, 0, 0] and np.all(state.owner == 0) and np.all(state.armies >= 1)
    assert state.hand_sizes == [6 - 3 + 1, 0, 0]      # no end-of-turn card: the game is over
    assert state.legal_moves() == []
    state.check()
    with pytest.raises(IllegalMove) as err:
        state.apply(Move.end_attack())
    assert err.value.code == k.E_GAME_OVER


def test_two_player_game_ends_on_first_elimination():
    rules = mini_rules(players=2)
    state = rules.make_state([0, 0, 0, 0, 1], [1, 1, 1, 70, 2], phase="attack")
    state.apply(Move.blitz(3, 4))
    assert state.is_over and state.winner == 0 and state.ranks == [1, 2]
    state.check()


def test_positions_can_start_with_eliminated_players():
    rules = mini_rules(players=3)
    state = rules.make_state([0, 0, 2, 2, 2], [2] * 5, current_player=2)
    assert state.ranks == [0, 3, 0] and not state.is_alive(1)
    state.apply(Move.place(2, state.pending))
    state.apply(Move.end_attack())
    state.apply(Move.end_turn())
    assert state.current_player == 0
