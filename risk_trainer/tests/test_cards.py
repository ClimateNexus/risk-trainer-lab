import numpy as np
import pytest

from risk_trainer.engine import IllegalMove, Move, Ruleset
from risk_trainer.engine import kernel as k

from .conftest import cards, classic_position, mini_rules

INF = ["Alaska", "Venezuela", "Peru"]
CAV = ["Greenland", "Alberta", "Ontario"]
ART = ["Northwest Territory", "Western United States", "Eastern United States"]


def value(rules, names, trades=0):
    state = classic_position(rules, {"Japan": (0, 1)}, trades=trades)
    return int(k.set_value(rules.table, state.s, *cards(rules, *names)))


def test_fixed_values_default(classic):
    assert value(classic, INF) == 4
    assert value(classic, CAV) == 6
    assert value(classic, ART) == 8
    assert value(classic, ["Alaska", "Greenland", "Northwest Territory"]) == 10
    assert value(classic, INF, trades=7) == 4                       # fixed: no escalation


def test_invalid_sets(classic):
    assert value(classic, ["Alaska", "Venezuela", "Greenland"]) == -1     # two infantry + cavalry
    assert value(classic, ["Greenland", "Alberta", "Western United States"]) == -1
    assert value(classic, ["Alaska", "Alaska", "Venezuela"]) == -1        # same card twice


def test_wild_cards(classic):
    assert value(classic, ["wild1", "Alaska", "Venezuela"]) == 4          # completes three infantry
    assert value(classic, ["Greenland", "wild2", "Alberta"]) == 6
    assert value(classic, ["wild1", "Alaska", "Greenland"]) == 10         # completes one of each
    assert value(classic, ["wild1", "wild2", "Northwest Territory"]) == 10   # best available
    rules = Ruleset.classic(fixed_cavalry=20)
    assert value(rules, ["wild1", "wild2", "Greenland"]) == 20


def test_fixed_values_configurable_and_flat():
    rules = Ruleset.classic(fixed_artillery=4, fixed_infantry=6, fixed_cavalry=8, fixed_mixed=12)
    assert [value(rules, s) for s in (INF, CAV, ART)] == [6, 8, 4]
    assert value(rules, ["Alaska", "Greenland", "Northwest Territory"]) == 12
    flat = Ruleset.classic(fixed_flat=10)
    assert [value(flat, s) for s in (INF, CAV, ART)] == [10, 10, 10]
    assert value(flat, ["wild1", "Alaska", "Greenland"]) == 10


def test_escalating_values():
    rules = Ruleset.classic(card_mode="escalating")
    expected = [4, 6, 8, 10, 12, 15, 20, 25, 30, 35]
    assert [value(rules, INF, trades=i) for i in range(10)] == expected
    assert value(rules, ART, trades=3) == value(rules, CAV, trades=3) == 10   # set type is irrelevant
    assert value(rules, ["Alaska", "Venezuela", "Greenland"], trades=3) == -1
    custom = Ruleset.classic(card_mode="escalating", escalating_values=(5, 10), escalating_step=3)
    assert [value(custom, INF, trades=i) for i in range(5)] == [5, 10, 13, 16, 19]


def test_escalation_counts_trades_by_all_players():
    rules = Ruleset(mini_rules().board, mini_rules(players=2, card_mode="escalating").settings)
    # cards: A inf(0) B cav(1) C art(2) D inf(3) E cav(4) wild(5) wild(6)
    state = rules.make_state([0, 0, 1, 1, 1], [5] * 5, hands=[[0, 1, 2], [3, 4, 5]])
    base = state.pending
    state.apply(Move.trade(0, 1, 2))
    assert state.pending == base + 4 and state.trades == 1
    state.apply(Move.place(0, state.pending))
    state.apply(Move.end_attack())
    state.apply(Move.end_turn())
    base = state.pending
    state.apply(Move.trade(3, 4, 5))
    assert state.pending == base + 6 and state.trades == 2


def test_trade_moves_cards_and_pays_armies(classic):
    hand = cards(classic, *INF)
    state = classic_position(classic, {"Japan": (0, 3)}, hands=[hand])
    assert state.pending == 3 and state.hand(0) == sorted(hand)
    assert [m for m in state.legal_moves() if m.kind == k.MV_TRADE] == [
        (k.MV_TRADE, *sorted(hand), 4, 4)]
    state.apply(Move.trade(*hand))
    assert state.pending == 3 + 4
    assert state.hand(0) == [] and state.hand_sizes[0] == 0 and state.trades == 1
    assert all(state.card_location[c] == k.CARD_DISCARD for c in hand)
    assert state.armies.sum() == 41 + 3          # no territory bonus: player 0 owns none of them
    state.check()


def test_territory_bonus(classic):
    hand = cards(classic, *INF)
    alaska, peru = classic.board.tid("Alaska"), classic.board.tid("Peru")
    # Default: once per trade, on the first listed card whose territory you own.
    state = classic_position(classic, {"Alaska": (0, 3), "Peru": (0, 1)}, hands=[hand])
    state.apply(Move.trade(*hand))
    assert state.armies[alaska] == 5 and state.armies[peru] == 1
    assert state.armies[classic.board.tid("Venezuela")] == 1         # not owned: nothing
    assert state.pending == 3 + 4
    state = classic_position(classic, {"Alaska": (0, 3), "Peru": (0, 1)}, hands=[hand])
    state.apply(Move.trade(peru, alaska, hand[1]))                   # the order picks the territory
    assert state.armies[peru] == 3 and state.armies[alaska] == 3
    state = classic_position(classic, {"Peru": (0, 1)}, hands=[hand])
    state.apply(Move.trade(*hand))                                   # skips cards you do not own
    assert state.armies[peru] == 3

    every = Ruleset.classic(territory_bonus_max_cards=3)
    state = classic_position(every, {"Alaska": (0, 3), "Peru": (0, 1)}, hands=[hand])
    state.apply(Move.trade(*hand))
    assert state.armies[alaska] == 5 and state.armies[peru] == 3     # +2 for each owned card

    none = Ruleset.classic(territory_bonus=0)
    state = classic_position(none, {"Alaska": (0, 3)}, hands=[hand])
    state.apply(Move.trade(*hand))
    assert state.armies[alaska] == 3


def test_bad_trades_are_rejected(classic):
    hand = cards(classic, *INF)
    other = cards(classic, *CAV)
    state = classic_position(classic, {"Japan": (0, 3)}, hands=[hand + other[:1], other[1:]])
    before = state.s.copy()
    for bad in [Move.trade(*other),                      # not all mine
                Move.trade(hand[0], hand[1], other[0]),  # mine, but not a set
                Move.trade(hand[0], hand[0], hand[1]),
                Move.trade(hand[0], hand[1], 99)]:
        with pytest.raises(IllegalMove):
            state.apply(bad)
        assert np.array_equal(state.s, before)
    state.apply(Move.place(classic.board.tid("Japan"), 3))
    with pytest.raises(IllegalMove) as err:              # attack phase now
        state.apply(Move.trade(*hand))
    assert err.value.code == k.E_PHASE


def test_no_trade_offered_without_a_set(classic):
    hand = cards(classic, "Alaska", "Venezuela", "Greenland", "Alberta")
    state = classic_position(classic, {"Japan": (0, 3)}, hands=[hand])
    assert all(m.kind == k.MV_PLACE for m in state.legal_moves())
    assert not state.must_trade()


def test_forced_trade_at_five_cards(classic):
    hand = cards(classic, "Alaska", "Venezuela", "Greenland", "Alberta", "Northwest Territory")
    state = classic_position(classic, {"Japan": (0, 3)}, hands=[hand])
    assert state.must_trade()
    legal = state.legal_moves()
    assert legal and all(m.kind == k.MV_TRADE and m.lo == 10 for m in legal)
    assert len(legal) == 4                               # 2 infantry x 2 cavalry x 1 artillery
    with pytest.raises(IllegalMove) as err:
        state.apply(Move.place(classic.board.tid("Japan"), 1))
    assert err.value.code == k.E_MUST_TRADE
    state.apply(legal[0].move())
    assert not state.must_trade() and state.hand_sizes[0] == 2 and state.pending == 13
    assert all(m.kind == k.MV_PLACE for m in state.legal_moves())


def test_any_five_cards_contain_a_set(classic):
    """So a forced trade is always possible."""
    rng = np.random.default_rng(0)
    for _ in range(300):
        hand = rng.choice(44, size=5, replace=False).tolist()
        state = classic_position(classic, {"Japan": (0, 3)}, hands=[hand])
        assert any(m.kind == k.MV_TRADE for m in state.legal_moves())


def test_huge_hand_does_not_overflow_the_move_list(classic):
    state = classic_position(classic, {"Japan": (0, 3)}, hands=[list(range(44))])
    legal = state.legal_array()
    assert len(legal) == k.MAX_TRADE_ROWS and np.all(legal[:, 0] == k.MV_TRADE)
    state.apply(Move.trade(*legal[-1, 1:4]))
    state.check()


def capture(rules, state, src="Alaska", dst="Kamchatka"):
    state.apply(Move.blitz(rules.board.tid(src), rules.board.tid(dst)))
    if state.phase_name == "occupy":
        state.apply(Move.occupy(state.armies[rules.board.tid(src)] - 1))   # everyone moves in
    assert state.owner[rules.board.tid(dst)] == 0
    return state


def test_card_only_after_a_capture_and_only_one(classic):
    holdings = {"Alaska": (0, 60), "Kamchatka": (2, 1), "Japan": (3, 1), "Mongolia": (2, 1)}
    quiet = classic_position(classic, holdings, phase="attack")
    quiet.apply(Move.end_attack())
    quiet.apply(Move.end_turn())
    assert quiet.hand_sizes[0] == 0 and quiet.current_player == 1

    state = classic_position(classic, holdings, phase="attack")
    capture(classic, state)
    capture(classic, state, "Kamchatka", "Japan")
    capture(classic, state, "Japan", "Mongolia")
    state.apply(Move.end_attack())
    assert state.hand_sizes[0] == 0                      # the card comes at the end of the turn
    state.apply(Move.end_turn())
    assert state.hand_sizes[0] == 1 and len(state.hand(0)) == 1
    assert np.count_nonzero(state.card_location == k.CARD_PILE) == 43
    state.check()


def test_discards_are_reshuffled_when_the_pile_is_empty(classic):
    state = classic_position(
        classic, {"Alaska": (0, 60), "Kamchatka": (2, 1), "Japan": (2, 1)}, phase="attack",
        hands=[[], [0, 1, 2]], discards=range(3, 44))
    assert np.count_nonzero(state.card_location == k.CARD_PILE) == 0
    capture(classic, state)
    state.apply(Move.end_attack())
    state.apply(Move.end_turn())
    assert state.hand_sizes[0] == 1 and state.hand(0)[0] >= 3
    assert np.count_nonzero(state.card_location == k.CARD_PILE) == 40
    assert np.count_nonzero(state.card_location == k.CARD_DISCARD) == 0


def test_no_card_when_every_card_is_held(classic):
    state = classic_position(
        classic, {"Alaska": (0, 60), "Kamchatka": (2, 1), "Japan": (2, 1)}, phase="attack",
        hands=[[], list(range(0, 22)), list(range(22, 44))])
    capture(classic, state)
    state.apply(Move.end_attack())
    state.apply(Move.end_turn())
    assert state.hand_sizes[0] == 0
    state.check()
