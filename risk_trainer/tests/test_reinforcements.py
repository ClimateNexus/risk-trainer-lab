import pytest

from risk_trainer.engine import Move, Ruleset

from .conftest import classic_position, mini_rules

NA = ["Alaska", "Northwest Territory", "Greenland", "Alberta", "Ontario", "Quebec",
      "Western United States", "Eastern United States", "Central America"]
SA = ["Venezuela", "Peru", "Brazil", "Argentina"]
AUS = ["Indonesia", "New Guinea", "Western Australia", "Eastern Australia"]
SCATTERED = ["Iceland", "Egypt", "Japan", "India", "Congo", "Ural", "Siam", "Ukraine",
             "Madagascar", "Mongolia", "Great Britain", "Yakutsk", "China", "Irkutsk"]


def holding(rules, names, **kwargs):
    return classic_position(rules, {n: (0, 1) for n in names}, **kwargs)


@pytest.mark.parametrize("count, expected", [(1, 3), (8, 3), (9, 3), (11, 3), (12, 4), (14, 4)])
def test_territory_count_with_minimum_three(classic, count, expected):
    state = holding(classic, SCATTERED[:count])
    assert state.territory_counts[0] == count
    assert state.continents_held(0) == []
    assert state.reinforcements(0) == expected


def test_continent_bonuses(classic):
    assert holding(classic, AUS).reinforcements(0) == 3 + 2
    assert holding(classic, SA).reinforcements(0) == 3 + 2
    assert holding(classic, NA).reinforcements(0) == 3 + 5
    assert holding(classic, NA + SA).reinforcements(0) == 13 // 3 + 5 + 2
    assert holding(classic, NA[:-1] + SA).reinforcements(0) == 12 // 3 + 2      # NA one short
    assert holding(classic, NA + SA + AUS + SCATTERED).reinforcements(0) == 31 // 3 + 5 + 2 + 2
    everything_but_japan = classic_position(classic, {"Japan": (1, 1)}, default=(0, 1))
    assert everything_but_japan.reinforcements(0) == 41 // 3 + 5 + 2 + 5 + 3 + 2   # no Asia
    assert everything_but_japan.reinforcements(1) == 3


def test_each_continent_bonus(classic):
    board = classic.board
    for c, members in enumerate(board.continent_members):
        owner = [1] * 42
        for t in members:
            owner[t] = 0
        state = classic.make_state(owner, [1] * 42)
        assert state.continents_held(0) == [c]
        assert state.reinforcements(0) == max(3, len(members) // 3) + board.continent_bonus[c]


def test_bonuses_and_minimum_are_configurable():
    rules = Ruleset.classic(continent_bonuses={"Australia": 4, "Asia": 10}, min_reinforcements=5,
                            territories_per_army=2)
    assert holding(rules, AUS).reinforcements(0) == 5 + 4
    assert holding(rules, SA).reinforcements(0) == 5 + 2
    assert holding(rules, SCATTERED).reinforcements(0) == 14 // 2


def test_turn_starts_with_reinforcements_to_place(classic):
    state = holding(classic, NA + SA, current_player=0)
    assert state.phase_name == "reinforce" and state.pending == 11
    alaska = classic.board.tid("Alaska")
    state.apply(Move.place(alaska, 4))
    assert state.pending == 7 and state.armies[alaska] == 5 and state.phase_name == "reinforce"
    state.apply(Move.place(alaska, 7))
    assert state.pending == 0 and state.armies[alaska] == 12 and state.phase_name == "attack"


def test_next_player_gets_their_own_reinforcements():
    rules = mini_rules(players=2)
    state = rules.make_state([0, 0, 1, 1, 1], [3] * 5, current_player=0, phase="fortify")
    state.apply(Move.end_turn())
    assert state.current_player == 1 and state.phase_name == "reinforce"
    assert state.pending == 3 + 3 and state.turn == 2
