import pytest

from risk_trainer.engine import Board, Ruleset, Settings
from risk_trainer.engine import kernel as k

from .conftest import MINI_MAP


@pytest.fixture(scope="module")
def board():
    return Board.classic()


def test_classic_shape(board):
    assert board.n_territories == 42
    assert board.continents == ("North America", "South America", "Europe", "Africa", "Asia", "Australia")
    assert [len(m) for m in board.continent_members] == [9, 4, 7, 6, 12, 4]
    assert board.continent_bonus == (5, 2, 5, 3, 7, 2)
    assert len(set(board.territories)) == 42


def test_classic_borders(board):
    edges = {frozenset((a, b)) for a, ns in enumerate(board.neighbours) for b in ns}
    assert len(edges) == 83
    for a, ns in enumerate(board.neighbours):
        assert a not in ns
        for b in ns:
            assert a in board.neighbours[b]

    def adjacent(x, y):
        return board.tid(y) in board.neighbours[board.tid(x)]

    for x, y in [
        ("Alaska", "Kamchatka"), ("Greenland", "Iceland"), ("Brazil", "North Africa"),
        ("Central America", "Venezuela"), ("Siam", "Indonesia"), ("Southern Europe", "Egypt"),
        ("East Africa", "Middle East"), ("Western Europe", "North Africa"), ("Ukraine", "Ural"),
    ]:
        assert adjacent(x, y) and adjacent(y, x)
    for x, y in [("Japan", "Alaska"), ("Argentina", "South Africa"), ("India", "Indonesia"),
                 ("Western Australia", "Siam"), ("Greenland", "Great Britain")]:
        assert not adjacent(x, y)


def test_classic_map_is_connected(board):
    seen, todo = {0}, [0]
    while todo:
        for n in board.neighbours[todo.pop()]:
            if n not in seen:
                seen.add(n)
                todo.append(n)
    assert len(seen) == 42


def test_classic_deck(board):
    assert board.n_cards == 44 and board.wild_cards == 2
    assert [board.card_symbol.count(s) for s in range(3)] == [14, 14, 14]


def test_lookup(board):
    assert board.territories[board.tid("alaska")] == "Alaska"
    assert board.continent_of[board.tid("Siam")] == board.cid("asia")
    with pytest.raises(KeyError):
        board.tid("Atlantis")


def test_compiled_adjacency_matches_board(classic):
    b = classic.board
    for a in range(42):
        for c in range(42):
            assert bool(k.is_adjacent(classic.table, a, c)) == (c in b.neighbours[a])


def test_one_way_border_rejected():
    bad = {**MINI_MAP, "adjacency": {**MINI_MAP["adjacency"], "A": ["B", "C"]}}
    with pytest.raises(ValueError):
        Board.from_dict(bad)


def test_custom_map_and_bonus_override():
    rules = Ruleset(Board.from_dict(MINI_MAP), Settings(players=2, continent_bonuses={"East": 9}))
    state = rules.make_state([0, 0, 1, 1, 1], [1] * 5, current_player=1)
    assert state.reinforcements(0) == 3 + 2
    assert state.reinforcements(1) == 3 + 9
