"""Shared helpers for building positions by hand."""
from __future__ import annotations

import pytest

from risk_trainer.engine import Board, Ruleset, Settings

# A five-territory strip:  A - B - C - D - E   (West = A, B; East = C, D, E)
MINI_MAP = {
    "name": "mini",
    "continents": [
        {"name": "West", "bonus": 2, "territories": ["A", "B"]},
        {"name": "East", "bonus": 3, "territories": ["C", "D", "E"]},
    ],
    "adjacency": {"A": ["B"], "B": ["A", "C"], "C": ["B", "D"], "D": ["C", "E"], "E": ["D"]},
    "cards": {"wilds": 2, "symbols": {"A": "infantry", "B": "cavalry", "C": "artillery",
                                      "D": "infantry", "E": "cavalry"}},
}


@pytest.fixture(scope="session")
def classic() -> Ruleset:
    return Ruleset.classic()


def mini_rules(**settings) -> Ruleset:
    settings.setdefault("players", 3)
    return Ruleset(Board.from_dict(MINI_MAP), Settings(**settings))


def classic_position(rules: Ruleset, holdings: dict, default=(1, 1), **kwargs):
    """Position on the classic map.  `holdings` maps territory name ->
    (player, armies); every other territory gets `default`."""
    board = rules.board
    owner = [default[0]] * board.n_territories
    armies = [default[1]] * board.n_territories
    for name, (player, count) in holdings.items():
        owner[board.tid(name)] = player
        armies[board.tid(name)] = count
    return rules.make_state(owner, armies, **kwargs)


def cards(rules: Ruleset, *names: str) -> list[int]:
    """Card ids by territory name; 'wild1' / 'wild2' for the wild cards."""
    n = rules.board.n_territories
    return [n + int(x[4:]) - 1 if x.startswith("wild") else rules.board.tid(x) for x in names]
