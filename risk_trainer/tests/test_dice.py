from fractions import Fraction
from itertools import product

import numpy as np
import pytest

from risk_trainer.engine import kernel as k
from risk_trainer.engine.odds import roll_odds

# Chance of (attacker losses, defender losses) for one roll; the standard Risk figures.
KNOWN = {
    (3, 2): {(0, 2): Fraction(2890, 7776), (1, 1): Fraction(2611, 7776), (2, 0): Fraction(2275, 7776)},
    (3, 1): {(0, 1): Fraction(855, 1296), (1, 0): Fraction(441, 1296)},
    (2, 2): {(0, 2): Fraction(295, 1296), (1, 1): Fraction(420, 1296), (2, 0): Fraction(581, 1296)},
    (2, 1): {(0, 1): Fraction(125, 216), (1, 0): Fraction(91, 216)},
    (1, 2): {(0, 1): Fraction(55, 216), (1, 0): Fraction(161, 216)},
    (1, 1): {(0, 1): Fraction(15, 36), (1, 0): Fraction(21, 36)},
}


@pytest.mark.parametrize("dice, expected", [
    ((6, 5, 4, 5, 4), (0, 2)),   # attacker wins both
    ((6, 3, 1, 6, 2), (1, 1)),   # tie on the top die goes to the defender
    ((1, 0, 0, 1, 0), (1, 0)),   # 1 v 1 tie
    ((5, 0, 0, 4, 4), (0, 1)),   # one attacker die: only one comparison
    ((6, 6, 6, 1, 0), (0, 1)),   # one defender die: only one comparison
    ((3, 3, 3, 3, 3), (2, 0)),   # all ties
    ((2, 6, 4, 3, 5), (0, 2)),   # dice are sorted first: 6 v 5, 4 v 3
    ((1, 2, 0, 2, 1), (2, 0)),   # 2 v 2 tie, 1 v 1 tie
    ((6, 1, 0, 5, 2), (1, 1)),
])
def test_resolve_dice(dice, expected):
    assert tuple(k.resolve_dice(*dice)) == expected


@pytest.mark.parametrize("att, dfd", sorted(KNOWN))
def test_every_dice_combination(att, dfd):
    """Run all 6^n rolls through the engine's comparison; counts must equal
    the known fractions exactly."""
    counts = {}
    for dice in product(range(1, 7), repeat=att + dfd):
        a = list(dice[:att]) + [0] * (3 - att)
        d = list(dice[att:]) + [0] * (2 - dfd)
        outcome = tuple(int(x) for x in k.resolve_dice(*a, *d))
        counts[outcome] = counts.get(outcome, 0) + 1
    total = 6 ** (att + dfd)
    assert {o: Fraction(n, total) for o, n in counts.items()} == KNOWN[att, dfd]
    assert {o: Fraction(p).limit_denominator(7776) for o, p in roll_odds(att, dfd).items()} == KNOWN[att, dfd]


@pytest.mark.parametrize("att, dfd", sorted(KNOWN))
def test_rolled_dice_match_the_odds(att, dfd):
    rng = np.array([1234 + 10 * att + dfd], np.uint64)
    trials = 300_000
    counts = {}
    for _ in range(trials):
        outcome = k.roll_battle(rng, att, dfd)
        counts[outcome] = counts.get(outcome, 0) + 1
    assert set(counts) == set(KNOWN[att, dfd])
    for outcome, p in KNOWN[att, dfd].items():
        assert abs(counts[outcome] / trials - float(p)) < 0.004
        assert sum(outcome) == min(att, dfd)


def test_rng_is_reproducible_and_fair():
    a = np.array([42], np.uint64)
    b = np.array([42], np.uint64)
    assert [int(k.rng_next(a)) for _ in range(50)] == [int(k.rng_next(b)) for _ in range(50)]
    c = np.array([43], np.uint64)
    assert int(k.rng_next(c)) != int(k.rng_next(a))
    faces = np.bincount([k.rng_below(a, 6) for _ in range(120_000)], minlength=6)
    assert len(faces) == 6
    assert np.all(np.abs(faces - 20_000) < 600)   # about 4 standard deviations
