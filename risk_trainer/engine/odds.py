"""Exact battle odds, worked out from the dice rather than simulated.

Army counts follow the engine: `attackers` is the number of armies on the
attacking territory, of which one must stay behind.  (Published odds tables
usually count only the armies that can attack, i.e. attackers - 1.)
"""
from __future__ import annotations

from functools import lru_cache
from itertools import product


@lru_cache(maxsize=None)
def roll_odds(att_dice: int, def_dice: int) -> dict[tuple[int, int], float]:
    """Chance of each (attacker losses, defender losses) for one roll."""
    counts: dict[tuple[int, int], int] = {}
    for dice in product(range(1, 7), repeat=att_dice + def_dice):
        att = sorted(dice[:att_dice], reverse=True)
        dfd = sorted(dice[att_dice:], reverse=True)
        al = dl = 0
        for a, d in zip(att, dfd):
            if a > d:
                dl += 1
            else:
                al += 1
        counts[al, dl] = counts.get((al, dl), 0) + 1
    total = 6 ** (att_dice + def_dice)
    return {outcome: n / total for outcome, n in counts.items()}


@lru_cache(maxsize=None)
def blitz_outcomes(attackers: int, defenders: int, stop: int = 1) -> dict[tuple[int, int], float]:
    """Chance of each final (attacker armies, defender armies) after a blitz
    that keeps `stop` armies back on the attacking territory."""
    if defenders == 0 or attackers <= stop:
        return {(attackers, defenders): 1.0}
    result: dict[tuple[int, int], float] = {}
    for (al, dl), p in roll_odds(min(3, attackers - stop), min(2, defenders)).items():
        for end, q in blitz_outcomes(attackers - al, defenders - dl, stop).items():
            result[end] = result.get(end, 0.0) + p * q
    return result


def win_probability(attackers: int, defenders: int, stop: int = 1) -> float:
    """Chance a blitz captures the territory."""
    return sum(p for (_, d), p in blitz_outcomes(attackers, defenders, stop).items() if d == 0)
