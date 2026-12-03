"""Blitz win rates against known Risk probabilities."""
import numpy as np
import pytest

from risk_trainer.engine import Move
from risk_trainer.engine import kernel as k
from risk_trainer.engine.odds import blitz_outcomes, win_probability

from .conftest import classic_position

# Published odds (e.g. Osborne 2003, "Markov chains for the RISK board game
# revisited") count attacking armies, i.e. one fewer than sit on the territory.
PUBLISHED = {(1, 1): 0.417, (2, 1): 0.754, (3, 1): 0.916, (3, 2): 0.656, (4, 2): 0.785,
             (5, 3): 0.769, (5, 5): 0.506, (10, 10): 0.568}


@pytest.mark.parametrize("matchup, expected", sorted(PUBLISHED.items()))
def test_exact_odds_match_published_tables(matchup, expected):
    attacking, defending = matchup
    assert win_probability(attacking + 1, defending) == pytest.approx(expected, abs=0.0006)


# (armies on the attacking territory, defenders)
MATCHUPS = [(10, 6), (11, 6), (5, 3), (6, 3), (2, 1), (4, 1), (4, 2), (8, 8), (20, 20), (5, 9), (30, 12)]


@pytest.mark.parametrize("attackers, defenders", MATCHUPS)
def test_simulated_dice_match_exact_odds(attackers, defenders):
    rng = np.array([1000 * attackers + defenders], np.uint64)
    trials = 200_000
    wins = k.simulate_blitz(rng, attackers, defenders, 1, trials)
    assert wins / trials == pytest.approx(win_probability(attackers, defenders), abs=0.01)


@pytest.mark.parametrize("attackers, defenders", [(10, 6), (5, 3), (11, 6), (6, 3), (3, 2)])
def test_blitz_move_matches_exact_odds(classic, attackers, defenders):
    """Same check through the real game: a blitz move on the board."""
    start = classic_position(
        classic, {"Alaska": (0, attackers), "Kamchatka": (2, defenders)}, phase="attack")
    kam = classic.board.tid("Kamchatka")
    move = Move.blitz(classic.board.tid("Alaska"), kam)
    trials = 60_000
    wins = 0
    rng = start.rng
    for _ in range(trials):
        s = start.s.copy()
        assert k.apply_move(classic.table, s, rng, *move) == k.OK
        wins += s[k.S_OWNER + kam] == 0
    assert wins / trials == pytest.approx(win_probability(attackers, defenders), abs=0.01)


def test_blitz_keeping_armies_back():
    outcomes = blitz_outcomes(12, 8, stop=4)
    assert sum(outcomes.values()) == pytest.approx(1.0)
    for (a, d), _ in outcomes.items():
        assert d == 0 or a == 4        # it ends in a capture or with exactly 4 left
        assert a >= 4                  # the armies kept back never fight
    assert win_probability(12, 8, stop=4) < win_probability(12, 8)
    rng = np.array([5], np.uint64)
    wins = k.simulate_blitz(rng, 12, 8, 4, 200_000)
    assert wins / 200_000 == pytest.approx(win_probability(12, 8, stop=4), abs=0.01)
