"""A bot that plays uniformly random legal moves."""
from __future__ import annotations

from typing import Optional

import numpy as np

from ..engine import kernel as k
from ..engine.state import GameState, Move, _rng_array


class RandomBot:
    """Picks a legal move at random, then a random count within its range
    (armies to place or move, dice to roll, armies a blitz keeps back).

    Same policy as the compiled ``kernel.random_move``; pass ``rng=state.rng``
    to share the game's generator and reproduce ``state.play_random()`` exactly.
    """

    name = "random"

    def __init__(self, seed: int = 0, rng: Optional[np.ndarray] = None):
        self.rng = rng if rng is not None else _rng_array(seed)

    def choose(self, state: GameState) -> Move:
        rows = state.legal_array()
        kind, a, b, c, lo, hi = rows[k.rng_below(self.rng, len(rows))].tolist()
        if kind != k.MV_TRADE:
            c = lo + int(k.rng_below(self.rng, hi - lo + 1)) if hi > lo else lo
        return Move(kind, a, b, c)
