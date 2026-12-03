"""Compiled use of the style network: which persona dials should a player who
looks ahead be imagined with, in this position?

The style network (see learn/policy.py) reads a position from the mover's
point of view (layout version 1: the board only) and gives a weight to every
row of a fixed table of styles.  ``style_dials`` turns that into six dials:
the weighted mix of the table (``MIX``), or one row drawn by those weights
(``DRAW``).  ``mc_kernel.evaluate`` calls it at the start of each turn of a
player it is driving, so that inside an imagined game such a player's style
follows the position instead of staying fixed.

The network travels as the two arrays ``value_kernel.pack`` makes, plus the
style table.  Python code should normally use ``MonteCarloBot(policy=...)``.
"""
from __future__ import annotations

import math

import numpy as np

from ..bots.persona_kernel import N_DIALS
from ..engine._jit import njit
from .value_kernel import encode, feature_count, pack, run_layers

MIX = 0         # the dials are the weighted average of the table's styles
DRAW = 1        # the dials are one style, drawn by its weight
BEST = 2        # the dials are the style with the highest score

__all__ = ["MIX", "DRAW", "BEST", "pack", "no_policy", "scratch", "style_weights", "style_dials"]


def no_policy() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """What to pass when there is no style network: ``shape[0] == 0`` says so."""
    return np.zeros(1, np.float32), np.zeros(2, np.int64), np.zeros((1, N_DIALS))


def scratch(R, shape) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The scratch arrays ``style_dials`` needs for this map and network."""
    widest = int(max(shape[2:], default=1))
    return (np.zeros(feature_count(R, 1), np.float32), np.zeros(widest, np.float32),
            np.zeros(widest, np.float32))


@njit
def style_weights(R, S, seat, net, shape, x, a, b):
    """Run the style network for player `seat` in position S and leave the
    weight of each table style (they sum to 1) at the start of `a`.  Returns
    how many styles there are.  x, a and b are scratch arrays (``scratch``)."""
    encode(R, S, seat, np.zeros((1, 1)), np.zeros(1), 1, x)
    k = run_layers(x, net, shape, a, b)
    top = a[0]
    for i in range(1, k):
        if a[i] > top:
            top = a[i]
    total = 0.0
    for i in range(k):
        a[i] = math.exp(a[i] - top)
        total += a[i]
    for i in range(k):
        a[i] /= total
    return k


@njit
def style_dials(R, S, seat, net, shape, table, mode, u, x, a, b, out):
    """Write the dials the style network gives player `seat` in position S to
    out[0:N_DIALS].  `mode` is MIX, DRAW or BEST; `u` is a random number from
    0 to 1, used only to draw."""
    if mode == BEST:
        encode(R, S, seat, np.zeros((1, 1)), np.zeros(1), 1, x)
        k = run_layers(x, net, shape, a, b)
        pick = 0
        for i in range(1, k):
            if a[i] > a[pick]:
                pick = i
        for j in range(N_DIALS):
            out[j] = table[pick, j]
        return
    k = style_weights(R, S, seat, net, shape, x, a, b)
    if mode == DRAW:
        pick = k - 1
        acc = 0.0
        for i in range(k):
            acc += a[i]
            if u < acc:
                pick = i
                break
        for j in range(N_DIALS):
            out[j] = table[pick, j]
        return
    for j in range(N_DIALS):
        out[j] = 0.0
    for i in range(k):
        w = a[i]
        for j in range(N_DIALS):
            out[j] += w * table[i, j]
