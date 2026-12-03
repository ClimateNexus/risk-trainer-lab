"""Compiled core of opponent reading: how well does each of many playing
styles explain a move somebody just made?

``score_styles`` takes a position, the move a player made from it and a table
of styles (rows of persona dials).  For every style it asks the persona code
what a player of that style would have done in the same position, several
times over with different inner noise, and adds the log of how often that
agreed with the real move to the style's running total.  Styles whose totals
stay high are the ones that play like this player.

Python code should normally use ``OpponentModel`` in ``opponents.py``.
"""
from __future__ import annotations

import math

import numpy as np

from ..bots.persona_kernel import persona_move, seed_bot_rng, workspace_size
from ..engine._jit import njit
from ..engine.kernel import (
    MV_ATTACK, MV_BLITZ, MV_FORTIFY, MV_PLACE, MV_TRADE, PH_ATTACK, PH_FORTIFY, PH_REINFORCE,
    S_PHASE,
)

SLIP = 0.10             # chance allowed for a move no style predicts: nobody plays to a formula
OTHER_SOURCE = 0.7      # credit for attacking the right territory from a different one
OTHER_TARGET = 0.4      # credit for attacking (or fortifying) at all, but somewhere else


@njit
def _agreement(phase, mv, guess):
    """How closely the style's move `guess` matches the real move `mv`, 0 to 1.
    Compared by what was decided, not by exact numbers of armies."""
    if phase == PH_REINFORCE:
        if mv[0] == MV_TRADE:
            return 1.0 if guess[0] == MV_TRADE else 0.0
        if guess[0] == MV_PLACE and guess[1] == mv[1]:
            return 1.0
        return 0.0
    if phase == PH_ATTACK:
        attacked = mv[0] == MV_ATTACK or mv[0] == MV_BLITZ
        would = guess[0] == MV_ATTACK or guess[0] == MV_BLITZ
        if not attacked:
            return 0.0 if would else 1.0
        if not would:
            return 0.0
        if guess[2] == mv[2]:
            return 1.0 if guess[1] == mv[1] else OTHER_SOURCE
        return OTHER_TARGET
    if phase == PH_FORTIFY:
        moved = mv[0] == MV_FORTIFY
        would = guess[0] == MV_FORTIFY
        if not moved:
            return 0.0 if would else 1.0
        if not would:
            return 0.0
        return 1.0 if guess[2] == mv[2] else OTHER_TARGET
    return -1.0


@njit
def score_styles(R, S, M, mv, styles, seed, repeats, totals, matches):
    """Score every row of `styles` against the move `mv` made from position
    S (with grudge record M).  Adds the log-chance to totals[k] and the plain
    agreement (0 to 1) to matches[k].  Returns 1 if the move was one worth
    scoring, 0 if not (moving in after a capture says little about style)."""
    phase = S[S_PHASE]
    if phase != PH_REINFORCE and phase != PH_ATTACK and phase != PH_FORTIFY:
        return 0
    W = np.zeros(workspace_size(R), np.int32)
    guess = np.zeros(4, np.int32)
    brng = np.zeros(1, np.uint64)
    for k in range(styles.shape[0]):
        agree = 0.0
        for r in range(repeats):
            seed_bot_rng(brng, seed + r)        # the same inner noise for every style
            persona_move(R, S, brng, styles[k], M, W, guess)
            agree += _agreement(phase, mv, guess)
        agree /= repeats
        totals[k] += math.log(SLIP + (1.0 - SLIP) * agree)
        matches[k] += agree
    return 1
