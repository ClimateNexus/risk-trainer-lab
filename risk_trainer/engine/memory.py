"""Who has hurt whom: a small running record kept next to a position.

``M`` (float64, MAX_PLAYERS * MAX_PLAYERS) holds one number per ordered pair
of players.  ``M[victim * MAX_PLAYERS + attacker]`` is the victim's *grudge*
against the attacker, in rough "armies of harm":

* every army the victim loses to the attacker adds 1;
* losing a territory adds ``CAPTURE_HARM`` more;
* if that loss also broke a continent the victim held, the continent's bonus
  is added on top (``BONUS_HARM`` per bonus army);
* harm the victim deals back is subtracted (getting even), never below 0;
* each time a player starts a turn, their grudges fade by ``DECAY``.

The record depends only on what happened on the board, never on who the
players are, so it can be rebuilt from any observed game.  The persona bots
read it to decide whom to take revenge on.
"""
from __future__ import annotations

from ._jit import njit
from .kernel import (
    MAX_PLAYERS, MV_ATTACK, MV_BLITZ, OK, R_N, R_O_CBONUS, R_O_CMEM, R_O_CSTART, R_O_TCONT,
    S_CUR, S_LAST_DEF_LOSS, S_OWNER, S_TERR, S_TURN, apply_move,
)

MEM_SIZE = MAX_PLAYERS * MAX_PLAYERS

CAPTURE_HARM = 2.0   # extra harm for losing a territory
BONUS_HARM = 1.0     # extra harm per bonus army of a continent that was broken
DECAY = 0.85         # a player's grudges are multiplied by this at the start of their turn


@njit
def continent_holder(R, S, c):
    """The player who owns every territory of continent c, or -1."""
    cstart = R[R_O_CSTART]
    cmem = R[R_O_CMEM]
    first = R[cstart + c]
    holder = S[S_OWNER + R[cmem + first]]
    for i in range(first + 1, R[cstart + c + 1]):
        if S[S_OWNER + R[cmem + i]] != holder:
            return -1
    return holder


@njit
def apply_tracked(R, S, rng, M, kind, a, b, c):
    """``kernel.apply_move`` that also keeps the grudge record ``M`` up to
    date.  Returns OK or an E_* code; on an error nothing changes."""
    p = S[S_CUR]
    q = -1
    bonus = 0
    if (kind == MV_BLITZ or kind == MV_ATTACK) and b >= 0 and b < R[R_N]:
        q = S[S_OWNER + b]
        if q != p:
            cont = R[R[R_O_TCONT] + b]
            if continent_holder(R, S, cont) == q:
                bonus = R[R[R_O_CBONUS] + cont]
    turn = S[S_TURN]
    err = apply_move(R, S, rng, kind, a, b, c)
    if err != OK:
        return err
    if q >= 0 and q != p:
        harm = 1.0 * S[S_LAST_DEF_LOSS]
        if S[S_OWNER + b] == p:
            harm += CAPTURE_HARM + BONUS_HARM * bonus
        if S[S_TERR + q] == 0:          # q is out of the game: nothing left to remember
            for r in range(MAX_PLAYERS):
                M[q * MAX_PLAYERS + r] = 0.0
                M[r * MAX_PLAYERS + q] = 0.0
        else:
            M[q * MAX_PLAYERS + p] += harm
            left = M[p * MAX_PLAYERS + q] - harm
            M[p * MAX_PLAYERS + q] = left if left > 0.0 else 0.0
    if S[S_TURN] != turn:               # a new turn has started: that player cools down a little
        base = S[S_CUR] * MAX_PLAYERS
        for r in range(MAX_PLAYERS):
            M[base + r] *= DECAY
    return OK
