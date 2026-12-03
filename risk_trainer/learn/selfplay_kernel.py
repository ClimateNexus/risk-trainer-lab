"""Compiled self-play for training data: play persona games and keep positions.

``sample_games`` deals and plays whole games between personas, exactly as
``bots.persona_kernel.persona_games`` does for the same seeds and dials, and
on the way copies some positions into a buffer.  A position is taken only at
the very start of a player's turn (reinforce phase, nothing placed or traded
yet), which is the moment the trainer will later want judged.

Which turn starts are kept is a uniform random choice over the whole game
("reservoir sampling"), drawn from its own random stream so that taking
samples never changes how the game is played.  Everything follows from the
seed: the same seed gives the same game and the same samples.

Python code should normally use ``sample_games`` in ``selfplay.py``.
"""
from __future__ import annotations

import numpy as np

from ..bots.persona_kernel import persona_move, seed_bot_rng, workspace_size
from ..engine._jit import njit
from ..engine.kernel import (
    PH_GAME_OVER, R_K, R_N, R_P, S_CUR, S_OWNER, S_PHASE, S_RANK, S_TURN, S_WINNER,
    rng_below, seed_rng, setup_game,
)
from ..engine.memory import MEM_SIZE, apply_tracked

_SALT = 0x2545F4914F6CDD1D & ((1 << 62) - 1)    # separates "which positions" from the dice


@njit
def sample_games(R, first_seed, max_turns, dials, pos, counts, winners, turns, ranks):
    """Play len(winners) games with seeds first_seed, first_seed + 1, ...

    `dials` is (games x players x N_DIALS).  `pos` is (games x cap x state
    size): game g's kept positions go in pos[g, :counts[g]], at most `cap` of
    them, a uniform sample of that game's turn starts (all of them, in order,
    when the game has no more than `cap`).  Also fills each game's winner
    (-1 = the turn limit was reached), turns started and final placings.
    """
    S = np.zeros(S_OWNER + 2 * R[R_N] + R[R_K], np.int32)
    M = np.zeros(MEM_SIZE, np.float64)
    W = np.zeros(workspace_size(R), np.int32)
    mv = np.zeros(4, np.int32)
    rng = np.zeros(1, np.uint64)
    brng = np.zeros(1, np.uint64)
    srng = np.zeros(1, np.uint64)
    P = R[R_P]
    cap = pos.shape[1]
    for g in range(winners.shape[0]):
        seed = first_seed + g
        seed_rng(rng, seed)
        seed_bot_rng(brng, seed)
        seed_rng(srng, seed ^ _SALT)
        setup_game(R, S, rng)
        M[:] = 0.0
        D = dials[g]
        seen = 0
        turn_seen = -1
        while S[S_PHASE] != PH_GAME_OVER and S[S_TURN] <= max_turns:
            if S[S_TURN] != turn_seen:
                turn_seen = S[S_TURN]
                slot = seen
                if seen >= cap:
                    slot = rng_below(srng, seen + 1)
                if slot < cap:
                    pos[g, slot, :] = S
                seen += 1
            persona_move(R, S, brng, D[S[S_CUR]], M, W, mv)
            apply_tracked(R, S, rng, M, mv[0], mv[1], mv[2], mv[3])
        counts[g] = seen if seen < cap else cap
        winners[g] = S[S_WINNER]
        turns[g] = S[S_TURN]
        for p in range(P):
            ranks[g, p] = S[S_RANK + p]
