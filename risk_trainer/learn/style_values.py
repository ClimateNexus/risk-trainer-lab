"""Which style wins most from here?  Measured, not imitated.

For a position at the start of a look-ahead player's turn, ``style_values``
plays the turn out in each of a handful of styles, many times over the same
dice, and scores where each leaves the player (the trainer's own playouts:
the given style for this turn, then the player's usual way of playing for the
turns after it, then the value network's verdict at the horizon).  The result
is one number per style: the chance of winning if this turn is played that
way.  A style network trained on those numbers (learn/policy_model.train_values)
learns to pick, turn by turn, the style that does best in positions like the
one in front of it.

    starts = turn_starts(batch)                       # batch: learn/decisions.Decisions
    q = style_values(batch.take(starts), styles, value, playouts=128)   # rows x styles

Doing this again with the resulting network as "the usual way of playing"
(`policy=`) is the next turn of the loop.  Nothing here needs PyTorch.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Optional

import numpy as np

from ..bots.persona import PRESETS
from ..bots.persona_kernel import N_DIALS, persona_move, seed_bot_rng, workspace_size
from ..engine import Ruleset
from ..engine import kernel as k
from ..engine._jit import njit
from ..search import mc_kernel as mk
from ..search import policy_kernel as pok
from ..search import value_kernel as vk
from .decisions import Decisions
from .encoding import Encoder
from .policy import Policy
from .trainer_games import table_for


def turn_starts(batch: Decisions) -> np.ndarray:
    """The rows that are the first decision of a turn: the position the turn
    started from."""
    key = batch.turn_key
    first = np.append(True, key[1:] != key[:-1])
    return np.flatnonzero(first & (batch.raw[:, k.S_PHASE] == k.PH_REINFORCE))


def always(dials: np.ndarray) -> Policy:
    """A style network that answers with these dials whatever the position
    (the smallest there can be: it stands for "plays one fixed style")."""
    size = Encoder().size
    weights = [(np.zeros((1, size), np.float32), np.zeros(1, np.float32)),
               (np.zeros((1, 1), np.float32), np.zeros(1, np.float32))]
    return Policy(weights, np.asarray(dials, np.float64).reshape(1, N_DIALS), {"mode": "best"})


@njit
def _values(R, raw, mem, styles, seats, known, thinks, drives, seeds, n, horizon, net, shape,
            pnet, pshape, ptable, pmode, told, out):
    """out[i, s] = average playout score for the mover of row i when the turn
    is played in style s."""
    P = R[k.R_P]
    K = styles.shape[0]
    W = np.zeros(workspace_size(R), np.int32)
    brng = np.zeros(1, np.uint64)
    S = np.zeros(raw.shape[1], np.int32)
    M = np.zeros(mem.shape[1], np.float64)
    C = np.zeros((K, 4), np.int32)
    halt = np.zeros(K, np.int32)
    active = np.arange(K).astype(np.int32)
    lo = np.zeros((P, N_DIALS))
    hi = np.ones((P, N_DIALS))
    pool = np.zeros((P, 1, N_DIALS))
    pool_rows = np.zeros(P, np.int64)
    sums = np.zeros(K)
    gaps = np.zeros(K)
    for i in range(raw.shape[0]):
        for j in range(raw.shape[1]):
            S[j] = raw[i, j]
        for j in range(mem.shape[1]):
            M[j] = mem[i, j]
        me = S[k.S_CUR]
        for q in range(P):
            pool_rows[q] = 1 if known[i, q] else 0
            for j in range(N_DIALS):
                pool[q, 0, j] = seats[i, q, j]
        for s in range(K):
            seed_bot_rng(brng, seeds[i])
            persona_move(R, S, brng, styles[s], M, W, C[s])
            sums[s] = 0.0
            gaps[s] = 0.0
        mk.evaluate_guided(R, S, M, me, C, halt, active, styles, lo, hi, pool, pool_rows,
                           seeds[i], n, 600, mk.OBJ_WIN, horizon, net, shape, thinks[i],
                           pnet, pshape, ptable, pmode, drives[i], told, sums, gaps)
        for s in range(K):
            out[i, s] = sums[s] / n


def style_values(batch: Decisions, styles: np.ndarray, value, playouts: int = 128,
                 horizon: int = 10, policy: Optional[Policy] = None,
                 base: str = "steady", thinker_style: Optional[str] = "steady",
                 threads: int = 1, seed: int = 0) -> np.ndarray:
    """The chance of winning for the mover of each row of `batch` (turn-start
    positions) if the turn is played in each of `styles`: rows x styles.

    After that turn the mover, and every other look-ahead player at the table,
    plays on as `policy` says (None: the fixed `base` style).  Persona seats
    play their own dials.  `thinker_style` is the base style the tables'
    thinkers were given when the positions were recorded (None: a style each,
    as ``table_for`` deals them).  The same dice are used for every style of
    a row, so the differences between styles are much surer than the levels.
    """
    styles = np.ascontiguousarray(styles, np.float64)
    told = np.ascontiguousarray(PRESETS[base].dials, np.float64)
    policy = policy if policy is not None else always(told)
    pnet, pshape = pok.pack(policy.weights)
    ptable = np.ascontiguousarray(policy.styles, np.float64)
    pmode = {"mix": pok.MIX, "draw": pok.DRAW, "best": pok.BEST}[policy.meta.get("mode", "mix")]
    net, shape = vk.pack(value.weights)
    out = np.zeros((len(batch), len(styles)), np.float32)
    seeds = (np.arange(len(batch), dtype=np.int64) * 104_729 + seed) & 0x3FFFFFFF

    # Who sits where at each row's table.
    seats = np.zeros((len(batch), k.MAX_PLAYERS, N_DIALS))
    known = np.zeros((len(batch), k.MAX_PLAYERS), np.bool_)
    thinks = np.zeros((len(batch), k.MAX_PLAYERS))
    for t, table_seed in enumerate(batch.t_seed):
        rows = np.flatnonzero(batch.table == t)
        if not len(rows):
            continue
        players, dials, thinkers = table_for(int(table_seed))
        if thinker_style:
            dials = dials.copy()
            dials[thinkers] = PRESETS[thinker_style].dials
        seats[rows, :players] = dials
        known[rows, :players] = True
        thinks[rows, :players] = thinkers
    drives = thinks.copy()
    drives[np.arange(len(batch)), batch.mover] = 1.0

    jobs = []
    players = batch.players
    for p in np.unique(players):
        rows = np.flatnonzero(players == p)
        table = Ruleset.classic(players=int(p)).table
        for part in np.array_split(rows, max(1, min(len(rows), threads * 8))):
            if len(part):
                jobs.append((table, int(p), part))

    def work(job) -> None:
        table, p, rows = job
        got = np.zeros((len(rows), len(styles)), np.float32)
        _values(table, np.ascontiguousarray(batch.raw[rows]), np.ascontiguousarray(batch.mem[rows]),
                styles, np.ascontiguousarray(seats[rows, :p]),
                np.ascontiguousarray(known[rows, :p]), np.ascontiguousarray(thinks[rows]),
                np.ascontiguousarray(drives[rows]), seeds[rows], playouts, horizon, net, shape,
                pnet, pshape, ptable, pmode, told, got)
        out[rows] = got

    if threads <= 1:
        for job in jobs:
            work(job)
    else:
        with ThreadPoolExecutor(threads) as pool:
            list(pool.map(work, jobs))
    return out
