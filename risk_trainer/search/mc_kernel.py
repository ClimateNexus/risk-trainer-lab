"""Compiled core of the Monte Carlo trainer.

Two jobs, both on the engine's flat arrays:

``candidates``  lists a manageable set of sensible moves for the player to
                move: the move a persona would make, plus the alternatives
                worth comparing with it.
``evaluate``    scores candidate moves by playing the rest of the game many
                times after each one.  In these playouts the trainer's own
                later moves are made by a persona (its "base style") and the
                opponents by personas with dials drawn afresh every playout.

Python code should normally use ``MonteCarloBot`` in ``monte_carlo.py``.
"""
from __future__ import annotations

import numpy as np

from ..bots.persona_kernel import (
    N_DIALS, best_trade, persona_move, rng_unit, seed_bot_rng, win_prob, workspace_size,
)
from ..engine._jit import njit
from ..engine.kernel import (
    MAX_PLAYERS, MV_BLITZ, MV_END_ATTACK, MV_END_TURN, MV_FORTIFY, MV_OCCUPY, MV_PLACE, MV_TRADE,
    OK, PH_ATTACK, PH_FORTIFY, PH_GAME_OVER, PH_OCCUPY, PH_REINFORCE, R_C, R_FORTIFY_CONNECTED,
    R_K, R_MAXDEG, R_N, R_O_DEG, R_O_NBR, R_P, S_ALIVE, S_CUR, S_HAND, S_OCC_FROM, S_OCC_MIN,
    S_OWNER, S_PENDING, S_PHASE, S_RANK, S_RESUME, S_TERR, S_TURN, S_WINNER, must_trade,
    rng_below, seed_rng,
)
from ..engine.memory import MEM_SIZE, apply_tracked
from .policy_kernel import style_dials
from .value_kernel import chances, feature_count

MAX_CANDIDATES = 24     # rows a candidate list can hold
MAX_PLACE = 10          # territories considered for reinforcements
MAX_ATTACK = 14         # attacks considered at each step
MIN_ODDS = 0.25         # attacks with a smaller chance are not considered
SPLIT_FROM = 5          # this many armies or more are placed in two halves

OBJ_WIN = 0             # score a playout 1 for a win, 0 otherwise
OBJ_PLACE = 1           # score by final placing: 1 for first down to 0 for last

_SALT = 0x5DEECE66D     # separates the "who are my opponents" stream from the dice
_SALT_STYLE = 0x2545F491  # ...and the "which style did the style network draw" stream


# ===========================================================================
# Candidate moves
# ===========================================================================

@njit
def _add(C, k, kind, a, b, c):
    """Append a move to the list unless it is already there or the list is full."""
    for i in range(k):
        if C[i, 0] == kind and C[i, 1] == a and C[i, 2] == b and C[i, 3] == c:
            return k
    if k >= C.shape[0]:
        return k
    C[k, 0] = kind
    C[k, 1] = a
    C[k, 2] = b
    C[k, 3] = c
    return k + 1


@njit
def _mark_reach(R, S, p, src, W):
    """Flag (in W's "seen" block) the territories a fortify from src may reach."""
    N = R[R_N]
    odeg = R[R_O_DEG]
    onbr = R[R_O_NBR]
    maxdeg = R[R_MAXDEG]
    o_queue = 4 * N
    o_seen = 5 * N
    for t in range(N):
        W[o_seen + t] = 0
    W[o_seen + src] = 1
    if R[R_FORTIFY_CONNECTED] == 0:
        for i in range(R[odeg + src]):
            u = R[onbr + src * maxdeg + i]
            if S[S_OWNER + u] == p:
                W[o_seen + u] = 1
        return
    W[o_queue] = src
    head = 0
    tail = 1
    while head < tail:
        t = W[o_queue + head]
        head += 1
        for i in range(R[odeg + t]):
            u = R[onbr + t * maxdeg + i]
            if W[o_seen + u] == 0 and S[S_OWNER + u] == p:
                W[o_seen + u] = 1
                W[o_queue + tail] = u
                tail += 1


@njit
def _fortify_from(R, S, p, src, amount, most, W, C, k):
    """Add fortify moves from src to the `most` most threatened places it can reach."""
    N = R[R_N]
    oa = S_OWNER + N
    o_nen = 3 * N
    o_seen = 5 * N
    _mark_reach(R, S, p, src, W)
    W[o_seen + src] = 0
    for _ in range(most):
        best = -1e9
        dst = -1
        for u in range(N):
            if W[o_seen + u] == 0:
                continue
            # Most threatened border first; when only stepping stones are in
            # reach (adjacent-only fortify) any of them will do.
            score = 2.0 * W[u] - S[oa + u] if W[o_nen + u] > 0 else -1000.0 - S[oa + u]
            if score > best:
                best = score
                dst = u
        if dst < 0:
            break
        W[o_seen + dst] = 0
        k = _add(C, k, MV_FORTIFY, src, dst, amount)
    return k


@njit
def candidates(R, S, brng, d, M, W, C):
    """List candidate moves for the player to move into C (rows of kind, a,
    b, c) and return how many.  Row 0 is always the move a persona with dials
    `d` would make, so choosing among the rows can only improve on it."""
    N = R[R_N]
    oa = S_OWNER + N
    p = S[S_CUR]
    phase = S[S_PHASE]
    o_nen = 3 * N
    o_res = 7 * N + 4 * R[R_C] + MAX_PLAYERS
    persona_move(R, S, brng, d, M, W, C[0])       # also surveys the board into W
    k = 1

    if phase == PH_OCCUPY:
        lo = S[S_OCC_MIN]
        hi = S[oa + S[S_OCC_FROM]] - 1
        k = _add(C, k, MV_OCCUPY, 0, 0, hi)
        k = _add(C, k, MV_OCCUPY, 0, 0, lo)
        k = _add(C, k, MV_OCCUPY, 0, 0, (lo + hi) // 2)

    elif phase == PH_REINFORCE:
        if must_trade(R, S):
            return 1
        if C[0, 0] != MV_TRADE and S[S_RESUME] == 0 and S[S_HAND + p] >= 3:
            if best_trade(R, S, p, W) >= 0:
                k = _add(C, k, MV_TRADE, W[o_res], W[o_res + 1], W[o_res + 2])
        pending = S[S_PENDING]
        n = pending if pending < SPLIT_FROM else (pending + 1) // 2
        score = np.empty(N, np.float64)
        for t in range(N):
            if S[S_OWNER + t] == p and W[o_nen + t] > 0:
                score[t] = W[t] + S[oa + t]         # big stacks and big threats first
            else:
                score[t] = -1.0
        for _ in range(MAX_PLACE):
            spot = -1
            best = -0.5
            for t in range(N):
                if score[t] > best:
                    best = score[t]
                    spot = t
            if spot < 0:
                break
            score[spot] = -1.0
            k = _add(C, k, MV_PLACE, spot, 0, n)

    elif phase == PH_ATTACK:
        k = _add(C, k, MV_END_ATTACK, 0, 0, 0)
        odeg = R[R_O_DEG]
        onbr = R[R_O_NBR]
        maxdeg = R[R_MAXDEG]
        pairs = N * maxdeg
        odds = np.empty(pairs, np.float64)
        m = 0
        for t in range(N):
            for i in range(maxdeg):
                odds[m] = -1.0
                if i < R[odeg + t] and S[S_OWNER + t] == p and S[oa + t] >= 2:
                    u = R[onbr + t * maxdeg + i]
                    if S[S_OWNER + u] != p:
                        pw = win_prob(S[oa + t] - 1, S[oa + u])
                        if pw >= MIN_ODDS:
                            odds[m] = pw
                m += 1
        for _ in range(MAX_ATTACK):
            pick = -1
            best = 0.0
            for j in range(pairs):
                if odds[j] > best:
                    best = odds[j]
                    pick = j
            if pick < 0:
                break
            odds[pick] = -1.0
            t = pick // maxdeg
            k = _add(C, k, MV_BLITZ, t, R[onbr + pick], 1)

    elif phase == PH_FORTIFY:
        k = _add(C, k, MV_END_TURN, 0, 0, 0)
        used = np.zeros(N, np.uint8)
        for _ in range(3):                  # the biggest stacks with no enemy next to them
            src = -1
            most = 1
            for t in range(N):
                if (S[S_OWNER + t] == p and used[t] == 0 and W[o_nen + t] == 0
                        and S[oa + t] > most):
                    most = S[oa + t]
                    src = t
            if src < 0:
                break
            used[src] = 1
            k = _fortify_from(R, S, p, src, most - 1, 3, W, C, k)
        src = -1                            # and half of the biggest stack on a border
        most = 3
        for t in range(N):
            if S[S_OWNER + t] == p and W[o_nen + t] > 0 and S[oa + t] > most:
                most = S[oa + t]
                src = t
        if src >= 0:
            k = _fortify_from(R, S, p, src, most // 2, 2, W, C, k)
    return k


# ===========================================================================
# Playouts
# ===========================================================================

@njit
def redeal_hidden(R, S, me, prng, cards, where):
    """Shuffle every card `me` cannot see - the other players' hands, the
    draw pile and the discards - keeping how many are in each place.  The
    trainer must not plan around cards it would not know in a real game."""
    K = R[R_K]
    oc = S_OWNER + 2 * R[R_N]
    m = 0
    for c in range(K):
        if S[oc + c] != me:
            cards[m] = c
            where[m] = S[oc + c]
            m += 1
    for i in range(m - 1, 0, -1):
        j = rng_below(prng, i + 1)
        x = where[i]
        where[i] = where[j]
        where[j] = x
    for i in range(m):
        S[oc + cards[i]] = where[i]


@njit
def playout_score(R, S, me, objective):
    """What a finished (or abandoned) playout is worth to `me`, from 0 to 1."""
    if objective == OBJ_WIN:
        if S[S_WINNER] == me:
            return 1.0
        if S[S_PHASE] == PH_GAME_OVER or S[S_TERR + me] == 0:
            return 0.0
        return S[S_TERR + me] / R[R_N]          # ran out of turns: share of the map
    P = R[R_P]
    if S[S_TERR + me] == 0:
        rank = 1.0 * S[S_RANK + me]
    elif S[S_WINNER] == me:
        rank = 1.0
    else:
        rank = (1.0 + S[S_ALIVE]) / 2.0         # still in at the limit: middle of the survivors
    return (P - rank) / (P - 1.0)


@njit
def evaluate(R, S0, M0, me, C, halt, active, styles, opp_lo, opp_hi, pool, pool_rows, seed0, n,
             turn_limit, objective, horizon, net, shape, thinks, sums, gaps):
    """``evaluate_guided`` with no style network: every player keeps one style
    through each playout."""
    evaluate_guided(R, S0, M0, me, C, halt, active, styles, opp_lo, opp_hi, pool, pool_rows,
                    seed0, n, turn_limit, objective, horizon, net, shape, thinks,
                    np.zeros(1, np.float32), np.zeros(2, np.int64), np.zeros((1, N_DIALS)), 0,
                    np.zeros(MAX_PLAYERS), np.zeros(N_DIALS), sums, gaps)


@njit
def evaluate_guided(R, S0, M0, me, C, halt, active, styles, opp_lo, opp_hi, pool, pool_rows,
                    seed0, n, turn_limit, objective, horizon, net, shape, thinks, pnet, pshape,
                    ptable, pmode, drives, told, sums, gaps):
    """Play `n` playouts after each candidate move C[k], k in `active`, and
    add each one's score to sums[k].

    Playout i (seed seed0 + i) uses the same dice seed, the same hidden-card
    shuffle and the same opponents for every candidate, so the candidates are
    compared like for like.  active[0] is the reference move: for every other
    candidate, gaps[k] collects the squared difference between its score and
    the reference's in the same playout, which says how sure the comparison
    is.  Opponent q's dials are one of the first pool_rows[q] rows of pool[q],
    picked at random (what is believed about that player); if pool_rows[q] is
    0 they are drawn uniformly between opp_lo[q] and opp_hi[q] instead.  A
    playout stops as soon as `me` is eliminated, or after `turn_limit` more
    turns.

    halt[k] = 1 scores candidate k as "make this attack, then attack no more
    this turn" instead of letting the base style carry the turn on.  That is
    the honest price of a single attack: the trainer decides again after every
    move, so it should not be put off an attack by what the base style might
    do next, nor talked into one by it.

    With a value network (`net`, `shape` from value_kernel.pack; shape[0] = 0
    means none) and horizon > 0, a playout for objective OBJ_WIN is not played
    to the end: it stops at the first turn start more than `horizon`
    player-turns on, and scores the network's chance that `me` wins from
    there, given the styles everyone is playing with in that playout and,
    for a network that takes it, which players look ahead (thinks[q] > 0.5:
    the trainer itself, and opponents no style explains).

    styles[k] are the dials `me` plays with for the rest of the playout after
    candidate k.  Usually every row is the trainer's current style; a row with
    other dials asks "what if I played on like that instead?".

    With a style network (`pnet`, `pshape`, `ptable` from policy_kernel;
    pshape[0] = 0 means none), the players with drives[q] > 0.5 do not keep
    one style through the playout: at the start of each of their turns after
    the present one the network picks their dials from the position (see
    policy_kernel.style_dials; `pmode` is MIX or DRAW).  The value network is
    still told the styles the playout started with, and `told` for `me`: it
    was trained on players described by one style each.
    """
    P = R[R_P]
    size = S0.shape[0]
    S = np.empty(size, np.int32)
    B = np.empty(size, np.int32)
    M = np.empty(MEM_SIZE, np.float64)
    W = np.zeros(workspace_size(R), np.int32)
    D = np.empty((P, N_DIALS), np.float64)
    cards = np.empty(R[R_K], np.int32)
    where = np.empty(R[R_K], np.int32)
    mv = np.zeros(4, np.int32)
    rng = np.zeros(1, np.uint64)
    brng = np.zeros(1, np.uint64)
    prng = np.zeros(1, np.uint64)
    limit = S0[S_TURN] + turn_limit
    this_turn = S0[S_TURN]
    ask = shape[0] > 0 and horizon > 0 and objective == OBJ_WIN
    cut = this_turn + horizon
    widest = 6
    for i in range(2, shape.shape[0]):
        if shape[i] > widest:
            widest = shape[i]
    feats = np.zeros(feature_count(R, 3), np.float32)
    buf_a = np.zeros(widest, np.float32)
    buf_b = np.zeros(widest, np.float32)
    seat_chances = np.zeros(6, np.float64)
    guided = pshape[0] > 0
    D0 = D                                  # the styles the value network is told
    srng = prng                             # the stream styles are drawn from (guided only)
    px = feats
    pa = buf_a
    pb = buf_b
    if guided:
        D0 = np.empty((P, N_DIALS), np.float64)
        srng = np.zeros(1, np.uint64)
        pwide = 1
        for i in range(2, pshape.shape[0]):
            if pshape[i] > pwide:
                pwide = pshape[i]
        px = np.zeros(feature_count(R, 1), np.float32)
        pa = np.zeros(pwide, np.float32)
        pb = np.zeros(pwide, np.float32)
    for i in range(n):
        seed = seed0 + i
        seed_rng(prng, seed ^ _SALT)
        for q in range(P):
            if q == me:
                pass                        # set per candidate below
            elif pool_rows[q] > 0:
                row = rng_below(prng, pool_rows[q])
                for j in range(N_DIALS):
                    D[q, j] = pool[q, row, j]
            else:
                for j in range(N_DIALS):
                    D[q, j] = opp_lo[q, j] + (opp_hi[q, j] - opp_lo[q, j]) * rng_unit(prng)
        B[:] = S0
        redeal_hidden(R, B, me, prng, cards, where)
        reference = 0.0
        for x in range(active.shape[0]):
            k = active[x]
            for j in range(N_DIALS):
                D[me, j] = styles[k, j]
            if guided:
                if x == 0:                  # remember the styles this playout starts with
                    for q in range(P):
                        for j in range(N_DIALS):
                            D0[q, j] = D[q, j]
                else:                       # ...and give them back to the next candidate
                    for q in range(P):
                        if q != me:
                            for j in range(N_DIALS):
                                D[q, j] = D0[q, j]
                for j in range(N_DIALS):
                    D0[me, j] = told[j]
                seed_rng(srng, seed ^ _SALT_STYLE)
            last_turn = this_turn
            S[:] = B
            M[:] = M0
            seed_rng(rng, seed)
            seed_bot_rng(brng, seed)
            if apply_tracked(R, S, rng, M, C[k, 0], C[k, 1], C[k, 2], C[k, 3]) != OK:
                sums[k] -= 1e9              # not a legal move: make sure it is never chosen
                continue
            hold = halt[k] == 1
            while S[S_PHASE] != PH_GAME_OVER and S[S_TERR + me] > 0 and S[S_TURN] <= limit:
                if ask and S[S_TURN] > cut:
                    break
                if hold:
                    if S[S_TURN] != this_turn or S[S_CUR] != me:
                        hold = False
                    elif S[S_PHASE] == PH_ATTACK:
                        apply_tracked(R, S, rng, M, MV_END_ATTACK, 0, 0, 0)
                        continue
                if guided and S[S_TURN] != last_turn:
                    last_turn = S[S_TURN]
                    q = S[S_CUR]
                    if drives[q] > 0.5:
                        style_dials(R, S, q, pnet, pshape, ptable, pmode, rng_unit(srng),
                                    px, pa, pb, D[q])
                persona_move(R, S, brng, D[S[S_CUR]], M, W, mv)
                apply_tracked(R, S, rng, M, mv[0], mv[1], mv[2], mv[3])
            if ask and S[S_PHASE] != PH_GAME_OVER and S[S_TERR + me] > 0 and S[S_TURN] > cut:
                score = chances(R, S, me, D0, thinks, net, shape, feats, buf_a, buf_b,
                                seat_chances)
            else:
                score = playout_score(R, S, me, objective)
            sums[k] += score
            if x == 0:
                reference = score
            else:
                gaps[k] += (score - reference) * (score - reference)
