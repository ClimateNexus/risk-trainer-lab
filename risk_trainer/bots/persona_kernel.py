"""Compiled decision logic for the persona bots.

One policy, steered by six dials (each 0..1), plays every kind of opponent.
It is written in the same style as ``engine/kernel.py`` - plain functions over
flat arrays, compiled with Numba - so whole games between personas run without
touching Python.  Python code should normally use ``bots/persona.py``.

Arrays used here, besides the engine's ``R``, ``S`` and ``rng``:

``d``    (float64, N_DIALS)   one player's dials
``D``    (float64, P x N_DIALS)   the dials of everyone at the table
``M``    (float64)            the grudge record (see ``engine/memory.py``)
``W``    (int32)              scratch space; make it with ``workspace_size``
``brng`` (uint64, length 1)   the bots' own random numbers, kept apart from
                              the dice so a recorded game can be replayed

How a decision is made
----------------------
Every possible attack gets an *urge*: the chance of winning times what the
target is worth to this persona, minus the chance of losing times how much
this persona minds losing.  What a target is worth is a sum of motives, each
scaled by a dial: conquest for its own sake (aggression), the card for a first
capture, finishing or breaking a continent (continent focus), finishing off or
bullying a weak player (opportunism), and revenge (spite).  The persona
attacks while the best urge is above ``ATTACK_URGE`` and the odds are above
its personal minimum; caution raises that minimum and holds armies back,
while a furious spiteful player all but ignores the odds.  Reinforcements go
to threatened borders first (as far as caution demands) and then to wherever
the best attack starts.
"""
from __future__ import annotations

import numpy as np

from ..engine._jit import njit
from ..engine.kernel import (
    CARDS_ESCALATING, MAX_PLAYERS, MV_BLITZ, MV_END_ATTACK, MV_END_TURN, MV_FORTIFY, MV_OCCUPY,
    MV_PLACE, MV_TRADE, OK, PH_ATTACK, PH_FORTIFY, PH_GAME_OVER, PH_OCCUPY, PH_REINFORCE,
    R_C, R_CARD_MODE, R_ESC_LEN, R_ESC_STEP, R_FIXED, R_FORTIFY_CONNECTED, R_K, R_MAXDEG, R_N,
    R_O_CBONUS, R_O_CMEM, R_O_CSTART, R_O_DEG, R_O_ESC, R_O_NBR, R_O_TCONT, R_P, R_TERR_BONUS_MAX,
    S_ALIVE, S_CAPTURED, S_CUR, S_HAND, S_LAST_ATT_LOSS, S_LAST_DEF_LOSS, S_OCC_FROM, S_OCC_MIN,
    S_OCC_TO, S_OWNER, S_PENDING, S_PHASE, S_RANK, S_RESUME, S_TERR, S_TRADES, S_TURN, S_WINNER,
    check_state, must_trade, rng_next, seed_rng, set_value, setup_game,
)
from ..engine.memory import MEM_SIZE, apply_tracked
from ..engine.odds import roll_odds

# --- the dials -------------------------------------------------------------
D_AGGRESSION = 0     # how readily it attacks
D_CAUTION = 1        # how much it keeps back to defend borders
D_CONTINENT = 2      # how hard it chases and holds whole continents
D_SPITE = 3          # how strongly it retaliates against whoever attacked it
D_OPPORTUNISM = 4    # how keenly it goes after weak or nearly-dead players
D_HOARDING = 5       # how long it sits on cards before trading
N_DIALS = 6

# --- tuning constants ------------------------------------------------------
ATTACK_URGE = 0.75       # attack while the best urge is at least this...
STOP_URGE = 0.8          # ...plus this x caution once the turn's card is earned
NOISE = 0.30             # random wobble on every urge, so no two games are alike
CARD_VALUE = 1.0         # worth of the first capture of a turn (it earns a card)
CONQUEST_VALUE = 1.5     # x aggression: worth of any capture
REVENGE_VALUE = 4.0      # x spite x anger: worth of hitting whoever hurt us
FULL_ANGER = 6.0         # grudge at which anger is complete (see engine/memory.py)
PROVOKED = 4.0           # grudge that counts as "provoked" in the statistics
BULLY_VALUE = 1.0        # x (0.4 + 0.6 x aggression): worth of hitting a player we dwarf
BORED_FROM = 120         # player-turns before a long game starts to wear on patience
BORED_SPAN = 240         # ...and how many more until patience is as thin as it gets
BORED_MOST = 0.8         # share of caution that boredom can wear away
LONG_SHOT = 0.5          # statistics: attacks with a lower chance than this are "long shots"

# --- statistics gathered per player per game (columns of the stats array) ---
ST_TURNS = 0             # turns taken
ST_ATTACKS = 1           # blitz attacks launched
ST_ATTACK_TURNS = 2      # turns with at least one attack
ST_CAPTURES = 3          # territories captured
ST_LOST = 4              # armies lost while attacking
ST_KILLED = 5            # enemy armies destroyed while attacking
ST_PROVOKED = 6          # turns started with a real grudge against one of several opponents
ST_RETALIATED = 7        # ...of those, turns in which that player was attacked
ST_LONG_SHOTS = 8        # attacks launched with less than a LONG_SHOT chance
ST_CONT_TURNS = 9        # continents held at the start of each turn, summed
ST_CONT_ANY = 10         # turns started holding at least one continent
ST_TRADES = 11           # card sets traded
ST_TRADE_CARDS = 12      # cards in hand at each trade, summed
ST_KILLS = 13            # players eliminated while at least three were still in
ST_WEAKEST = 14          # ...attacks aimed at the opponent with the fewest armies
ST_KEPT_BACK = 15        # armies deliberately held back from attacks, summed
ST_CHOICE_ATTACKS = 16   # attacks made while at least three players were still in
N_STATS = 17

# --- exact blitz odds for up to WIN_CAP committed attackers / defenders -----
WIN_CAP = 30


def _build_win_table() -> np.ndarray:
    w = np.zeros((WIN_CAP + 1, WIN_CAP + 1))
    w[:, 0] = 1.0
    for n in range(1, WIN_CAP + 1):
        for dfd in range(1, WIN_CAP + 1):
            total = 0.0
            for (al, dl), pr in sorted(roll_odds(min(3, n), min(2, dfd)).items()):
                total += pr * w[n - al, dfd - dl]
            w[n, dfd] = total
    return w.ravel()


WIN = _build_win_table()

_SH11 = np.uint64(11)
_TO_UNIT = 1.0 / 9007199254740992.0     # 2 ** -53


@njit
def rng_unit(rng):
    """Random float in [0, 1)."""
    return np.float64(rng_next(rng) >> _SH11) * _TO_UNIT


@njit
def seed_bot_rng(brng, seed):
    """Start the bots' generator for game `seed`, unrelated to the dice."""
    seed_rng(brng, seed)
    brng[0] = rng_next(brng)


@njit
def win_prob(n, defenders):
    """Chance that `n` committed attackers capture a territory holding
    `defenders` armies.  Exact up to WIN_CAP a side; larger battles are
    scaled down, which slightly understates how decisive they are."""
    if defenders <= 0:
        return 1.0
    if n <= 0:
        return 0.0
    if n > WIN_CAP or defenders > WIN_CAP:
        m = n if n > defenders else defenders
        n = (n * WIN_CAP) // m
        defenders = (defenders * WIN_CAP) // m
        if n < 1:
            return 0.0
        if defenders < 1:
            defenders = 1
    return WIN[n * (WIN_CAP + 1) + defenders]


# ===========================================================================
# Scratch space and the survey of the board
# ===========================================================================
# Layout of W for a map with N territories and C continents:
#   [0 .. N)        largest enemy stack next to each of the player's territories
#   [N .. 2N)       the territory holding that stack
#   [2N .. 3N)      second largest enemy stack next to it
#   [3N .. 4N)      number of enemy neighbours
#   [4N .. 7N)      queue, seen flags and first step for path searches
#   then per continent (C each): territories owned, holder (-1 = split),
#        the player's armies there, everyone else's armies there
#   then MAX_PLAYERS: total armies per player
#   then 4: the result of the last search (from, to, count / third card)

@njit
def workspace_size(R):
    return 7 * R[R_N] + 4 * R[R_C] + MAX_PLAYERS + 4


@njit
def survey(R, S, p, W):
    """Fill W with what player p sees and return the continent p should aim
    for (-1 if none): mostly where p already owns a good share, with a lean
    towards small continents and away from ones full of enemy armies."""
    N = R[R_N]
    C = R[R_C]
    oa = S_OWNER + N
    odeg = R[R_O_DEG]
    onbr = R[R_O_NBR]
    maxdeg = R[R_MAXDEG]
    otc = R[R_O_TCONT]
    o_arg = N
    o_m2 = 2 * N
    o_nen = 3 * N
    o_cown = 7 * N
    o_chold = o_cown + C
    o_cmy = o_chold + C
    o_cen = o_cmy + C
    o_parm = o_cen + C
    for q in range(MAX_PLAYERS):
        W[o_parm + q] = 0
    for c in range(C):
        W[o_cown + c] = 0
        W[o_chold + c] = -2
        W[o_cmy + c] = 0
        W[o_cen + c] = 0
    for t in range(N):
        o = S[S_OWNER + t]
        a = S[oa + t]
        W[o_parm + o] += a
        c = R[otc + t]
        h = W[o_chold + c]
        if h == -2:
            W[o_chold + c] = o
        elif h != o:
            W[o_chold + c] = -1
        if o == p:
            W[o_cown + c] += 1
            W[o_cmy + c] += a
            m1 = 0
            m2 = 0
            arg = -1
            nen = 0
            base = onbr + t * maxdeg
            for i in range(R[odeg + t]):
                u = R[base + i]
                if S[S_OWNER + u] != p:
                    nen += 1
                    e = S[oa + u]
                    if e > m1:
                        m2 = m1
                        m1 = e
                        arg = u
                    elif e > m2:
                        m2 = e
            W[t] = m1
            W[o_arg + t] = arg
            W[o_m2 + t] = m2
            W[o_nen + t] = nen
        else:
            W[o_cen + c] += a
    cstart = R[R_O_CSTART]
    mine = W[o_parm + p] + 1.0
    target = -1
    best = -1e9
    for c in range(C):
        size = R[cstart + c + 1] - R[cstart + c]
        own = W[o_cown + c]
        if own == 0 or own == size:
            continue
        score = 2.0 * own / size + (W[o_cmy + c] - 0.7 * W[o_cen + c]) / mine - 0.04 * size
        if score > best:
            best = score
            target = c
    return target


@njit
def boredom(S):
    """0 in a normal game, rising to BORED_MOST in one that drags on.  Bored
    players shed caution and attack more, which is what ends a stand-off."""
    x = (S[S_TURN] - BORED_FROM) / BORED_SPAN
    if x < 0.0:
        return 0.0
    if x > BORED_MOST:
        return BORED_MOST
    return x


@njit
def _max_enemy_next_to(R, S, p, t):
    """Largest stack p's enemies have next to territory t."""
    oa = S_OWNER + R[R_N]
    base = R[R_O_NBR] + t * R[R_MAXDEG]
    m = 0
    for i in range(R[R[R_O_DEG] + t]):
        u = R[base + i]
        if S[S_OWNER + u] != p and S[oa + u] > m:
            m = S[oa + u]
    return m


# ===========================================================================
# The pieces of a turn
# ===========================================================================

@njit
def best_attack(R, S, brng, d, M, W, p, target, extra):
    """Score every attack player p could make and remember the best in W
    (from, to, armies to keep back).  `extra` armies are imagined on top of
    every stack, for deciding where to place reinforcements.  Returns the
    best urge, or -1e9 if no attack clears p's minimum odds.  Call ``survey``
    first."""
    N = R[R_N]
    C = R[R_C]
    oa = S_OWNER + N
    odeg = R[R_O_DEG]
    onbr = R[R_O_NBR]
    maxdeg = R[R_MAXDEG]
    otc = R[R_O_TCONT]
    cstart = R[R_O_CSTART]
    cbonus = R[R_O_CBONUS]
    o_arg = N
    o_m2 = 2 * N
    o_nen = 3 * N
    o_cown = 7 * N
    o_chold = o_cown + C
    o_parm = o_chold + 3 * C
    o_res = o_parm + MAX_PLAYERS

    aggr = d[D_AGGRESSION]
    caut = d[D_CAUTION]
    focus = d[D_CONTINENT]
    spite = d[D_SPITE]
    opp = d[D_OPPORTUNISM]

    card_worth = 1.0        # how much an opponent's cards are worth taking
    if R[R_CARD_MODE] == CARDS_ESCALATING:
        k = S[S_TRADES]
        n_esc = R[R_ESC_LEN]
        if k < n_esc:
            nxt = R[R[R_O_ESC] + k]
        else:
            nxt = R[R[R_O_ESC] + n_esc - 1] + R[R_ESC_STEP] * (k - n_esc + 1)
        card_worth = nxt / 8.0
        if card_worth < 0.5:
            card_worth = 0.5
        elif card_worth > 5.0:
            card_worth = 5.0

    strongest = 1.0
    for q in range(R[R_P]):
        s = 1.0 * (W[o_parm + q] + S[S_TERR + q])
        if s > strongest:
            strongest = s
    my_armies = 1.0 * W[o_parm + p]
    bored = boredom(S)
    nerve = caut * (1.0 - bored)        # caution as it applies to starting a fight
    base_value = CONQUEST_VALUE * aggr + bored
    if S[S_CAPTURED] == 0:
        base_value += CARD_VALUE
    break_weight = (0.2 + 0.5 * aggr + 0.3 * focus) * 0.6
    bully_weight = BULLY_VALUE * (0.4 + 0.6 * aggr)
    base_risk = 0.5 + 1.5 * nerve
    base_pmin = 0.35 + 0.45 * nerve - 0.15 * aggr

    best = -1e9
    for t in range(N):
        if S[S_OWNER + t] != p or W[o_nen + t] == 0:
            continue
        a = S[oa + t] + extra
        if a < 2:
            continue
        guard = nerve       # how much to hold back; more on the edge of a continent we hold
        if W[o_chold + R[otc + t]] == p:
            guard += focus * (1.0 - caut) * 0.7 * (1.0 - bored)
        nb = onbr + t * maxdeg
        for i in range(R[odeg + t]):
            u = R[nb + i]
            q = S[S_OWNER + u]
            if q == p:
                continue
            anger = M[p * MAX_PLAYERS + q] / FULL_ANGER
            if anger > 1.0:
                anger = 1.0
            rage = spite * anger
            # Armies to keep back, against the other enemies next to t.
            other = W[o_m2 + t] if W[o_arg + t] == u else W[t]
            lim = a - 1 if a - 1 < other else other
            keep = 1 + int(guard * 0.8 * (1.0 - rage) * lim)
            if keep > a - 1:
                keep = a - 1
            pw = win_prob(a - keep, S[oa + u])
            pmin = base_pmin - 0.6 * rage
            if pmin < 0.05:
                pmin = 0.05
            if pw < pmin:
                continue
            v = base_value + REVENGE_VALUE * rage
            c = R[otc + u]
            bonus = R[cbonus + c]
            if c == target:
                f = (W[o_cown + c] + 1.0) / (R[cstart + c + 1] - R[cstart + c])
                v += focus * (1.0 + 3.0 * f * f + 0.2 * bonus)
            if W[o_chold + c] == q:
                v += break_weight * bonus
            q_strength = 1.0 * (W[o_parm + q] + S[S_TERR + q])
            feasible = ((a - 1) / q_strength - 0.6) / 0.6      # could this stack wipe q out?
            if feasible > 0.0:
                if feasible > 1.0:
                    feasible = 1.0
                v += opp * feasible * (2.0 + 1.2 * card_worth * S[S_HAND + q])
            v += opp * 2.0 * (1.0 - q_strength / strongest)
            bully = my_armies / (W[o_parm + q] + 1.0) - 1.5
            if bully > 0.0:
                if bully > 2.0:
                    bully = 2.0
                v += bully_weight * bully
            urge = pw * v - (1.0 - pw) * base_risk * (1.0 - rage) + NOISE * (rng_unit(brng) - 0.5)
            if urge > best:
                best = urge
                W[o_res] = t
                W[o_res + 1] = u
                W[o_res + 2] = keep
    return best


@njit
def best_trade(R, S, p, W):
    """Find the best set in p's hand and remember it in W (three cards, the
    one that should earn the territory bonus first).  Returns its value in
    armies, or -1 if p holds no set.  Call ``survey`` first."""
    N = R[R_N]
    K = R[R_K]
    oc = S_OWNER + 2 * N
    o_res = 7 * N + 4 * R[R_C] + MAX_PLAYERS
    best = -1
    best_value = -1
    for c1 in range(K):
        if S[oc + c1] != p:
            continue
        for c2 in range(c1 + 1, K):
            if S[oc + c2] != p:
                continue
            for c3 in range(c2 + 1, K):
                if S[oc + c3] != p:
                    continue
                v = set_value(R, S, c1, c2, c3)
                if v < 0:
                    continue
                score = 16 * v
                if R[R_TERR_BONUS_MAX] > 0 and (
                        (c1 < N and S[S_OWNER + c1] == p) or (c2 < N and S[S_OWNER + c2] == p)
                        or (c3 < N and S[S_OWNER + c3] == p)):
                    score += 8
                score -= (1 if c1 >= N else 0) + (1 if c2 >= N else 0) + (1 if c3 >= N else 0)
                if score > best:
                    best = score
                    best_value = v
                    W[o_res] = c1
                    W[o_res + 1] = c2
                    W[o_res + 2] = c3
    if best < 0:
        return -1
    # The territory bonus goes to the first listed card whose territory p
    # owns: list the most threatened one first.
    first = -1
    threat = -1
    for i in range(3):
        c = W[o_res + i]
        if c < N and S[S_OWNER + c] == p and W[c] > threat:
            threat = W[c]
            first = i
    if first > 0:
        c = W[o_res]
        W[o_res] = W[o_res + first]
        W[o_res + first] = c
    return best_value


@njit
def _choose_reinforce(R, S, brng, d, M, W, p, target, mv):
    N = R[R_N]
    C = R[R_C]
    oa = S_OWNER + N
    o_nen = 3 * N
    o_chold = 7 * N + C
    o_res = 7 * N + 4 * C + MAX_PLAYERS
    otc = R[R_O_TCONT]
    forced = must_trade(R, S)
    hand = S[S_HAND + p]
    if forced or (S[S_RESUME] == 0 and hand >= 3):
        value = best_trade(R, S, p, W)
        if value >= 0:
            # Hoarders wait for a bigger hand or the best kind of set.
            keen = (1.0 - d[D_HOARDING]) + 0.25 * (hand - 3)
            if R[R_CARD_MODE] != CARDS_ESCALATING:
                top = R[R_FIXED]
                for i in range(1, 4):
                    if R[R_FIXED + i] > top:
                        top = R[R_FIXED + i]
                if value >= top:
                    keen += 0.25
            if forced or keen > 0.5:
                mv[0] = MV_TRADE
                mv[1] = W[o_res]
                mv[2] = W[o_res + 1]
                mv[3] = W[o_res + 2]
                return
    pending = S[S_PENDING]
    caut = d[D_CAUTION]
    hold = caut + d[D_CONTINENT] * (1.0 - caut) * 0.7     # guard level for continents we hold
    # Defence first: the border that falls furthest short of what caution asks.
    need = -1e9
    spot = -1
    for t in range(N):
        if S[S_OWNER + t] != p:
            continue
        if spot < 0:
            spot = t
        if W[o_nen + t] == 0:
            continue
        guard = hold if W[o_chold + R[otc + t]] == p else 0.3 * caut
        x = guard * 1.2 * W[t] - S[oa + t]
        if x > need:
            need = x
            spot = t
    mv[0] = MV_PLACE
    if need > 0.0:
        n = int(need) + 1
        mv[1] = spot
        mv[3] = n if n < pending else pending
        return
    # Then offence: everything on the stack with the most tempting attack.
    if best_attack(R, S, brng, d, M, W, p, target, pending) > -1e8:
        spot = W[o_res]
    mv[1] = spot
    mv[3] = pending


@njit
def _choose_occupy(R, S, d, p, mv):
    """After a capture: how many armies follow in."""
    src = S[S_OCC_FROM]
    dst = S[S_OCC_TO]
    lo = S[S_OCC_MIN]
    hi = S[S_OWNER + R[R_N] + src] - 1
    behind = _max_enemy_next_to(R, S, p, src)
    ahead = _max_enemy_next_to(R, S, p, dst)
    if behind == 0:
        n = hi                      # nothing left to guard at the back
    elif ahead == 0:
        n = lo                      # a dead end: send as few as allowed
    else:
        share = ahead / (ahead + behind)
        share += (1.0 - share) * 0.9 * d[D_AGGRESSION]
        n = int(share * hi + 0.5)
    if n < lo:
        n = lo
    if n > hi:
        n = hi
    mv[0] = MV_OCCUPY
    mv[3] = n


@njit
def _choose_fortify(R, S, brng, d, W, p, mv):
    """Move the biggest stack that has no enemy next to it up to a border."""
    N = R[R_N]
    C = R[R_C]
    oa = S_OWNER + N
    odeg = R[R_O_DEG]
    onbr = R[R_O_NBR]
    maxdeg = R[R_MAXDEG]
    otc = R[R_O_TCONT]
    o_nen = 3 * N
    o_queue = 4 * N
    o_seen = 5 * N
    o_first = 6 * N
    o_chold = 7 * N + C
    mv[0] = MV_END_TURN
    src = -1
    most = 1
    for t in range(N):
        if S[S_OWNER + t] == p and W[o_nen + t] == 0 and S[oa + t] > most:
            most = S[oa + t]
            src = t
    if src < 0:
        return
    caut = d[D_CAUTION]
    hold = caut + d[D_CONTINENT] * (1.0 - caut) * 0.7
    for t in range(N):
        W[o_seen + t] = 0
    W[o_seen + src] = 1
    W[o_queue] = src
    head = 0
    tail = 1
    dst = -1
    best = -1e9
    while head < tail:
        t = W[o_queue + head]
        head += 1
        for i in range(R[odeg + t]):
            u = R[onbr + t * maxdeg + i]
            if W[o_seen + u] == 1 or S[S_OWNER + u] != p:
                continue
            W[o_seen + u] = 1
            W[o_first + u] = u if t == src else W[o_first + t]
            W[o_queue + tail] = u
            tail += 1
            if W[o_nen + u] > 0:
                guard = hold if W[o_chold + R[otc + u]] == p else 0.3 * caut
                have = S[oa + u]
                score = (guard * 1.2 * W[u] - caut * have + (1.0 - caut) * 0.5 * have
                         + NOISE * (rng_unit(brng) - 0.5))
                if score > best:
                    best = score
                    dst = u
    if dst < 0:
        return
    if R[R_FORTIFY_CONNECTED] == 0:
        dst = W[o_first + dst]          # adjacent-only rule: one step along the way
    mv[0] = MV_FORTIFY
    mv[1] = src
    mv[2] = dst
    mv[3] = most - 1


@njit
def persona_move(R, S, brng, d, M, W, mv):
    """Choose the current player's next move with dials `d` and write it to
    mv[0:4] as (kind, a, b, c).  The position is not changed."""
    phase = S[S_PHASE]
    p = S[S_CUR]
    mv[0] = MV_END_TURN
    mv[1] = 0
    mv[2] = 0
    mv[3] = 0
    if phase == PH_OCCUPY:
        _choose_occupy(R, S, d, p, mv)
        return
    target = survey(R, S, p, W)
    if phase == PH_REINFORCE:
        _choose_reinforce(R, S, brng, d, M, W, p, target, mv)
    elif phase == PH_ATTACK:
        enough = ATTACK_URGE
        if S[S_CAPTURED] == 1:
            enough += STOP_URGE * d[D_CAUTION] * (1.0 - boredom(S))
        if best_attack(R, S, brng, d, M, W, p, target, 0) >= enough:
            o_res = 7 * R[R_N] + 4 * R[R_C] + MAX_PLAYERS
            mv[0] = MV_BLITZ
            mv[1] = W[o_res]
            mv[2] = W[o_res + 1]
            mv[3] = W[o_res + 2]
        else:
            mv[0] = MV_END_ATTACK
    elif phase == PH_FORTIFY:
        _choose_fortify(R, S, brng, d, W, p, mv)


# ===========================================================================
# Whole games
# ===========================================================================

@njit
def _continents_held(R, S, p):
    cstart = R[R_O_CSTART]
    cmem = R[R_O_CMEM]
    held = 0
    for c in range(R[R_C]):
        full = 1
        for i in range(R[cstart + c], R[cstart + c + 1]):
            if S[S_OWNER + R[cmem + i]] != p:
                full = 0
                break
        held += full
    return held


@njit
def play_personas(R, S, rng, brng, D, M, W, max_turns, check, stats):
    """Play on from position S with persona D[p] moving for player p, until
    the game ends or `max_turns` turns have started.

    Returns the number of moves played, or a negative number if `check` is
    set and a move was rejected or produced a bad position.  `stats` is a
    (players x N_STATS) int32 array to add behaviour counts to, or an array
    with no rows to skip the counting.
    """
    N = R[R_N]
    P = R[R_P]
    oa = S_OWNER + N
    o_parm = 7 * N + 4 * R[R_C]
    mv = np.zeros(4, np.int32)
    collect = stats.shape[0] > 0
    moves = 0
    turn_seen = -1
    provoker = -1
    retaliated = False
    attacked = False
    q = 0
    alive = 0
    while S[S_PHASE] != PH_GAME_OVER and S[S_TURN] <= max_turns:
        p = S[S_CUR]
        if collect and S[S_TURN] != turn_seen:
            turn_seen = S[S_TURN]
            stats[p, ST_TURNS] += 1
            held = _continents_held(R, S, p)
            stats[p, ST_CONT_TURNS] += held
            if held > 0:
                stats[p, ST_CONT_ANY] += 1
            provoker = -1
            worst = PROVOKED
            if S[S_ALIVE] >= 3:         # with one opponent left there is nobody else to hit
                for r in range(P):
                    if r != p and S[S_TERR + r] > 0 and M[p * MAX_PLAYERS + r] >= worst:
                        worst = M[p * MAX_PLAYERS + r]
                        provoker = r
            if provoker >= 0:
                stats[p, ST_PROVOKED] += 1
            retaliated = False
            attacked = False
        persona_move(R, S, brng, D[p], M, W, mv)
        kind = mv[0]
        if collect:
            if kind == MV_BLITZ:
                src = mv[1]
                dst = mv[2]
                q = S[S_OWNER + dst]
                alive = S[S_ALIVE]
                stats[p, ST_ATTACKS] += 1
                stats[p, ST_KEPT_BACK] += mv[3] - 1
                if not attacked:
                    attacked = True
                    stats[p, ST_ATTACK_TURNS] += 1
                if q == provoker and not retaliated:
                    retaliated = True
                    stats[p, ST_RETALIATED] += 1
                if win_prob(S[oa + src] - mv[3], S[oa + dst]) < LONG_SHOT:
                    stats[p, ST_LONG_SHOTS] += 1
                if alive >= 3:
                    stats[p, ST_CHOICE_ATTACKS] += 1
                    weakest = True      # W still holds the survey made for this move
                    for r in range(P):
                        if (r != p and r != q and S[S_TERR + r] > 0
                                and W[o_parm + r] < W[o_parm + q]):
                            weakest = False
                            break
                    if weakest:
                        stats[p, ST_WEAKEST] += 1
            elif kind == MV_TRADE:
                stats[p, ST_TRADES] += 1
                stats[p, ST_TRADE_CARDS] += S[S_HAND + p]
        err = apply_tracked(R, S, rng, M, kind, mv[1], mv[2], mv[3])
        moves += 1
        if err != OK:
            return -100 + err
        if collect and kind == MV_BLITZ:
            stats[p, ST_LOST] += S[S_LAST_ATT_LOSS]
            stats[p, ST_KILLED] += S[S_LAST_DEF_LOSS]
            if S[S_OWNER + mv[2]] == p:
                stats[p, ST_CAPTURES] += 1
                if S[S_ALIVE] < alive and alive >= 3:
                    stats[p, ST_KILLS] += 1
        if check:
            bad = check_state(R, S)
            if bad != 0:
                return -bad
    return moves


@njit
def persona_games(R, first_seed, max_turns, check, dials, winners, turns, moves, ranks, stats):
    """Deal and play len(winners) games with seeds first_seed, first_seed + 1, ...

    `dials` is (games x players x N_DIALS), or has a single game's worth to
    use the same table every time.  Fills winner (-1 = turn limit reached),
    turns, moves (negative = failed check) and final ranks for each game, and
    behaviour counts into `stats` (games x players x N_STATS; give it no
    rows to skip the counting).
    """
    S = np.zeros(S_OWNER + 2 * R[R_N] + R[R_K], np.int32)
    M = np.zeros(MEM_SIZE, np.float64)
    W = np.zeros(workspace_size(R), np.int32)
    rng = np.zeros(1, np.uint64)
    brng = np.zeros(1, np.uint64)
    no_stats = np.zeros((0, N_STATS), np.int32)
    P = R[R_P]
    for g in range(winners.shape[0]):
        seed_rng(rng, first_seed + g)
        seed_bot_rng(brng, first_seed + g)
        setup_game(R, S, rng)
        M[:] = 0.0
        D = dials[g] if dials.shape[0] > 1 else dials[0]
        if stats.shape[0] > 0:
            moves[g] = play_personas(R, S, rng, brng, D, M, W, max_turns, check, stats[g])
        else:
            moves[g] = play_personas(R, S, rng, brng, D, M, W, max_turns, check, no_stats)
        winners[g] = S[S_WINNER]
        turns[g] = S[S_TURN]
        for p in range(P):
            ranks[g, p] = S[S_RANK + p]
