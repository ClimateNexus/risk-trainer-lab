"""Compiled core of the Risk engine: random numbers, dice and every rule.

Everything here works on three flat NumPy arrays:

``R``  (int32, read-only)  the rules table: map, card deck and settings,
                           built once by ``Ruleset`` (see ``state.py``).
``S``  (int32)             one game position.  Copying a position is one
                           small array copy (about 170 numbers for the
                           classic map).
``rng`` (uint64, length 1) the random number generator state.

The index constants below say where each value lives.  Python code should
normally use ``GameState`` instead of touching the arrays directly.
"""
from __future__ import annotations

import numpy as np

from ._jit import njit

MAX_PLAYERS = 6

# --- turn phases -----------------------------------------------------------
PH_REINFORCE = 0   # trade cards and place armies
PH_ATTACK = 1
PH_OCCUPY = 2      # choose how many armies follow into a captured territory
PH_FORTIFY = 3
PH_GAME_OVER = 4

# --- move kinds: a move is (kind, a, b, c) ---------------------------------
MV_TRADE = 0       # a, b, c = the three card ids
MV_PLACE = 1       # a = territory, c = armies
MV_ATTACK = 2      # a = from, b = to, c = attacker dice (0 = as many as allowed)
MV_BLITZ = 3       # a = from, b = to, c = armies to keep back on `from` (0 = 1)
MV_END_ATTACK = 4
MV_OCCUPY = 5      # c = armies to move in
MV_FORTIFY = 6     # a = from, b = to, c = armies
MV_END_TURN = 7    # skip fortify

# --- error codes returned by apply_move ------------------------------------
OK = 0
E_GAME_OVER = -1
E_PHASE = -2
E_KIND = -3
E_RANGE = -4        # territory / card id out of range
E_OWNER = -5
E_ADJACENT = -6
E_ARMIES = -7       # not enough armies, or a bad army / dice count
E_CARDS = -8        # not a valid set of cards from the player's hand
E_MUST_TRADE = -9
E_NO_TRADE = -10    # trading is not allowed right now
E_NO_PATH = -11

# --- card symbols and locations --------------------------------------------
SYM_INFANTRY = 0
SYM_CAVALRY = 1
SYM_ARTILLERY = 2
SYM_WILD = 3
SET_MIXED = 3       # index of the "one of each" value in the fixed table

CARD_PILE = -1      # in the draw pile
CARD_DISCARD = -2   # traded in; reshuffled when the pile runs out

CARDS_FIXED = 0
CARDS_ESCALATING = 1

# --- layout of S -----------------------------------------------------------
S_PHASE = 0
S_CUR = 1           # player to move
S_TURN = 2          # player-turns started so far (first turn is 1)
S_PENDING = 3       # armies still to place
S_TRADES = 4        # sets traded in so far, by anyone
S_CAPTURED = 5      # 1 if the player has captured a territory this turn
S_OCC_FROM = 6      # the capture waiting for an occupy decision
S_OCC_TO = 7
S_OCC_MIN = 8
S_RESUME = 9        # 1 while placing armies from a mid-turn forced trade
S_ELIM = 10         # 1 if the capture being resolved eliminated a player
S_WINNER = 11       # -1 until the game is over
S_ALIVE = 12        # players still in the game
S_LAST_ATT_LOSS = 13   # losses in the most recent attack / blitz
S_LAST_DEF_LOSS = 14
S_HAND = 16         # [6] cards held by each player
S_TERR = 22         # [6] territories owned by each player
S_RANK = 28         # [6] final placing: 0 = still playing, 1 = winner
S_OWNER = 40        # [N] owner of each territory
#   armies: S_OWNER + N      [N]
#   cards:  S_OWNER + 2 * N  [K] where each card is (player, CARD_PILE or CARD_DISCARD)

# --- layout of R -----------------------------------------------------------
R_N = 0             # territories
R_C = 1             # continents
R_K = 2             # cards (card i < N shows territory i; the rest are wild)
R_MAXDEG = 3
R_P = 4             # players
R_FORTIFY_CONNECTED = 5
R_CARD_MODE = 6
R_FORCE_AT = 7      # must trade when holding this many cards
R_ELIM_AT = 8       # ...or this many straight after eliminating someone
R_TERR_BONUS = 9    # armies for a traded card showing a territory you own
R_TERR_BONUS_MAX = 10   # how many cards per trade can earn that bonus
R_MIN_REINF = 11
R_TERR_DIV = 12
R_FIXED = 13        # [4] infantry, cavalry, artillery, mixed
R_ESC_LEN = 17
R_ESC_STEP = 18
R_START = 19        # starting armies per player
R_RANDOM_FIRST = 20
R_O_DEG = 24        # offsets of the variable-length tables that follow
R_O_NBR = 25
R_O_CSTART = 26
R_O_CMEM = 27
R_O_CBONUS = 28
R_O_SYM = 29
R_O_ESC = 30
R_O_TCONT = 31      # continent of each territory
R_HEADER = 32

LEGAL_COLS = 6      # legal-move rows are (kind, a, b, c, lo, hi)
LEGAL_ROWS = 4096   # buffer size that always fits the list on maps up to ~60 territories
MAX_TRADE_ROWS = 1024   # trades listed at most (only reachable with 20+ cards in hand)

_GOLDEN = np.uint64(0x9E3779B97F4A7C15)
_MIX1 = np.uint64(0xBF58476D1CE4E5B9)
_MIX2 = np.uint64(0x94D049BB133111EB)
_SH30 = np.uint64(30)
_SH27 = np.uint64(27)
_SH31 = np.uint64(31)
_SIX = np.uint64(6)


# ===========================================================================
# Random numbers and dice
# ===========================================================================

@njit
def rng_next(rng):
    """Next 64 random bits (SplitMix64)."""
    x = rng[0] + _GOLDEN
    rng[0] = x
    z = (x ^ (x >> _SH30)) * _MIX1
    z = (z ^ (z >> _SH27)) * _MIX2
    return z ^ (z >> _SH31)


@njit
def seed_rng(rng, seed):
    """Start the generator from a seed.  The seed is scrambled first so that
    nearby seeds (0, 1, 2, ...) give unrelated streams."""
    rng[0] = np.uint64(seed)
    rng[0] = rng_next(rng)


@njit
def rng_below(rng, n):
    """Random integer in 0..n-1."""
    return np.int64(rng_next(rng) % np.uint64(n))


@njit
def resolve_dice(a1, a2, a3, d1, d2):
    """Compare attacker dice with defender dice; unused dice are 0.

    Highest against highest, then second against second; the defender wins
    ties.  Returns (attacker losses, defender losses).
    """
    if a1 < a2:
        a1, a2 = a2, a1
    if a2 < a3:
        a2, a3 = a3, a2
    if a1 < a2:
        a1, a2 = a2, a1
    if d1 < d2:
        d1, d2 = d2, d1
    att_loss = 0
    def_loss = 0
    if a1 > d1:
        def_loss += 1
    else:
        att_loss += 1
    if a2 > 0 and d2 > 0:
        if a2 > d2:
            def_loss += 1
        else:
            att_loss += 1
    return att_loss, def_loss


@njit
def roll_battle(rng, att_dice, def_dice):
    """Roll one round of dice.  Returns (attacker losses, defender losses)."""
    r = rng_next(rng)
    a1 = np.int64(r % _SIX) + 1
    r = r // _SIX
    a2 = 0
    a3 = 0
    d2 = 0
    if att_dice >= 2:
        a2 = np.int64(r % _SIX) + 1
        r = r // _SIX
    if att_dice >= 3:
        a3 = np.int64(r % _SIX) + 1
        r = r // _SIX
    d1 = np.int64(r % _SIX) + 1
    r = r // _SIX
    if def_dice >= 2:
        d2 = np.int64(r % _SIX) + 1
    return resolve_dice(a1, a2, a3, d1, d2)


@njit
def simulate_blitz(rng, attackers, defenders, stop, trials):
    """How many of `trials` blitzes capture the territory.

    `attackers` is the number of armies on the attacking territory; `stop`
    of them are kept back (at least 1) and the rest are committed.
    """
    wins = 0
    for _ in range(trials):
        a = attackers
        d = defenders
        while a > stop and d > 0:
            dice = a - stop
            if dice > 3:
                dice = 3
            al, dl = roll_battle(rng, dice, 2 if d >= 2 else 1)
            a -= al
            d -= dl
        if d == 0:
            wins += 1
    return wins


# ===========================================================================
# Small helpers
# ===========================================================================

@njit
def is_adjacent(R, a, b):
    base = R[R_O_NBR] + a * R[R_MAXDEG]
    for i in range(R[R[R_O_DEG] + a]):
        if R[base + i] == b:
            return True
    return False


@njit
def reinforcements(R, S, p):
    """Armies player p receives at the start of a turn (before card trades)."""
    n = S[S_TERR + p] // R[R_TERR_DIV]
    if n < R[R_MIN_REINF]:
        n = R[R_MIN_REINF]
    cstart = R[R_O_CSTART]
    cmem = R[R_O_CMEM]
    cbonus = R[R_O_CBONUS]
    for c in range(R[R_C]):
        full = True
        for i in range(R[cstart + c], R[cstart + c + 1]):
            if S[S_OWNER + R[cmem + i]] != p:
                full = False
                break
        if full:
            n += R[cbonus + c]
    return n


@njit
def set_value(R, S, c1, c2, c3):
    """Armies paid for trading these three cards now, or -1 if not a set."""
    if c1 == c2 or c1 == c3 or c2 == c3:
        return -1
    osym = R[R_O_SYM]
    s1 = R[osym + c1]
    s2 = R[osym + c2]
    s3 = R[osym + c3]
    wilds = 0
    if s1 == SYM_WILD:
        wilds += 1
    if s2 == SYM_WILD:
        wilds += 1
    if s3 == SYM_WILD:
        wilds += 1

    # Which kinds of set can these cards form?  kind = a symbol (three of a
    # kind) or SET_MIXED (one of each).  With a wild there can be a choice;
    # the player gets the best one.
    kind_a = -1
    kind_b = -1
    if wilds == 0:
        if s1 == s2 and s2 == s3:
            kind_a = s1
        elif s1 != s2 and s1 != s3 and s2 != s3:
            kind_a = SET_MIXED
        else:
            return -1
    elif wilds == 1:
        if s1 == SYM_WILD:
            x, y = s2, s3
        elif s2 == SYM_WILD:
            x, y = s1, s3
        else:
            x, y = s1, s2
        kind_a = x if x == y else SET_MIXED
    elif wilds == 2:
        kind_a = SET_MIXED
        kind_b = s1
        if s1 == SYM_WILD:
            kind_b = s2 if s2 != SYM_WILD else s3
    else:
        kind_a = SET_MIXED

    if R[R_CARD_MODE] == CARDS_ESCALATING:
        k = S[S_TRADES]
        n = R[R_ESC_LEN]
        if k < n:
            return R[R[R_O_ESC] + k]
        return R[R[R_O_ESC] + n - 1] + R[R_ESC_STEP] * (k - n + 1)
    value = R[R_FIXED + kind_a]
    if kind_b >= 0 and R[R_FIXED + kind_b] > value:
        value = R[R_FIXED + kind_b]
    return value


@njit
def must_trade(R, S):
    return S[S_HAND + S[S_CUR]] >= R[R_FORCE_AT]


@njit
def _connected(R, S, src, dst):
    """Is there a path src -> dst through territories of src's owner?"""
    N = R[R_N]
    p = S[S_OWNER + src]
    if S[S_OWNER + dst] != p:
        return False
    odeg = R[R_O_DEG]
    onbr = R[R_O_NBR]
    maxdeg = R[R_MAXDEG]
    seen = np.zeros(N, np.uint8)
    stack = np.empty(N, np.int32)
    stack[0] = src
    seen[src] = 1
    top = 1
    while top > 0:
        top -= 1
        t = stack[top]
        for i in range(R[odeg + t]):
            u = R[onbr + t * maxdeg + i]
            if seen[u] == 0 and S[S_OWNER + u] == p:
                if u == dst:
                    return True
                seen[u] = 1
                stack[top] = u
                top += 1
    return False


# ===========================================================================
# Turn flow
# ===========================================================================

@njit
def _begin_turn(R, S):
    S[S_TURN] += 1
    S[S_PHASE] = PH_REINFORCE
    S[S_PENDING] = reinforcements(R, S, S[S_CUR])
    S[S_CAPTURED] = 0
    S[S_RESUME] = 0
    S[S_ELIM] = 0
    S[S_OCC_FROM] = -1
    S[S_OCC_TO] = -1
    S[S_OCC_MIN] = 0
    S[S_LAST_ATT_LOSS] = 0
    S[S_LAST_DEF_LOSS] = 0


@njit
def _draw_card(R, S, rng):
    """Give the current player a random card from the draw pile."""
    K = R[R_K]
    oc = S_OWNER + 2 * R[R_N]
    n = 0
    for c in range(K):
        if S[oc + c] == CARD_PILE:
            n += 1
    if n == 0:  # pile is empty: shuffle the discards back in
        for c in range(K):
            if S[oc + c] == CARD_DISCARD:
                S[oc + c] = CARD_PILE
                n += 1
    if n == 0:  # every card is in someone's hand
        return
    j = rng_below(rng, n)
    for c in range(K):
        if S[oc + c] == CARD_PILE:
            if j == 0:
                S[oc + c] = S[S_CUR]
                S[S_HAND + S[S_CUR]] += 1
                return
            j -= 1


@njit
def _end_turn(R, S, rng):
    if S[S_CAPTURED] == 1:
        _draw_card(R, S, rng)
    P = R[R_P]
    p = S[S_CUR]
    while True:
        p += 1
        if p == P:
            p = 0
        if S[S_TERR + p] > 0:
            break
    S[S_CUR] = p
    _begin_turn(R, S)


@njit
def _finish_reinforce(R, S):
    """Move on to the attack phase once nothing is left to place or trade."""
    if S[S_PENDING] == 0 and not must_trade(R, S):
        S[S_PHASE] = PH_ATTACK
        S[S_RESUME] = 0


@njit
def _occupy(R, S, n):
    oa = S_OWNER + R[R_N]
    S[oa + S[S_OCC_FROM]] -= n
    S[oa + S[S_OCC_TO]] = n
    S[S_OCC_FROM] = -1
    S[S_OCC_TO] = -1
    S[S_OCC_MIN] = 0
    S[S_PHASE] = PH_ATTACK
    if S[S_ELIM] == 1:
        S[S_ELIM] = 0
        # Taking a player's cards can force an immediate trade.
        if S[S_HAND + S[S_CUR]] >= R[R_ELIM_AT]:
            S[S_PHASE] = PH_REINFORCE
            S[S_RESUME] = 1
            _finish_reinforce(R, S)


@njit
def _capture(R, S, src, dst, dice):
    """Defender on dst has no armies left: hand the territory over."""
    N = R[R_N]
    oa = S_OWNER + N
    p = S[S_CUR]
    q = S[S_OWNER + dst]
    S[S_OWNER + dst] = p
    S[S_TERR + p] += 1
    S[S_TERR + q] -= 1
    S[S_CAPTURED] = 1
    S[S_OCC_FROM] = src
    S[S_OCC_TO] = dst
    S[S_OCC_MIN] = dice
    if S[S_TERR + q] == 0:  # q is eliminated; p takes their cards
        S[S_RANK + q] = S[S_ALIVE]
        S[S_ALIVE] -= 1
        oc = oa + N
        for c in range(R[R_K]):
            if S[oc + c] == q:
                S[oc + c] = p
        S[S_HAND + p] += S[S_HAND + q]
        S[S_HAND + q] = 0
        S[S_ELIM] = 1
        if S[S_ALIVE] == 1:
            S[S_ELIM] = 0
            _occupy(R, S, dice)
            S[S_RANK + p] = 1
            S[S_WINNER] = p
            S[S_PHASE] = PH_GAME_OVER
            return
    if S[oa + src] - 1 == dice:  # no choice to make
        _occupy(R, S, dice)
    else:
        S[S_PHASE] = PH_OCCUPY


# ===========================================================================
# Moves
# ===========================================================================

@njit
def _do_trade(R, S, c1, c2, c3):
    if S[S_PHASE] != PH_REINFORCE:
        return E_PHASE
    K = R[R_K]
    N = R[R_N]
    if c1 < 0 or c1 >= K or c2 < 0 or c2 >= K or c3 < 0 or c3 >= K:
        return E_RANGE
    if S[S_RESUME] == 1 and not must_trade(R, S):
        return E_NO_TRADE
    p = S[S_CUR]
    oa = S_OWNER + N
    oc = oa + N
    if S[oc + c1] != p or S[oc + c2] != p or S[oc + c3] != p:
        return E_CARDS
    value = set_value(R, S, c1, c2, c3)
    if value < 0:
        return E_CARDS
    S[S_PENDING] += value
    bonus_left = R[R_TERR_BONUS_MAX]
    for i in range(3):
        c = c1 if i == 0 else (c2 if i == 1 else c3)
        if c < N and S[S_OWNER + c] == p and bonus_left > 0:
            S[oa + c] += R[R_TERR_BONUS]
            bonus_left -= 1
        S[oc + c] = CARD_DISCARD
    S[S_HAND + p] -= 3
    S[S_TRADES] += 1
    _finish_reinforce(R, S)
    return OK


@njit
def _do_place(R, S, t, n):
    if S[S_PHASE] != PH_REINFORCE:
        return E_PHASE
    if t < 0 or t >= R[R_N]:
        return E_RANGE
    if must_trade(R, S):
        return E_MUST_TRADE
    if S[S_OWNER + t] != S[S_CUR]:
        return E_OWNER
    if n < 1 or n > S[S_PENDING]:
        return E_ARMIES
    S[S_OWNER + R[R_N] + t] += n
    S[S_PENDING] -= n
    _finish_reinforce(R, S)
    return OK


@njit
def _check_attack(R, S, src, dst):
    if S[S_PHASE] != PH_ATTACK:
        return E_PHASE
    N = R[R_N]
    if src < 0 or src >= N or dst < 0 or dst >= N:
        return E_RANGE
    if S[S_OWNER + src] != S[S_CUR] or S[S_OWNER + dst] == S[S_CUR]:
        return E_OWNER
    if not is_adjacent(R, src, dst):
        return E_ADJACENT
    if S[S_OWNER + N + src] < 2:
        return E_ARMIES
    return OK


@njit
def _do_attack(R, S, rng, src, dst, dice):
    err = _check_attack(R, S, src, dst)
    if err != OK:
        return err
    oa = S_OWNER + R[R_N]
    most = S[oa + src] - 1
    if most > 3:
        most = 3
    if dice == 0:
        dice = most
    if dice < 1 or dice > most:
        return E_ARMIES
    al, dl = roll_battle(rng, dice, 2 if S[oa + dst] >= 2 else 1)
    S[oa + src] -= al
    S[oa + dst] -= dl
    S[S_LAST_ATT_LOSS] = al
    S[S_LAST_DEF_LOSS] = dl
    if S[oa + dst] == 0:
        _capture(R, S, src, dst, dice)
    return OK


@njit
def _do_blitz(R, S, rng, src, dst, stop):
    err = _check_attack(R, S, src, dst)
    if err != OK:
        return err
    oa = S_OWNER + R[R_N]
    if stop == 0:
        stop = 1
    if stop < 1 or stop >= S[oa + src]:
        return E_ARMIES
    a = S[oa + src]
    d = S[oa + dst]
    a0 = a
    d0 = d
    dice = 0
    while a > stop and d > 0:
        dice = a - stop        # only committed armies roll, so `stop` always remain
        if dice > 3:
            dice = 3
        al, dl = roll_battle(rng, dice, 2 if d >= 2 else 1)
        a -= al
        d -= dl
    S[oa + src] = a
    S[oa + dst] = d
    S[S_LAST_ATT_LOSS] = a0 - a
    S[S_LAST_DEF_LOSS] = d0 - d
    if d == 0:
        _capture(R, S, src, dst, dice)
    return OK


@njit
def _do_occupy(R, S, n):
    if S[S_PHASE] != PH_OCCUPY:
        return E_PHASE
    if n < S[S_OCC_MIN] or n > S[S_OWNER + R[R_N] + S[S_OCC_FROM]] - 1:
        return E_ARMIES
    _occupy(R, S, n)
    return OK


@njit
def _do_fortify(R, S, rng, src, dst, n):
    if S[S_PHASE] != PH_FORTIFY:
        return E_PHASE
    N = R[R_N]
    if src < 0 or src >= N or dst < 0 or dst >= N or src == dst:
        return E_RANGE
    p = S[S_CUR]
    if S[S_OWNER + src] != p or S[S_OWNER + dst] != p:
        return E_OWNER
    oa = S_OWNER + N
    if n < 1 or n > S[oa + src] - 1:
        return E_ARMIES
    if not is_adjacent(R, src, dst):
        if R[R_FORTIFY_CONNECTED] == 0:
            return E_ADJACENT
        if not _connected(R, S, src, dst):
            return E_NO_PATH
    S[oa + src] -= n
    S[oa + dst] += n
    _end_turn(R, S, rng)
    return OK


@njit
def apply_move(R, S, rng, kind, a, b, c):
    """Play one move for the current player.  Returns OK or an E_* code;
    on an error the position is left unchanged."""
    if S[S_PHASE] == PH_GAME_OVER:
        return E_GAME_OVER
    if kind == MV_PLACE:
        return _do_place(R, S, a, c)
    if kind == MV_BLITZ:
        return _do_blitz(R, S, rng, a, b, c)
    if kind == MV_ATTACK:
        return _do_attack(R, S, rng, a, b, c)
    if kind == MV_OCCUPY:
        return _do_occupy(R, S, c)
    if kind == MV_END_ATTACK:
        if S[S_PHASE] != PH_ATTACK:
            return E_PHASE
        S[S_PHASE] = PH_FORTIFY
        return OK
    if kind == MV_FORTIFY:
        return _do_fortify(R, S, rng, a, b, c)
    if kind == MV_END_TURN:
        if S[S_PHASE] != PH_FORTIFY:
            return E_PHASE
        _end_turn(R, S, rng)
        return OK
    if kind == MV_TRADE:
        return _do_trade(R, S, a, b, c)
    return E_KIND


# ===========================================================================
# Legal moves
# ===========================================================================

@njit
def _row(out, m, kind, a, b, c, lo, hi):
    out[m, 0] = kind
    out[m, 1] = a
    out[m, 2] = b
    out[m, 3] = c
    out[m, 4] = lo
    out[m, 5] = hi
    return m + 1


@njit
def legal_moves(R, S, out):
    """List the current player's legal moves into `out`; returns the count.

    Each row is (kind, a, b, c, lo, hi).  For a trade a, b, c are the cards
    and lo = hi = the armies paid.  For every other kind the move's `c` may be
    any value in lo..hi (armies to place / move, dice to roll, or armies a
    blitz keeps back).
    """
    N = R[R_N]
    oa = S_OWNER + N
    phase = S[S_PHASE]
    p = S[S_CUR]
    m = 0
    if phase == PH_REINFORCE:
        forced = must_trade(R, S)
        if (forced or S[S_RESUME] == 0) and S[S_HAND + p] >= 3:
            K = R[R_K]
            oc = oa + N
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
                        if v >= 0 and m < MAX_TRADE_ROWS:
                            m = _row(out, m, MV_TRADE, c1, c2, c3, v, v)
        if not forced and S[S_PENDING] > 0:
            for t in range(N):
                if S[S_OWNER + t] == p:
                    m = _row(out, m, MV_PLACE, t, 0, 0, 1, S[S_PENDING])
    elif phase == PH_ATTACK:
        odeg = R[R_O_DEG]
        onbr = R[R_O_NBR]
        maxdeg = R[R_MAXDEG]
        for t in range(N):
            if S[S_OWNER + t] != p:
                continue
            a = S[oa + t]
            if a < 2:
                continue
            dice = 3 if a > 3 else a - 1
            for i in range(R[odeg + t]):
                u = R[onbr + t * maxdeg + i]
                if S[S_OWNER + u] != p:
                    m = _row(out, m, MV_ATTACK, t, u, 0, 1, dice)
                    m = _row(out, m, MV_BLITZ, t, u, 0, 1, a - 1)
        m = _row(out, m, MV_END_ATTACK, 0, 0, 0, 0, 0)
    elif phase == PH_OCCUPY:
        src = S[S_OCC_FROM]
        m = _row(out, m, MV_OCCUPY, src, S[S_OCC_TO], 0, S[S_OCC_MIN], S[oa + src] - 1)
    elif phase == PH_FORTIFY:
        odeg = R[R_O_DEG]
        onbr = R[R_O_NBR]
        maxdeg = R[R_MAXDEG]
        if R[R_FORTIFY_CONNECTED] == 0:
            for t in range(N):
                if S[S_OWNER + t] != p or S[oa + t] < 2:
                    continue
                for i in range(R[odeg + t]):
                    u = R[onbr + t * maxdeg + i]
                    if S[S_OWNER + u] == p:
                        m = _row(out, m, MV_FORTIFY, t, u, 0, 1, S[oa + t] - 1)
        else:
            # Label each connected group of the player's territories.
            group = np.full(N, -1, np.int32)
            stack = np.empty(N, np.int32)
            for start in range(N):
                if S[S_OWNER + start] != p or group[start] >= 0:
                    continue
                group[start] = start
                stack[0] = start
                top = 1
                while top > 0:
                    top -= 1
                    t = stack[top]
                    for i in range(R[odeg + t]):
                        u = R[onbr + t * maxdeg + i]
                        if group[u] < 0 and S[S_OWNER + u] == p:
                            group[u] = start
                            stack[top] = u
                            top += 1
            for t in range(N):
                if group[t] < 0 or S[oa + t] < 2:
                    continue
                for u in range(N):
                    if u != t and group[u] == group[t]:
                        m = _row(out, m, MV_FORTIFY, t, u, 0, 1, S[oa + t] - 1)
        m = _row(out, m, MV_END_TURN, 0, 0, 0, 0, 0)
    return m


# ===========================================================================
# Setup, checking, random play
# ===========================================================================

@njit
def setup_game(R, S, rng):
    """Deal territories and starting armies at random and start turn 1."""
    N = R[R_N]
    K = R[R_K]
    P = R[R_P]
    oa = S_OWNER + N
    oc = oa + N
    S[:] = 0
    order = np.arange(N)
    for i in range(N - 1, 0, -1):
        j = rng_below(rng, i + 1)
        order[i], order[j] = order[j], order[i]
    first_seat = rng_below(rng, P)  # who gets any left-over territories
    for i in range(N):
        p = (i + first_seat) % P
        t = order[i]
        S[S_OWNER + t] = p
        S[oa + t] = 1
        S[S_TERR + p] += 1
    for p in range(P):
        owned = S[S_TERR + p]
        for _ in range(R[R_START] - owned):
            j = rng_below(rng, owned)
            for t in range(N):
                if S[S_OWNER + t] == p:
                    if j == 0:
                        S[oa + t] += 1
                        break
                    j -= 1
    for c in range(K):
        S[oc + c] = CARD_PILE
    S[S_ALIVE] = P
    S[S_WINNER] = -1
    S[S_CUR] = rng_below(rng, P) if R[R_RANDOM_FIRST] == 1 else 0
    _begin_turn(R, S)


@njit
def check_state(R, S):
    """0 if the position is internally consistent, else a positive code
    (see ``CHECK_MESSAGES`` in state.py)."""
    N = R[R_N]
    K = R[R_K]
    P = R[R_P]
    oa = S_OWNER + N
    oc = oa + N
    phase = S[S_PHASE]
    cur = S[S_CUR]
    if phase < 0 or phase > PH_GAME_OVER:
        return 1
    if cur < 0 or cur >= P:
        return 2
    terr = np.zeros(MAX_PLAYERS, np.int64)
    hand = np.zeros(MAX_PLAYERS, np.int64)
    for t in range(N):
        o = S[S_OWNER + t]
        if o < 0 or o >= P:
            return 3
        terr[o] += 1
        a = S[oa + t]
        if phase == PH_OCCUPY and t == S[S_OCC_TO]:
            if a != 0:
                return 4
        elif a < 1:
            return 4
    for c in range(K):
        loc = S[oc + c]
        if loc < CARD_DISCARD or loc >= P:
            return 5
        if loc >= 0:
            hand[loc] += 1
    alive = 0
    for p in range(MAX_PLAYERS):
        if terr[p] != S[S_TERR + p]:
            return 6
        if hand[p] != S[S_HAND + p]:
            return 7
        if p < P:
            if terr[p] > 0:
                alive += 1
                if S[S_RANK + p] > 1:
                    return 8
            else:
                if S[S_RANK + p] < 2 or S[S_RANK + p] > P or hand[p] != 0:
                    return 8
    if alive != S[S_ALIVE]:
        return 9
    if terr[cur] == 0:
        return 10
    if S[S_PENDING] < 0:
        return 11
    if phase == PH_GAME_OVER:
        if alive != 1 or S[S_WINNER] != cur or S[S_RANK + cur] != 1:
            return 12
    else:
        if alive < 2 or S[S_WINNER] != -1:
            return 12
        for p in range(P):
            if S[S_RANK + p] == 1:
                return 12
    if phase == PH_REINFORCE:
        if S[S_PENDING] == 0 and not must_trade(R, S):
            return 13
    elif phase != PH_GAME_OVER and S[S_PENDING] != 0:
        return 13
    if phase == PH_OCCUPY:
        src = S[S_OCC_FROM]
        dst = S[S_OCC_TO]
        if src < 0 or src >= N or dst < 0 or dst >= N:
            return 14
        if S[S_OWNER + src] != cur or S[S_OWNER + dst] != cur:
            return 14
        if not is_adjacent(R, src, dst):
            return 14
        if S[S_OCC_MIN] < 1 or S[S_OCC_MIN] >= S[oa + src] - 1:
            return 14
    return 0


@njit
def random_move(R, S, rng, buf, mv):
    """Pick a uniformly random legal move (then a uniformly random count)
    and write it to mv[0:4].  This is the whole RandomBot policy."""
    n = legal_moves(R, S, buf)
    i = rng_below(rng, n)
    lo = buf[i, 4]
    hi = buf[i, 5]
    mv[0] = buf[i, 0]
    mv[1] = buf[i, 1]
    mv[2] = buf[i, 2]
    if buf[i, 0] == MV_TRADE:
        mv[3] = buf[i, 3]
    elif hi > lo:
        mv[3] = lo + rng_below(rng, hi - lo + 1)
    else:
        mv[3] = lo


@njit
def play_random(R, S, rng, buf, max_turns, check):
    """Play random moves until the game ends or `max_turns` turns have started.

    Returns the number of moves played, or minus the check_state code if
    `check` is set and a move produced a bad position (or was rejected).
    """
    mv = np.zeros(4, np.int32)
    moves = 0
    while S[S_PHASE] != PH_GAME_OVER and S[S_TURN] <= max_turns:
        random_move(R, S, rng, buf, mv)
        err = apply_move(R, S, rng, mv[0], mv[1], mv[2], mv[3])
        moves += 1
        if check:
            if err != OK:
                return -100 + err
            bad = check_state(R, S)
            if bad != 0:
                return -bad
    return moves


@njit
def random_games(R, first_seed, max_turns, check, winners, turns, moves):
    """Deal and play len(winners) random games with seeds first_seed,
    first_seed + 1, ...  Fills winner (-1 = turn limit reached), turns and
    moves (negative = failed check) for each game."""
    S = np.zeros(S_OWNER + 2 * R[R_N] + R[R_K], np.int32)
    buf = np.zeros((LEGAL_ROWS, LEGAL_COLS), np.int32)
    rng = np.zeros(1, np.uint64)
    for g in range(winners.shape[0]):
        seed_rng(rng, first_seed + g)
        setup_game(R, S, rng)
        moves[g] = play_random(R, S, rng, buf, max_turns, check)
        winners[g] = S[S_WINNER]
        turns[g] = S[S_TURN]
