"""Compiled use of the value network: a position's features and the network's
answer, straight from the engine's arrays, so the trainer's playouts can ask
"who is winning here?" without leaving compiled code.

``encode`` writes exactly the row that ``learn.encoding.Encoder.encode`` gives
for one position (all three layout versions: plain, with the players' styles,
and with styles plus who looks ahead), and
``chances`` gives exactly ``learn.value.Value.chances`` for it.  The tests hold
the two versions to each other; change one and the other must follow.

The network's layers travel as two plain arrays made by ``pack``:

    net     every layer's weights then biases, one after another (float32).
            The first layer's weights are stored input by input, so that the
            many inputs that are zero can be skipped; the others row by row.
    shape   [number of layers, inputs, width of each layer...]

Python code should normally use ``MonteCarloBot(value=..., horizon=...)``.
"""
from __future__ import annotations

import math

import numpy as np

from ..bots.persona_kernel import N_DIALS
from ..engine._jit import njit
from ..engine.kernel import (
    CARDS_ESCALATING, MAX_PLAYERS, R_C, R_CARD_MODE, R_K, R_MIN_REINF, R_N, R_O_CBONUS,
    R_O_CMEM, R_O_CSTART, R_O_SYM, R_P, R_TERR_DIV, S_ALIVE, S_CAPTURED, S_CUR, S_HAND,
    S_OWNER, S_PENDING, S_PHASE, S_TERR, S_TRADES, S_TURN,
)
from ..learn.encoding import (
    ARMY_SCALE, CARD_SCALE, INCOME_SCALE, MINE_FEATURES, PENDING_SCALE, ROUND_SCALE,
    SEAT_FEATURES, STYLE_FEATURES, SYMBOL_SCALE, TABLE_FEATURES, TERRITORY_FEATURES,
    TOTAL_ARMY_SCALE, TRADE_SCALE, UNKNOWN_DIAL,
)

SEATS = MAX_PLAYERS


def pack(weights) -> tuple[np.ndarray, np.ndarray]:
    """A network's layers (a list of (weights, biases), as in ``Value.weights``)
    as the two arrays the compiled code reads."""
    parts = []
    shape = [len(weights), weights[0][0].shape[1]]
    for i, (w, b) in enumerate(weights):
        w = np.asarray(w, np.float32)
        parts.append(np.ascontiguousarray(w.T if i == 0 else w).ravel())
        parts.append(np.asarray(b, np.float32).ravel())
        shape.append(w.shape[0])
    return np.concatenate(parts), np.array(shape, np.int64)


def no_network() -> tuple[np.ndarray, np.ndarray]:
    """What to pass when there is no network: ``shape[0] == 0`` says so."""
    return np.zeros(1, np.float32), np.zeros(2, np.int64)


LATEST = 3      # the newest layout version this compiled code can write


@njit
def feature_count(R, version):
    """Length of a feature row in layout version 1, 2 or 3."""
    n = R[R_N] * TERRITORY_FEATURES + SEATS * (SEAT_FEATURES + R[R_C]) \
        + TABLE_FEATURES + MINE_FEATURES
    if version >= 2:
        n += SEATS * STYLE_FEATURES
    if version >= 3:
        n += SEATS
    return n


@njit
def version_of(R, inputs):
    """Which layout version has rows of this length; 0 if none does."""
    for version in range(1, LATEST + 1):
        if feature_count(R, version) == inputs:
            return version
    return 0


def readable(rules, value) -> bool:
    """True if this compiled code can feed the network (a ``learn.value.Value``):
    its input size is one of the layouts written here."""
    return int(version_of(rules.table, int(value.weights[0][0].shape[1]))) > 0


@njit
def encode(R, S, me, D, T, version, x):
    """Write position S, seen by player `me`, into x as features (see
    learn/encoding.py) in layout `version`.  From version 2, D[q] are the
    dials of player q, all taken as known; from version 3, T[q] > 0.5 says
    player q looks ahead."""
    N = R[R_N]
    C = R[R_C]
    K = R[R_K]
    P = R[R_P]
    oa = S_OWNER + N
    oc = S_OWNER + 2 * N
    per_seat = SEAT_FEATURES + C
    seats_at = N * TERRITORY_FEATURES
    table_at = seats_at + SEATS * per_seat
    mine_at = table_at + TABLE_FEATURES
    styles_at = mine_at + MINE_FEATURES
    per_style = STYLE_FEATURES + (1 if version >= 3 else 0)
    size = styles_at + (SEATS * per_style if version >= 2 else 0)
    for i in range(size):
        x[i] = 0.0

    # --- territories, and each player's totals on the way ---
    count = np.zeros(SEATS)
    total = np.zeros(SEATS)
    bonus = np.zeros(SEATS)
    everyone = 0.0
    for t in range(N):
        q = S[S_OWNER + t]
        a = S[oa + t]
        x[t * TERRITORY_FEATURES + (q - me) % P] = 1.0
        x[t * TERRITORY_FEATURES + SEATS] = math.log1p(a) / ARMY_SCALE
        count[q] += 1.0
        total[q] += a
        everyone += a
    if everyone < 1.0:
        everyone = 1.0

    # --- continents held ---
    cstart = R[R_O_CSTART]
    cmem = R[R_O_CMEM]
    cbonus = R[R_O_CBONUS]
    for c in range(C):
        first = R[cstart + c]
        holder = S[S_OWNER + R[cmem + first]]
        for i in range(first + 1, R[cstart + c + 1]):
            if S[S_OWNER + R[cmem + i]] != holder:
                holder = -1
                break
        if holder >= 0:
            bonus[holder] += R[cbonus + c]
            x[seats_at + ((holder - me) % P) * per_seat + SEAT_FEATURES + c] = 1.0

    # --- seats, each written where it sits relative to `me` ---
    cur = S[S_CUR]
    for q in range(P):
        at = seats_at + ((q - me) % P) * per_seat
        alive = count[q] > 0.0
        x[at] = 1.0
        x[at + 2] = count[q] / N
        x[at + 3] = total[q] / everyone
        x[at + 4] = math.log1p(total[q]) / TOTAL_ARMY_SCALE
        x[at + 6] = S[S_HAND + q] / CARD_SCALE
        if q == cur:
            x[at + 7] = 1.0
        if alive:
            x[at + 1] = 1.0
            income = count[q] // R[R_TERR_DIV]
            if income < R[R_MIN_REINF]:
                income = R[R_MIN_REINF]
            x[at + 5] = (income + bonus[q]) / INCOME_SCALE
            x[at + 8] = ((q - cur) % P) / P

    # --- the table ---
    x[table_at] = math.log1p((S[S_TURN] - 1) / P) / ROUND_SCALE
    x[table_at + 1] = S[S_TRADES] / TRADE_SCALE
    x[table_at + 2] = S[S_ALIVE] / SEATS
    x[table_at + 3 + P - 2] = 1.0
    phase = S[S_PHASE]
    if 0 <= phase < 4:
        x[table_at + 8 + phase] = 1.0
    x[table_at + 12] = S[S_PENDING] / PENDING_SCALE
    x[table_at + 13] = S[S_CAPTURED]
    if R[R_CARD_MODE] == CARDS_ESCALATING:
        x[table_at + 14] = 1.0

    # --- my own cards ---
    osym = R[R_O_SYM]
    symbol = np.zeros(4)
    shown = 0.0
    for c in range(K):
        if S[oc + c] == me:
            symbol[R[osym + c]] += 1.0
            if c < N and S[S_OWNER + c] == me:
                shown += 1.0
    kinds = 0.0
    most = 0.0
    for j in range(3):
        x[mine_at + j] = symbol[j] / SYMBOL_SCALE
        if symbol[j] > 0.0:
            kinds += 1.0
        if symbol[j] > most:
            most = symbol[j]
    x[mine_at + 3] = symbol[3] / SYMBOL_SCALE
    x[mine_at + 4] = shown / SYMBOL_SCALE
    if most + symbol[3] >= 3.0 or kinds + symbol[3] >= 3.0:
        x[mine_at + 5] = 1.0

    # --- everyone's style ---
    if version >= 2:
        for q in range(P):
            at = styles_at + ((q - me) % P) * per_style
            x[at] = 1.0
            for j in range(N_DIALS):
                x[at + 1 + j] = D[q, j]
            if version >= 3 and T[q] > 0.5:
                x[at + STYLE_FEATURES] = 1.0
    return size


@njit
def run_layers(x, net, shape, a, b):
    """Run the network on features x and leave its last layer's outputs at the
    start of `a`; returns how many there are.  `a` and `b` are scratch arrays
    at least as long as the widest layer."""
    layers = shape[0]
    n_in = shape[1]
    width = shape[2]
    at = 0
    # First layer: skip the inputs that are zero (most of them are).
    for o in range(width):
        a[o] = net[n_in * width + o]
    for i in range(n_in):
        v = x[i]
        if v != 0.0:
            row = i * width
            for o in range(width):
                a[o] += net[row + o] * v
    at = n_in * width + width
    n_in = width
    for layer in range(1, layers):
        for o in range(width):
            if a[o] < 0.0:
                a[o] = 0.0
        width = shape[2 + layer]
        for o in range(width):
            acc = net[at + n_in * width + o]
            row = at + o * n_in
            for i in range(n_in):
                acc += net[row + i] * a[i]
            b[o] = acc
        at += n_in * width + width
        n_in = width
        for o in range(width):
            a[o] = b[o]
    return width


@njit
def forward(x, net, shape, a, b, out):
    """Run the network on features x; the six seats' scores go to out.  `a`
    and `b` are scratch arrays at least as long as the widest layer."""
    run_layers(x, net, shape, a, b)
    for o in range(SEATS):
        out[o] = a[o]


@njit
def chances(R, S, me, D, T, net, shape, x, a, b, out):
    """The network's chance of winning for each seat relative to `me` (0 =
    me), written to out; seats that are empty or eliminated get 0.  Returns
    me's own chance.  D and T are every player's dials and "looks ahead" flag
    (used if the network's layout has them); x, a and b are scratch arrays
    (see ``scratch``)."""
    P = R[R_P]
    encode(R, S, me, D, T, version_of(R, shape[1]), x)
    forward(x, net, shape, a, b, out)
    top = -1e30
    for r in range(SEATS):
        if r < P and S[S_TERR + (me + r) % P] > 0:
            if out[r] > top:
                top = out[r]
        else:
            out[r] = -1e30
    total = 0.0
    for r in range(SEATS):
        if out[r] > -1e29:
            out[r] = math.exp(out[r] - top)
            total += out[r]
        else:
            out[r] = 0.0
    for r in range(SEATS):
        out[r] /= total
    return out[0]


def scratch(R, shape) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The scratch arrays ``chances`` needs for this map and network."""
    widest = max(SEATS, int(max(shape[2:], default=SEATS)))
    return (np.zeros(feature_count(R, LATEST), np.float32), np.zeros(widest, np.float32),
            np.zeros(widest, np.float32), np.zeros(SEATS, np.float64))
