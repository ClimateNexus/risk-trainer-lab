"""Positions as fixed-size rows of numbers for the neural network.

    enc = Encoder()                                   # classic map
    x = enc.encode(raw, players, me)                  # (batch, FEATURES) float32
    win, place = targets(winner, placings, players, me)

A position is always described from one player's point of view, called "me".
Seats are renumbered relative to me in turn order: seat 0 is me, seat 1 the
player who moves after me, and so on.  Games with fewer than six players
leave the unused seats at zero, so 2 to 6 players share one layout.

Layout of a row (classic map: 42 territories, 6 continents, FEATURES = 405):

``territories``  42 x 7.  For each territory: who owns it, as six 0/1 flags
                 by relative seat; then its armies as log(1 + armies) / 5.
``seats``        6 x 15.  For each relative seat:
                 0 in this game            1 still alive
                 2 territories / 42        3 share of all armies on the board
                 4 log(1 + armies) / 7     5 armies due next turn / 30 (before cards)
                 6 cards in hand / 6       7 is the player to move
                 8 turns until they move, as a fraction of the players
                 9..14 holds each continent (0/1), in the map's order
``table``        15 numbers about the game as a whole:
                 0 log(1 + rounds played) / 5      1 card sets traded so far / 20
                 2 players alive / 6               3..7 number of players is 2, 3, 4, 5, 6
                 8..11 phase is reinforce, attack, occupy, fortify
                 12 armies waiting to be placed / 20
                 13 the mover has captured a territory this turn
                 14 card sets grow in value with each trade (escalating cards)
``mine``         6 numbers about my own cards, the only ones I can see:
                 0..3 infantry, cavalry, artillery, wild held (each / 5)
                 4 cards showing a territory I own / 5     5 I hold a set I could trade

Other players' cards appear only as counts; which cards they hold, and the
order of the draw pile, are never used.

``Encoder(styles=True)`` (version 2 of the layout) appends one more block:

``styles``       6 x 7.  For each relative seat: 1 if that player's style is
                 known, then their six persona dials (see bots/persona.py).
                 A seat whose style is not known has 0 and six 0.5s; an empty
                 seat is all zero.  FEATURES is then 447 on the classic map.
                 A network given the styles can judge a position for the
                 particular players in it, which is what the trainer's
                 look-ahead needs: there it knows the style of every seat.

``Encoder(thinks=True)`` (version 3) widens each seat of that block to 8:
after the dials comes 1 if that player *looks ahead* (a trainer, a "smart"
seat, a person) rather than playing a persona's habits.  A strong player wins
more often from the same position, and the network can only know that if it is
told.  FEATURES is then 453.  Versions 1 and 2 are unchanged.

``LAYOUT`` gives the slice of each block.  Rotating the point of view to
the next seat rotates the seat order inside ``territories`` and ``seats``
and leaves ``table`` unchanged.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from ..bots.persona_kernel import N_DIALS
from ..engine import Ruleset
from ..engine import kernel as k

SEATS = k.MAX_PLAYERS
TERRITORY_FEATURES = SEATS + 1
SEAT_FEATURES = 9
TABLE_FEATURES = 15
MINE_FEATURES = 6
STYLE_FEATURES = 1 + N_DIALS    # version 2 only: "style known", then the dials
UNKNOWN_DIAL = 0.5              # what a dial reads when the style is not known

ARMY_SCALE = 5.0            # log(1 + 147) = 5
TOTAL_ARMY_SCALE = 7.0      # log(1 + 1096) = 7
INCOME_SCALE = 30.0
CARD_SCALE = 6.0
ROUND_SCALE = 5.0
TRADE_SCALE = 20.0
PENDING_SCALE = 20.0
SYMBOL_SCALE = 5.0


class Encoder:
    """Turns raw engine positions into feature rows for one map.

    The player count is given per position, so one encoder serves games of
    every size on the map.  `rules` supplies the map and the reinforcement
    and card settings (default: classic map, default settings).
    """

    def __init__(self, rules: Optional[Ruleset] = None, styles: bool = False,
                 thinks: bool = False):
        rules = rules or Ruleset.classic()
        self.thinks = bool(thinks)          # version 3: ...and whether each seat looks ahead
        self.styles = bool(styles) or self.thinks   # version 2: every seat's style is an input
        self.version = 3 if self.thinks else 2 if self.styles else 1
        self.style_features = STYLE_FEATURES + (1 if self.thinks else 0)
        R = rules.table
        self.n = n = int(R[k.R_N])
        self.cards = int(R[k.R_K])
        self.continents = c = int(R[k.R_C])
        self.state_size = rules.state_size
        start, mem, bonus = int(R[k.R_O_CSTART]), int(R[k.R_O_CMEM]), int(R[k.R_O_CBONUS])
        self._member = np.zeros((c, n), np.float32)             # continent x territory
        for i in range(c):
            self._member[i, R[mem + R[start + i]: mem + R[start + i + 1]]] = 1.0
        self._csize = self._member.sum(axis=1)
        self._bonus = R[bonus: bonus + c].astype(np.float32)
        self._min_reinf = int(R[k.R_MIN_REINF])
        self._terr_div = int(R[k.R_TERR_DIV])
        self._escalating = float(R[k.R_CARD_MODE] == k.CARDS_ESCALATING)
        symbols = R[int(R[k.R_O_SYM]): int(R[k.R_O_SYM]) + self.cards]
        self._symbol = np.eye(4, dtype=np.float32)[symbols]     # card x symbol

        self.seat_features = SEAT_FEATURES + c
        t = n * TERRITORY_FEATURES
        s = SEATS * self.seat_features
        self.layout = {
            "territories": slice(0, t),
            "seats": slice(t, t + s),
            "table": slice(t + s, t + s + TABLE_FEATURES),
            "mine": slice(t + s + TABLE_FEATURES, t + s + TABLE_FEATURES + MINE_FEATURES),
        }
        self.size = t + s + TABLE_FEATURES + MINE_FEATURES
        if self.styles:
            self.layout["styles"] = slice(self.size, self.size + SEATS * self.style_features)
            self.size += SEATS * self.style_features

    @classmethod
    def version_of(cls, version: int, rules: Optional[Ruleset] = None) -> "Encoder":
        """The encoder for layout version 1, 2 or 3."""
        if version not in (1, 2, 3):
            raise ValueError(f"there is no encoding version {version}")
        return cls(rules, styles=version >= 2, thinks=version >= 3)

    def encode(self, raw: np.ndarray, players, me, dials=None, thinks=None) -> np.ndarray:
        """Feature rows (batch x size, float32) for positions `raw`
        (batch x state size) seen by player `me` in games of `players`
        players.  `players` and `me` may be single numbers or one per row.

        `dials` (only used by a styles encoder) are the players' persona
        dials by absolute seat, 6 x N_DIALS or one such table per row; NaN,
        or leaving `dials` out, means that seat's style is not known.  `thinks`
        (version 3) says which seats look ahead: 6 numbers by absolute seat, or
        one such row per position; left out, nobody does."""
        raw = np.asarray(raw)
        if raw.ndim == 1:
            raw = raw[None]
        if raw.shape[1] != self.state_size:
            raise ValueError(f"positions have {raw.shape[1]} numbers, expected {self.state_size}")
        b, n = len(raw), self.n
        raw = raw.astype(np.int64)
        players = np.broadcast_to(np.asarray(players, np.int64), (b,))
        me = np.broadcast_to(np.asarray(me, np.int64), (b,))
        if b and (players.min() < 2 or players.max() > SEATS or me.min() < 0
                  or (me >= players).any()):
            raise ValueError("players must be 2 to 6 and `me` one of them")
        owner = raw[:, k.S_OWNER: k.S_OWNER + n]
        armies = raw[:, k.S_OWNER + n: k.S_OWNER + 2 * n].astype(np.float32)
        where = raw[:, k.S_OWNER + 2 * n:]                      # where each card is
        seat = np.arange(SEATS)
        out = np.zeros((b, self.size), np.float32)

        # --- territories ---
        rel_owner = (owner - me[:, None]) % players[:, None]
        terr = out[:, self.layout["territories"]].reshape(b, n, TERRITORY_FEATURES)
        terr[:, :, :SEATS] = rel_owner[:, :, None] == seat
        terr[:, :, SEATS] = np.log1p(armies) / ARMY_SCALE

        # --- seats, first by absolute seat number, then turned to face `me` ---
        owns = (owner[:, :, None] == seat).astype(np.float32)          # batch x territory x seat
        count = owns.sum(axis=1)
        total = np.einsum("bt,bts->bs", armies, owns)
        held = (np.einsum("ct,bts->bcs", self._member, owns)
                == self._csize[None, :, None]).astype(np.float32)      # batch x continent x seat
        alive = count > 0
        income = np.maximum(self._min_reinf, count // self._terr_div) \
            + np.einsum("c,bcs->bs", self._bonus, held)
        present = seat[None, :] < players[:, None]
        cur = raw[:, k.S_CUR]
        until = (seat[None, :] - cur[:, None]) % players[:, None]
        everyone = np.maximum(armies.sum(axis=1, keepdims=True), 1.0)
        absolute = np.zeros((b, SEATS, self.seat_features), np.float32)
        absolute[:, :, 0] = 1.0
        absolute[:, :, 1] = alive
        absolute[:, :, 2] = count / n
        absolute[:, :, 3] = total / everyone
        absolute[:, :, 4] = np.log1p(total) / TOTAL_ARMY_SCALE
        absolute[:, :, 5] = np.where(alive, income, 0.0) / INCOME_SCALE
        absolute[:, :, 6] = raw[:, k.S_HAND: k.S_HAND + SEATS] / CARD_SCALE
        absolute[:, :, 7] = seat[None, :] == cur[:, None]
        absolute[:, :, 8] = np.where(alive, until / players[:, None], 0.0)
        absolute[:, :, SEAT_FEATURES:] = held.transpose(0, 2, 1)
        absolute *= present[:, :, None]
        facing = (me[:, None] + seat[None, :]) % players[:, None]       # relative -> absolute
        turned = np.take_along_axis(absolute, facing[:, :, None], axis=1)
        turned *= present[:, :, None]
        out[:, self.layout["seats"]] = turned.reshape(b, -1)

        # --- the table ---
        table = out[:, self.layout["table"]]
        table[:, 0] = np.log1p((raw[:, k.S_TURN] - 1) / players) / ROUND_SCALE
        table[:, 1] = raw[:, k.S_TRADES] / TRADE_SCALE
        table[:, 2] = raw[:, k.S_ALIVE] / SEATS
        table[:, 3:8] = players[:, None] == np.arange(2, 7)
        table[:, 8:12] = raw[:, k.S_PHASE, None] == np.arange(4)
        table[:, 12] = raw[:, k.S_PENDING] / PENDING_SCALE
        table[:, 13] = raw[:, k.S_CAPTURED]
        table[:, 14] = self._escalating

        # --- my own cards ---
        mine = (where == me[:, None]).astype(np.float32)               # batch x card
        symbols = mine @ self._symbol                                    # inf, cav, art, wild
        plain, wild = symbols[:, :3], symbols[:, 3]
        cards = out[:, self.layout["mine"]]
        cards[:, :4] = symbols / SYMBOL_SCALE
        cards[:, 4] = (mine[:, :n] * (owner == me[:, None])).sum(axis=1) / SYMBOL_SCALE
        cards[:, 5] = ((plain.max(axis=1) + wild >= 3)
                       | ((plain > 0).sum(axis=1) + wild >= 3))

        # --- everyone's style (version 2) ---
        if self.styles:
            if dials is None:
                given = np.full((b, SEATS, N_DIALS), np.nan, np.float32)
            else:
                given = np.broadcast_to(np.asarray(dials, np.float32), (b, SEATS, N_DIALS))
            turned = np.take_along_axis(given, facing[:, :, None], axis=1)
            known = ~np.isnan(turned).any(axis=2) & present
            block = out[:, self.layout["styles"]].reshape(b, SEATS, self.style_features)
            block[:, :, 0] = known
            block[:, :, 1:STYLE_FEATURES] = np.where(known[:, :, None], turned, UNKNOWN_DIAL) \
                * present[:, :, None]
            if self.thinks and thinks is not None:
                flags = np.broadcast_to(np.asarray(thinks, np.float32), (b, SEATS))
                block[:, :, STYLE_FEATURES] = \
                    (np.take_along_axis(flags, facing, axis=1) > 0.5) & present
        return out


def targets(winner, placings, players, me) -> tuple[np.ndarray, np.ndarray]:
    """What the network should predict for positions seen by `me`.

    Returns (win, place), each batch x 6 by relative seat (0 = me):
    ``win``    1 for the seat that won the game, else 0 (all 0 if unknown)
    ``place``  how well each seat finished, 1 = won ... 0 = first out, and
               -1 for unused seats and placings that are not known
    `placings` is batch x 6 by absolute seat: 1 = winner ... players = first
    out, 0 or less = not known.
    """
    winner = np.atleast_1d(np.asarray(winner, np.int64))
    b = len(winner)
    players = np.broadcast_to(np.asarray(players, np.int64), (b,))
    me = np.broadcast_to(np.asarray(me, np.int64), (b,))
    placings = np.asarray(placings, np.int64).reshape(b, -1)
    seat = np.arange(SEATS)
    present = seat[None, :] < players[:, None]
    facing = (me[:, None] + seat[None, :]) % players[:, None]
    win = ((facing == winner[:, None]) & present & (winner[:, None] >= 0)).astype(np.float32)
    rank = np.take_along_axis(placings, np.minimum(facing, placings.shape[1] - 1), axis=1)
    known = present & (rank > 0)
    span = np.maximum(players[:, None] - 1, 1)
    place = np.where(known, (players[:, None] - rank) / span, -1.0).astype(np.float32)
    return win, place


_CLASSIC = Encoder()
FEATURES = _CLASSIC.size        # length of a feature row on the classic map
LAYOUT = _CLASSIC.layout        # where each block sits in the row
