"""Opponent reading: work out how each player plays from the moves they make.

    model = OpponentModel(players=4)
    model.observe(state, move)        # for every move anyone makes, before it is applied
    model.estimate(2)                 # player 2's likely dials so far
    model.describe(2)                 # the same in words

The model keeps a fixed table of a couple of hundred playing styles (the
named presets, any styles fitted from saved games, and a spread of random
ones).  Every time a player moves, each style is scored on how well it
predicts that move.  A player's *belief* is then a weight per style: styles
that keep predicting them well weigh more.  The trainer draws each opponent's
character from that belief when it imagines the rest of the game, instead of
assuming everyone is a random character.

Nothing here is specific to bots: a person's moves are read the same way,
which is how ``fit_style`` turns saved games into a "plays like you" style.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np

from ..bots import persona_kernel as pk
from ..bots.persona import DIAL_NAMES, PRESETS, Persona
from ..engine.board import DATA_DIR
from ..engine.state import GameState, Move
from . import reading_kernel as rk

STYLES_FILE = DATA_DIR / "styles.json"      # styles fitted from saved games, by name
RANDOM_STYLES = 192         # random styles in the table, besides the named ones
REPEATS = 3                 # times each style is asked what it would do
SHARPNESS = 0.5             # below 1: moves in one turn are not independent evidence
OPEN_MIND = 0.15            # share of belief always left on "could be anyone"
POOR_FIT, GOOD_FIT = 0.45, 0.80   # how often the best style must match before it is trusted
ENOUGH = 6                  # scored moves before a belief is used at all
STRONG_AFTER = 20           # scored moves before a player can be called unreadable
STRONG_BELOW = GOOD_FIT     # ...and the agreement below which they are (thinkers: about 0.77; personas: 0.92)
JITTER = 0.06               # spread added to drawn styles so the table's gaps are covered
_SEED_STEP = 7919           # the inner-noise seed moves on by this much per observed move


def fitted_styles(path: Optional[Path] = None) -> dict[str, Persona]:
    """Styles fitted from saved games (see scripts/fit_style.py), by name."""
    path = STYLES_FILE if path is None else Path(path)
    if not path.exists():
        return {}
    raw = json.loads(path.read_text())
    return {name: Persona.from_dials([entry["dials"][d] for d in DIAL_NAMES], name)
            for name, entry in raw.items()}


def style_table(extra: Optional[np.ndarray] = None, random_styles: int = RANDOM_STYLES,
                seed: int = 2024) -> np.ndarray:
    """The styles every belief is spread over: presets, fitted styles, any
    `extra` rows, then random ones.  The same table for a given seed."""
    rows = [p.dials for p in PRESETS.values()] + [p.dials for p in fitted_styles().values()]
    table = np.array(rows, np.float64)
    if extra is not None and len(extra):
        table = np.vstack([table, np.asarray(extra, np.float64).reshape(-1, pk.N_DIALS)])
    spread = np.random.default_rng(seed).random((random_styles, pk.N_DIALS))
    return np.ascontiguousarray(np.vstack([table, spread]))


class OpponentModel:
    """A belief about every player's style, updated one observed move at a time."""

    def __init__(self, players: int, styles: Optional[np.ndarray] = None, seed: int = 0):
        self.players = int(players)
        self.styles = style_table() if styles is None else np.ascontiguousarray(styles, np.float64)
        k = len(self.styles)
        self.totals = np.zeros((self.players, k))       # log-score of each style, per player
        self.matches = np.zeros((self.players, k))      # plain agreement, summed
        self.seen = np.zeros(self.players, np.int64)    # scored moves per player
        self._seed = int(seed) & 0x3FFFFFFF
        self._mv = np.zeros(4, np.int32)

    def observe(self, state: GameState, move: Move) -> None:
        """Take in one move.  `state` is the position it was made from."""
        p = state.current_player
        self._mv[:] = move
        self._seed += _SEED_STEP
        self.seen[p] += rk.score_styles(state.rules.table, state.s, state.mem, self._mv,
                                        self.styles, self._seed, REPEATS,
                                        self.totals[p], self.matches[p])

    # --- what is believed ------------------------------------------------------

    def weights(self, player: int) -> np.ndarray:
        """How much belief sits on each style for this player (sums to 1)."""
        t = self.totals[player]
        # A player no style predicts well (a person, or a bot that looks ahead)
        # has not really been read: keep the belief about them broad.
        trust = (self.agreement(player) - POOR_FIT) / (GOOD_FIT - POOR_FIT)
        trust = min(1.0, max(0.1, trust))
        w = np.exp(SHARPNESS * trust * (t - t.max()))
        w /= w.sum()
        return (1.0 - OPEN_MIND) * w + OPEN_MIND / len(w)

    def known(self, player: int) -> bool:
        """True once enough of this player's moves have been seen to say anything."""
        return bool(self.seen[player] >= ENOUGH)

    def unreadable(self, player: int) -> bool:
        """True when plenty of this player's moves have been seen and still no
        style predicts them: not a creature of habit, so probably someone who
        looks ahead (a person, another trainer).  The trainer treats such
        players as strong."""
        return bool(self.seen[player] >= STRONG_AFTER
                    and self.agreement(player) < STRONG_BELOW)

    def estimate(self, player: int) -> np.ndarray:
        """The player's likely dials: the belief-weighted average style."""
        return self.weights(player) @ self.styles

    def best(self, player: int) -> np.ndarray:
        """The single style that has predicted this player best."""
        return self.styles[int(np.argmax(self.totals[player]))].copy()

    def agreement(self, player: int) -> float:
        """How often the best style has matched this player's moves, 0 to 1."""
        if self.seen[player] == 0:
            return 0.0
        return float(self.matches[player].max() / self.seen[player])

    def draw(self, player: int, rows: int, rng: np.random.Generator) -> np.ndarray:
        """`rows` styles drawn from the belief about this player, each nudged a
        little so the gaps between the table's styles are covered too."""
        picks = rng.choice(len(self.styles), size=rows, p=self.weights(player))
        drawn = self.styles[picks] + rng.normal(0.0, JITTER, (rows, pk.N_DIALS))
        return np.clip(drawn, 0.0, 1.0)

    def describe(self, player: int) -> str:
        if not self.known(player):
            return f"too few moves seen ({int(self.seen[player])})"
        dials = self.estimate(player)
        words = ", ".join(f"{name} {value:.2f}" for name, value in zip(DIAL_NAMES, dials))
        return f"{words}  ({int(self.seen[player])} moves, best style agrees {self.agreement(player):.0%})"

