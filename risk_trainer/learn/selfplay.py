"""Generate training games: personas play each other and positions are kept.

    rules = Ruleset.classic(players=5)
    dials = random_lineups(np.random.default_rng(1), games=1000, players=5)
    batch = sample_games(rules, dials, first_seed=0, per_game=8, threads=4)
    batch.raw        # (samples x state size) positions at turn starts
    batch.winner     # per game

Game i is exactly the game ``bots.persona_games`` plays for seed
first_seed + i with the same dials, so any sample can be reproduced.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Optional

import numpy as np

from ..bots import PRESETS
from ..bots import persona_kernel as pk
from ..engine import Ruleset
from ..engine import kernel as k
from . import selfplay_kernel as sk

SOURCE_SELFPLAY = 0     # personas against each other, played in compiled code
SOURCE_PRACTICE = 1     # a game from the practice board (a person may be in a seat)
SOURCE_TRAINER = 2      # tables with look-ahead players in them (scripts/make_trainer_games.py)
SOURCE_NAMES = {SOURCE_SELFPLAY: "selfplay", SOURCE_PRACTICE: "practice",
                SOURCE_TRAINER: "trainer"}


@dataclass
class Games:
    """A batch of labelled positions.  Arrays starting ``g_`` have one row per
    game; ``raw``, ``game`` and ``mover`` have one row per kept position.

    Seats beyond a game's player count hold -1 in ``g_placings`` and NaN in
    ``g_dials``.  A seat whose dials are not known (a person, the trainer)
    is NaN too.  ``g_winner`` is -1 and placings are 0 where a result is not
    known; ``samples_of_finished`` drops those games.  ``g_thinks`` marks the
    seats that looked ahead (a trainer, a "smart" seat, a person) rather than
    playing a persona's habits; left out, nobody did.
    """
    raw: np.ndarray          # (S, state size) int16 or int32: the engine's position array
    game: np.ndarray         # (S,) int32: row of the game each position came from
    mover: np.ndarray        # (S,) int8: the player about to move
    g_seed: np.ndarray       # (G,) int64
    g_players: np.ndarray    # (G,) int8
    g_winner: np.ndarray     # (G,) int8
    g_placings: np.ndarray   # (G, 6) int8: 1 = winner ... players = first out
    g_dials: np.ndarray      # (G, 6, N_DIALS) float32
    g_turns: np.ndarray      # (G,) int32: player-turns started
    g_source: np.ndarray     # (G,) int8: SOURCE_SELFPLAY or SOURCE_PRACTICE
    g_human: np.ndarray      # (G,) int8: the person's seat, -1 if every seat was a bot
    g_thinks: Optional[np.ndarray] = None   # (G, 6) int8: 1 = that seat looked ahead

    FIELDS = ("raw", "game", "mover", "g_seed", "g_players", "g_winner", "g_placings",
              "g_dials", "g_turns", "g_source", "g_human", "g_thinks")

    def __post_init__(self) -> None:
        if self.g_thinks is None:
            self.g_thinks = np.zeros((len(self.g_seed), k.MAX_PLAYERS), np.int8)

    @property
    def games(self) -> int:
        return len(self.g_seed)

    @property
    def samples(self) -> int:
        return len(self.raw)

    def arrays(self) -> dict[str, np.ndarray]:
        return {name: getattr(self, name) for name in self.FIELDS}

    def take(self, rows: np.ndarray) -> "Games":
        """The same games with only the given positions (a mask or indices)."""
        return Games(self.raw[rows], self.game[rows], self.mover[rows],
                     *(getattr(self, name) for name in self.FIELDS[3:]))

    def samples_of_finished(self) -> "Games":
        """Drop positions from games without a known winner."""
        return self.take(self.g_winner[self.game] >= 0)


def compact(raw: np.ndarray) -> np.ndarray:
    """Positions as 16-bit numbers when every value fits (it nearly always
    does: the largest are army counts and the turn number), else 32-bit."""
    raw = np.asarray(raw)
    if raw.size == 0 or (raw.min() >= -32768 and raw.max() <= 32767):
        return raw.astype(np.int16)
    return raw.astype(np.int32)


def random_lineups(rng: np.random.Generator, games: int, players: int,
                   preset_share: float = 0.3) -> np.ndarray:
    """Dials for `games` tables of `players` personas: each seat is a random
    character, or with chance `preset_share` one of the named presets."""
    dials = rng.random((games, players, pk.N_DIALS))
    presets = np.stack([p.dials for p in PRESETS.values()])
    use = rng.random((games, players)) < preset_share
    which = rng.integers(0, len(presets), (games, players))
    dials[use] = presets[which[use]]
    return np.ascontiguousarray(dials)


def sample_games(rules: Ruleset, dials: np.ndarray, first_seed: int = 0, per_game: int = 8,
                 max_turns: int = 3000, threads: int = 1) -> Games:
    """Play one game per row of `dials` (games x players x dials) and keep up
    to `per_game` turn-start positions from each, spread evenly over the game.
    Game i uses seed first_seed + i whatever the thread count."""
    players = rules.settings.players
    dials = np.ascontiguousarray(dials, np.float64)
    if dials.ndim != 3 or dials.shape[1:] != (players, pk.N_DIALS):
        raise ValueError(f"dials must be games x {players} x {pk.N_DIALS}, got {dials.shape}")
    if per_game < 1:
        raise ValueError("per_game must be at least 1")
    games = len(dials)
    size = rules.state_size
    winners = np.full(games, -1, np.int32)
    turns = np.zeros(games, np.int32)
    ranks = np.zeros((games, players), np.int32)
    counts = np.zeros(games, np.int32)
    threads = max(1, min(int(threads), games))
    chunk = max(1, min(256, -(-games // (threads * 4)))) if games else 1
    spans = [(lo, min(lo + chunk, games)) for lo in range(0, games, chunk)]
    kept: list = [None] * len(spans)

    def run(i: int) -> None:
        lo, hi = spans[i]
        pos = np.zeros((hi - lo, per_game, size), np.int32)
        sk.sample_games(rules.table, int(first_seed) + lo, int(max_turns), dials[lo:hi], pos,
                        counts[lo:hi], winners[lo:hi], turns[lo:hi], ranks[lo:hi])
        filled = np.arange(per_game)[None, :] < counts[lo:hi, None]
        kept[i] = compact(pos[filled])          # game by game, each game's rows in order

    if threads == 1:
        for i in range(len(spans)):
            run(i)
    else:
        with ThreadPoolExecutor(threads) as pool:
            list(pool.map(run, range(len(spans))))

    wide = any(part.dtype == np.int32 for part in kept)
    raw = (np.concatenate(kept).astype(np.int32 if wide else np.int16) if games
           else np.zeros((0, size), np.int16))
    placings = np.full((games, k.MAX_PLAYERS), -1, np.int8)
    placings[:, :players] = ranks
    all_dials = np.full((games, k.MAX_PLAYERS, pk.N_DIALS), np.nan, np.float32)
    all_dials[:, :players] = dials
    return Games(
        raw=raw,
        game=np.repeat(np.arange(games, dtype=np.int32), counts),
        mover=raw[:, k.S_CUR].astype(np.int8),
        g_seed=int(first_seed) + np.arange(games, dtype=np.int64),
        g_players=np.full(games, players, np.int8),
        g_winner=winners.astype(np.int8),
        g_placings=placings,
        g_dials=all_dials,
        g_turns=turns,
        g_source=np.full(games, SOURCE_SELFPLAY, np.int8),
        g_human=np.full(games, -1, np.int8),
    )


def concat(parts: list[Games]) -> Games:
    """Several batches as one."""
    if not parts:
        raise ValueError("nothing to join")
    offsets = np.cumsum([0] + [p.games for p in parts[:-1]])
    wide = any(p.raw.dtype == np.int32 for p in parts)
    raw = np.concatenate([p.raw for p in parts]).astype(np.int32 if wide else np.int16)
    game = np.concatenate([p.game + off for p, off in zip(parts, offsets)]).astype(np.int32)
    rest = {name: np.concatenate([getattr(p, name) for p in parts]) for name in Games.FIELDS[2:]}
    return Games(raw=raw, game=game, **rest)
