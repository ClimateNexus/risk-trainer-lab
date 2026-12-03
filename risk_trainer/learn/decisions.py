"""The trainer's searched decisions, kept as lessons for the style network.

A *decision* is one move a look-ahead player chose after searching, with the
position and grudge record it was made from.  ``play_table(decisions=True)``
(learn/trainer_games.py) collects them; here they are stored in files, scored
against a table of styles, and turned into what the style network trains on.

    batch = from_tables(tables)                  # tables from play_tables_raw(decisions=True)
    save(folder / "decisions-000000.npz", batch)
    batch = load_all(folder)
    agree = agreements(batch, styles)            # rows x styles: would that style have made the move?
    target = rest_of_turn(batch, agree)          # log-chance of the rest of the turn under each style

A style *agrees* with a decision when the persona code, given that style's
dials, makes the same choice from the same position (search/reading_kernel
defines "the same").  The style network is trained to put its weight on the
styles that reproduce the rest of the turn the search actually played.

Nothing here needs PyTorch.
"""
from __future__ import annotations

import math
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from ..bots.persona_kernel import persona_move, seed_bot_rng, workspace_size
from ..engine import Ruleset
from ..engine import kernel as k
from ..engine._jit import njit
from ..search.reading_kernel import SLIP, _agreement
from .encoding import Encoder
from .selfplay import compact

REPEATS = 3                 # times each style is asked what it would do (as in opponent reading)
FOLDER = "decisions"        # the sub-folder of a dataset the files live in


@dataclass
class Decisions:
    """A batch of decisions.  Rows are in playing order within each table."""
    raw: np.ndarray         # rows x state size: the position the move was made from
    mem: np.ndarray         # rows x MEM_SIZE: the grudge record at that moment
    move: np.ndarray        # rows x 4: the move chosen (kind, a, b, c)
    base: np.ndarray        # rows: True if that was also the base style's move
    table: np.ndarray       # rows: which table (index into the t_ arrays)
    t_seed: np.ndarray      # tables: the table's seed
    t_players: np.ndarray   # tables: how many players sat at it

    def __len__(self) -> int:
        return len(self.raw)

    @property
    def players(self) -> np.ndarray:
        return self.t_players[self.table].astype(np.int64)

    @property
    def mover(self) -> np.ndarray:
        return self.raw[:, k.S_CUR].astype(np.int64)

    @property
    def turn_key(self) -> np.ndarray:
        """A number that is the same for the rows of one turn and no others."""
        return self.table.astype(np.int64) * 100_000 + self.raw[:, k.S_TURN].astype(np.int64)

    def take(self, rows: np.ndarray) -> "Decisions":
        return Decisions(self.raw[rows], self.mem[rows], self.move[rows], self.base[rows],
                         self.table[rows], self.t_seed, self.t_players)


def from_tables(tables: list[dict]) -> Decisions:
    """The decisions of tables played with ``play_table(decisions=True)``."""
    kept = [t for t in tables if len(t.get("d_raw", ()))]
    if not kept:
        raise ValueError("these tables hold no decisions (play them with decisions=True)")
    wide = any(t["d_raw"].dtype == np.int32 for t in kept)
    return Decisions(
        raw=np.concatenate([t["d_raw"] for t in kept]).astype(np.int32 if wide else np.int16),
        mem=np.concatenate([t["d_mem"] for t in kept]),
        move=np.concatenate([t["d_move"] for t in kept]),
        base=np.concatenate([t["d_base"] for t in kept]),
        table=np.concatenate([np.full(len(t["d_raw"]), i, np.int32) for i, t in enumerate(kept)]),
        t_seed=np.array([t["seed"] for t in kept], np.int64),
        t_players=np.array([t["players"] for t in kept], np.int8),
    )


def concat(parts: list[Decisions]) -> Decisions:
    if not parts:
        raise ValueError("nothing to join")
    offsets = np.cumsum([0] + [len(p.t_seed) for p in parts[:-1]])
    return Decisions(
        raw=compact(np.concatenate([p.raw.astype(np.int32) for p in parts])),
        mem=np.concatenate([p.mem for p in parts]),
        move=np.concatenate([p.move for p in parts]),
        base=np.concatenate([p.base for p in parts]),
        table=np.concatenate([p.table + off for p, off in zip(parts, offsets)]).astype(np.int32),
        t_seed=np.concatenate([p.t_seed for p in parts]),
        t_players=np.concatenate([p.t_players for p in parts]),
    )


def save(path: os.PathLike, batch: Decisions) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part.npz")
    np.savez_compressed(partial, raw=batch.raw, mem=batch.mem, move=batch.move, base=batch.base,
                        table=batch.table, t_seed=batch.t_seed, t_players=batch.t_players)
    os.replace(partial, path)
    return path


def load(path: os.PathLike) -> Decisions:
    with np.load(path) as d:
        return Decisions(d["raw"], d["mem"], d["move"], d["base"], d["table"], d["t_seed"],
                         d["t_players"])


def files(folder: os.PathLike) -> list[Path]:
    """The decision files in a folder, oldest first."""
    folder = Path(folder)
    return sorted(folder.glob("decisions-*.npz")) if folder.is_dir() else []


def next_file(folder: os.PathLike) -> Path:
    return Path(folder) / f"decisions-{len(files(folder)):06d}.npz"


def load_all(folder: os.PathLike) -> Decisions:
    found = files(folder)
    if not found:
        raise FileNotFoundError(f"no decision files in {folder}")
    return concat([load(path) for path in found])


# --- scoring decisions against styles ------------------------------------------------

@njit
def _score_rows(R, raw, mem, move, styles, seeds, repeats, out):
    """out[i, s] = how often style s makes the move of row i, 0 to 1."""
    W = np.zeros(workspace_size(R), np.int32)
    guess = np.zeros(4, np.int32)
    mv = np.zeros(4, np.int32)
    brng = np.zeros(1, np.uint64)
    S = np.zeros(raw.shape[1], np.int32)
    M = np.zeros(mem.shape[1], np.float64)
    for i in range(raw.shape[0]):
        for j in range(raw.shape[1]):
            S[j] = raw[i, j]
        for j in range(mem.shape[1]):
            M[j] = mem[i, j]
        for j in range(4):
            mv[j] = move[i, j]
        phase = S[k.S_PHASE]
        for s in range(styles.shape[0]):
            agree = 0.0
            for r in range(repeats):
                seed_bot_rng(brng, seeds[i] + r)        # the same inner noise for every style
                persona_move(R, S, brng, styles[s], M, W, guess)
                agree += _agreement(phase, mv, guess)
            out[i, s] = agree / repeats


def agreements(batch: Decisions, styles: np.ndarray, repeats: int = REPEATS,
               threads: int = 1, seed: int = 0) -> np.ndarray:
    """How well each style reproduces each decision: rows x styles, 0 to 1.
    `styles` may also be one set of dials per row (rows x 1 x dials is not
    needed: see ``agreement_of``)."""
    styles = np.ascontiguousarray(styles, np.float64)
    out = np.zeros((len(batch), len(styles)), np.float32)
    seeds = (np.arange(len(batch), dtype=np.int64) * 7919 + seed) & 0x3FFFFFFF
    players = batch.players
    jobs = []
    for p in np.unique(players):
        rows = np.flatnonzero(players == p)
        table = Ruleset.classic(players=int(p)).table
        for part in np.array_split(rows, max(1, min(threads * 4, len(rows) // 256 or 1))):
            jobs.append((table, part))

    def work(job) -> None:
        table, rows = job
        got = np.zeros((len(rows), len(styles)), np.float32)
        _score_rows(table, np.ascontiguousarray(batch.raw[rows]),
                    np.ascontiguousarray(batch.mem[rows]),
                    np.ascontiguousarray(batch.move[rows]), styles, seeds[rows], repeats, got)
        out[rows] = got

    if threads <= 1:
        for job in jobs:
            work(job)
    else:
        with ThreadPoolExecutor(threads) as pool:
            list(pool.map(work, jobs))
    return out


@njit
def _score_own(R, raw, mem, move, dials, seeds, repeats, out):
    """out[i] = how often the dials of row i make the move of row i."""
    W = np.zeros(workspace_size(R), np.int32)
    guess = np.zeros(4, np.int32)
    mv = np.zeros(4, np.int32)
    brng = np.zeros(1, np.uint64)
    S = np.zeros(raw.shape[1], np.int32)
    M = np.zeros(mem.shape[1], np.float64)
    for i in range(raw.shape[0]):
        for j in range(raw.shape[1]):
            S[j] = raw[i, j]
        for j in range(mem.shape[1]):
            M[j] = mem[i, j]
        for j in range(4):
            mv[j] = move[i, j]
        agree = 0.0
        for r in range(repeats):
            seed_bot_rng(brng, seeds[i] + r)
            persona_move(R, S, brng, dials[i], M, W, guess)
            agree += _agreement(S[k.S_PHASE], mv, guess)
        out[i] = agree / repeats


def agreement_of(batch: Decisions, dials: np.ndarray, repeats: int = REPEATS,
                 seed: int = 0) -> np.ndarray:
    """How well a set of dials *per row* (rows x dials) reproduces each
    decision: what a style network's answers are worth, row by row."""
    dials = np.ascontiguousarray(dials, np.float64)
    out = np.zeros(len(batch), np.float32)
    seeds = (np.arange(len(batch), dtype=np.int64) * 7919 + seed) & 0x3FFFFFFF
    players = batch.players
    for p in np.unique(players):
        rows = np.flatnonzero(players == p)
        got = np.zeros(len(rows), np.float32)
        _score_own(Ruleset.classic(players=int(p)).table, np.ascontiguousarray(batch.raw[rows]),
                   np.ascontiguousarray(batch.mem[rows]), np.ascontiguousarray(batch.move[rows]),
                   dials[rows], seeds[rows], repeats, got)
        out[rows] = got
    return out


def log_chance(agree: np.ndarray) -> np.ndarray:
    """Agreement (0 to 1) as the log-chance of the move under that style."""
    return np.log(SLIP + (1.0 - SLIP) * agree.astype(np.float32))


def rest_of_turn(batch: Decisions, agree: np.ndarray) -> np.ndarray:
    """For each row, each style's log-chance of this move *and every later
    move of the same turn*: rows x styles.  Positions early in a turn then
    ask for the style that reproduces the whole turn."""
    out = log_chance(agree)
    key = batch.turn_key
    for i in range(len(out) - 2, -1, -1):
        if key[i] == key[i + 1]:
            out[i] += out[i + 1]
    return out


def features(batch: Decisions, encoder: Optional[Encoder] = None) -> np.ndarray:
    """Each decision's position as the style network reads it (layout
    version 1, from the mover's point of view)."""
    encoder = encoder or Encoder()
    return encoder.encode(batch.raw, batch.players, batch.mover)


def split(batch: Decisions, fraction: float = 0.1, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Row numbers for training and for checking, split by table so that no
    game is in both."""
    tables = len(batch.t_seed)
    held = np.random.default_rng(seed).random(tables) < fraction
    if tables > 1 and not held.any():
        held[0] = True
    mask = held[batch.table]
    return np.flatnonzero(~mask), np.flatnonzero(mask)


def best_single_style(target: np.ndarray, styles: np.ndarray) -> tuple[int, np.ndarray]:
    """The one table style that explains these decisions best (the largest
    total per-move log-chance): the "distilled persona".  `target` is
    ``log_chance(agree)`` (per move, not rest-of-turn)."""
    best = int(np.argmax(target.sum(axis=0, dtype=np.float64)))
    return best, np.asarray(styles, np.float64)[best].copy()
