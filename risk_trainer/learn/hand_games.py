"""Hand-played games as training material: what happened when a person sat
at the practice board.

There are only a few dozen of these against hundreds of thousands of games
between bots, but they are the only ones that show how a person's positions
turn out, so the improvement loop gives them a small fixed share of every
training batch (see ``pools`` in model.train and scripts/improve.py).

    paths = hand_played()                   # saved games a person played, with a result
    learn, held_out = split(paths)          # every fifth is kept back for checking
    x, win = rows(practice_games(learn), encoder)
    predicts(value, practice_games(held_out))

A game counts if a seat was the person's, it has a result (played to the end,
or left and so conceded: see play/record.py) and it got properly under way.
Every fifth game in file order, which is the order they were played in, is
held out of training, so a game stays on the same side as more are played.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from .dataset import _views, practice_games
from .encoding import Encoder, targets
from .selfplay import Games
from .value import Value

PERSON = "you"              # the person's seat in a saved game (play/session.py's HUMAN)
MIN_MOVES = 30              # shorter games never got going
HOLD_OUT_EVERY = 5
SHARE = 0.02                # of every training batch


def hand_played(folder: Optional[os.PathLike] = None, min_moves: int = MIN_MOVES) -> list[Path]:
    """The saved games (default folder: ``saved_games/``) that a person played
    in and that have a result, oldest first."""
    from ..play import record       # here, not at the top: play/ pulls in the whole trainer

    found = []
    for path in record.saved_games(folder):
        try:
            saved = record.load(path)
        except (OSError, ValueError):
            continue                # being written, or not a game file
        if (PERSON in saved["seats"] and record.result(saved) is not None
                and len(saved["moves"]) >= min_moves):
            found.append(path)
    return found


def split(paths: Sequence[Path], every: int = HOLD_OUT_EVERY) -> tuple[list[Path], list[Path]]:
    """(games to learn from, games held out): every `every`-th in order is held out."""
    paths = list(paths)
    held = [p for i, p in enumerate(paths) if i % every == every - 1]
    learn = [p for i, p in enumerate(paths) if i % every != every - 1]
    return learn, held


def rows(games: Optional[Games], encoder: Encoder, style_mask: float = 0.0,
         seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Every kept position of every game, once from each surviving player's
    side, as (features, win) for the encoder's layout.  `style_mask` hides
    seats' styles as Dataset.batches does."""
    if games is None or not games.samples:
        return np.zeros((0, encoder.size), np.float32), np.zeros((0, 6), np.float32)
    r, me = _views(games, "all", 0.0, 0, "alive", None)
    g = games.game[r]
    players = games.g_players[g]
    if encoder.styles:
        dials = games.g_dials[g].astype(np.float32)
        if style_mask > 0:
            rng = np.random.default_rng(seed)
            hide = rng.random(dials.shape[:2]) < style_mask
            hide |= (rng.random(len(dials)) < style_mask / 2)[:, None]
            dials[hide] = np.nan
        x = encoder.encode(games.raw[r], players, me, dials,
                           games.g_thinks[g] if encoder.thinks else None)
    else:
        x = encoder.encode(games.raw[r], players, me)
    win, _ = targets(games.g_winner[g], games.g_placings[g], players, me)
    return x, win


def pool(paths: Sequence[Path], encoder: Encoder, style_mask: float = 0.25,
         seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """The rows training draws from: these games with every style shown and
    again with some hidden, as the boosted trainer games are."""
    games = practice_games(paths) if paths else None
    parts = [rows(games, encoder, mask, seed) for mask in (0.0, style_mask)]
    return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])


def predicts(value: Value, paths: Sequence[Path]) -> dict:
    """How well a saved network predicts the winners of these games: rows,
    games, loss and how often its favourite won (as loop.predicts)."""
    games = practice_games(paths) if paths else None
    x, win = rows(games, value.encoder)
    if not len(x):
        return {"games": 0, "rows": 0, "loss": 0.0, "accuracy": 0.0}
    p = value.chances(x)
    winner = win.argmax(axis=1)
    loss = float(-np.log(np.maximum(p[np.arange(len(p)), winner], 1e-12)).mean())
    return {"games": int(games.games), "rows": int(len(x)), "loss": loss,
            "accuracy": float((p.argmax(axis=1) == winner).mean())}
