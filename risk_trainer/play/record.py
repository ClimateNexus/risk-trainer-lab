"""Saved practice games: one small file per game, written as the game goes.

A file holds the game's seed and every move in order.  The engine's dice come
from the seed, so replaying the moves rebuilds every position of the game
exactly, dice and cards included; nothing else needs storing.  The plain-word
event list and the final board are kept as well, the first for reading and the
second as a check that a replay really is the same game.

    for position, move in replay(load(path)):
        ...            # the position just before each move, and the move made

A hand-played game that was left unfinished after it had properly begun has
``conceded_to``: the opponent most likely to win at that point.  Such a game
counts as the person's loss to that seat.  ``result`` gives the winner either
way.

These files are what the trainer later studies to learn how a person plays.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Iterator, Optional

from ..engine import GameState, Move, Ruleset

FORMAT = 1


def default_dir() -> Path:
    """Where games are kept: the project's ``saved_games`` folder, or the
    folder named by the RISK_TRAINER_GAMES setting."""
    named = os.environ.get("RISK_TRAINER_GAMES")
    return Path(named) if named else Path(__file__).resolve().parents[2] / "saved_games"


def write(path: os.PathLike, record: dict) -> None:
    """Write a game file so that a crash part-way never leaves a broken one."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    partial.write_text(json.dumps(record, separators=(",", ":")))
    os.replace(partial, path)


def load(path: os.PathLike) -> dict:
    record = json.loads(Path(path).read_text())
    if record.get("format") != FORMAT:
        raise ValueError(f"{path}: not a saved game this version can read")
    return record


def result(record: dict) -> Optional[int]:
    """Who won: the winner of a finished game, or the seat an unfinished
    hand-played game was conceded to.  None if the game has no result."""
    if record.get("over") and record.get("winner") is not None:
        return int(record["winner"])
    conceded = record.get("conceded_to")
    return int(conceded) if conceded is not None else None


def saved_games(folder: Optional[os.PathLike] = None) -> list[Path]:
    """Every saved game in a folder, oldest first."""
    folder = Path(folder) if folder is not None else default_dir()
    return sorted(folder.glob("*.json")) if folder.is_dir() else []


def new_game(record: dict) -> GameState:
    """The opening position of a saved game."""
    rules = Ruleset.classic(players=len(record["seats"]), card_mode=record["card_mode"])
    return rules.new_game(record["seed"])


def replay(record: dict, check: bool = True) -> Iterator[tuple[GameState, Move]]:
    """Play a saved game again, giving the position before each move and the
    move.  The position handed out is a copy, safe to keep.  With `check`,
    raises ValueError if the replay does not end on the recorded board."""
    state = new_game(record)
    for kind, a, b, c in record["moves"]:
        move = Move(kind, a, b, c)
        yield state.copy(), move
        state.apply(move)
    if check and (state.owner.tolist() != record["owner"]
                  or state.armies.tolist() != record["armies"]):
        raise ValueError("the saved moves do not lead to the saved board")
