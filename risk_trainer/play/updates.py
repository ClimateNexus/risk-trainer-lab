"""Keeping a running practice board on the latest version without anyone
stopping and starting it.

The board is run by a small *minder* process (see ``__main__.py``) that starts
the real board as a child and watches for new versions of the project.  When
one appears, the minder first checks that it starts cleanly and compiles it,
then leaves a note saying it is ready.  The board picks the note up at the
next safe moment - a new game, a page refresh, the end of a game, or when the
person asks - saves where it is, and exits with ``RESTART``; the minder starts
the new version, which carries the same game on.  The page waits, reloads
itself and continues.

A "version" is the latest git commit that changed what the board runs (the
package itself or the trained network), so half-finished edits are never
loaded, and commits that only touch notes, tests, scripts or saved games do
not count as a new version.
"""
from __future__ import annotations

import json
import os
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Optional

PROJECT = Path(__file__).resolve().parents[2]
# What a running board is made of: a commit touching none of these is not a new version.
RUNS = ("risk_trainer", "models", ":(exclude)risk_trainer/tests", ":(exclude)risk_trainer/scripts",
        ":(exclude)models/history.json")       # the improvement loop's log is not a new version
RESTART = 75                    # exit code: "start me again on the new version"
READY_FILE_ENV = "RISK_BOARD_READY_FILE"      # the minder's note: which version is ready
RESUME_FILE_ENV = "RISK_BOARD_RESUME_FILE"    # the board's note: which game to carry on


def current_version() -> dict:
    """The version of the project on disk: {"id": short commit id, "when":
    when it was committed (ISO text)}.  Both None outside a git checkout."""
    try:
        out = subprocess.run(
            ["git", "-C", str(PROJECT), "log", "-1", "--format=%h %cI", "--", *RUNS],
            capture_output=True, text=True, timeout=10)
        commit, when = out.stdout.split()
        return {"id": commit, "when": when}
    except (OSError, ValueError, subprocess.SubprocessError):
        return {"id": None, "when": None}


def describe(version: dict) -> str:
    """A version in words for the terminal."""
    if not version.get("id"):
        return "an untracked copy"
    try:
        when = datetime.fromisoformat(version["when"]).astimezone().strftime("%H:%M on %d %b")
    except (TypeError, ValueError):
        when = "an unknown time"
    return f"version {version['id']} (saved at {when})"


def read_note(path: Optional[os.PathLike]) -> dict:
    """A note file's contents, or {} if it is missing or unreadable."""
    if not path:
        return {}
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}


def write_note(path: os.PathLike, note: dict) -> None:
    path = Path(path)
    partial = path.with_name(path.name + ".part")
    partial.write_text(json.dumps(note))
    os.replace(partial, path)


def starts_cleanly(timeout: float = 900.0) -> tuple[bool, str]:
    """Load and compile the version on disk in a separate process, without
    disturbing the board that is running.  Returns (ok, what went wrong)."""
    import sys

    try:
        done = subprocess.run(
            [sys.executable, "-c", "from risk_trainer.play import warm_up; warm_up()"],
            cwd=PROJECT, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError) as err:
        return False, str(err)
    if done.returncode != 0:
        lines = (done.stderr or done.stdout).strip().splitlines()
        return False, lines[-1] if lines else f"exit code {done.returncode}"
    return True, ""
