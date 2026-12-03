"""The improvement loop's judging and book-keeping: is a newly trained network
better than the one the trainer uses, and if so, make it the trainer's.

A round (see scripts/improve.py) plays games with look-ahead players, trains a
candidate network on them, and puts it through the *gate*:

  a. against personas (four line-ups, the same games for both networks) the
     candidate must not win more than `slack` fewer games than the current
     network;
  b. head to head, sitting at tables with two copies of the current trainer
     and two random personas, it must win more often than the current network
     does in that same seat over the same games, by more than chance: a
     one-sided exact sign test on the games the two results differ in
     (McNemar's test), at the 5% level.

  c. at small tables (the trainer against one persona, and against two) it
     must not win more than `slack` fewer games than the same trainer with no
     network at all, playing every imagined game to the end.  Networks that
     have never seen a one-on-one game can be badly wrong there, and playing
     everything out is always available as the safe choice.

Only a candidate that passes all three is copied over the trainer's network file,
``models/trainer.npz``.  The board reads that file afresh for every new game,
so a passed round reaches the practice board with no restart.  Every round,
passed or not, is appended to ``models/history.json``.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Optional, Sequence

import numpy as np

from ..engine import Ruleset
from .dataset import Dataset
from .value import MODEL_FILE, Value

TRAINER_MODEL = MODEL_FILE.with_name("trainer.npz")      # the network the trainer looks ahead with
HISTORY_FILE = MODEL_FILE.with_name("history.json")
PERSONA_LINEUPS = ("random", "turtle", "steady", "opportunist")
HEAD_TO_HEAD = "smart:steady,smart:steady,random,random"   # two current trainers, two personas
SMALL_TABLES = (2, 3)       # part c: table sizes checked against playing everything out
SLACK = 16 / 800            # part a: how far below the current network it may fall
ALPHA = 0.05                # part b: the chance of passing by luck that is tolerated


# --- playing the gate's games ------------------------------------------------------

def play_series(lineup: str, games: int, network: Optional[Value],
                opponent_network: Optional[Value] = None, seed: int = 0, horizon: int = 10,
                playouts: int = 1000, players: int = 5, parallel: int = 8,
                time_limit: float = 1.0, plan: Optional[int] = None,
                plan_playouts: int = 128) -> np.ndarray:
    """Play `games` tournament games (seeds seed ...) with `network` in the
    test seat and return whether each was won.  `opponent_network` is what the
    line-up's ``smart:`` seats look ahead with.  `plan` makes the test seat
    compare that many whole-turn styles before each turn (see MonteCarloBot).
    The games are the trainer tournament's (scripts/trainer_tournament.py), so
    results compare with it."""
    from ..scripts.trainer_tournament import play_one

    rules = Ruleset.classic(players=players)
    args = SimpleNamespace(
        playouts=playouts, time_limit=time_limit, search_threads=1, style="steady",
        objective="win", confidence=1.5, no_reading=False, no_halt=False, advisors=False,
        network=network, horizon=horizon if network is not None else 0,
        opponent_network=opponent_network, max_turns=3000,
        plan=plan, plan_playouts=plan_playouts)
    if network is None and opponent_network is not None:
        args.horizon = horizon                  # the smart seats still need it
    with ThreadPoolExecutor(parallel) as pool:
        jobs = [pool.submit(play_one, rules, lineup, g, seed + g, args, True)
                for g in range(games)]
        return np.array([job.result()[0] == 1 for job in jobs])


# --- the arithmetic ------------------------------------------------------------------

def wilson(wins: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """The 95% range for a win rate (Wilson's interval)."""
    if n == 0:
        return 0.0, 1.0
    p = wins / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def sign_test(candidate: Sequence[bool], current: Sequence[bool]) -> dict:
    """Paired comparison over the same games.  `only_candidate` games were won
    with the candidate but not with the current network, `only_current` the
    other way round; `p` is the chance of the candidate doing at least this
    well in those games if the two were really equal (one-sided, exact)."""
    candidate, current = np.asarray(candidate, bool), np.asarray(current, bool)
    if candidate.shape != current.shape:
        raise ValueError("the two series must be the same games")
    b = int((candidate & ~current).sum())
    c = int((~candidate & current).sum())
    n = b + c
    p = sum(math.comb(n, i) for i in range(b, n + 1)) / 2 ** n if n else 1.0
    return {"only_candidate": b, "only_current": c, "p": p}


def judge(persona_candidate: dict, persona_current: dict, head_candidate: Sequence[bool],
          head_current: Sequence[bool], small: Optional[dict] = None, slack: float = SLACK,
          alpha: float = ALPHA) -> dict:
    """The gate's verdict.  The persona arguments map each line-up to its
    series of wins (the same line-ups and games for both).  `small` maps a
    table size to {"candidate": series, "full": series, ...}: the candidate
    and the trainer with no network (every playout played out) in the same
    games against personas; any other series given there (such as "current")
    is reported but not judged."""
    if set(persona_candidate) != set(persona_current):
        raise ValueError("both networks must have played the same line-ups")
    games = sum(len(persona_current[name]) for name in persona_current)
    wins_candidate = sum(int(np.sum(persona_candidate[name])) for name in persona_candidate)
    wins_current = sum(int(np.sum(persona_current[name])) for name in persona_current)
    allowed = int(round(slack * games))
    part_a = wins_candidate >= wins_current - allowed
    test = sign_test(head_candidate, head_current)
    head_c, head_n = int(np.sum(head_candidate)), int(np.sum(head_current))
    part_b = head_c > head_n and test["p"] <= alpha
    reasons = []
    if not part_a:
        reasons.append(f"against personas it won {wins_candidate} of {games}, more than "
                       f"{allowed} below the current network's {wins_current}")
    if not part_b:
        reasons.append(
            f"head to head it won {head_c} of {len(head_candidate)} against the current "
            f"network's {head_n}: " + ("not more" if head_c <= head_n else
                                       f"more, but that could be luck (p = {test['p']:.2f})"))
    tables = {}
    part_c = True
    for size, played in sorted((small or {}).items()):
        n = len(played["full"])
        wins = {who: int(np.sum(series)) for who, series in played.items()}
        below = int(round(slack * n))
        fine = wins["candidate"] >= wins["full"] - below
        part_c &= fine
        tables[str(size)] = {"games": n, **wins, "allowed_below": below, "passed": bool(fine),
                             **{f"vs_full_{key}": value for key, value in
                                sign_test(played["candidate"], played["full"]).items()}}
        if not fine:
            reasons.append(f"at {size} players it won {wins['candidate']} of {n}, more than "
                           f"{below} below the {wins['full']} of playing every game out")
    return {
        "passed": part_a and part_b and part_c, "reasons": reasons,
        "only_small_tables_failed": part_a and part_b and not part_c,
        "small_tables": {"passed": bool(part_c), "by_size": tables},
        "personas": {"games": games, "candidate": wins_candidate, "current": wins_current,
                     "allowed_below": allowed, "passed": part_a,
                     "by_lineup": {name: {"candidate": int(np.sum(persona_candidate[name])),
                                          "current": int(np.sum(persona_current[name])),
                                          "games": len(persona_current[name])}
                                   for name in persona_current}},
        "head_to_head": {"games": len(head_candidate), "candidate": head_c, "current": head_n,
                         "passed": part_b, **test},
    }


def run_gate(candidate: Value, current: Value, games: int = 200, head_games: int = 300,
             seed: int = 0, parallel: int = 8, horizon: int = 10, playouts: int = 1000,
             log: Callable[[str], None] = print) -> dict:
    """Play both parts of the gate for both networks and judge them."""
    started = time.perf_counter()
    persona = {"candidate": {}, "current": {}}
    for name in PERSONA_LINEUPS:
        for who, network in (("candidate", candidate), ("current", current)):
            wins = play_series(name, games, network, seed=seed, horizon=horizon,
                               playouts=playouts, parallel=parallel)
            persona[who][name] = wins
            log(f"  personas / {name:11s} {who:9s} {int(wins.sum()):>4} of {games}  "
                f"({time.perf_counter() - started:.0f}s)")
    head = {}
    for who, network in (("candidate", candidate), ("current", current)):
        head[who] = play_series(HEAD_TO_HEAD, head_games, network, opponent_network=current,
                                seed=seed, horizon=horizon, playouts=playouts, parallel=parallel)
        log(f"  head to head           {who:9s} {int(head[who].sum()):>4} of {head_games}  "
            f"({time.perf_counter() - started:.0f}s)")
    small = {}
    for size in SMALL_TABLES:               # part c: a sanity check where networks are weakest
        small[size] = {}
        for who, network in (("candidate", candidate), ("current", current), ("full", None)):
            small[size][who] = play_series("random", games, network, seed=seed, horizon=horizon,
                                           playouts=playouts, players=size, parallel=parallel)
            log(f"  {size} players             {who:9s} {int(small[size][who].sum()):>4} of {games}"
                f"  ({time.perf_counter() - started:.0f}s)")
    verdict = judge(persona["candidate"], persona["current"], head["candidate"], head["current"],
                    small)
    verdict["seconds"] = round(time.perf_counter() - started)
    verdict["settings"] = {"games": games, "head_games": head_games, "seed": seed,
                           "horizon": horizon, "playouts": playouts}
    return verdict


# --- how well a network predicts winners (no PyTorch needed) --------------------------

def predicts(value: Value, data: Dataset, sources: Optional[Sequence[int]] = None,
             validation: float = 0.1, style_mask: float = 0.0) -> dict:
    """A saved network's loss and winner-picking rate on the dataset's
    validation games (optionally only some sources), read through its own
    layout version."""
    loss = right = rows = 0.0
    for x, win, _ in data.batches("validation", 16384, validation=validation, shuffle=False,
                                  encoder=value.encoder, sources=sources,
                                  style_mask=style_mask):
        p = value.chances(x)
        winner = win.argmax(axis=1)
        loss += float(-np.log(np.maximum(p[np.arange(len(p)), winner], 1e-12)).sum())
        right += float((p.argmax(axis=1) == winner).sum())
        rows += len(x)
    return {"rows": int(rows), "loss": loss / max(1.0, rows), "accuracy": right / max(1.0, rows)}


# --- the trainer's network file and the record of rounds -----------------------------

def history(path: Optional[os.PathLike] = None) -> list[dict]:
    path = Path(path) if path is not None else HISTORY_FILE
    return json.loads(path.read_text()) if path.exists() else []


def record(entry: dict, path: Optional[os.PathLike] = None) -> list[dict]:
    """Append a round to the history file."""
    path = Path(path) if path is not None else HISTORY_FILE
    rounds = history(path)
    rounds.append(entry)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    partial.write_text(json.dumps(rounds, indent=1))
    os.replace(partial, path)
    return rounds


def promote(candidate: os.PathLike, verdict: dict, number: int,
            trainer: Optional[os.PathLike] = None) -> Optional[Path]:
    """Make the candidate the trainer's network if it passed the gate and the
    compiled look-ahead on disk can read it; keep the old one beside it.
    Returns where the old network was kept, or None if nothing changed (the
    reasons are added to the verdict)."""
    from ..search import value_kernel

    trainer = Path(trainer) if trainer is not None else TRAINER_MODEL
    candidate = Path(candidate)
    if not verdict.get("passed"):
        return None
    if not value_kernel.readable(Ruleset.classic(), Value.load(candidate)):
        verdict["passed"] = False
        verdict.setdefault("reasons", []).append(
            "the compiled look-ahead on disk cannot read this network's layout")
        return None
    kept = trainer.with_name(f"{trainer.stem}-before-round-{number}{trainer.suffix}")
    if trainer.exists():
        shutil.copy2(trainer, kept)
    partial = trainer.with_name(trainer.name + ".part")
    shutil.copy2(candidate, partial)
    os.replace(partial, trainer)
    return kept


def stamp() -> str:
    return datetime.now().isoformat(timespec="seconds")
