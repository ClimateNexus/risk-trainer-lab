"""Measure a style network: the same games played by the current trainer, by a
trainer with a fixed "distilled" style, and by a trainer guided by the network.

    python -m risk_trainer.scripts.policy_tournament play --who policy --parts a b c \
        --policy models/policy.npz --out results.json [--parallel 8]
    python -m risk_trainer.scripts.policy_tournament report --out results.json

`play` adds one contender's games to the results file (each game: won or
not), so the three contenders can be played at different times, or on
different computers and the files merged (`merge`).  Every contender plays the
same seeds, so `report` can compare them game by game.  A long series can be
played in pieces (--first N --games M plays games N to N+M-1; keep N a multiple
of 30 so every table size keeps its seat order) and `report` joins them.

  --who current      the trainer as it is: base style Steady, no style network
  --who distilled    the single fixed style that best fits the trainer's own
                     searched moves (read from the policy file's notes), no network
  --who policy       the style network picks the style, move by move
  --who plan         no network: before each turn the trainer compares 24 whole-turn
                     styles by playouts and plays the turn in the best
  --who current+1500 the current trainer given 1,500 playouts a move in the measured seat
                     only (any number): what extra thinking time alone is worth
  --who NAME=FILE    another style network under a name of its own (add ":draw",
                     ":best" or ":self" to the name for those options, ":plan" to
                     plan each turn as well)

Parts (1,000 playouts, horizon 10, the trainer's value network throughout):
  a   the four persona line-ups, 200 games each
  b   head to head: a table of two current trainers and two random personas, 600 games
  c   a table of four named Smart personas (current-trainer look-ahead), 200 games
  d   a duel: one on one against the current trainer, 300 games (the current
      trainer against itself wins half, give or take who moves first)
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from risk_trainer.bots.persona import Persona
from risk_trainer.engine import Ruleset
from risk_trainer.learn.loop import PERSONA_LINEUPS, HEAD_TO_HEAD, TRAINER_MODEL, sign_test, wilson
from risk_trainer.learn.policy import Policy
from risk_trainer.learn.value import Value
from risk_trainer.scripts.trainer_tournament import play_one

SMART_TABLE = "smart:spiteful,smart:aggressor,smart:turtle,smart:opportunist"
PARTS = {         # line-up, games, smart seats use the value network, players at the table
    "a": [(name, 200, False, 5) for name in PERSONA_LINEUPS],
    "b": [(HEAD_TO_HEAD, 600, True, 5)],
    "c": [(SMART_TABLE, 200, True, 5)],
    "d": [("smart:steady", 300, True, 2)],
}


def series(lineup: str, games: int, value: Value, smart: bool, style="steady", policy=None,
           policy_mode=None, self_only: bool = False, seed: int = 0, horizon: int = 10,
           playouts: int = 1000, players: int = 5, parallel: int = 8,
           time_limit: float = 1.0, plan: int = 0, plan_playouts: int = 128,
           my_playouts: int = 0) -> list[int]:
    """Play `games` games (seeds seed ...) and return 1 for each one won."""
    rules = Ruleset.classic(players=players)
    args = SimpleNamespace(
        playouts=playouts, time_limit=time_limit, search_threads=1, style=style,
        objective="win", confidence=1.5, no_reading=False, no_halt=False, advisors=False,
        network=value, horizon=horizon, opponent_network=value if smart else None,
        max_turns=3000, policy_network=policy, policy_mode=policy_mode,
        policy_self_only=self_only, plan=plan, plan_playouts=plan_playouts,
        my_playouts=my_playouts)
    with ThreadPoolExecutor(parallel) as pool:
        jobs = [pool.submit(play_one, rules, lineup, g, seed + g, args, True)
                for g in range(games)]
        return [int(job.result()[0] == 1) for job in jobs]


def read(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def write(path: Path, results: dict) -> None:
    partial = path.with_name(path.name + ".part")
    partial.write_text(json.dumps(results))
    os.replace(partial, path)


def play(args) -> None:
    out = Path(args.out)
    value = Value.load(args.value or TRAINER_MODEL)
    who, style, policy, mode, self_only = args.who, "steady", None, None, False
    plan = args.plan if (who == "plan" or ":plan" in who) else 0
    my_playouts = int(who.split("+")[1]) if who.startswith("current+") else 0
    if "=" in who:
        who, file = who.split("=", 1)
        policy = Policy.load(file)
        mode = next((m for m in ("draw", "mix", "best") if f":{m}" in who), None)
        self_only = ":self" in who
    elif who == "policy":
        policy = Policy.load(args.policy)
    elif who == "distilled":
        style = Persona.from_dials(Policy.load(args.policy).meta["distilled"], "distilled")
    elif who not in ("current", "plan") and not my_playouts:
        raise SystemExit("--who must be current, distilled, policy, plan or NAME=FILE")
    for part in args.parts:
        for lineup, games, smart, players in PARTS[part]:
            games = args.games or games
            key = f"{part}|{lineup}|{who}" + (f"@{args.first}" if args.first else "")
            if key in read(out) and len(read(out)[key]) >= games and not args.again:
                print(f"{key}: already played", flush=True)
                continue
            started = time.perf_counter()
            wins = series(lineup, games, value, smart, style, policy, mode, self_only,
                          seed=args.seed + args.first, horizon=args.horizon,
                          playouts=args.playouts, players=players,
                          parallel=args.parallel, plan=plan, plan_playouts=args.plan_playouts,
                          my_playouts=my_playouts)
            results = read(out)
            results[key] = wins
            write(out, results)
            print(f"{key}: {sum(wins)} of {games}  ({time.perf_counter() - started:.0f}s)",
                  flush=True)


def merge(args) -> None:
    out = Path(args.out)
    results = read(out)
    for other in args.files:
        results.update(read(Path(other)))
    write(out, results)
    print(f"{out}: {len(results)} series")


def joined(results: dict) -> dict:
    """Series played in pieces (keys ending @first) put back together, as far
    as the pieces run on from each other."""
    pieces: dict = {}
    for key, wins in results.items():
        name, _, first = key.partition("@")
        pieces.setdefault(name, {})[int(first or 0)] = wins
    whole = {}
    for name, parts in pieces.items():
        wins: list = []
        for first in sorted(parts):
            if first != len(wins):
                break
            wins += parts[first]
        if wins:
            whole[name] = wins
    return whole


def report(args) -> None:
    results = joined(read(Path(args.out)))
    contenders = sorted({key.split("|")[2] for key in results},
                        key=lambda w: (w != "current", w))
    for part, lineups in PARTS.items():
        totals: dict = {}
        print(f"\npart {part}")
        for lineup, _, _, _ in lineups:
            base = results.get(f"{part}|{lineup}|current")
            for who in contenders:
                wins = results.get(f"{part}|{lineup}|{who}")
                if wins is None:
                    continue
                n = len(wins)
                lo, hi = wilson(sum(wins), n)
                line = (f"  {lineup[:44]:44s} {who:18s} {sum(wins):>4} of {n}  "
                        f"{sum(wins) / n:6.1%}  ({lo:.1%} - {hi:.1%})")
                if base is not None and who != "current":
                    n = min(n, len(base))
                    t = sign_test(wins[:n], base[:n])
                    line += (f"   v current: +{t['only_candidate']} -{t['only_current']}, "
                             f"p = {t['p']:.3f}")
                print(line)
                m = min(len(wins), len(base)) if base else len(wins)
                totals.setdefault(who, []).append((wins[:m], base[:m] if base else None))
        if len(lineups) > 1:
            for who, parts in totals.items():
                wins = [w for part_wins, _ in parts for w in part_wins]
                lo, hi = wilson(sum(wins), len(wins))
                line = (f"  {'all of part ' + part:44s} {who:18s} {sum(wins):>4} of {len(wins)}  "
                        f"{sum(wins) / len(wins):6.1%}  ({lo:.1%} - {hi:.1%})")
                if who != "current" and all(b is not None for _, b in parts):
                    t = sign_test(wins, [w for _, b in parts for w in b])
                    line += (f"   v current: +{t['only_candidate']} -{t['only_current']}, "
                             f"p = {t['p']:.3f}")
                print(line)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("play")
    p.add_argument("--who", required=True)
    p.add_argument("--parts", nargs="+", default=["a", "b", "c"], choices=sorted(PARTS))
    p.add_argument("--policy", default=None, help="the style network (for policy and distilled)")
    p.add_argument("--value", default=None, help="the value network (default: the trainer's)")
    p.add_argument("--out", required=True)
    p.add_argument("--games", type=int, default=0, help="games per line-up (default: the part's)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--first", type=int, default=0, help="start at this game of the series")
    p.add_argument("--playouts", type=int, default=1000)
    p.add_argument("--horizon", type=int, default=10)
    p.add_argument("--parallel", type=int, default=8)
    p.add_argument("--again", action="store_true", help="replay series already in the file")
    p.add_argument("--plan", type=int, default=24, help="styles compared when planning a turn")
    p.add_argument("--plan-playouts", type=int, default=128)
    p.set_defaults(run=play)
    p = sub.add_parser("merge")
    p.add_argument("--out", required=True)
    p.add_argument("files", nargs="+")
    p.set_defaults(run=merge)
    p = sub.add_parser("report")
    p.add_argument("--out", required=True)
    p.set_defaults(run=report)
    args = ap.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
