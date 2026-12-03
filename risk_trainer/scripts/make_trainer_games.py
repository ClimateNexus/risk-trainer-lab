"""Play training games with look-ahead players in them and add them to the dataset.

    python -m risk_trainer.scripts.make_trainer_games --games 2000 [--workers 8]

Each table has 4 to 6 seats.  About half are "thinkers" (the trainer's search
with its current network, each with its own base style) and the rest plain
personas.  Positions at turn starts are kept with the result, every seat's
dials and which seats were thinkers, as shards of source "trainer" in
``training_data/`` beside the persona games.  Run it again to add more: it
carries on from the last seed it used.

These games are what lets a retrained network learn how positions turn out
when strong players play on (see learn/trainer_games.py and scripts/improve.py).

With --decisions, every move the thinkers chose is kept as well, in
``<dataset>/decisions/``: the lessons the style network learns from (see
learn/decisions.py and scripts/train_policy.py).  --policy gives the thinkers a
style network to look ahead with.
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np

from risk_trainer.learn import Dataset
from risk_trainer.learn.dataset import default_dir
from risk_trainer.learn import decisions as dec
from risk_trainer.learn.trainer_games import as_games, play_tables_raw
from risk_trainer.learn.value import MODEL_FILE

TRAINER_MODEL = MODEL_FILE.with_name("trainer.npz")
FIRST_SEED = 10_000_000         # well clear of the seeds tournaments and persona games use


def generate(data: Dataset, games: int, workers: int, network, playouts: int = 300,
             horizon: int = 10, per_game: int = 24, shard_games: int = 1000,
             log=print, decisions: bool = False, policy=None, policy_mode=None,
             thinker_style=None) -> dict:
    """Play `games` tables and add them to `data`, a shard at a time so that a
    stopped run loses little.  Returns what was added.  With `decisions`, the
    thinkers' moves are also saved, a file per shard, in the dataset's
    ``decisions`` folder; `policy` is the style network they look ahead with."""
    kept_decisions = 0
    seed = int(data.manifest.get("trainer_next_seed") or FIRST_SEED)
    started = time.perf_counter()
    added = finished = positions = thinker_wins = 0
    while added < games:
        n = min(shard_games, games - added)
        tables = play_tables_raw(seed, n, workers=workers, network=network, playouts=playouts,
                                 horizon=horizon, per_game=per_game,
                                 log=log if added == 0 else None, decisions=decisions,
                                 policy=policy, policy_mode=policy_mode,
                                 thinker_style=thinker_style)
        if decisions:
            lessons = dec.from_tables(tables)
            folder = data.folder / dec.FOLDER
            dec.save(dec.next_file(folder), lessons)
            kept_decisions += len(lessons)
        batch = as_games(tables)
        done = batch.g_winner >= 0
        thinker_wins += sum(int(batch.g_thinks[i, batch.g_winner[i]])
                            for i in np.flatnonzero(done))
        batch = batch.samples_of_finished()
        data.manifest["trainer_next_seed"] = seed + n
        data.add(batch)
        seed += n
        added += n
        finished += int(done.sum())
        positions += batch.samples
        rate = added / (time.perf_counter() - started)
        log(f"  {added:>7,} / {games:,} tables  {rate * 3600:,.0f} an hour"
            + (f"  about {(games - added) / rate / 60:.0f} min left" if added < games else ""))
    return {"tables": added, "finished": finished, "positions": positions,
            "thinker_wins": thinker_wins, "seconds": round(time.perf_counter() - started),
            "playouts": playouts, "horizon": horizon, "first_seed": seed - added,
            "decisions": kept_decisions}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--games", type=int, default=1000, help="tables to play in this run")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2),
                    help="processes to play on (default: half the cores)")
    ap.add_argument("--out", default=None, help="dataset folder (default: training_data/)")
    ap.add_argument("--network", default=None,
                    help=f"the thinkers' network (default: {TRAINER_MODEL.name}, the trainer's)")
    ap.add_argument("--playouts", type=int, default=300, help="imagined games per thinker move")
    ap.add_argument("--horizon", type=int, default=10)
    ap.add_argument("--per-game", type=int, default=24, help="positions kept from each game")
    ap.add_argument("--shard-games", type=int, default=1000, help="tables per file")
    ap.add_argument("--decisions", action="store_true",
                    help="also keep every move the thinkers chose (lessons for the style network)")
    ap.add_argument("--policy", default=None, metavar="FILE",
                    help="a style network the thinkers look ahead with (default: none)")
    ap.add_argument("--policy-mode", choices=["mix", "draw", "best"], default=None)
    ap.add_argument("--thinker-style", default=None, metavar="PRESET",
                    help="give every thinker this base style (e.g. steady, the trainer's own) "
                         "instead of a style each")
    args = ap.parse_args()

    data = Dataset(args.out if args.out else default_dir())
    network = args.network or TRAINER_MODEL
    print(f"thinkers use {network} at horizon {args.horizon}, {args.playouts} playouts a move; "
          f"{args.workers} workers")
    made = generate(data, args.games, args.workers, network, args.playouts, args.horizon,
                    args.per_game, args.shard_games, decisions=args.decisions,
                    policy=args.policy, policy_mode=args.policy_mode,
                    thinker_style=args.thinker_style)
    if args.decisions:
        print(f"Kept {made['decisions']:,} thinker decisions in {data.folder / dec.FOLDER}.")
    print(f"Played {made['tables']:,} tables in {made['seconds']}s: {made['finished']:,} finished, "
          f"{made['positions']:,} positions kept; a thinker won "
          f"{made['thinker_wins'] / max(1, made['finished']):.0%} of them.")
    print(f"{data.folder} now holds {data.games:,} games in {len(data.shards)} files.")


if __name__ == "__main__":
    main()
