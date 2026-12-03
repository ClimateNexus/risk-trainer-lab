"""Play persona games and save labelled positions for training the network.

    python -m risk_trainer.scripts.make_dataset --games 100000
    python -m risk_trainer.scripts.make_dataset --games 2000 --out /tmp/try --threads 4

Each game is played to the end in compiled code between personas whose
characters are drawn at random (with some of the named presets mixed in), and
a handful of turn-start positions from it are kept together with who won.
Run it again on the same folder to add more: it carries on with new games.
`--practice` also converts the games saved by the practice board.
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np

from risk_trainer.engine import Ruleset
from risk_trainer.learn import Dataset, practice_games, random_lineups, sample_games
from risk_trainer.learn.dataset import default_dir


def human(n: float) -> str:
    for unit in ("bytes", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "bytes" else f"{n:.1f} {unit}"
        n /= 1024
    return ""


def clock(seconds: float) -> str:
    seconds = int(round(seconds))
    if seconds < 90:
        return f"{seconds} s"
    if seconds < 5400:
        return f"{seconds / 60:.0f} min"
    return f"{seconds / 3600:.1f} h"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--games", type=int, default=10_000, help="games to play in this run")
    ap.add_argument("--players", default="4,5,6",
                    help="player counts to mix, e.g. 4,5,6 (each shard uses one of them in turn)")
    ap.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 2) // 2),
                    help="CPU cores to use (default: half of them)")
    ap.add_argument("--out", default=None, help="dataset folder (default: training_data/)")
    ap.add_argument("--seed", type=int, default=0,
                    help="first game seed for a new dataset (a continued one carries on)")
    ap.add_argument("--per-game", type=int, default=8, help="positions kept from each game")
    ap.add_argument("--shard-games", type=int, default=5000, help="games per file")
    ap.add_argument("--cards", choices=("fixed", "escalating"), default="fixed")
    ap.add_argument("--max-turns", type=int, default=3000,
                    help="a game still going after this many turns is dropped")
    ap.add_argument("--preset-share", type=float, default=0.3,
                    help="chance that a seat is a named preset instead of a random character")
    ap.add_argument("--practice", action="store_true",
                    help="also (re)convert the practice board's saved games")
    args = ap.parse_args()

    counts = [int(p) for p in args.players.split(",")]
    if not counts or any(not 2 <= p <= 6 for p in counts):
        ap.error("--players must list numbers from 2 to 6")
    data = Dataset(args.out if args.out else default_dir())
    data.check_settings(card_mode=args.cards, max_turns=args.max_turns,
                        per_game=args.per_game, preset_share=args.preset_share)
    rules = {p: Ruleset.classic(players=p, card_mode=args.cards) for p in counts}
    seed = data.manifest["next_seed"] if data.manifest["next_seed"] is not None else args.seed
    if data.games:
        print(f"{data.folder} already holds {data.games:,} games; adding to it.")

    # Compile (or load the compiled code) before the clock starts.
    for p in counts:
        sample_games(rules[p], random_lineups(np.random.default_rng(0), 4, p), 0, 2, 50)

    size = max(1, min(args.shard_games, -(-args.games // len(counts))))
    started = time.perf_counter()
    done = kept = finished = 0
    shard = len(data.shards)
    while done < args.games:
        n = min(size, args.games - done)
        players = counts[shard % len(counts)]
        lineups = random_lineups(np.random.default_rng([seed, 0x11EA]), n, players,
                                 args.preset_share)
        games = sample_games(rules[players], lineups, seed, args.per_game, args.max_turns,
                             args.threads)
        finished += int((games.g_winner >= 0).sum())
        games = games.samples_of_finished()
        data.add(games, next_seed=seed + n)
        seed += n
        done += n
        kept += games.samples
        shard += 1
        elapsed = time.perf_counter() - started
        rate = done / elapsed
        left = (args.games - done) / rate
        print(f"  {done:>9,} / {args.games:,} games  ({players} players)  "
              f"{rate:,.0f} games/s  {kept / elapsed:,.0f} positions/s"
              + (f"  about {clock(left)} left" if done < args.games else ""), flush=True)

    elapsed = time.perf_counter() - started
    print(f"Played {done:,} games in {clock(elapsed)} on {args.threads} cores: "
          f"{finished:,} finished, {kept:,} positions kept.")

    if args.practice:
        practice = practice_games()
        data.set_practice(practice)
        if practice is None:
            print("No finished practice games to convert.")
        else:
            print(f"Practice board: {practice.games} finished games, {practice.samples:,} positions.")

    print(f"{data.folder} now holds {data.games:,} games and {data.samples:,} positions "
          f"in {len(data.shards)} files, {human(data.bytes_on_disk())} on disk.")


if __name__ == "__main__":
    main()
