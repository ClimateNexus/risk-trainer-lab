"""Play many all-random games, checking the position after every move.

    python -m risk_trainer.scripts.random_games [--games 1000] [--players 5]
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from risk_trainer.engine import Ruleset, random_games


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--games", type=int, default=1000)
    ap.add_argument("--players", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-turns", type=int, default=5000)
    ap.add_argument("--card-mode", choices=["fixed", "escalating"], default="fixed")
    args = ap.parse_args()

    rules = Ruleset.classic(players=args.players, card_mode=args.card_mode)
    t = time.perf_counter()
    winners, turns, moves = random_games(
        rules, args.games, first_seed=args.seed, max_turns=args.max_turns, check=True)
    dt = time.perf_counter() - t

    errors = int(np.count_nonzero(moves < 0))
    unfinished = int(np.count_nonzero((winners < 0) & (moves >= 0)))
    done = winners >= 0
    print(f"{args.games} games, {args.players} random bots, {args.card_mode} cards, "
          f"seeds {args.seed}..{args.seed + args.games - 1}  ({dt:.1f}s with checks on)")
    print(f"  finished with a winner: {int(done.sum())}")
    print(f"  hit the {args.max_turns}-turn limit: {unfinished}")
    print(f"  illegal move or bad position: {errors}")
    print(f"  positions checked: {int(moves[moves > 0].sum()):,}")
    if done.any():
        print(f"  turns per game: mean {turns[done].mean():.0f}, median {np.median(turns[done]):.0f}, "
              f"range {turns[done].min()}-{turns[done].max()}")
        share = np.bincount(winners[done], minlength=args.players) / done.sum()
        print("  wins by seat: " + "  ".join(f"P{p} {s:.1%}" for p, s in enumerate(share)))
    raise SystemExit(1 if errors else 0)


if __name__ == "__main__":
    main()
