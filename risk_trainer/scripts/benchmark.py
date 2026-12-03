"""Engine speed: games per second for random bots and for persona bots.

    python -m risk_trainer.scripts.benchmark [--games 2000] [--players 5]
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np

from risk_trainer.bots import PersonaBot, RandomBot, persona_games
from risk_trainer.engine import Ruleset, _jit, play_game, random_games


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--games", type=int, default=2000)
    ap.add_argument("--players", type=int, default=5)
    ap.add_argument("--python-games", type=int, default=40)
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 1)
    args = ap.parse_args()

    rules = Ruleset.classic(players=args.players)
    t = time.perf_counter()
    random_games(rules, 2)                     # compiles (or loads the cache)
    play_game(rules, [RandomBot(seed=p) for p in range(args.players)], seed=0)
    print(f"compiled code: {'Numba' if _jit.USE_JIT else 'OFF (pure Python)'}, "
          f"ready in {time.perf_counter() - t:.1f}s")
    print(f"{args.players} random bots, classic map, fixed cards\n")

    for threads in sorted({1, args.threads}):
        t = time.perf_counter()
        winners, turns, moves = random_games(rules, args.games, threads=threads)
        dt = time.perf_counter() - t
        print(f"compiled playouts, {threads} thread(s): {args.games / dt:8.0f} games/s   "
              f"{moves.sum() / dt / 1e6:5.2f}M moves/s")
    print(f"    game length: {turns.mean():.0f} turns, {moves.mean():.0f} moves on average; "
          f"{np.count_nonzero(winners < 0)} unfinished")

    t = time.perf_counter()
    total = 0
    for seed in range(args.python_games):
        total += play_game(rules, [RandomBot(seed=10 * seed + p) for p in range(args.players)],
                           seed=seed).moves
    dt = time.perf_counter() - t
    print(f"RandomBot through the Python API:  {args.python_games / dt:8.0f} games/s   "
          f"{total / dt / 1e6:5.2f}M moves/s")

    # Persona bots play far fewer, far better moves per game than random bots.
    lineup = (["aggressor", "turtle", "continent_grabber", "spiteful", "opportunist", "random"]
              * args.players)[:args.players]
    persona_games(rules, lineup, 2)
    print(f"\n{args.players} persona bots ({', '.join(lineup)})")
    for threads in sorted({1, args.threads}):
        t = time.perf_counter()
        games = persona_games(rules, lineup, 4 * args.games, threads=threads, stats=False)
        dt = time.perf_counter() - t
        print(f"compiled playouts, {threads} thread(s): {games.games / dt:8.0f} games/s   "
              f"{games.moves.sum() / dt / 1e6:5.2f}M moves/s")
    print(f"    game length: {games.turns.mean():.0f} turns, {games.moves.mean():.0f} moves on average; "
          f"{np.count_nonzero(games.winners < 0)} unfinished")
    t = time.perf_counter()
    total = 0
    for seed in range(args.python_games):
        total += play_game(rules, [PersonaBot(name, seed=10 * seed + p) for p, name in enumerate(lineup)],
                           seed=seed).moves
    dt = time.perf_counter() - t
    print(f"PersonaBot through the Python API: {args.python_games / dt:8.0f} games/s   "
          f"{total / dt / 1e6:5.2f}M moves/s")

    state = rules.new_game(0)
    n = 200_000
    t = time.perf_counter()
    for _ in range(n):
        state.copy()
    print(f"\ncopy a position: {(time.perf_counter() - t) / n * 1e6:.2f} microseconds "
          f"({state.s.nbytes} bytes)")


if __name__ == "__main__":
    main()
