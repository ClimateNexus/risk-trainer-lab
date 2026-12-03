"""Persona tournament: win rates and how each persona behaves.

    python -m risk_trainer.scripts.tournament [--games 5000]
        [--lineup aggressor,turtle,continent_grabber,spiteful,opportunist]

The lineup has one entry per player: a preset name, or "random" for a fresh
random persona every game.  Seats are shuffled every game.
"""
from __future__ import annotations

import argparse
import math
import os
import time

import numpy as np

from risk_trainer.bots import DIAL_NAMES, PRESETS, STAT_NAMES, persona_games
from risk_trainer.engine import Ruleset

DEFAULT_LINEUP = "aggressor,turtle,continent_grabber,spiteful,opportunist"


def wilson(wins: float, n: float, z: float = 1.96) -> tuple[float, float]:
    """95% confidence range for a win rate."""
    if n == 0:
        return 0.0, 1.0
    p = wins / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def behaviour_rows(t: dict) -> list[tuple[str, np.ndarray, str]]:
    """(label, value per persona, format) from summed statistics."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return [
            ("attacks per turn", t["attacks"] / t["turns"], "{:.2f}"),
            ("territories taken per turn", t["captures"] / t["turns"], "{:.2f}"),
            ("turns with no attack", t["turns"] - t["attack_turns"], "share"),
            ("long-shot attacks (under 50%)", t["long_shots"] / t["attacks"], "{:.1%}"),
            ("armies kept back per attack", t["armies_kept_back"] / t["attacks"], "{:.2f}"),
            ("enemy armies killed per army lost", t["armies_killed"] / t["armies_lost"], "{:.2f}"),
            ("retaliation rate when provoked", t["retaliations"] / t["provoked_turns"], "{:.1%}"),
            ("turns holding a continent", t["turns_with_continent"] / t["turns"], "{:.1%}"),
            ("continents held on average", t["continent_turns"] / t["turns"], "{:.2f}"),
            ("attacks aimed at weakest player", t["attacks_on_weakest"] / t["choice_attacks"], "{:.1%}"),
            ("players knocked out per game", t["kills"], "per game"),
            ("cards in hand when trading", t["cards_at_trade"] / t["trades"], "{:.2f}"),
        ]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--games", type=int, default=5000)
    ap.add_argument("--lineup", default=DEFAULT_LINEUP,
                    help=f"comma-separated, one per player; presets: {', '.join(PRESETS)}, or random")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--max-turns", type=int, default=3000)
    ap.add_argument("--card-mode", choices=["fixed", "escalating"], default="fixed")
    ap.add_argument("--check", action="store_true", help="verify the position after every move")
    args = ap.parse_args()

    lineup = [name.strip() for name in args.lineup.split(",")]
    players = len(lineup)
    rules = Ruleset.classic(players=players, card_mode=args.card_mode)
    persona_games(rules, lineup, 2)                     # compiles (or loads the cache)
    t = time.perf_counter()
    games = persona_games(rules, lineup, args.games, first_seed=args.seed,
                          max_turns=args.max_turns, check=args.check, threads=args.threads)
    dt = time.perf_counter() - t

    errors = int(np.count_nonzero(games.moves < 0))
    done = games.finished
    n_done = int(done.sum())
    print(f"{args.games} games, {players} players, {args.card_mode} cards, "
          f"seeds {args.seed}..{args.seed + args.games - 1}  "
          f"({dt:.1f}s, {args.games / dt:.0f} games/s on {args.threads} threads"
          f"{', checks on' if args.check else ''})")
    print(f"  finished with a winner: {n_done}    hit the {args.max_turns}-turn limit: "
          f"{args.games - n_done - errors}    illegal move or bad position: {errors}")
    if n_done:
        print(f"  game length: {games.turns[done].mean():.0f} player-turns on average "
              f"(about {games.turns[done].mean() / players:.0f} rounds), "
              f"longest {games.turns[done].max()}")

    # Entries with the same name are reported together.
    names = list(dict.fromkeys(games.names))
    group = np.array([names.index(n) for n in games.names])
    seats = np.bincount(group, minlength=len(names))
    wins = np.bincount(group, weights=games.wins(), minlength=len(names))
    place = np.bincount(group, weights=games.mean_rank(), minlength=len(names)) / seats
    totals = np.zeros((len(names), len(STAT_NAMES)))
    np.add.at(totals, group, games.stat_totals())
    t_by_name = dict(zip(STAT_NAMES, totals.T))

    width = max(18, max(len(n) for n in names) + 2)
    print(f"\nWin rates (an even share would be {1 / players:.1%})")
    print(f"  {'persona':<{width}}{'seats':>6}{'wins':>8}{'win rate':>10}   {'95% range':<15}{'avg place':>10}")
    for i in np.argsort(-wins / seats):
        n = seats[i] * n_done
        lo, hi = wilson(wins[i], n)
        print(f"  {names[i]:<{width}}{seats[i]:>6}{int(wins[i]):>8}{wins[i] / max(n, 1):>10.1%}   "
              f"{f'{lo:.1%} - {hi:.1%}':<15}{place[i]:>10.2f}")

    print("\nBehaviour")
    col = max(12, max(len(n) for n in names) + 2)
    print(f"  {'':<34}" + "".join(f"{n:>{col}}" for n in names))
    for label, values, fmt in behaviour_rows(t_by_name):
        if fmt == "share":
            cells = [f"{v / max(t, 1):.1%}" for v, t in zip(values, t_by_name["turns"])]
        elif fmt == "per game":
            cells = [f"{v / (args.games * s):.2f}" for v, s in zip(values, seats)]
        else:
            cells = [fmt.format(v) if np.isfinite(v) else "-" for v in values]
        print(f"  {label:<34}" + "".join(f"{c:>{col}}" for c in cells))

    # For random personas: does a high or a low setting of each dial win more?
    random_seat = np.array([n == "random" for n in games.names])[games.entry] & done[:, None]
    if random_seat.any():
        won = (np.arange(players)[None, :] == games.winners[:, None])[random_seat]
        dials = games.dials[random_seat]
        print(f"\nRandom personas: win rate by dial setting ({len(won)} seat-games, "
              f"{won.mean():.1%} overall)")
        print(f"  {'dial':<18}{'low (0-0.33)':>14}{'middle':>10}{'high (0.67-1)':>15}")
        for d, dial in enumerate(DIAL_NAMES):
            level = np.minimum((dials[:, d] * 3).astype(int), 2)
            rates = [won[level == x].mean() if np.any(level == x) else float("nan") for x in range(3)]
            print(f"  {dial.replace('_', ' '):<18}{rates[0]:>14.1%}{rates[1]:>10.1%}{rates[2]:>15.1%}")
    raise SystemExit(1 if errors else 0)


if __name__ == "__main__":
    main()
