"""Fit a playing style to the person's saved games: the "plays like you" bot.

    python -m risk_trainer.scripts.fit_style [--games-dir saved_games] [--name like_you]

Every move the person made in their saved practice games is compared with what
thousands of candidate styles (settings of the six persona dials) would have
done in the same position.  The style that agrees most often is written to
``risk_trainer/data/styles.json``.  From then on it can be picked as an
opponent on the practice board, and the trainer keeps it among the styles it
considers when reading an opponent.

It is a rough copy: six dials cannot capture everything a person does.  The
report says how often the copy picks the same move as the person, next to the
same figure for the stock "steady" style, and how well that holds up on a game
the fit never saw.
"""
from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np

from risk_trainer.bots import PRESETS
from risk_trainer.bots import persona_kernel as pk
from risk_trainer.bots.persona import DIAL_NAMES
from risk_trainer.play import record
from risk_trainer.search import reading_kernel as rk
from risk_trainer.search.opponents import STYLES_FILE

REPEATS = 4


def human_moves(path: Path) -> list:
    """(position, move) for every move the person made in one saved game."""
    saved = record.load(path)
    if saved.get("human") is None:
        return []
    seat = saved["human"]
    return [(state, move) for state, move in record.replay(saved, check=False)
            if state.current_player == seat]


def score(moves: list, styles: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """Log-score and plain agreement of every style over these moves, and how
    many of the moves counted."""
    styles = np.ascontiguousarray(styles, np.float64)
    totals = np.zeros(len(styles))
    matches = np.zeros(len(styles))
    mv = np.zeros(4, np.int32)
    counted = 0
    for i, (state, move) in enumerate(moves):
        mv[:] = move
        counted += rk.score_styles(state.rules.table, state.s, state.mem, mv, styles,
                                   1000 + 31 * i, REPEATS, totals, matches)
    return totals, matches, counted


def fit(moves: list, rng: np.random.Generator, wide: int = 3000, rounds: int = 3) -> np.ndarray:
    """The dials that best explain these moves: a wide random search, then
    closer and closer looks around the best few."""
    styles = np.vstack([[p.dials for p in PRESETS.values()], rng.random((wide, pk.N_DIALS))])
    totals, _, _ = score(moves, styles)
    spread = 0.12
    for _ in range(rounds):
        top = styles[np.argsort(-totals)[:12]]
        near = np.clip(np.repeat(top, 40, axis=0) + rng.normal(0, spread, (480, pk.N_DIALS)), 0, 1)
        near_totals, _, _ = score(moves, near)
        styles = np.vstack([top, near])
        totals = np.concatenate([np.sort(totals)[::-1][:12], near_totals])
        spread *= 0.6
    return styles[int(np.argmax(totals))]


def agreement(moves: list, dials: np.ndarray) -> float:
    _, matches, counted = score(moves, dials.reshape(1, -1))
    return float(matches[0] / max(1, counted))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--games-dir", type=Path, default=record.default_dir())
    ap.add_argument("--name", default="like_you", help="the name the style is saved under")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true", help="report only; do not save the style")
    args = ap.parse_args()

    games = [(path, human_moves(path)) for path in record.saved_games(args.games_dir)]
    games = [(path, moves) for path, moves in games if len(moves) >= 20]
    if not games:
        raise SystemExit(f"no saved games with a person's moves in {args.games_dir}")
    everything = [m for _, moves in games for m in moves]
    rng = np.random.default_rng(args.seed)
    print(f"{len(games)} games, {len(everything)} of your moves")

    dials = fit(everything, rng)
    steady = PRESETS["steady"].dials
    random_styles = rng.random((200, pk.N_DIALS))
    _, random_matches, counted = score(everything, random_styles)
    print(f"\nbest-fitting style ({counted} moves counted; moving in after a capture is not):")
    for name, value in zip(DIAL_NAMES, dials):
        print(f"  {name:16s} {value:.2f}")
    fitted = agreement(everything, dials)
    print(f"\npicks the same move as you:  the copy {fitted:.0%},  "
          f"steady {agreement(everything, steady):.0%},  "
          f"a random style {random_matches.mean() / counted:.0%} on average")

    held = []
    if len(games) >= 3:             # fit on the other games, test on the one left out
        for i, (path, moves) in enumerate(games):
            rest = [m for j, (_, other) in enumerate(games) if j != i for m in other]
            held.append((agreement(moves, fit(rest, rng, wide=1500, rounds=2)),
                         agreement(moves, steady), len(moves)))
        weights = np.array([n for _, _, n in held], float)
        copy = float(np.average([a for a, _, _ in held], weights=weights))
        base = float(np.average([b for _, b, _ in held], weights=weights))
        print(f"on games the fit had not seen:  the copy {copy:.0%},  steady {base:.0%}")

    if args.dry_run:
        return
    styles = json.loads(STYLES_FILE.read_text()) if STYLES_FILE.exists() else {}
    styles[args.name] = {
        "dials": {name: round(float(value), 3) for name, value in zip(DIAL_NAMES, dials)},
        "games": len(games),
        "moves": int(counted),
        "agreement": round(fitted, 3),
        "fitted": date.today().isoformat(),
    }
    STYLES_FILE.write_text(json.dumps(styles, indent=2) + "\n")
    print(f"\nsaved as {args.name!r} in {STYLES_FILE}")


if __name__ == "__main__":
    main()
