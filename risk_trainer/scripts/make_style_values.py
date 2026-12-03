"""Measure which style wins most from recorded turn-start positions.

    python -m risk_trainer.scripts.make_style_values --data training_data \
        --out training_data/style_values-0.npz [--playouts 128] [--styles 24] [--threads 8]
        [--part 0/2] [--policy models/policy.npz]

Reads the decision files in ``<data>/decisions/`` (see make_trainer_games
--decisions), takes the position at the start of every look-ahead player's
turn, and plays that turn in each of a handful of styles (see
learn/style_values.py).  Saves the positions as feature rows with each
style's measured chance of winning: what scripts/train_policy.py --values
trains the style network on.  --part I/N does one N-th of the positions, so
the work can be shared between computers.  --policy is the style network the
players are imagined to follow *after* the turn (default: the fixed Steady
style): give the last network to take the next turn of the loop.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from risk_trainer.bots.persona import PRESETS
from risk_trainer.engine import kernel as k
from risk_trainer.learn import decisions as dec
from risk_trainer.learn.dataset import default_dir
from risk_trainer.learn.loop import TRAINER_MODEL
from risk_trainer.learn.policy import Policy
from risk_trainer.learn.style_values import style_values, turn_starts
from risk_trainer.learn.value import Value
from risk_trainer.search.opponents import style_table


def save(path: Path, **arrays) -> None:
    partial = path.with_name(path.name + ".part.npz")
    np.savez_compressed(partial, **arrays)
    os.replace(partial, path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default=None, help="dataset folder holding decisions/")
    ap.add_argument("--out", required=True)
    ap.add_argument("--styles", type=int, default=24, help="styles compared (rows of the table)")
    ap.add_argument("--playouts", type=int, default=128, help="imagined games per style")
    ap.add_argument("--horizon", type=int, default=10)
    ap.add_argument("--value", default=None, help="the value network (default: the trainer's)")
    ap.add_argument("--policy", default=None, help="the style network followed after the turn")
    ap.add_argument("--thinker-style", default="steady",
                    help="the base style the recorded thinkers had ('' = a style each)")
    ap.add_argument("--positions", type=int, default=0, help="use at most this many (0 = all)")
    ap.add_argument("--part", default="0/1", help="I/N: do the I-th of N equal shares")
    ap.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    folder = Path(args.data if args.data else default_dir()) / dec.FOLDER
    batch = dec.load_all(folder)
    starts = turn_starts(batch)
    if args.positions and args.positions < len(starts):
        starts = np.sort(np.random.default_rng(args.seed).choice(starts, args.positions, False))
    index, share = (int(v) for v in args.part.split("/"))
    starts = starts[index::share]
    rows = batch.take(starts)
    styles = style_table(random_styles=max(0, args.styles - len(PRESETS)))[: args.styles]
    value = Value.load(args.value or TRAINER_MODEL)
    policy = Policy.load(args.policy) if args.policy else None
    print(f"{len(rows):,} turn starts from {len(batch.t_seed):,} tables; {len(styles)} styles x "
          f"{args.playouts} playouts; afterwards players follow "
          f"{args.policy or 'the fixed steady style'}", flush=True)
    started = time.perf_counter()
    q = np.zeros((len(rows), len(styles)), np.float32)
    step = max(args.threads * 64, 512)
    for at in range(0, len(rows), step):
        part = np.arange(at, min(at + step, len(rows)))
        q[part] = style_values(rows.take(part), styles, value, args.playouts, args.horizon,
                               policy, thinker_style=args.thinker_style or None,
                               threads=args.threads, seed=args.seed + at)
        spent = time.perf_counter() - started
        done = part[-1] + 1
        print(f"  {done:>7,} / {len(rows):,}  {spent:.0f}s, about "
              f"{spent / done * (len(rows) - done) / 60:.0f} min left", flush=True)
    meta = {"playouts": args.playouts, "horizon": args.horizon, "policy": args.policy,
            "part": args.part, "seconds": round(time.perf_counter() - started)}
    save(Path(args.out), x=dec.features(rows).astype(np.float16), q=q, styles=styles,
         table_seed=rows.t_seed[rows.table], players=rows.players.astype(np.int8),
         turn=rows.raw[:, k.S_TURN].astype(np.int32),
         meta=np.array(json.dumps(meta)))
    steady = list(PRESETS).index("steady")
    adv = q - q[:, [steady]]
    print(f"saved {args.out}; average chance of winning by style, less Steady's: "
          + ", ".join(f"{name} {adv[:, i].mean():+.3f}" for i, name in enumerate(PRESETS)))


if __name__ == "__main__":
    main()
