"""Train the style network on the trainer's recorded decisions and save it.

    python -m risk_trainer.scripts.make_trainer_games --games 600 --decisions --thinker-style steady
    python -m risk_trainer.scripts.train_policy [--data training_data] [--out models/policy.npz]

Reads the decision files in ``<data>/decisions/``, scores every decision
against a table of styles (which styles would have made that move?), trains
the network on nine tables in ten and checks it on the tenth.  It prints how
often the network's choice of dials reproduces the search's move there, next
to the trainer's own base style (Steady) and the single best fixed style (the
"distilled persona", also written into the saved file's notes).  Needs PyTorch.

    python -m risk_trainer.scripts.train_policy --values training_data/style_values-*.npz

With --values the network learns from measured results instead (see
scripts/make_style_values.py): for each turn-start position, how often each of
a handful of styles went on to win.  It then prints what following the
network's choice is worth, in chance of winning per turn, on positions it did
not train on, next to always playing Steady and the best single style.
"""
from __future__ import annotations

import argparse
import os
import time
from datetime import date
from pathlib import Path

import numpy as np

from risk_trainer.bots.persona import DIAL_NAMES, PRESETS
from risk_trainer.learn import decisions as dec
from risk_trainer.learn.dataset import default_dir
from risk_trainer.learn.policy import POLICY_FILE
from risk_trainer.search.opponents import style_table


def from_values(args) -> None:
    """Train on measured style values and report what the choices are worth."""
    import json

    from risk_trainer.learn.policy_model import advantages, to_policy, train_values  # PyTorch

    parts = [np.load(path) for path in args.values]
    styles = parts[0]["styles"]
    if any(not np.array_equal(part["styles"], styles) for part in parts):
        raise SystemExit("these files compare different styles")
    x = np.concatenate([part["x"] for part in parts]).astype(np.float32)
    q = np.concatenate([part["q"] for part in parts])
    table = np.concatenate([part["table_seed"] for part in parts])
    players = np.concatenate([part["players"] for part in parts])
    settings = [json.loads(str(part["meta"])) for part in parts]
    held = np.random.default_rng(args.seed).random(int(table.max()) + 1 - int(table.min())) < 0.15
    check = held[table - int(table.min())]
    rows_train, rows_check = np.flatnonzero(~check), np.flatnonzero(check)
    print(f"{len(x):,} turn starts, {len(styles)} styles, {settings[0]['playouts']} playouts each; "
          f"training on {len(rows_train):,}, checking on {len(rows_check):,}")
    started = time.perf_counter()
    net, history = train_values(x, q, rows_train, rows_check, epochs=args.epochs,
                                hidden=args.hidden, layers=args.layers, batch_size=args.batch,
                                lr=args.lr, seed=args.seed, threads=args.threads)
    policy = to_policy(net, styles, {"mode": "best"})
    seconds = time.perf_counter() - started

    names = list(PRESETS)
    steady = names.index("steady")
    adv = advantages(q)
    best = int(np.argmax(adv[rows_train].mean(axis=0)))
    picks = policy.scores_for(x[rows_check]).argmax(axis=1)
    over_steady = q[rows_check] - q[rows_check][:, [steady]]
    gain = over_steady[np.arange(len(rows_check)), picks]
    fixed = over_steady[:, best]
    def spread(v):
        return 1.96 * float(v.std()) / max(1.0, np.sqrt(len(v)))
    print(f"\nchecked on {len(rows_check):,} turn starts from tables it never trained on:")
    print("  chance of winning added per turn, compared with playing the turn as Steady")
    print(f"    the network's pick        {gain.mean():+.4f}  (+/- {spread(gain):.4f})")
    print(f"    best single style (row {best:>2}) {fixed.mean():+.4f}  (+/- {spread(fixed):.4f})")
    print(f"    network over that style   {(gain - fixed).mean():+.4f}  "
          f"(+/- {spread(gain - fixed):.4f})")
    for size in np.unique(players):
        at = players[rows_check] == size
        if at.sum() >= 50:
            print(f"      {size} players: network {gain[at].mean():+.4f}, best single style "
                  f"{fixed[at].mean():+.4f}  ({int(at.sum()):,} turns)")
    used = np.bincount(picks, minlength=len(styles)) / max(1, len(picks))
    top = np.argsort(-used)[:6]
    print("  styles it picks most: " + ", ".join(
        f"{names[i] if i < len(names) else 'row ' + str(i)} {used[i]:.0%}" for i in top))
    words = ", ".join(f"{n} {v:.2f}" for n, v in zip(DIAL_NAMES, styles[best]))
    print(f"  best single style: {words}")
    policy.meta = {
        "mode": "best", "trained": date.today().isoformat(), "target": "measured style values",
        "turn_starts": int(len(x)), "styles": int(len(styles)), "epochs": args.epochs,
        "hidden": args.hidden, "layers": args.layers, "seconds": round(seconds),
        "playouts": settings[0]["playouts"], "after_the_turn": settings[0].get("policy"),
        "distilled": [float(v) for v in styles[best]],
        "check": {"rows": int(len(rows_check)), "gain_network": float(gain.mean()),
                  "gain_best_single": float(fixed.mean()),
                  "gain_network_over_single": float((gain - fixed).mean()),
                  "spread_network_over_single": spread(gain - fixed)},
        "history": history,
    }
    path = policy.save(args.out)
    print(f"\nsaved to {path} ({path.stat().st_size / 1e3:.0f} kB) after {seconds:.0f}s")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default=None, help="dataset folder holding decisions/ "
                                                 "(default: training_data/)")
    ap.add_argument("--out", default=None, help=f"where to save it (default: {POLICY_FILE})")
    ap.add_argument("--styles", type=int, default=256, help="rows in the style table")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--per-move", action="store_true",
                    help="train on each move alone instead of the rest of its turn")
    ap.add_argument("--values", nargs="+", default=None, metavar="FILE",
                    help="train on measured style values (make_style_values.py) instead")
    args = ap.parse_args()
    if args.values:
        return from_values(args)

    from risk_trainer.learn.policy_model import evaluate, fixed_loss, to_policy, train  # PyTorch

    folder = Path(args.data if args.data else default_dir()) / dec.FOLDER
    batch = dec.load_all(folder)
    named = len(PRESETS)
    styles = style_table(random_styles=args.styles - named)[: args.styles]
    print(f"{len(batch):,} decisions from {len(batch.t_seed):,} tables; "
          f"{batch.base.mean():.1%} were the base style's own move; {len(styles)} styles")
    started = time.perf_counter()
    agree = dec.agreements(batch, styles, threads=args.threads)
    print(f"scored against the style table in {time.perf_counter() - started:.0f}s")
    per_move = dec.log_chance(agree)
    target = per_move if args.per_move else dec.rest_of_turn(batch, agree)
    x = dec.features(batch)
    rows_train, rows_check = dec.split(batch, 0.1, args.seed)
    best, distilled = dec.best_single_style(per_move[rows_train], styles)

    net, history = train(x, target, rows_train, rows_check, epochs=args.epochs,
                         hidden=args.hidden, layers=args.layers, batch_size=args.batch,
                         lr=args.lr, seed=args.seed, threads=args.threads)
    policy = to_policy(net, styles)
    seconds = time.perf_counter() - started

    check = batch.take(rows_check)
    steady = PRESETS["steady"].dials
    chosen = policy.dials_for(x[rows_check])
    by = {
        "network": dec.agreement_of(check, chosen),
        "steady": dec.agreement_of(check, np.tile(steady, (len(check), 1))),
        "distilled": dec.agreement_of(check, np.tile(distilled, (len(check), 1))),
    }
    departed = ~check.base
    one_hot = np.zeros(len(styles))
    one_hot[best] = 1.0
    losses = {"network": evaluate(net, x, target, rows_check),
              "even weights": fixed_loss(target, rows_check),
              "distilled": fixed_loss(target, rows_check, one_hot)}
    print(f"\nchecked on {len(check):,} decisions from tables it never trained on "
          f"({departed.sum():,} where the search left the base move):")
    print("  reproduces the search's move      all      where it left the base move")
    for name, got in by.items():
        print(f"    {name:10s}                   {got.mean():6.1%}   {got[departed].mean():6.1%}")
    print("  loss (lower is better): " + ", ".join(f"{k} {v:.3f}" for k, v in losses.items()))
    words = ", ".join(f"{n} {v:.2f}" for n, v in zip(DIAL_NAMES, distilled))
    print(f"  distilled persona (table row {best}): {words}")

    meta = {
        "trained": date.today().isoformat(), "decisions": len(batch),
        "tables": len(batch.t_seed), "epochs": args.epochs, "hidden": args.hidden,
        "layers": args.layers, "styles": len(styles), "seconds": round(seconds),
        "target": "move" if args.per_move else "rest of turn",
        "distilled": [float(v) for v in distilled],
        "check": {"rows": len(check),
                  **{f"agree_{name}": float(got.mean()) for name, got in by.items()},
                  **{f"agree_departed_{name}": float(got[departed].mean())
                     for name, got in by.items()},
                  **{f"loss_{name.replace(' ', '_')}": float(v) for name, v in losses.items()}},
        "history": history,
    }
    policy.meta = meta
    path = policy.save(args.out)
    print(f"\nsaved to {path} ({path.stat().st_size / 1e3:.0f} kB) after {seconds:.0f}s")


if __name__ == "__main__":
    main()
