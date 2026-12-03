"""Train the value network on the saved training games and save it.

    python -m risk_trainer.scripts.make_dataset --games 200000      # first, the games
    python -m risk_trainer.scripts.train_value [--epochs 6] [--hidden 256]

Reads the dataset in ``training_data/``, trains on nine games in ten and
tests on the tenth, prints how well the network predicts winners there next
to two simple yardsticks, and writes ``models/value.npz``.  Needs PyTorch
(`pip install -e .[learn]`); using the saved network afterwards does not.
"""
from __future__ import annotations

import argparse
import os
import time
from datetime import date

from risk_trainer.learn import Dataset
from risk_trainer.learn.dataset import default_dir
from risk_trainer.learn.value import MODEL_FILE


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default=None, help="dataset folder (default: training_data/)")
    ap.add_argument("--out", default=None, help=f"where to save the network (default: {MODEL_FILE})")
    ap.add_argument("--epochs", type=int, default=6, help="passes over the training games")
    ap.add_argument("--hidden", type=int, default=256, help="width of each layer")
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 2) // 2),
                    help="CPU cores to use (default: half of them)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--styles", action="store_true",
                    help="train the version 2 layout, which is also told every seat's style")
    ap.add_argument("--style-mask", type=float, default=0.25,
                    help="with --styles: how often a seat's style is hidden during training")
    args = ap.parse_args()

    from risk_trainer.learn.model import evaluate, to_value, train    # needs PyTorch

    data = Dataset(args.data if args.data else default_dir())
    if not data.games:
        raise SystemExit(f"no training games in {data.folder}; run make_dataset first")
    rows = data.count("train")
    print(f"{data.games:,} games, {data.samples:,} positions; {rows:,} training rows "
          f"(every position from each surviving player's side)")
    started = time.perf_counter()
    net, history = train(data, epochs=args.epochs, hidden=args.hidden, layers=args.layers,
                         batch_size=args.batch, lr=args.lr, seed=args.seed, threads=args.threads,
                         styles=args.styles, style_mask=args.style_mask)
    report = evaluate(net, data)
    blind = evaluate(net, data, style_mask=1.0, bins=0) if args.styles else None
    seconds = time.perf_counter() - started

    print(f"\ntested on {report['rows']:,} rows from games it never trained on:")
    print(f"  picks the eventual winner   network {report['accuracy']:.1%}   "
          f"biggest army {report['armies_accuracy']:.1%}")
    print(f"  loss (lower is better)      network {report['loss']:.3f}   "
          f"by army share {report['armies_loss']:.3f}   everyone equal {report['even_loss']:.3f}")
    if blind:
        print(f"  with every style hidden     picks the winner {blind['accuracy']:.1%}, "
              f"loss {blind['loss']:.3f}")
    print("  when it says my chance is...   I actually won")
    for band in report["calibration"]:
        print(f"    {band['predicted']:5.0%}                        {band['actual']:5.0%}"
              f"   ({band['rows']:,} rows)")

    meta = {
        "trained": date.today().isoformat(),
        "games": data.games, "positions": data.samples, "epochs": args.epochs,
        "hidden": args.hidden, "layers": args.layers, "seconds": round(seconds),
        "encoding": 2 if args.styles else 1,
        "blind": ({k: round(v, 4) for k, v in blind.items() if isinstance(v, float)}
                  if blind else None),
        "validation": {k: round(v, 4) for k, v in report.items() if isinstance(v, float)},
        "settings": data.manifest.get("settings", {}),
    }
    path = to_value(net, meta).save(args.out)
    print(f"\nsaved to {path} ({path.stat().st_size / 1e6:.1f} MB) after {seconds:.0f}s")


if __name__ == "__main__":
    main()
