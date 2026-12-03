"""One or more rounds of the improvement loop: play, retrain, test, and keep the
new network only if it is better.

    python -m risk_trainer.scripts.improve [--rounds 1] [--games 4000] [--workers 8]

A round:
  1. plays `--games` tables that mix look-ahead players (the trainer's search
     with its current network, ``models/trainer.npz``) with plain personas, and
     adds them to ``training_data/``;
  2. trains a candidate network on the persona games plus every trainer game
     so far, the trainer games making up a quarter of each batch, and the
     games a person played on the practice board (``saved_games/``) a further
     small share, with every fifth of those held out to check against;
  3. puts the candidate through the gate (see learn/loop.py): it must hold its
     own against personas, beat the current network head to head by more than
     chance, and not be worse at two- and three-player tables than a trainer
     that uses no network at all;
  4. if it passes, copies it over ``models/trainer.npz`` (the old network is
     kept beside it), which the practice board reads afresh for every new game;
     if not, leaves the trainer's network alone.
Either way the round's figures are appended to ``models/history.json``.

Needs PyTorch for step 2 (`pip install -e .[learn]`).  A round takes two to
three hours on a laptop at the defaults; `--skip-games` reuses the trainer
games already on disk.
"""
from __future__ import annotations

import argparse
import os
import time

from risk_trainer.learn import Dataset, Encoder, hand_games, loop
from risk_trainer.learn.dataset import default_dir
from risk_trainer.learn.selfplay import SOURCE_SELFPLAY, SOURCE_TRAINER
from risk_trainer.learn.value import MODEL_FILE, Value
from risk_trainer.scripts.make_trainer_games import generate

CANDIDATES = MODEL_FILE.with_name("candidates")


def one_round(args, number: int) -> dict:
    from risk_trainer.learn.model import evaluate, to_value, train    # needs PyTorch

    started = time.perf_counter()
    data = Dataset(args.data if args.data else default_dir())
    trainer_file = loop.TRAINER_MODEL
    current = Value.load(trainer_file)
    entry: dict = {"round": number, "started": loop.stamp(),
                   "current": {"file": trainer_file.name, "encoding": current.version}}
    print(f"\n===== round {number}: the trainer's network is {trainer_file.name} "
          f"(layout version {current.version}) =====", flush=True)

    # 1. games with look-ahead players in them
    if args.skip_games:
        print("1. using the trainer games already on disk")
    else:
        print(f"1. playing {args.games:,} tables on {args.workers} workers", flush=True)
        entry["games"] = generate(data, args.games, args.workers, trainer_file,
                                  playouts=args.thinker_playouts, horizon=args.horizon,
                                  shard_games=500)
    trainer_shards = [s for s in data.shards if s["source"] == "trainer"]
    entry["data"] = {"persona_games": sum(s["games"] for s in data.shards
                                          if s["source"] == "selfplay"),
                     "trainer_games": sum(s["games"] for s in trainer_shards),
                     "trainer_positions": sum(s["samples"] for s in trainer_shards)}
    if not trainer_shards:
        raise SystemExit("there are no trainer games to learn from; run without --skip-games")

    # 2. a candidate network
    print(f"2. training on {entry['data']['persona_games']:,} persona games and "
          f"{entry['data']['trainer_games']:,} trainer games", flush=True)
    pools, held_out = [], []
    if args.hand_share > 0:                     # what happened when a person played
        learn, held_out = hand_games.split(hand_games.hand_played(args.saved_games))
        x, win = hand_games.pool(learn, Encoder(styles=True, thinks=True), seed=number)
        entry["data"].update(hand_games=len(learn), hand_rows=len(x) // 2,
                             hand_games_held_out=len(held_out))
        if len(x):
            pools.append((x, win, args.hand_share))
        print(f"   and {len(learn)} hand-played games ({len(x) // 2:,} rows), "
              f"{args.hand_share:.0%} of every batch; {len(held_out)} more held out", flush=True)
    net, _ = train(data, epochs=args.epochs, hidden=args.hidden, layers=2, threads=args.threads,
                   styles=True, thinks=True, boost=(SOURCE_TRAINER,),
                   boost_share=args.boost_share, seed=number, pools=pools)
    meta = {"trained": loop.stamp(), "round": number, "encoding": 3, "hidden": args.hidden,
            "epochs": args.epochs, **entry["data"]}
    CANDIDATES.mkdir(parents=True, exist_ok=True)
    candidate_file = to_value(net, meta).save(CANDIDATES / f"round-{number}.npz")
    candidate = Value.load(candidate_file)
    entry["candidate"] = {"file": str(candidate_file.relative_to(MODEL_FILE.parent)),
                          "encoding": candidate.version}
    entry["predicts"] = {}
    for label, sources in (("persona_games", (SOURCE_SELFPLAY,)), ("trainer_games", (SOURCE_TRAINER,))):
        entry["predicts"][label] = {"candidate": loop.predicts(candidate, data, sources),
                                    "current": loop.predicts(current, data, sources)}
        c, o = entry["predicts"][label]["candidate"], entry["predicts"][label]["current"]
        print(f"   on held-out {label.replace('_', ' ')} ({c['rows']:,} rows): candidate picks "
              f"the winner {c['accuracy']:.1%} (loss {c['loss']:.3f}); current "
              f"{o['accuracy']:.1%} (loss {o['loss']:.3f})", flush=True)

    if held_out:
        entry["predicts"]["hand_played_held_out"] = {
            "candidate": hand_games.predicts(candidate, held_out),
            "current": hand_games.predicts(current, held_out)}
        c, o = (entry["predicts"]["hand_played_held_out"][who] for who in ("candidate", "current"))
        print(f"   on {c['games']} held-out hand-played games ({c['rows']:,} rows, too few to "
              f"be sure of): candidate picks the winner {c['accuracy']:.1%} (loss "
              f"{c['loss']:.3f}); current {o['accuracy']:.1%} (loss {o['loss']:.3f})", flush=True)

    # 3. the gate
    print(f"3. the gate: {args.gate_games} games against each of {len(loop.PERSONA_LINEUPS)} "
          f"persona line-ups and {args.head_games} head to head, for both networks", flush=True)
    verdict = loop.run_gate(candidate, current, games=args.gate_games,
                            head_games=args.head_games, seed=args.seed, parallel=args.parallel,
                            horizon=args.horizon)

    # 4. keep it, or not
    kept = loop.promote(candidate_file, verdict, number, trainer_file)
    entry["gate"] = verdict
    entry["promoted"] = kept is not None
    entry["previous_kept_as"] = kept.name if kept else None
    entry["seconds"] = round(time.perf_counter() - started)
    loop.record(entry)
    p, h = verdict["personas"], verdict["head_to_head"]
    print(f"   personas: candidate {p['candidate']} of {p['games']}, current {p['current']} "
          f"(may be up to {p['allowed_below']} below): {'pass' if p['passed'] else 'FAIL'}")
    print(f"   head to head: candidate {h['candidate']} of {h['games']}, current {h['current']}; "
          f"won where the other lost {h['only_candidate']} v {h['only_current']}, "
          f"p = {h['p']:.3f}: {'pass' if h['passed'] else 'FAIL'}")
    for size, t in verdict["small_tables"]["by_size"].items():
        print(f"   {size} players against personas: candidate {t['candidate']} of {t['games']}, "
              f"current network {t['current']}, no network (every game played out) {t['full']} "
              f"(may be up to {t['allowed_below']} below that): {'pass' if t['passed'] else 'FAIL'}")
    if kept:
        print(f"4. PASSED: {trainer_file.name} is now the round {number} network "
              f"(the old one is kept as {kept.name})")
    else:
        print("4. NOT BETTER, so the trainer keeps its network: " + "; ".join(verdict["reasons"]))
    return entry


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--games", type=int, default=4000, help="tables to play each round")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) * 2 // 3),
                    help="processes for playing the tables")
    ap.add_argument("--parallel", type=int, default=max(1, (os.cpu_count() or 2) * 2 // 3),
                    help="gate games played at once")
    ap.add_argument("--threads", type=int, default=4, help="CPU cores for training")
    ap.add_argument("--data", default=None, help="dataset folder (default: training_data/)")
    ap.add_argument("--skip-games", action="store_true",
                    help="do not play new tables; train on the trainer games already there")
    ap.add_argument("--thinker-playouts", type=int, default=300)
    ap.add_argument("--horizon", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--boost-share", type=float, default=0.25,
                    help="share of every training batch that comes from trainer games")
    ap.add_argument("--hand-share", type=float, default=hand_games.SHARE,
                    help="further share that comes from hand-played games (0: leave them out)")
    ap.add_argument("--saved-games", default=None,
                    help="folder of practice-board games (default: saved_games/)")
    ap.add_argument("--gate-games", type=int, default=200, help="per persona line-up")
    ap.add_argument("--head-games", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0, help="first seed of the gate's games")
    args = ap.parse_args()

    if not loop.TRAINER_MODEL.exists():
        raise SystemExit(f"{loop.TRAINER_MODEL} is missing: it is the network the trainer uses")
    first = len(loop.history()) + 1
    for number in range(first, first + args.rounds):
        one_round(args, number)


if __name__ == "__main__":
    main()
