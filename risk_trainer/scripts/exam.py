"""The exam: compare a trainer setting with the baseline, stopping as soon as
the answer is clear (see risk_trainer/learn/exam.py and research/README.md).

    python -m risk_trainer.scripts.exam run --candidate '{"plan": 24}' [--tables b c]
        [--workers 8] [--batch 30] [--max-games N] [--baseline research/baseline.json]
    python -m risk_trainer.scripts.exam show
    python -m risk_trainer.scripts.exam saved --candidate '{"plan": 24}' [--tables b]
    python -m risk_trainer.scripts.exam import-old FILE [--check 4] [--workers 4]
    python -m risk_trainer.scripts.exam play --spec '{...}' --table b --games 0-29
        [--table-settings '{...}'] [--store DIR] [--workers 8]

`run` examines a candidate.  --candidate is the options that differ from the
defaults, as JSON or as a file holding JSON.  Tables: a.random a.turtle
a.steady a.opportunist (or "a" for all four), b (head to head), c (Smart
personas), d (one on one), s2 s3 (or "small").  The first table named decides.

`show` lists what the results store holds.  `saved` replays the stopping rule
over results already stored and says how many games it would have taken.

`import-old` brings in the game-by-game results of scripts/policy_tournament.py
(a results file), after replaying a few games of each series to check that
they come out the same.  `play` only plays and stores games; the experiment
queue uses it to play a candidate whose code is in another folder.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from risk_trainer.learn import exam

# What the earlier tool's contender names meant, as specs (see policy_tournament.py).
OLD_NAMES = {
    "current": {},
    "plan": {"plan": 24},
    "current+1500": {"playouts": 1500},
    "policy": {"policy": "models/policy.npz", "policy_opponents": True},
    "net:plan": {"policy": "models/policy.npz", "policy_opponents": True, "plan": 24},
    "net:self:plan": {"policy": "models/policy.npz", "plan": 24},
}


def spec_from(text: str) -> dict:
    """A spec given as JSON or as the name of a file holding JSON."""
    text = text.strip()
    if not text.startswith("{"):
        text = Path(text).read_text()
    data = json.loads(text)
    return data.get("spec", data) if isinstance(data, dict) else data


def game_numbers(text: str) -> list[int]:
    """"0-29" or "0-9,40,45-49" as a list of game numbers."""
    out: list[int] = []
    for piece in text.split(","):
        first, _, last = piece.partition("-")
        out += list(range(int(first), int(last or first) + 1))
    return out


def run(args) -> None:
    base = exam.baseline(args.baseline)
    result = exam.run(spec_from(args.candidate), base, tables=args.tables,
                      store=exam.Store(args.store), workers=args.workers, batch=args.batch,
                      max_games=args.max_games, p1=args.p1, alpha=args.alpha, beta=args.beta,
                      stop_on_miss=not args.all_tables)
    print()
    print(exam.describe(result))
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=1) + "\n")


def play(args) -> None:
    store = exam.Store(args.store)
    table = json.loads(args.table_settings) if args.table_settings else None
    spec = spec_from(args.spec)
    played = exam.play_into(store, spec, args.table, game_numbers(args.games), table,
                            args.workers)
    print(f"{exam.contender_id(spec, table)} {args.table}: {played} games played")


def show(args) -> None:
    store = exam.Store(args.store)
    base = exam.baseline(args.baseline)
    base_id = exam.contender_id(base["spec"], base.get("table"))
    code = exam.code_digest()
    for cid, who in store.contenders().items():
        what = exam.differences(who.get("spec", {}), base["spec"]) if who else "unknown"
        stale = "" if who.get("code") == code else "  (played by other code than this folder's)"
        print(f"{cid}  {'the baseline' if cid == base_id else what}{stale}")
        for table in exam.TABLES:
            games = store.games(cid, table)
            if games:
                print(f"    {table:14s} {sum(games.values()):>4} of {len(games)}")


def saved(args) -> None:
    store = exam.Store(args.store)
    base = exam.baseline(args.baseline)
    cand_id = exam.contender_id(spec_from(args.candidate), base.get("table"))
    base_id = exam.contender_id(base["spec"], base.get("table"))
    for table in exam.tables_named(args.tables):
        mine, theirs = store.games(cand_id, table), store.games(base_id, table)
        n = 0
        while n in mine and n in theirs:
            n += 1
        if not n:
            print(f"{table}: nothing stored for both")
            continue
        got = exam.follow([mine[g] for g in range(n)], [theirs[g] for g in range(n)],
                          batch=args.batch, p1=args.p1, alpha=args.alpha, beta=args.beta)
        print(f"{table}: {got['verdict']} after {got['games']} of {n} games stored for both "
              f"(won where the other lost {got['only_candidate']} v {got['only_baseline']}; "
              f"whole series: candidate {sum(mine[g] for g in range(n))}, baseline "
              f"{sum(theirs[g] for g in range(n))})")


def import_old(args) -> None:
    from risk_trainer.scripts.policy_tournament import PARTS, joined

    store = exam.Store(args.store)
    old = joined(json.loads(Path(args.file).read_text()))
    lineups = {(part, lineup): name for name, (lineup, _, _, _) in exam.TABLES.items()
               for part in PARTS if name.split(".")[0] == part
               and any(lineup == row[0] for row in PARTS[part])}
    for key, wins in sorted(old.items()):
        part, lineup, who = key.split("|")
        table = lineups.get((part, lineup))
        if who not in OLD_NAMES or table is None:
            print(f"{key}: skipped (not a contender this tool knows)")
            continue
        spec = OLD_NAMES[who]
        cid = exam.contender_id(spec)
        if len(store.games(cid, table)) >= len(wins):
            print(f"{key}: already in the store")
            continue
        step = max(1, len(wins) // max(1, args.check))
        sample = list(range(0, len(wins), step))[: args.check]
        again = exam.play(spec, table, sample, workers=args.workers)
        wrong = [g for g in sample if again[g] != wins[g]]
        if wrong:
            print(f"{key}: NOT imported; games {wrong} came out differently when replayed")
            continue
        store.add(cid, table, dict(enumerate(wins)), exam.identity(spec))
        print(f"{key}: imported {sum(wins)} of {len(wins)} as {cid} {table} "
              f"({len(sample)} games replayed and matched)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="command", required=True)

    def common(p, candidate: bool = True):
        if candidate:
            p.add_argument("--candidate", required=True, help="options as JSON, or a JSON file")
            p.add_argument("--tables", nargs="+", default=["b"])
            p.add_argument("--batch", type=int, default=30, help="games between checks")
            p.add_argument("--p1", type=float, default=0.6,
                           help="'better' means winning this share of the games the two differ in")
            p.add_argument("--alpha", type=float, default=0.05,
                           help="chance of calling an equal candidate BETTER")
            p.add_argument("--beta", type=float, default=0.10,
                           help="chance of calling a truly better one NOT BETTER")
        p.add_argument("--baseline", default=None, help="default: research/baseline.json")
        p.add_argument("--store", default=None, help="default: research/results")

    p = sub.add_parser("run")
    common(p)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--max-games", type=int, default=None, help="per table (default: its full series)")
    p.add_argument("--all-tables", action="store_true",
                   help="carry on to the other tables even if the first says NOT BETTER")
    p.add_argument("--out", default=None, help="also write the result here as JSON")
    p.set_defaults(go=run)
    p = sub.add_parser("saved")
    common(p)
    p.set_defaults(go=saved)
    p = sub.add_parser("show")
    common(p, candidate=False)
    p.set_defaults(go=show)
    p = sub.add_parser("import-old")
    p.add_argument("file")
    p.add_argument("--check", type=int, default=4, help="games of each series to replay first")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--store", default=None)
    p.set_defaults(go=import_old)
    p = sub.add_parser("play")
    p.add_argument("--spec", required=True)
    p.add_argument("--table", required=True, choices=sorted(exam.TABLES))
    p.add_argument("--games", required=True, help="e.g. 0-29")
    p.add_argument("--table-settings", default=None)
    p.add_argument("--store", default=None)
    p.add_argument("--workers", type=int, default=8)
    p.set_defaults(go=play)
    args = ap.parse_args()
    args.go(args)


if __name__ == "__main__":
    main()
