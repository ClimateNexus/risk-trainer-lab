"""The experiment queue: a list of ideas, each examined against the baseline
and written up, without anyone standing by (see research/README.md).

    python -m risk_trainer.scripts.experiments list
    python -m risk_trainer.scripts.experiments add --id plan-12 --title "Planning with 12 styles"
        --claim "Half as many styles plans as well." --candidate '{"plan": 12}' [--tables b c]
        [--branch some/branch] [--baseline FILE]
    python -m risk_trainer.scripts.experiments run [--max N] [--workers 8]
    python -m risk_trainer.scripts.experiments run --host user@second-machine --workers 10
    python -m risk_trainer.scripts.experiments status --host user@second-machine
    python -m risk_trainer.scripts.experiments collect --host user@second-machine
    python -m risk_trainer.scripts.experiments report

An experiment is one file in research/queue/: what is claimed, the candidate's
options, the tables to play, and for an idea that needs new code, the git
branch holding it.  `run` takes the queued experiments in order, examines each
(risk_trainer/learn/exam.py), writes the verdict into its file and adds a
dated entry marked "auto" to research/LOG.md.

`run` never releases anything.  BETTER means "a candidate for release": the
board's defaults and research/baseline.json are only changed by hand.

With --host the queue runs on another computer instead: this folder is copied
there (and each branch's folder), the run is started so that it carries on if
this computer sleeps, and `collect` later brings the results and verdicts
back.  `status` shows how far it has got.
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import socket
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Optional

from risk_trainer.learn import exam

QUEUE = exam.PROJECT / "research" / "queue"
LOG = exam.PROJECT / "research" / "LOG.md"
REMOTE_ROOT = "risk-trainer-exp"                    # in the other computer's home folder
REMOTE_PYTHON = "~/risk-trainer/.venv/bin/python"
NOT_COPIED = (".venv", ".numba_cache", "training_data", "map_source", ".git", "__pycache__",
              ".pytest_cache", "models/candidates", "saved_games")
QUEUED, RUNNING, SENT, DONE, FAILED = "queued", "running", "sent", "done", "failed"


# --- the queue's files -------------------------------------------------------------------

def load(queue: Path = QUEUE) -> list[dict]:
    """Every experiment, in the order they run (file name order)."""
    out = []
    for file in sorted(Path(queue).glob("*.json")):
        exp = json.loads(file.read_text())
        exp["_file"] = str(file)
        out.append(exp)
    return out


def save(exp: dict) -> None:
    file = Path(exp["_file"])
    data = {k: v for k, v in exp.items() if not k.startswith("_")}
    partial = file.with_name(file.name + ".part")
    partial.write_text(json.dumps(data, indent=1) + "\n")
    os.replace(partial, file)


def add(queue: Path, id: str, title: str, claim: str, candidate: dict,
        tables: Optional[list] = None, branch: Optional[str] = None,
        baseline: Optional[dict] = None) -> dict:
    """Put a new experiment at the end of the queue."""
    exam.normal(candidate)                              # a misspelt option stops here
    tables = exam.tables_named(tables or ["b"])
    queue = Path(queue)
    queue.mkdir(parents=True, exist_ok=True)
    existing = load(queue)
    if any(exp["id"] == id for exp in existing):
        raise ValueError(f"there is already an experiment called {id!r}")
    number = 10 * (len(existing) + 1)
    while any(Path(exp["_file"]).name.startswith(f"{number:03d}-") for exp in existing):
        number += 10
    exp = {"id": id, "title": title, "claim": claim, "candidate": candidate,
           "baseline": baseline, "tables": tables, "branch": branch, "status": QUEUED,
           "added": datetime.now().strftime("%Y-%m-%d"),
           "_file": str(queue / f"{number:03d}-{id}.json")}
    save(exp)
    return exp


# --- running one ---------------------------------------------------------------------------

def _safe(branch: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_." else "-" for ch in branch)


def checkout_for(branch: str, checkouts: Optional[os.PathLike] = None) -> Path:
    """The folder holding `branch`'s code: under `checkouts` if given (as on a
    computer without git), otherwise the branch's git worktree, made if need be."""
    if checkouts:
        folder = Path(checkouts).expanduser() / _safe(branch)
        if not folder.is_dir():
            raise FileNotFoundError(f"no folder {folder} for branch {branch}")
        return folder
    listing = subprocess.run(["git", "-C", str(exam.PROJECT), "worktree", "list", "--porcelain"],
                             capture_output=True, text=True, check=True).stdout
    trees, folder = [], None
    for line in listing.splitlines():
        if line.startswith("worktree "):
            folder = Path(line[len("worktree "):])
        elif line.startswith("branch "):
            trees.append((line[len("branch refs/heads/"):], folder))
    for name, where in trees:
        if name == branch:
            return where
    others = [where.parent for _, where in trees[1:]] or [trees[0][1].parent.parent / "worktrees"]
    folder = others[0] / _safe(branch)
    subprocess.run(["git", "-C", str(exam.PROJECT), "worktree", "add", str(folder), branch],
                   check=True, capture_output=True, text=True)
    return folder


def log_entry(exp: dict) -> str:
    """The research-log entry for a finished experiment."""
    result = exp["result"]
    verdict = result["verdict"]
    meaning = {exam.BETTER: "a candidate for release; nothing was released automatically",
               exam.NOT_BETTER: "not taken further as it stands",
               exam.UNDECIDED: "no clear answer from the full series"}[verdict]
    lines = [
        "", f"## Q-{exp['id']}. {exp['title']}  (auto)", "",
        f"- **Date:** {exp['finished'][:10]}, run by the experiment queue on {exp['where']}.",
        f"- **Claim:** {exp['claim']}",
        f"- **Candidate:** {result['differs']}"
        + (f", code from branch `{exp['branch']}`" if exp.get("branch") else "")
        + f" (results id {result['candidate']}).",
        f"- **Measured against:** {result['baseline_name']} (results id {result['baseline']}).",
        "- **Result:**", "",
    ]
    lines += ["  " + row for row in exam.table_rows(result).splitlines()]
    lines += ["", f"- **Verdict:** {verdict}, decided by the first table: {meaning}. "
                  f"{result['games_played']} games played, {result['seconds'] / 60:.0f} minutes; "
                  f"stopping early left {result['games_saved']} games unplayed.", ""]
    return "\n".join(lines)


def run_one(exp: dict, workers: int = 8, store: Optional[exam.Store] = None,
            checkouts: Optional[os.PathLike] = None, log=print, **settings) -> dict:
    """Examine one experiment and write the outcome into its file."""
    store = store or exam.Store()
    base = exp.get("baseline") or exam.baseline()
    exp.update(status=RUNNING, started=datetime.now().isoformat(timespec="seconds"),
               where=socket.gethostname())
    save(exp)
    try:
        root, player = exam.PROJECT, None
        if exp.get("branch"):
            root = checkout_for(exp["branch"], checkouts)

            def player(spec, table, games, root=root):
                done = subprocess.run(
                    [sys.executable, "-m", "risk_trainer.scripts.exam", "play",
                     "--spec", json.dumps(spec), "--table", table,
                     "--games", ",".join(str(g) for g in games),
                     "--table-settings", json.dumps(base.get("table") or {}),
                     "--store", str(store.root.resolve()), "--workers", str(workers)],
                    cwd=root, capture_output=True, text=True)
                if done.returncode != 0:
                    raise RuntimeError((done.stderr or done.stdout).strip().splitlines()[-1])
        result = exam.run(exp["candidate"], base, tables=exp["tables"], store=store,
                          workers=workers, log=log, candidate_root=root, play_candidate=player,
                          **settings)
        exp.update(status=DONE, result=result)
    except Exception as err:                    # one broken experiment must not stop the queue
        exp.update(status=FAILED, error=f"{type(err).__name__}: {err}")
        log(f"  failed: {exp['error']}")
    exp["finished"] = datetime.now().isoformat(timespec="seconds")
    if exp["status"] == DONE:
        exp["log_entry"] = log_entry(exp)
    save(exp)
    return exp


def write_up(exp: dict, log_file: Path = LOG) -> bool:
    """Add a finished experiment's entry to the research log, once."""
    if exp.get("status") != DONE or exp.get("logged"):
        return False
    with open(log_file, "a") as out:
        out.write(exp["log_entry"])
    exp["logged"] = True
    save(exp)
    return True


# --- another computer ------------------------------------------------------------------------

def _ssh(host: str, command: str, check: bool = True) -> str:
    done = subprocess.run(["ssh", "-o", "ConnectTimeout=10", host, command],
                          capture_output=True, text=True)
    if check and done.returncode != 0:
        raise RuntimeError(f"{host}: {(done.stderr or done.stdout).strip()}")
    return done.stdout


def _at(host: str, path: str) -> str:
    """A folder in the other computer's home, as rsync names it."""
    return f"{host}:{path}"


def _copy(source: str, target: str, delete: bool = False, everything: bool = False) -> None:
    command = ["rsync", "-a"] + (["--delete"] if delete else [])
    for name in () if everything else NOT_COPIED:
        command += ["--exclude", name]
    subprocess.run(command + [source, target], check=True, capture_output=True, text=True)


def busy(host: str) -> bool:
    # "[ ]" keeps the search from finding the very command that is doing the searching
    return bool(_ssh(host, "pgrep -f 'risk_trainer.scripts.experiments[ ]run' || true").strip())


def send(host: str, workers: int, most: Optional[int], queue: Path = QUEUE,
         python: str = REMOTE_PYTHON, store: Optional[exam.Store] = None,
         log_file: Path = LOG, log=print) -> list[dict]:
    """Copy this folder (and each queued branch's) to `host` and start the
    queue there.  Returns the experiments handed over."""
    store = store or exam.Store()
    todo = [exp for exp in load(queue) if exp["status"] == QUEUED][: most or None]
    if not todo:
        log("nothing is queued")
        return []
    if busy(host):
        raise RuntimeError(f"a queue is already running on {host}: wait for it, then collect")
    base = f"{REMOTE_ROOT}/base"
    if _ssh(host, f"test -d {base}/research/queue && echo yes || true").strip():
        collect(host, queue, store, log_file, log)      # copying over it would lose its work
    _ssh(host, f"mkdir -p {base}/research/queue {base}/research/results")
    _copy(f"{exam.PROJECT}/", _at(host, f"{base}/"))
    _copy(f"{Path(queue)}/", _at(host, f"{base}/research/queue/"), delete=True, everything=True)
    if store.root.is_dir():
        _copy(f"{store.root}/", _at(host, f"{base}/research/results/"), everything=True)
    for branch in sorted({exp["branch"] for exp in todo if exp.get("branch")}):
        _copy(f"{checkout_for(branch)}/", _at(host, f"{REMOTE_ROOT}/{_safe(branch)}/"),
              delete=True)
    limit = f" --max {len(todo)}"
    _ssh(host, f"cd {base} && nohup {python} -u -m risk_trainer.scripts.experiments run "
               f"--workers {int(workers)} --checkouts ~/{REMOTE_ROOT} --no-log{limit} "
               "> run.log 2>&1 < /dev/null &")
    for exp in todo:
        exp.update(status=SENT, where=host, sent=datetime.now().isoformat(timespec="seconds"))
        save(exp)
    log(f"{len(todo)} experiment(s) started on {host} with {workers} workers; "
        "it carries on if this computer sleeps. Use status and collect.")
    return todo


def collect(host: str, queue: Path = QUEUE, store: Optional[exam.Store] = None,
            log_file: Path = LOG, log=print) -> list[dict]:
    """Bring back what `host` has finished: the games it played, and each
    finished experiment's verdict and log entry."""
    store = store or exam.Store()
    base = f"{REMOTE_ROOT}/base"
    finished = []
    with tempfile.TemporaryDirectory() as tmp:
        _copy(_at(host, f"{base}/research/results/"), f"{tmp}/results/", everything=True)
        _copy(_at(host, f"{base}/research/queue/"), f"{tmp}/queue/", everything=True)
        added = store.merge(exam.Store(Path(tmp) / "results"))
        theirs = {exp["id"]: exp for exp in load(Path(tmp) / "queue")}
        for exp in load(queue):
            remote = theirs.get(exp["id"])
            if exp["status"] != SENT or not remote or remote["status"] not in (DONE, FAILED):
                continue
            for key in ("status", "result", "error", "started", "finished", "log_entry"):
                if key in remote:
                    exp[key] = remote[key]
            exp["where"] = host
            save(exp)
            write_up(exp, log_file)
            finished.append(exp)
    log(f"{added} new game results brought back; {len(finished)} experiment(s) finished"
        + ("; the queue is still running there" if busy(host) else ""))
    return finished


# --- the command line ----------------------------------------------------------------------

def _verdict(exp: dict) -> str:
    if exp["status"] == DONE:
        return exp["result"]["verdict"]
    return {FAILED: "failed: " + exp.get("error", "")[:40]}.get(exp["status"], "")


def cmd_list(args) -> None:
    exps = load(args.queue)
    if not exps:
        print("the queue is empty")
    for exp in exps:
        where = f" on {exp['where']}" if exp["status"] in (SENT, RUNNING) and exp.get("where") else ""
        print(f"{exp['id']:28s} {exp['status'] + where:34s} {_verdict(exp):12s} {exp['title']}")


def cmd_add(args) -> None:
    from risk_trainer.scripts.exam import spec_from

    base = None
    if args.baseline:
        base = exam.baseline(args.baseline)
    exp = add(args.queue, args.id, args.title, args.claim, spec_from(args.candidate),
              args.tables, args.branch, base)
    print(f"added {Path(exp['_file']).name}")


def cmd_run(args) -> None:
    if args.host:
        send(args.host, args.workers, args.max, args.queue, args.remote_python)
        return
    todo = [exp for exp in load(args.queue) if exp["status"] == QUEUED][: args.max or None]
    if not todo:
        print("nothing is queued")
    for number, exp in enumerate(todo, 1):
        print(f"\n[{number} of {len(todo)}] {exp['id']}: {exp['title']}", flush=True)
        run_one(exp, workers=args.workers, checkouts=args.checkouts,
                log=lambda text: print(text, flush=True))
        if exp["status"] == DONE:
            print(exam.describe(exp["result"]), flush=True)
            if not args.no_log:
                write_up(exp)


def cmd_status(args) -> None:
    print("running" if busy(args.host) else "not running")
    print(_ssh(args.host, f"tail -n {args.lines} {REMOTE_ROOT}/base/run.log 2>/dev/null || true"),
          end="")


def cmd_collect(args) -> None:
    for exp in collect(args.host, args.queue):
        print(f"\n{exp['id']}: {exp['title']}")
        print(exam.describe(exp["result"]) if exp["status"] == DONE else exp.get("error", ""))


def cmd_report(args) -> None:
    for exp in load(args.queue):
        if exp["status"] == DONE:
            print(f"\n{exp['id']}: {exp['title']}\n  claim: {exp['claim']}")
            print("  " + exam.describe(exp["result"]).replace("\n", "\n  "))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--queue", type=Path, default=QUEUE, help="default: research/queue")
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("list").set_defaults(go=cmd_list)
    sub.add_parser("report").set_defaults(go=cmd_report)
    p = sub.add_parser("add")
    p.add_argument("--id", required=True)
    p.add_argument("--title", required=True)
    p.add_argument("--claim", required=True)
    p.add_argument("--candidate", required=True, help="options as JSON, or a JSON file")
    p.add_argument("--tables", nargs="+", default=None, help="default: b; the first decides")
    p.add_argument("--branch", default=None, help="git branch holding the candidate's code")
    p.add_argument("--baseline", default=None, help="another baseline file than research/baseline.json")
    p.set_defaults(go=cmd_add)
    p = sub.add_parser("run")
    p.add_argument("--max", type=int, default=None, help="at most this many experiments")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--host", default=None, help="run on this computer instead (ssh name)")
    p.add_argument("--remote-python", default=REMOTE_PYTHON)
    p.add_argument("--checkouts", default=None,
                   help="folder holding one folder per branch (where there is no git)")
    p.add_argument("--no-log", action="store_true", help="do not add to research/LOG.md")
    p.set_defaults(go=cmd_run)
    p = sub.add_parser("status")
    p.add_argument("--host", required=True)
    p.add_argument("--lines", type=int, default=15)
    p.set_defaults(go=cmd_status)
    p = sub.add_parser("collect")
    p.add_argument("--host", required=True)
    p.set_defaults(go=cmd_collect)
    args = ap.parse_args()
    args.go(args)


if __name__ == "__main__":
    main()
