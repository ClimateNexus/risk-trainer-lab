"""The exam: is one way of setting up the trainer better than another?

Two contenders play the same games (same seeds, same seat, same opponents) at
one or more tables.  The exam plays them a batch at a time and stops as soon
as the answer is clear, so a clear win or a clear miss costs a fraction of a
full series.  Every game ever played is kept in a results store, and a game
that is already there is never played again: the baseline's games, which are
half the cost of every comparison, are paid for once.

A *contender* is a small dictionary of trainer options (a "spec"), for example
``{"plan": 24}``; anything left out takes the value in ``DEFAULTS``.  Its
games are stored under a short id made from the spec, the table settings, the
network files it names (by content, so a replaced file is a new contender) and
the code that plays the games (so results never outlive the code they came
from).

The stopping rule is the sequential probability ratio test used for testing
chess engines.  Only games where exactly one of the two won carry information.
The test asks whether the candidate wins those games half the time (no
better) or ``p1`` of the time (better: 60% unless told otherwise), and stops
with BETTER, NOT BETTER, or, at the table's last game, UNDECIDED.

    from risk_trainer.learn import exam
    result = exam.run({"plan": 24}, exam.baseline(), tables=["b"], workers=8)
    print(exam.describe(result))
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Iterable, Optional, Sequence

from .loop import HEAD_TO_HEAD, PERSONA_LINEUPS

PROJECT = Path(__file__).resolve().parents[2]
STORE = PROJECT / "research" / "results"
BASELINE_FILE = PROJECT / "research" / "baseline.json"

SMART_TABLE = "smart:spiteful,smart:aggressor,smart:turtle,smart:opportunist"
# name: (line-up of opponents, seats at the table, games in a full series, what it is)
TABLES = {
    **{f"a.{name}": (name, 5, 200, f"four {name} personas") for name in PERSONA_LINEUPS},
    "b": (HEAD_TO_HEAD, 5, 600, "head to head: two look-ahead Steady players and two personas"),
    "c": (SMART_TABLE, 5, 200, "four Smart personas"),
    "d": ("smart:steady", 2, 300, "one on one against a look-ahead Steady player"),
    "s2": ("random", 2, 200, "one on one against a persona"),
    "s3": ("random", 3, 200, "three players: two personas"),
}
GROUPS = {"a": [f"a.{name}" for name in PERSONA_LINEUPS], "small": ["s2", "s3"],
          "all": list(TABLES)}

# What a spec may say, and what it means when it does not.
DEFAULTS = {
    "playouts": 1000,           # imagined games a move, for the seat being measured
    "horizon": 10,              # turns an imagined game runs before the network judges it
    "value": "models/trainer.npz",      # the judging network (null: play every game out)
    "style": "steady",          # base style: a preset's name or six dials
    "plan": 0,                  # whole-turn styles compared before each turn (0: no planning)
    "plan_playouts": 128,
    "policy": None,             # a style network file
    "policy_mode": None,
    "policy_opponents": False,
    "confidence": 1.5,
    "read_opponents": True,
    "halt_attacks": True,
}
# Options added after games were first stored.  One of these is part of a contender's
# identity only when it is switched on, so adding one never renames a contender that does not
# use it and none of its stored games is played again.
LATER = {
    "force_break": 0.0,         # always take an easy continent break with at least these odds
                                # (0: never; see MonteCarloBot and research log M2)
    "campaigns": 0,             # whole-turn goals built from the position, compared by the
}                               # plan beside its styles (0: none; idea T11)
# The rest of the table: what the "smart:" seats look ahead with.
TABLE_DEFAULTS = {
    "opponent_value": "models/trainer.npz",
    "opponent_playouts": 1000,
    "opponent_horizon": 10,
    "opponent_plan": 0,
}
# The files a tournament game is made of: a change to any of them is a change to the games.
CODE = ("risk_trainer/engine", "risk_trainer/bots", "risk_trainer/search",
        "risk_trainer/learn/value.py", "risk_trainer/learn/encoding.py",
        "risk_trainer/learn/policy.py", "risk_trainer/scripts/trainer_tournament.py")
TIME_LIMIT = 60.0       # seconds a move may take: never the limit, so games depend on seeds alone
BETTER, NOT_BETTER, UNDECIDED = "BETTER", "NOT BETTER", "UNDECIDED"


# --- contenders ---------------------------------------------------------------------

def normal(spec: Optional[dict], defaults: dict = DEFAULTS) -> dict:
    """A spec with every option filled in.  Unknown options are an error, so a
    misspelt one cannot quietly test nothing."""
    spec = dict(spec or {})
    spec.pop("name", None)
    later = LATER if defaults is DEFAULTS else {}
    unknown = sorted(set(spec) - set(defaults) - set(later))
    if unknown:
        raise ValueError(f"unknown option(s) {unknown}; known: {sorted({**defaults, **later})}")
    full = {**defaults, **{key: value for key, value in spec.items()
                           if key not in later or value != later[key]}}
    if isinstance(full.get("style"), (list, tuple)):
        full["style"] = [round(float(x), 6) for x in full["style"]]
    return full


def differences(spec: dict, other: dict) -> str:
    """How `spec` differs from `other`, in a few words."""
    a, b = normal(spec), normal(other)
    parts = [f"{key}={a.get(key, LATER.get(key))}" for key in {**a, **b}
             if a.get(key, LATER.get(key)) != b.get(key, LATER.get(key))]
    return ", ".join(parts) if parts else "the same options"


def _digest(path: Path) -> str:
    return hashlib.sha1(path.read_bytes()).hexdigest()[:12]


def code_digest(root: Path = PROJECT) -> str:
    """A fingerprint of the code that plays tournament games in `root`."""
    h = hashlib.sha1()
    for entry in CODE:
        path = Path(root) / entry
        files = sorted(path.rglob("*.py")) if path.is_dir() else [path] if path.exists() else []
        for file in files:
            if "tests" in file.parts or "__pycache__" in file.parts:
                continue
            h.update(str(file.relative_to(root)).encode())
            h.update(file.read_bytes())
    return h.hexdigest()[:12]


def identity(spec: dict, table: Optional[dict] = None, root: Path = PROJECT) -> dict:
    """Everything a contender's games depend on: its options, the table
    settings, the content of the network files, and the code."""
    spec, table = normal(spec), normal(table, TABLE_DEFAULTS)
    files = {}
    for name in (spec["value"], spec["policy"], table["opponent_value"]):
        if name:
            files[name] = _digest(Path(root) / name)
    return {"spec": spec, "table": table, "files": files, "code": code_digest(root)}


def contender_id(spec: dict, table: Optional[dict] = None, root: Path = PROJECT) -> str:
    """The short id a contender's games are stored under."""
    text = json.dumps(identity(spec, table, root), sort_keys=True)
    return hashlib.sha1(text.encode()).hexdigest()[:10]


def baseline(path: Optional[os.PathLike] = None) -> dict:
    """The baseline every experiment is measured against: {"name", "spec", "table"}."""
    data = json.loads(Path(path or BASELINE_FILE).read_text())
    return {"name": data.get("name", "baseline"), "spec": data.get("spec", {}),
            "table": data.get("table", {})}


def tables_named(names: Iterable[str]) -> list[str]:
    """Table names with the groups ("a", "small", "all") spelt out."""
    out: list[str] = []
    for name in names:
        for table in GROUPS.get(name, [name]):
            if table not in TABLES:
                raise ValueError(f"no table {table!r}; tables: {sorted(TABLES)}, "
                                 f"groups: {sorted(GROUPS)}")
            if table not in out:
                out.append(table)
    return out


# --- the results store ----------------------------------------------------------------

class Store:
    """Won or lost, by game number, for every contender and table: one small
    file each (``<store>/<contender id>/<table>.json``), plus a note of what
    the contender is.  Results are text: "1" won, "0" lost, "." not played."""

    def __init__(self, root: Optional[os.PathLike] = None):
        self.root = Path(root) if root is not None else STORE

    def _file(self, cid: str, table: str) -> Path:
        return self.root / cid / f"{table}.json"

    def games(self, cid: str, table: str) -> dict[int, int]:
        try:
            text = json.loads(self._file(cid, table).read_text())["won"]
        except (OSError, ValueError, KeyError):
            return {}
        return {i: int(ch) for i, ch in enumerate(text) if ch in "01"}

    def add(self, cid: str, table: str, results: dict[int, int],
            who: Optional[dict] = None) -> None:
        """Add results (game number: won).  A game already stored with the
        other outcome is an error: the same game must always end the same way."""
        have = self.games(cid, table)
        for game, won in results.items():
            if game in have and have[game] != int(won):
                raise ValueError(f"game {game} of table {table} for {cid} is stored as "
                                 f"{have[game]} but was now {int(won)}: the games are not "
                                 "repeatable, or two contenders share an id")
            have[int(game)] = int(won)
        if not have:
            return
        text = "".join(str(have[i]) if i in have else "." for i in range(max(have) + 1))
        folder = self.root / cid
        folder.mkdir(parents=True, exist_ok=True)
        if who is not None and not (folder / "contender.json").exists():
            _write(folder / "contender.json", who)
        _write(self._file(cid, table), {"table": table, "games": len(have),
                                        "wins": sum(have.values()), "won": text})

    def contenders(self) -> dict[str, dict]:
        out = {}
        for folder in sorted(self.root.glob("*/")):
            try:
                out[folder.name] = json.loads((folder / "contender.json").read_text())
            except (OSError, ValueError):
                out[folder.name] = {}
        return out

    def merge(self, other: "Store") -> int:
        """Take in everything another store holds; returns the games added."""
        added = 0
        for cid, who in other.contenders().items():
            for file in sorted((other.root / cid).glob("*.json")):
                if file.name == "contender.json":
                    continue
                table = file.stem
                new = other.games(cid, table)
                added += len(set(new) - set(self.games(cid, table)))
                self.add(cid, table, new, who or None)
        return added


def _write(path: Path, data: dict) -> None:
    partial = path.with_name(path.name + ".part")
    partial.write_text(json.dumps(data, indent=1) + "\n")
    os.replace(partial, path)


# --- playing ---------------------------------------------------------------------------

_loaded: dict = {}


def _network(kind: str, root: Path, name: Optional[str]):
    if not name:
        return None
    path = Path(root) / name
    key = (kind, str(path), path.stat().st_mtime_ns)
    if key not in _loaded:
        from .policy import Policy
        from .value import Value
        _loaded[key] = (Value if kind == "value" else Policy).load(path)
    return _loaded[key]


def play(spec: dict, table_name: str, games: Sequence[int], table: Optional[dict] = None,
         workers: int = 8, root: Path = PROJECT) -> dict[int, int]:
    """Play the numbered games of a table with this contender in the measured
    seat; returns {game number: 1 if it won}.  Game g is the tournament's game
    g: seed g, seat g modulo the table size, so results compare across runs,
    machines and contenders."""
    from ..bots.persona import Persona
    from ..engine import Ruleset
    from ..scripts.trainer_tournament import play_one

    spec, table = normal(spec), normal(table, TABLE_DEFAULTS)
    import inspect
    from ..search import MonteCarloBot
    for option in LATER:
        if spec.get(option) and option not in inspect.signature(MonteCarloBot.__init__).parameters:
            raise ValueError(f"this copy of the trainer has no {option!r} option: name the "
                             "branch that has (experiments add --branch ...)")
    lineup, players, _, _ = TABLES[table_name]
    rules = Ruleset.classic(players=players)
    value = _network("value", root, spec["value"])
    style = spec["style"]
    if not isinstance(style, str):
        style = Persona.from_dials(style, "custom")
    args = SimpleNamespace(
        playouts=table["opponent_playouts"], my_playouts=spec["playouts"],
        time_limit=TIME_LIMIT, search_threads=1, style=style, objective="win",
        confidence=spec["confidence"], no_reading=not spec["read_opponents"],
        no_halt=not spec["halt_attacks"], advisors=False, network=value,
        horizon=table["opponent_horizon"], my_horizon=spec["horizon"] if value else 0,
        opponent_network=_network("value", root, table["opponent_value"]),
        opponent_plan=table["opponent_plan"], max_turns=3000,
        policy_network=_network("policy", root, spec["policy"]),
        policy_mode=spec["policy_mode"], policy_self_only=not spec["policy_opponents"],
        plan=spec["plan"], plan_playouts=spec["plan_playouts"],
        force_break=spec.get("force_break", 0.0))
    games = [int(g) for g in games]
    with ThreadPoolExecutor(max(1, workers)) as pool:
        jobs = {g: pool.submit(play_one, rules, lineup, g, g, args, True) for g in games}
        return {g: int(job.result()[0] == 1) for g, job in jobs.items()}


def play_into(store: Store, spec: dict, table_name: str, games: Sequence[int],
              table: Optional[dict] = None, workers: int = 8, root: Path = PROJECT) -> int:
    """Play whichever of these games the store does not hold yet, and store
    them.  Returns how many were played."""
    cid = contender_id(spec, table, root)
    missing = sorted(set(int(g) for g in games) - set(store.games(cid, table_name)))
    if missing:
        store.add(cid, table_name, play(spec, table_name, missing, table, workers, root),
                  identity(spec, table, root))
    return len(missing)


# --- the stopping rule -------------------------------------------------------------------

def sprt(only_candidate: int, only_baseline: int, p1: float = 0.6, alpha: float = 0.05,
         beta: float = 0.10) -> dict:
    """Where the test stands after these many games that only the candidate
    won and that only the baseline won.  ``verdict`` is BETTER, NOT BETTER, or
    None while it is too early to say.

    `alpha` is the chance of calling an equal candidate BETTER; `beta` the
    chance of calling NOT BETTER one that really wins `p1` of the games the
    two differ in."""
    if not 0.5 < p1 < 1:
        raise ValueError("p1 must be between 0.5 and 1")
    llr = (only_candidate * math.log(p1 / 0.5) + only_baseline * math.log((1 - p1) / 0.5))
    upper, lower = math.log((1 - beta) / alpha), math.log(beta / (1 - alpha))
    verdict = BETTER if llr >= upper else NOT_BETTER if llr <= lower else None
    return {"verdict": verdict, "llr": llr, "lower": lower, "upper": upper}


def follow(candidate: Sequence[int], base: Sequence[int], batch: int = 30, **settings) -> dict:
    """Run the stopping rule over two finished series as the exam would have,
    a batch at a time: the verdict and the number of games it took.  For
    checking what early stopping would have saved on results already in hand."""
    n = min(len(candidate), len(base))
    seen = 0
    while seen < n:
        seen = min(n, seen + batch)
        b = sum(1 for i in range(seen) if candidate[i] and not base[i])
        c = sum(1 for i in range(seen) if base[i] and not candidate[i])
        state = sprt(b, c, **settings)
        if state["verdict"]:
            return {"verdict": state["verdict"], "games": seen, "of": n,
                    "only_candidate": b, "only_baseline": c}
    return {"verdict": UNDECIDED, "games": n, "of": n,
            "only_candidate": b if n else 0, "only_baseline": c if n else 0}


# --- the exam ----------------------------------------------------------------------------

Player = Callable[[dict, str, Sequence[int]], None]


def run(candidate: dict, base: Optional[dict] = None, tables: Sequence[str] = ("b",),
        store: Optional[Store] = None, workers: int = 8, batch: int = 30,
        max_games: Optional[int] = None, p1: float = 0.6, alpha: float = 0.05,
        beta: float = 0.10, stop_on_miss: bool = True, log: Callable[[str], None] = print,
        candidate_root: Path = PROJECT, play_candidate: Optional[Player] = None) -> dict:
    """Examine `candidate` (a spec) against `base` ({"name", "spec", "table"};
    default: research/baseline.json) at each table in turn.

    The first table decides: the overall verdict is that table's.  With
    `stop_on_miss`, later tables are skipped once the first says NOT BETTER.
    `candidate_root` and `play_candidate` are for a candidate whose code lives
    in another checkout (see scripts/experiments.py)."""
    base = base or baseline()
    store = store or Store()
    table_env = base.get("table") or {}
    tables = tables_named(tables)
    cand_id = contender_id(candidate, table_env, candidate_root)
    base_id = contender_id(base["spec"], table_env)
    if cand_id == base_id:
        raise ValueError("the candidate is the baseline: there is nothing to compare")
    result = {"verdict": UNDECIDED, "candidate": cand_id, "baseline": base_id,
              "baseline_name": base.get("name", "baseline"),
              "differs": differences(candidate, base["spec"]),
              "settings": {"p1": p1, "alpha": alpha, "beta": beta, "batch": batch},
              "tables": {}, "seconds": 0.0, "games_played": 0, "games_saved": 0}
    started = time.perf_counter()
    log(f"candidate differs from {result['baseline_name']} in: {result['differs']}")
    for number, name in enumerate(tables):
        full = min(TABLES[name][2], max_games or TABLES[name][2])
        log(f"table {name} ({TABLES[name][3]}), up to {full} games")
        seen, played, state, t0 = 0, 0, {"verdict": None}, time.perf_counter()
        while seen < full and not state["verdict"]:
            games = range(seen, min(full, seen + batch))
            if play_candidate is not None:
                missing = set(games) - set(store.games(cand_id, name))
                if missing:
                    play_candidate(candidate, name, sorted(missing))
                    played += len(missing)
            else:
                played += play_into(store, candidate, name, games, table_env, workers)
            played += play_into(store, base["spec"], name, games, table_env, workers)
            seen = games[-1] + 1
            mine, theirs = store.games(cand_id, name), store.games(base_id, name)
            lacking = [g for g in range(seen) if g not in mine or g not in theirs]
            if lacking:
                raise RuntimeError(f"games {lacking[:5]} of table {name} were not stored")
            b = sum(1 for g in range(seen) if mine[g] and not theirs[g])
            c = sum(1 for g in range(seen) if theirs[g] and not mine[g])
            state = sprt(b, c, p1, alpha, beta)
            log(f"  {seen:>4} games: candidate {sum(mine[g] for g in range(seen))}, baseline "
                f"{sum(theirs[g] for g in range(seen))}; won where the other lost {b} v {c}"
                + (f"  -> {state['verdict']}" if state["verdict"] else ""))
        verdict = state["verdict"] or UNDECIDED
        result["tables"][name] = {
            "verdict": verdict, "games": seen, "of": full,
            "candidate": sum(mine[g] for g in range(seen)),
            "baseline": sum(theirs[g] for g in range(seen)),
            "only_candidate": b, "only_baseline": c, "played_now": played,
            "seconds": round(time.perf_counter() - t0, 1)}
        result["games_played"] += played
        result["games_saved"] += 2 * (full - seen)
        if number == 0:
            result["verdict"] = verdict
            if verdict == NOT_BETTER and stop_on_miss:
                break
    result["seconds"] = round(time.perf_counter() - started, 1)
    return result


def describe(result: dict) -> str:
    """An exam's result in plain words."""
    lines = []
    for name, t in result["tables"].items():
        lines.append(
            f"{name} ({TABLES[name][3]}): {t['verdict']} after {t['games']} of {t['of']} games. "
            f"Candidate won {t['candidate']}, {result['baseline_name']} {t['baseline']}; "
            f"won where the other lost {t['only_candidate']} v {t['only_baseline']}.")
    first = next(iter(result["tables"]), None)
    meaning = {
        BETTER: "BETTER: the candidate beats the baseline by more than luck. It is a candidate "
                "for release; nothing is released automatically.",
        NOT_BETTER: "NOT BETTER: the candidate does not beat the baseline by the margin asked "
                    "for.",
        UNDECIDED: "UNDECIDED: the full series ended without a clear answer either way.",
    }[result["verdict"]]
    lines.append(f"Overall, decided by table {first}: {meaning}")
    lines.append(f"Games played now: {result['games_played']} (stored ones were reused); "
                 f"stopping early left {result['games_saved']} games of the full series "
                 f"unplayed; {result['seconds'] / 60:.1f} minutes.")
    return "\n".join(lines)


def table_rows(result: dict) -> str:
    """The result as a small table for the research log."""
    rows = ["| Table | Games | Candidate | Baseline | Won where the other lost | Verdict |",
            "| --- | --- | --- | --- | --- | --- |"]
    for name, t in result["tables"].items():
        rows.append(f"| {name}: {TABLES[name][3]} | {t['games']} of {t['of']} | {t['candidate']} "
                    f"| {t['baseline']} | {t['only_candidate']} v {t['only_baseline']} "
                    f"| {t['verdict']} |")
    return "\n".join(rows)
