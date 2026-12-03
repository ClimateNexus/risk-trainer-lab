"""The exam (learn/exam.py) and the experiment queue (scripts/experiments.py)."""
import json
import os

import numpy as np
import pytest

from risk_trainer.learn import exam
from risk_trainer.scripts import experiments as ex
from risk_trainer.scripts.exam import game_numbers, spec_from

# A table setting and two contenders small enough to play in a test.
TINY_TABLE = {"opponent_playouts": 30}
TINY_BASE = {"name": "tiny", "spec": {"playouts": 30}, "table": TINY_TABLE}
TINY_CANDIDATE = {"playouts": 30, "plan": 4, "plan_playouts": 8}


# --- the stopping rule -------------------------------------------------------------------

def test_the_test_says_nothing_until_the_evidence_is_in():
    assert exam.sprt(0, 0)["verdict"] is None
    assert exam.sprt(5, 5)["verdict"] is None
    state = exam.sprt(10, 4)
    assert state["lower"] < state["llr"] < state["upper"]


def test_enough_one_sided_games_decide_it_either_way():
    assert exam.sprt(16, 0)["verdict"] == exam.BETTER           # 16 * log(1.2) > log(18)
    assert exam.sprt(15, 0)["verdict"] is None
    assert exam.sprt(0, 11)["verdict"] == exam.NOT_BETTER       # 11 * log(0.8) < log(0.105)
    assert exam.sprt(0, 10)["verdict"] is None
    # the known results of 2 December 2026: planning, and round 2's network
    assert exam.sprt(172, 96)["verdict"] == exam.BETTER
    assert exam.sprt(119, 112)["verdict"] == exam.NOT_BETTER


def test_the_bounds_follow_the_error_rates_asked_for():
    loose, strict = exam.sprt(0, 0, alpha=0.2, beta=0.2), exam.sprt(0, 0, alpha=0.01, beta=0.01)
    assert loose["upper"] < strict["upper"] and loose["lower"] > strict["lower"]
    with pytest.raises(ValueError):
        exam.sprt(1, 1, p1=0.5)


def _series(rng, games, differ, p):
    """Two series of `games` games that differ in about `differ` of them; the
    candidate wins a differing game with chance p."""
    base = rng.random(games) < 0.4
    cand = base.copy()
    for g in np.flatnonzero(rng.random(games) < differ):
        mine = rng.random() < p
        cand[g], base[g] = mine, not mine
    return cand.astype(int).tolist(), base.astype(int).tolist()


def test_an_equal_candidate_is_rarely_called_better_and_a_better_one_usually_is():
    rng = np.random.default_rng(7)
    equal = [exam.follow(*_series(rng, 600, 0.45, 0.50))["verdict"] for _ in range(400)]
    better = [exam.follow(*_series(rng, 600, 0.45, 0.62))["verdict"] for _ in range(400)]
    assert equal.count(exam.BETTER) <= 0.07 * len(equal)        # alpha is 0.05
    assert equal.count(exam.NOT_BETTER) >= 0.6 * len(equal)
    assert better.count(exam.BETTER) >= 0.85 * len(better)


def test_following_a_finished_series_stops_early_and_counts_the_games():
    cand = [1] * 60 + [0] * 540
    base = [0] * 600
    got = exam.follow(cand, base, batch=30)
    assert got == {"verdict": exam.BETTER, "games": 30, "of": 600,
                   "only_candidate": 30, "only_baseline": 0}
    level = exam.follow([1, 0] * 30, [0, 1] * 30, batch=30)
    assert level["verdict"] == exam.UNDECIDED and level["games"] == 60


# --- contenders and their ids ----------------------------------------------------------------

def test_a_spec_is_filled_in_and_a_misspelt_option_is_refused():
    full = exam.normal({"plan": 24, "name": "planning"})
    assert full["plan"] == 24 and full["playouts"] == 1000 and "name" not in full
    with pytest.raises(ValueError, match="unknown option"):
        exam.normal({"plann": 24})
    assert exam.differences({"plan": 24, "playouts": 1500}, {}) == "playouts=1500, plan=24"
    assert exam.differences({}, {}) == "the same options"


def test_an_id_is_stable_and_changes_with_options_table_files_and_code(tmp_path):
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "trainer.npz").write_bytes(b"one")
    (tmp_path / "risk_trainer" / "search").mkdir(parents=True)
    (tmp_path / "risk_trainer" / "search" / "x.py").write_text("a = 1\n")
    first = exam.contender_id({}, {}, tmp_path)
    assert first == exam.contender_id({"playouts": 1000, "name": "same thing"}, None, tmp_path)
    assert first != exam.contender_id({"plan": 24}, {}, tmp_path)
    assert first != exam.contender_id({}, {"opponent_playouts": 500}, tmp_path)
    (tmp_path / "models" / "trainer.npz").write_bytes(b"two")         # a replaced network
    second = exam.contender_id({}, {}, tmp_path)
    assert second != first
    (tmp_path / "risk_trainer" / "search" / "x.py").write_text("a = 2\n")   # changed code
    assert exam.contender_id({}, {}, tmp_path) != second


def test_an_option_added_later_joins_the_id_only_when_switched_on(tmp_path):
    """Adding "force_break" must not rename any contender that does not use it."""
    assert "force_break" not in exam.normal({}) and "force_break" not in exam.DEFAULTS
    assert exam.normal({"plan": 24, "force_break": 0.0}) == exam.normal({"plan": 24})
    assert exam.normal({"force_break": 0.75})["force_break"] == 0.75
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "trainer.npz").write_bytes(b"one")
    assert exam.contender_id({"plan": 24, "force_break": 0}, {}, tmp_path) == \
        exam.contender_id({"plan": 24}, {}, tmp_path)
    assert exam.contender_id({"plan": 24, "force_break": 0.75}, {}, tmp_path) != \
        exam.contender_id({"plan": 24}, {}, tmp_path)
    assert exam.differences({"plan": 24, "force_break": 0.75}, {"plan": 24}) == "force_break=0.75"
    assert exam.differences({"plan": 24}, {"plan": 24, "force_break": 0.75}) == "force_break=0.0"
    with pytest.raises(ValueError, match="unknown option"):
        exam.normal({"force_break": 0.75}, exam.TABLE_DEFAULTS)     # not a table setting


def test_tables_and_groups_are_spelt_out():
    assert exam.tables_named(["b", "small", "b"]) == ["b", "s2", "s3"]
    assert len(exam.tables_named(["a"])) == 4
    with pytest.raises(ValueError, match="no table"):
        exam.tables_named(["z"])
    assert game_numbers("0-3,10,20-21") == [0, 1, 2, 3, 10, 20, 21]
    assert spec_from('{"spec": {"plan": 3}}') == {"plan": 3}


# --- the results store ---------------------------------------------------------------------

def test_the_store_keeps_games_refuses_contradictions_and_merges(tmp_path):
    store = exam.Store(tmp_path / "one")
    store.add("abc", "b", {0: 1, 2: 0}, {"spec": {"plan": 1}})
    store.add("abc", "b", {1: 1})
    assert store.games("abc", "b") == {0: 1, 1: 1, 2: 0}
    assert store.games("abc", "c") == {} and store.games("nobody", "b") == {}
    assert json.loads((tmp_path / "one" / "abc" / "b.json").read_text())["won"] == "110"
    with pytest.raises(ValueError, match="stored as"):
        store.add("abc", "b", {2: 1})
    other = exam.Store(tmp_path / "two")
    other.add("abc", "b", {2: 0, 5: 1}, {"spec": {"plan": 1}})
    other.add("xyz", "d", {0: 0}, {"spec": {}})
    assert store.merge(other) == 2
    assert store.games("abc", "b") == {0: 1, 1: 1, 2: 0, 5: 1}
    assert json.loads((tmp_path / "one" / "abc" / "b.json").read_text())["won"] == "110..1"
    assert store.contenders()["xyz"] == {"spec": {}}


# --- a real, tiny exam ------------------------------------------------------------------------

def test_a_tiny_exam_plays_stores_and_never_replays(tmp_path):
    store = exam.Store(tmp_path)
    said = []
    result = exam.run(TINY_CANDIDATE, TINY_BASE, tables=["s2"], store=store, workers=2,
                      batch=3, max_games=6, log=said.append)
    table = result["tables"]["s2"]
    assert result["verdict"] == table["verdict"] in (exam.BETTER, exam.NOT_BETTER, exam.UNDECIDED)
    assert table["games"] in (3, 6) and table["played_now"] == 2 * table["games"]
    assert table["only_candidate"] + table["only_baseline"] <= table["games"]
    assert "plan=4" in said[0] and "table s2" in said[1] and "Overall" in exam.describe(result)
    assert "| s2:" in exam.table_rows(result)

    cid = exam.contender_id(TINY_CANDIDATE, TINY_TABLE)
    kept = store.games(cid, "s2")
    assert sorted(kept) == list(range(table["games"]))
    assert store.contenders()[cid]["spec"]["plan"] == 4
    # the same games again come out the same, and an exam over them plays nothing
    assert exam.play(TINY_CANDIDATE, "s2", [0, 1], TINY_TABLE, workers=2) == {0: kept[0], 1: kept[1]}
    again = exam.run(TINY_CANDIDATE, TINY_BASE, tables=["s2"], store=store, workers=2,
                     batch=3, max_games=6, log=said.append)
    assert again["games_played"] == 0 and again["tables"]["s2"]["candidate"] == table["candidate"]
    with pytest.raises(ValueError, match="nothing to compare"):
        exam.run(TINY_BASE["spec"], TINY_BASE, tables=["s2"], store=store)


def test_the_measured_seat_can_have_its_own_playouts_and_the_seat_follows_the_game_number():
    """Game g is seed g in seat g modulo the table size, whichever games are asked for."""
    together = exam.play({"playouts": 20}, "s3", [0, 1, 2, 3], TINY_TABLE, workers=2)
    apart = {**exam.play({"playouts": 20}, "s3", [3], TINY_TABLE, workers=1),
             **exam.play({"playouts": 20}, "s3", [1], TINY_TABLE, workers=1)}
    assert apart == {3: together[3], 1: together[1]}


# --- the queue ---------------------------------------------------------------------------------

def test_the_queue_runs_in_order_writes_the_verdict_and_logs_once(tmp_path):
    queue, log_file = tmp_path / "queue", tmp_path / "LOG.md"
    log_file.write_text("# Research log\n")
    store = exam.Store(tmp_path / "results")
    first = ex.add(queue, "tiny-plan", "A tiny plan", "Planning helps even when tiny.",
                   TINY_CANDIDATE, ["s2"], baseline=TINY_BASE)
    ex.add(queue, "broken", "A broken one", "Its branch does not exist.", {"playouts": 31},
           ["s2"], branch="no/such-branch", baseline=TINY_BASE)
    with pytest.raises(ValueError, match="already"):
        ex.add(queue, "tiny-plan", "again", "again", TINY_CANDIDATE)
    with pytest.raises(ValueError, match="unknown option"):
        ex.add(queue, "typo", "typo", "typo", {"plann": 3})
    assert [e["id"] for e in ex.load(queue)] == ["tiny-plan", "broken"]
    assert os.path.basename(first["_file"]) == "010-tiny-plan.json"

    for exp in ex.load(queue):
        ex.run_one(exp, workers=2, store=store, checkouts=tmp_path / "nowhere",
                   log=lambda text: None, batch=3, max_games=3)
    done, broken = ex.load(queue)
    assert done["status"] == ex.DONE and done["result"]["tables"]["s2"]["games"] == 3
    assert broken["status"] == ex.FAILED and "no folder" in broken["error"]
    assert "(auto)" in done["log_entry"] and "Planning helps even when tiny." in done["log_entry"]
    assert "nothing was released" in done["log_entry"] or "not taken further" in done["log_entry"] \
        or "no clear answer" in done["log_entry"]
    assert ex.write_up(done, log_file) and not ex.write_up(done, log_file)
    assert not ex.write_up(broken, log_file)
    text = log_file.read_text()
    assert text.startswith("# Research log\n") and text.count("## Q-tiny-plan.") == 1


def test_a_branch_experiment_is_played_by_that_branchs_folder(tmp_path):
    """The candidate's games are played by a separate process in the branch's
    folder and land in the same store (here the folder is this project again)."""
    (tmp_path / "checkouts").mkdir()
    os.symlink(exam.PROJECT, tmp_path / "checkouts" / "idea-one", target_is_directory=True)
    store = exam.Store(tmp_path / "results")
    exp = ex.add(tmp_path / "queue", "branch-idea", "An idea on a branch", "It plays.",
                 {"playouts": 25}, ["s2"], branch="idea/one", baseline=TINY_BASE)
    ex.run_one(exp, workers=2, store=store, checkouts=tmp_path / "checkouts",
               log=lambda text: None, batch=2, max_games=2)
    assert exp["status"] == ex.DONE, exp.get("error")
    assert len(store.games(exp["result"]["candidate"], "s2")) == 2
    assert "branch `idea/one`" in exp["log_entry"]


# --- another computer (a folder standing in for it) ----------------------------------------

@pytest.fixture
def other_computer(tmp_path, monkeypatch):
    """A folder that plays the other computer's home: copies go there, commands
    run there, and the command that would start the queue is only noted."""
    import subprocess

    home = tmp_path / "other-home"
    home.mkdir()
    started = []

    def ssh(host, command, check=True):
        if "nohup" in command:
            started.append(command)
            return ""
        done = subprocess.run(["sh", "-c", command], cwd=home, capture_output=True, text=True,
                              env={**os.environ, "HOME": str(home)})
        return done.stdout

    monkeypatch.setattr(ex, "_ssh", ssh)
    monkeypatch.setattr(ex, "_at", lambda host, path: f"{home}/{path}")     # keeps a final "/"
    monkeypatch.setattr(ex, "busy", lambda host: False)
    return home, started


def test_a_queue_is_sent_to_another_computer_and_its_results_collected(tmp_path, other_computer):
    home, started = other_computer
    queue, log_file = tmp_path / "queue", tmp_path / "LOG.md"
    log_file.write_text("# Research log\n")
    store = exam.Store(tmp_path / "results")
    ex.add(queue, "tiny-plan", "A tiny plan", "Planning helps even when tiny.", TINY_CANDIDATE,
           ["s2"], baseline=TINY_BASE)
    said = []
    sent = ex.send("mini", 10, None, queue, "python3", store, log_file, said.append)
    assert [e["id"] for e in sent] == ["tiny-plan"]
    base = home / ex.REMOTE_ROOT / "base"
    assert (base / "risk_trainer" / "learn" / "exam.py").exists()
    assert not (base / ".venv").exists() and not (base / ".git").exists()
    assert len(started) == 1 and "--workers 10" in started[0] and "--max 1" in started[0]
    assert "--no-log" in started[0] and "python3 -u -m risk_trainer.scripts.experiments run" in started[0]
    assert ex.load(queue)[0]["status"] == ex.SENT and ex.load(queue)[0]["where"] == "mini"
    theirs = ex.load(base / "research" / "queue")
    assert [e["status"] for e in theirs] == [ex.QUEUED]         # it was copied before being marked
    assert ex.send("mini", 10, None, queue, "python3", store, log_file, said.append) == []

    # nothing has finished there yet
    assert ex.collect("mini", queue, store, log_file, said.append) == []
    # ...the other computer does its work...
    ex.run_one(theirs[0], workers=2, store=exam.Store(base / "research" / "results"),
               log=lambda text: None, batch=3, max_games=3)
    back = ex.collect("mini", queue, store, log_file, said.append)
    assert [e["id"] for e in back] == ["tiny-plan"]
    mine = ex.load(queue)[0]
    assert mine["status"] == ex.DONE and mine["logged"] and mine["where"] == "mini"
    assert len(store.games(mine["result"]["candidate"], "s2")) == 3
    assert len(store.games(mine["result"]["baseline"], "s2")) == 3
    assert log_file.read_text().count("## Q-tiny-plan.") == 1
    assert ex.collect("mini", queue, store, log_file, said.append) == []       # only once
    assert log_file.read_text().count("## Q-tiny-plan.") == 1

    # a second batch: what it holds is collected first, then the new queue replaces the old
    ex.add(queue, "another", "Another", "Another claim.", {"playouts": 31}, ["s2"],
           baseline=TINY_BASE)
    again = ex.send("mini", 4, 1, queue, "python3", store, log_file, said.append)
    assert [e["id"] for e in again] == ["another"] and len(started) == 2
    there = {e["id"]: e["status"] for e in ex.load(base / "research" / "queue")}
    assert there == {"tiny-plan": ex.DONE, "another": ex.QUEUED}
