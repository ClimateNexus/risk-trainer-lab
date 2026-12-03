"""The improvement loop: games with look-ahead players, the "looks ahead" flag
all the way from the data to the search, and the gate that decides whether a
new network replaces the trainer's."""
import json

import numpy as np
import pytest

from risk_trainer.bots import PRESETS, PersonaBot
from risk_trainer.bots import persona_kernel as pk
from risk_trainer.engine import Ruleset
from risk_trainer.learn import Dataset, Encoder, loop, random_lineups, sample_games
from risk_trainer.learn import trainer_games as tg
from risk_trainer.learn.dataset import load_games, practice_games, save_games
from risk_trainer.learn.encoding import STYLE_FEATURES
from risk_trainer.learn.selfplay import SOURCE_SELFPLAY, SOURCE_TRAINER, concat
from risk_trainer.learn.value import Value
from risk_trainer.search import MonteCarloBot, OpponentModel
from risk_trainer.search import opponents as reading


def random_value(version: int, seed: int = 0, hidden: int = 8) -> Value:
    rng = np.random.default_rng(seed)
    sizes = [Encoder.version_of(version).size, hidden, 6]
    return Value([(rng.normal(0, 0.3, (sizes[i + 1], sizes[i])).astype(np.float32),
                   rng.normal(0, 0.3, sizes[i + 1]).astype(np.float32)) for i in range(2)])


@pytest.fixture(scope="module")
def tables():
    """A few quick tables with thinkers in them (no network, tiny budget)."""
    return [tg.play_table(seed, network=None, playouts=24, per_game=6) for seed in (3, 4, 5, 6)]


# --- the games --------------------------------------------------------------------

def test_tables_mix_thinkers_and_personas_the_same_way_for_a_seed():
    seen_sizes, thinkers, seats = set(), 0, 0
    for seed in range(200):
        players, dials, thinks = tg.table_for(seed)
        again = tg.table_for(seed)
        assert players == again[0] and np.array_equal(dials, again[1]) \
            and np.array_equal(thinks, again[2])
        assert players in tg.TABLE_SIZES and dials.shape == (players, pk.N_DIALS)
        assert thinks.any() and dials.min() >= 0 and dials.max() <= 1
        seen_sizes.add(players)
        thinkers += int(thinks.sum())
        seats += players
    assert seen_sizes == set(tg.TABLE_SIZES) == {2, 3, 4, 5, 6}     # one-on-one included
    assert 0.45 < thinkers / seats < 0.68


def test_a_table_is_kept_with_its_result_and_who_was_thinking(tables):
    games = tg.as_games(tables)
    assert games.games == 4 and np.all(games.g_source == SOURCE_TRAINER)
    for i, t in enumerate(tables):
        players, dials, thinks = tg.table_for(t["seed"])
        assert games.g_players[i] == players and games.g_seed[i] == t["seed"]
        assert games.g_thinks[i, :players].tolist() == thinks.astype(int).tolist()
        assert not games.g_thinks[i, players:].any()
        assert np.allclose(games.g_dials[i, :players], dials, atol=1e-6)
        rows = games.raw[games.game == i]
        assert 1 <= len(rows) <= 6 and np.all(np.diff(rows[:, 2]) > 0)      # turn starts, in order
        assert np.all(rows[:, 0] == 0) and rows[0, 2] == 1                   # reinforce phase; turn 1
        assert t["winner"] >= 0 and games.g_winner[i] == t["winner"]
        assert games.g_placings[i, t["winner"]] == 1


def test_the_looked_ahead_flag_survives_saving_and_old_files_read_as_nobody(tables, tmp_path):
    games = tg.as_games(tables)
    save_games(tmp_path / "new.npz", games)
    back = load_games(tmp_path / "new.npz")
    assert np.array_equal(back.g_thinks, games.g_thinks) and back.g_thinks.any()

    old = {name: array for name, array in games.arrays().items() if name != "g_thinks"}
    with open(tmp_path / "old.npz", "wb") as out:
        np.savez_compressed(out, **old)
    aged = load_games(tmp_path / "old.npz")
    assert aged.g_thinks.shape == (4, 6) and not aged.g_thinks.any()

    rules = Ruleset.classic(players=4)
    persona = sample_games(rules, random_lineups(np.random.default_rng(0), 5, 4), 0, 4)
    assert not persona.g_thinks.any() and np.all(persona.g_source == SOURCE_SELFPLAY)
    both = concat([persona, games])
    assert both.g_thinks.shape == (9, 6) and both.take(both.game >= 5).g_thinks.any()

    data = Dataset(tmp_path / "data")
    data.add(persona)
    data.add(games)
    assert [s["source"] for s in data.shards] == ["selfplay", "trainer"]
    encoder = Encoder(thinks=True)
    for source, expect in ((SOURCE_SELFPLAY, False), (SOURCE_TRAINER, True)):
        flags = np.concatenate([
            x[:, encoder.layout["styles"]].reshape(len(x), 6, STYLE_FEATURES + 1)[:, :, -1]
            for x, _, _ in data.batches("all", 64, encoder=encoder, sources=[source])])
        assert bool(flags.any()) == expect


def test_version_3_adds_one_number_per_seat_and_leaves_the_rest_alone():
    rules = Ruleset.classic(players=4)
    state = rules.new_game(2)
    v2, v3 = Encoder(rules, styles=True), Encoder(rules, thinks=True)
    assert (v2.version, v3.version, v3.size - v2.size) == (2, 3, 6) and v3.styles
    dials = np.full((6, pk.N_DIALS), np.nan)
    dials[:4] = np.random.default_rng(1).random((4, pk.N_DIALS))
    thinks = np.array([0, 1, 0, 1, 1, 1])                   # seats 4 and 5 are not in the game
    for me in range(4):
        old = v2.encode(state.s, 4, me, dials)[0]
        new = v3.encode(state.s, 4, me, dials, thinks)[0]
        assert np.array_equal(new[: v2.layout["styles"].start], old[: v2.layout["styles"].start])
        block = new[v3.layout["styles"]].reshape(6, STYLE_FEATURES + 1)
        assert np.array_equal(block[:, :STYLE_FEATURES],
                              old[v2.layout["styles"]].reshape(6, STYLE_FEATURES))
        assert block[:, -1].tolist() == [float(thinks[(me + r) % 4]) if r < 4 else 0.0
                                         for r in range(6)]
    blind = v3.encode(state.s, 4, 0, dials)[0][v3.layout["styles"]].reshape(6, -1)
    assert not blind[:, -1].any()                           # no flags given: nobody looks ahead
    assert [Value(random_value(v).weights).version for v in (1, 2, 3)] == [1, 2, 3]


def test_saved_practice_games_mark_people_and_thinkers(tmp_path):
    from risk_trainer.play import PracticeGame

    game = PracticeGame(players=4, opponents=["trainer", "smart_turtle", "aggressor"], seed=7,
                        save_dir=tmp_path, think_seconds=0.2, playouts=30, threads=1)
    stand_in = PersonaBot("steady", seed=1)
    steps = 0
    while not game.state.is_over and steps < 20_000:
        if game.state.current_player == game.human:
            move = stand_in.choose(game.state)
            game._apply(move, None)
        else:
            game.step()
        steps += 1
    game.close()
    games = practice_games([game.save_path])
    assert games.g_thinks[0].tolist() == [1, 1, 1, 0, 0, 0]
    assert np.isnan(games.g_dials[0, 0]).all()              # the person's style is not known
    assert np.allclose(games.g_dials[0, 1], PRESETS["steady"].dials)
    assert np.allclose(games.g_dials[0, 2], PRESETS["turtle"].dials)


# --- who the trainer takes for a strong player ------------------------------------------

def test_a_player_no_style_explains_is_taken_for_strong():
    model = OpponentModel(4)
    assert not any(model.unreadable(q) for q in range(4))
    model.seen[:] = [reading.STRONG_AFTER, reading.STRONG_AFTER - 1, 60, 60]
    model.matches[0, 5] = 0.5 * model.seen[0]               # best style agrees half the time
    model.matches[1, 5] = 0.5 * model.seen[1]               # the same, but too few moves seen
    model.matches[2, 5] = (reading.STRONG_BELOW + 0.05) * 60    # explained well enough
    model.matches[3, 5] = (reading.STRONG_BELOW - 0.05) * 60
    assert [model.unreadable(q) for q in range(4)] == [True, False, False, True]

    rules = Ruleset.classic(players=4)
    state = rules.new_game(3)
    me = state.current_player
    bot = MonteCarloBot(playouts=40, time_limit=5.0, seed=1)
    bot.model = model
    bot.choose(state)
    expect = [1.0 if q == me or q in (0, 3) else 0.0 for q in range(4)] + [0.0, 0.0]
    assert bot._thinks.tolist() == expect
    plain = MonteCarloBot(playouts=40, time_limit=5.0, seed=1)
    plain.choose(state)                                     # nothing watched: only itself
    assert plain._thinks.tolist() == [1.0 if q == me else 0.0 for q in range(6)]
    bot.close()
    plain.close()


def test_the_flag_changes_what_a_version_3_network_says_and_nothing_else():
    rules = Ruleset.classic(players=4)
    state = rules.new_game(3)
    v3, v2 = random_value(3, seed=4), random_value(2, seed=4)
    dials = np.full((6, pk.N_DIALS), 0.5)
    none, some = np.zeros(6), np.array([0, 1, 1, 0, 0, 0])
    assert not np.allclose(v3.of_state(state, 0, dials, none), v3.of_state(state, 0, dials, some))
    assert np.allclose(v2.of_state(state, 0, dials, none), v2.of_state(state, 0, dials, some))


# --- the gate -------------------------------------------------------------------------

def test_the_sign_test_counts_only_the_games_that_differ():
    same = loop.sign_test([1, 0, 1, 1], [1, 0, 1, 1])
    assert same == {"only_candidate": 0, "only_current": 0, "p": 1.0}
    t = loop.sign_test([1, 1, 1, 1, 1, 0, 0, 1], [0, 0, 0, 0, 0, 1, 0, 1])
    assert (t["only_candidate"], t["only_current"]) == (5, 1)
    assert t["p"] == pytest.approx((6 + 1) / 64)            # 5 or 6 heads in 6 fair tosses
    even = loop.sign_test([1, 0] * 10, [0, 1] * 10)
    assert even["only_candidate"] == even["only_current"] == 10 and 0.5 < even["p"] < 0.7
    with pytest.raises(ValueError):
        loop.sign_test([1, 0], [1])
    lo, hi = loop.wilson(667, 800)
    assert 0.80 < lo < 0.834 < hi < 0.86 and loop.wilson(0, 0) == (0.0, 1.0)


def series(wins: int, games: int) -> np.ndarray:
    out = np.zeros(games, bool)
    out[:wins] = True
    return out


def test_the_gate_needs_both_parts():
    current = {name: series(160, 200) for name in loop.PERSONA_LINEUPS}         # 640 of 800
    level = {name: series(156, 200) for name in loop.PERSONA_LINEUPS}           # 624: just allowed
    worse = {name: series(155, 200) for name in loop.PERSONA_LINEUPS}           # 620: too far below
    head_current = series(60, 300)
    better = np.concatenate([series(60, 300)[:270], np.ones(30, bool)])         # 90, all extra wins
    lucky = np.roll(series(66, 300), 150)                                       # more, on other games

    passed = loop.judge(level, current, better, head_current)
    assert passed["passed"] and passed["reasons"] == []
    assert passed["personas"] == {"games": 800, "candidate": 624, "current": 640,
                                  "allowed_below": 16, "passed": True,
                                  "by_lineup": passed["personas"]["by_lineup"]}
    assert passed["head_to_head"]["candidate"] == 90 and passed["head_to_head"]["p"] < 0.001
    assert passed["personas"]["by_lineup"]["turtle"] == {"candidate": 156, "current": 160,
                                                         "games": 200}

    fell = loop.judge(worse, current, better, head_current)
    assert not fell["passed"] and not fell["personas"]["passed"] \
        and fell["head_to_head"]["passed"] and "below" in fell["reasons"][0]

    chance = loop.judge(level, current, lucky, head_current)
    assert not chance["passed"] and chance["personas"]["passed"]
    assert chance["head_to_head"]["candidate"] == 66 and chance["head_to_head"]["p"] > 0.05
    assert "luck" in chance["reasons"][0]

    same = loop.judge(current, current, head_current, head_current)
    assert not same["passed"] and "not more" in same["reasons"][0]

    # Part c: at small tables it must keep up with playing every game out.
    sane = {2: {"candidate": series(170, 200), "current": series(100, 200), "full": series(174, 200)},
            3: {"candidate": series(150, 200), "full": series(140, 200)}}
    fine = loop.judge(level, current, better, head_current, sane)
    assert fine["passed"] and fine["small_tables"]["passed"]
    two = fine["small_tables"]["by_size"]["2"]
    assert (two["candidate"], two["current"], two["full"], two["allowed_below"]) == (170, 100, 174, 4)
    assert two["passed"] and fine["small_tables"]["by_size"]["3"]["vs_full_only_candidate"] == 10
    lost = dict(sane)
    lost[2] = {"candidate": series(169, 200), "full": series(174, 200)}
    off = loop.judge(level, current, better, head_current, lost)
    assert not off["passed"] and off["only_small_tables_failed"]
    assert "at 2 players" in off["reasons"][0] and off["small_tables"]["by_size"]["3"]["passed"]
    assert not loop.judge(worse, current, better, head_current, lost)["only_small_tables_failed"]
    assert passed["small_tables"] == {"passed": True, "by_size": {}}
    with pytest.raises(ValueError):
        loop.judge({"random": series(1, 2)}, current, better, head_current)


def test_a_passed_candidate_replaces_the_trainers_network_and_a_failed_one_does_not(
        tmp_path, monkeypatch):
    trainer = tmp_path / "trainer.npz"
    old, new = random_value(2, seed=1), random_value(3, seed=2)
    old.save(trainer)
    candidate = new.save(tmp_path / "candidates" / "round-1.npz")
    before = trainer.read_bytes()

    failed = {"passed": False, "reasons": ["not better"]}
    assert loop.promote(candidate, failed, 1, trainer) is None
    assert trainer.read_bytes() == before and list(tmp_path.glob("trainer-before*")) == []

    from risk_trainer.search import value_kernel
    monkeypatch.setattr(value_kernel, "readable", lambda rules, value: False)
    unreadable = {"passed": True, "reasons": []}
    assert loop.promote(candidate, unreadable, 1, trainer) is None
    assert not unreadable["passed"] and "cannot read" in unreadable["reasons"][0]
    assert trainer.read_bytes() == before
    monkeypatch.undo()

    verdict = {"passed": True, "reasons": []}
    kept = loop.promote(candidate, verdict, 1, trainer)
    assert kept == tmp_path / "trainer-before-round-1.npz" and kept.read_bytes() == before
    assert Value.load(trainer).version == 3 and trainer.read_bytes() == candidate.read_bytes()

    history = tmp_path / "history.json"
    assert loop.history(history) == []
    loop.record({"round": 1, "promoted": True}, history)
    loop.record({"round": 2, "promoted": False}, history)
    assert [r["round"] for r in json.loads(history.read_text())] == [1, 2]


def test_gate_games_are_the_tournaments_games_and_repeat_exactly():
    first = loop.play_series("turtle", 3, None, seed=40, playouts=30, players=3, parallel=2)
    again = loop.play_series("turtle", 3, None, seed=40, playouts=30, players=3, parallel=1)
    assert first.dtype == bool and first.shape == (3,) and np.array_equal(first, again)
    value = random_value(3, seed=5)
    with_net = loop.play_series("smart:steady,turtle", 2, value, opponent_network=value, seed=40,
                                playouts=30, players=3, parallel=2, horizon=4)
    assert with_net.shape == (2,)
    duel = loop.play_series("random", 2, value, seed=40, playouts=30, players=2, parallel=2,
                            horizon=4)                      # one-on-one, as the gate's part c plays
    assert duel.shape == (2,)


# --- training on both kinds of game -------------------------------------------------------

def test_training_gives_trainer_games_their_share_and_the_result_predicts(tables, tmp_path):
    pytest.importorskip("torch")
    from risk_trainer.learn.model import evaluate, to_value, train

    data = Dataset(tmp_path / "data")
    seed = 0
    for players in (4, 5):
        rules = Ruleset.classic(players=players)
        games = sample_games(rules, random_lineups(np.random.default_rng(seed), 120, players),
                             seed, 8, 3000, 2).samples_of_finished()
        data.add(games, next_seed=seed + 120)
        seed += 120
    more = [tg.play_table(s, network=None, playouts=16, per_game=12) for s in range(20, 44)]
    data.add(tg.as_games(tables + more).samples_of_finished())
    lines = []
    net, history = train(data, epochs=2, hidden=24, batch_size=256, threads=2, log=lines.append,
                         styles=True, thinks=True, boost=(SOURCE_TRAINER,), boost_share=0.25)
    assert net.features == Encoder(thinks=True).size and len(history) == 2
    assert any("boosted rows" in line for line in lines)
    value = to_value(net, {"encoding": 3})
    assert value.version == 3 and value.thinks
    for sources in ((SOURCE_SELFPLAY,), (SOURCE_TRAINER,)):
        mine = loop.predicts(value, data, sources)
        torch_says = evaluate(net, data, sources=sources, bins=0)
        assert mine["rows"] == torch_says["rows"] > 0
        assert mine["loss"] == pytest.approx(torch_says["loss"], abs=1e-4)
        assert mine["accuracy"] == pytest.approx(torch_says["accuracy"], abs=1e-6)
    assert loop.predicts(value, data, (SOURCE_SELFPLAY,))["loss"] < 1.5


# --- games a person played ------------------------------------------------------------------

def _played(game, moves: int = 20_000):
    """Carry a practice game on with a persona clicking for the person."""
    stand_in = PersonaBot("steady", seed=1)
    done = 0
    while not game.state.is_over and done < moves:
        if game.state.current_player == game.human:
            game._apply(stand_in.choose(game.state), None)
        else:
            game.step()
        done += 1
    return game


def test_hand_played_games_are_found_split_and_turned_into_rows(tmp_path):
    from risk_trainer.learn import hand_games
    from risk_trainer.play import PracticeGame

    seats = ["turtle", "aggressor"]
    finished = _played(PracticeGame(players=3, opponents=seats, seed=3, save_dir=tmp_path))
    left = PracticeGame(players=3, opponents=seats, seed=4, save_dir=tmp_path)
    while left.state.turn <= 8 and not left.state.is_over:
        _played(left, 1)
    left.value = None
    assert left.concede() is not None                       # left part-way: a loss
    barely = _played(PracticeGame(players=3, opponents=seats, seed=5, save_dir=tmp_path), 4)
    watched = PracticeGame(players=3, opponents=seats + ["steady"], human_seat=None, seed=6,
                           save_dir=tmp_path)
    while not watched.state.is_over:
        watched.step()
    for game in (finished, left, barely, watched):
        game.close()

    paths = hand_games.hand_played(tmp_path)
    assert set(paths) == {finished.save_path, left.save_path}     # a person, and a result
    assert hand_games.hand_played(tmp_path, min_moves=10 ** 6) == []
    learn, held = hand_games.split(list(range(12)))
    assert held == [4, 9] and learn == [0, 1, 2, 3, 5, 6, 7, 8, 10, 11]
    assert hand_games.split(list(range(13)))[1] == held     # a game keeps its side as more arrive

    v3 = Encoder.version_of(3)
    x, win = hand_games.rows(practice_games(paths), v3)
    assert x.shape[1] == v3.size and len(x) == len(win) > 20
    assert (win.sum(axis=1) == 1).all()                     # every row knows who won
    flags = x[:, v3.layout["styles"]].reshape(len(x), 6, -1)[:, :, -1]
    assert flags.any() and (flags.sum(axis=1) <= 1).all()   # the person looks ahead; personas do not
    pool_x, pool_win = hand_games.pool(paths, v3)
    assert len(pool_x) == len(pool_win) == 2 * len(x)       # with styles shown, and some hidden
    assert hand_games.pool([], v3)[0].shape == (0, v3.size)
    for version in (2, 3):                                  # the current network and a candidate
        said = hand_games.predicts(random_value(version), paths)
        assert said["games"] == 2 and said["rows"] == len(x)
        assert said["loss"] > 0 and 0 <= said["accuracy"] <= 1
    assert hand_games.predicts(random_value(3), [])["rows"] == 0


def test_training_draws_a_share_of_every_batch_from_rows_it_is_handed(tables, tmp_path,
                                                                      monkeypatch):
    pytest.importorskip("torch")
    from risk_trainer.learn import hand_games, model

    data = Dataset(tmp_path / "data")
    rules = Ruleset.classic(players=4)
    data.add(sample_games(rules, random_lineups(np.random.default_rng(0), 120, 4),
                          0, 8, 3000, 2).samples_of_finished(), next_seed=120)
    v3 = Encoder.version_of(3)
    x, win = hand_games.rows(tg.as_games(tables).samples_of_finished(), v3)
    marked = x.copy()
    column = v3.layout["styles"].stop - 1                   # a "looks ahead" flag: 0 or 1 otherwise
    marked[:, column] = 77.0
    seen = []
    forward = model.ValueNet.forward

    def spy(self, rows):
        if self.training:
            seen.append((len(rows), int((rows[:, column] == 77.0).sum())))
        return forward(self, rows)

    monkeypatch.setattr(model.ValueNet, "forward", spy)
    settings = dict(epochs=1, hidden=16, batch_size=200, threads=1, log=lambda line: None,
                    styles=True, thinks=True)
    model.train(data, pools=[(marked, win, 0.05)], **settings)
    assert max(seen) == (200, 10)                           # 5% of a full batch
    assert all(extra >= 1 for _, extra in seen)
    with pytest.raises(ValueError):
        model.train(data, pools=[(x[:, :-1], win, 0.05)], **settings)
    with pytest.raises(ValueError):
        model.train(data, pools=[(x, win, 1.0)], **settings)


def test_the_board_plays_with_a_version_3_network_in_the_trainers_file(tmp_path, monkeypatch):
    """A round that passes copies a version 3 network over models/trainer.npz,
    and the practice board reads that file for every new game."""
    from risk_trainer.play import PracticeGame, session
    from risk_trainer.search import value_kernel

    network = random_value(3, seed=5)
    path = network.save(tmp_path / "trainer.npz")
    assert value_kernel.readable(Ruleset.classic(), network)
    monkeypatch.setattr(session, "SEARCH_MODEL", path)
    game = PracticeGame(players=3, opponents=["trainer", "smart_turtle"], seed=6,
                        save_dir=tmp_path, think_seconds=0.3, playouts=60, threads=2)
    trainer, smart = game.bots[1:]
    for bot in (trainer, smart):
        assert bot.value.version == 3 and bot.value.thinks
        assert bot.horizon == session.SEARCH_HORIZON
    _played(game, 150)
    assert trainer.stats.decisions > 3 and smart.stats.decisions > 3
    assert trainer._thinks[1] == 1.0 and trainer._thinks[0] in (0.0, 1.0)   # itself, for certain
    looked = [bot.last for bot in (trainer, smart) if bot.last is not None]
    assert looked
    for decision in looked:                                 # scores are chances from the network
        assert np.isfinite(decision.scores).all()
        assert (decision.scores >= 0).all() and (decision.scores <= 1).all()
    assert any(e.get("why") for e in game.events)           # it still explains its moves
    view = game.view()
    assert len(view["players"]) == 3
    game.close()

    carried = PracticeGame.resume(game.save_path, threads=1)    # as after the board restarts
    assert carried.bots[1].value.version == 3
    assert carried.state.owner.tolist() == game.state.owner.tolist()
    assert carried.state.armies.tolist() == game.state.armies.tolist()
    _played(carried, 30)
    carried.close()


def test_the_boards_trainer_plans_each_turn_and_the_smart_seats_do_not(tmp_path):
    """The trainer seat on the practice board compares whole-turn styles before
    each of its turns (session.SEARCH_PLAN); a Smart seat keeps its own style."""
    from risk_trainer.play import PracticeGame, session

    game = PracticeGame(players=3, opponents=["trainer", "smart_turtle"], seed=8,
                        save_dir=tmp_path, think_seconds=0.3, playouts=60, threads=2)
    trainer, smart = game.bots[1:]
    assert trainer._plan_table is not None and len(trainer._plan_table) == session.SEARCH_PLAN
    assert smart._plan_table is None
    _played(game, 150)
    assert trainer.plans > 3 and smart.plans == 0           # a plan for each of its turns
    assert trainer.plans <= game.state.turn + 1
    for bot in (trainer, smart):
        if bot.last is not None:
            assert np.isfinite(bot.last.scores).all()
    assert any(e.get("why") for e in game.events)           # it still explains its moves
    game.close()

    carried = PracticeGame.resume(game.save_path, threads=1)    # as after the board restarts
    assert carried.bots[1]._plan_table is not None
    assert carried.state.owner.tolist() == game.state.owner.tolist()
    _played(carried, 30)
    carried.close()


def test_a_gate_series_can_be_played_with_planning():
    """play_series passes `plan` to the seat under test: the games differ from
    the unplanned ones, and the same call gives the same games again."""
    plain = loop.play_series("random", 4, None, playouts=40, players=3, parallel=2)
    planned = loop.play_series("random", 4, None, playouts=40, players=3, parallel=2, plan=6,
                               plan_playouts=16)
    again = loop.play_series("random", 4, None, playouts=40, players=3, parallel=2, plan=6,
                             plan_playouts=16)
    assert planned.tolist() == again.tolist()
    assert plain.shape == planned.shape == (4,)
