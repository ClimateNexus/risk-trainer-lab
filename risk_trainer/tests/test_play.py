"""Practice board: the game logic behind the page, and the local server."""
import json
import threading
import urllib.error
import urllib.request

import pytest

from risk_trainer.bots import PersonaBot
from risk_trainer.engine import Board
from risk_trainer.engine import kernel as k
from risk_trainer.play import ActionError, PracticeGame, board_map, legal_actions, warm_up
from risk_trainer.play.server import HOST, PracticeApp, make_server

PERSONAS = ["turtle", "aggressor", "continent_grabber"]


def as_action(move) -> dict:
    """An engine move written the way the page sends it."""
    kind, a, b, c = move
    return {
        k.MV_PLACE: {"kind": "place", "territory": a, "armies": c},
        k.MV_TRADE: {"kind": "trade", "cards": [a, b, c]},
        k.MV_ATTACK: {"kind": "attack", "from": a, "to": b, "dice": c},
        k.MV_BLITZ: {"kind": "blitz", "from": a, "to": b, "keep": c},
        k.MV_OCCUPY: {"kind": "occupy", "armies": c},
        k.MV_FORTIFY: {"kind": "fortify", "from": a, "to": b, "armies": c},
        k.MV_END_ATTACK: {"kind": "end_attack"},
        k.MV_END_TURN: {"kind": "end_turn"},
    }[kind]


def play_out(game: PracticeGame, limit: int = 20_000) -> int:
    """Finish the game with a persona clicking for the person."""
    stand_in = PersonaBot("steady", seed=1)
    moves = 0
    while not game.state.is_over and moves < limit:
        if game.state.current_player == game.human:
            game.act(as_action(stand_in.choose(game.state)))
        else:
            assert game.step()
        moves += 1
    return moves


# --- the map ---------------------------------------------------------------

def test_board_map_places_every_territory_and_border():
    board = Board.classic()
    m = board_map(board)
    assert [t["name"] for t in m["territories"]] == list(board.territories)
    for t in m["territories"]:
        assert 30 <= t["x"] <= m["width"] - 30 and 30 <= t["y"] <= m["height"] - 30
        assert t["continent"] == board.continent_of[t["id"]] and t["label"]
    spots = {(t["x"], t["y"]) for t in m["territories"]}
    assert len(spots) == 42
    pairs = {(b["a"], b["b"]) for b in m["borders"]}
    expected = {(a, b) for a, ns in enumerate(board.neighbours) for b in ns if a < b}
    assert pairs == expected and len(m["borders"]) == len(expected)
    wraps = [b for b in m["borders"] if b["wraps"]]
    assert [(board.territories[b["a"]], board.territories[b["b"]]) for b in wraps] == [
        ("Alaska", "Kamchatka")]
    assert [c["name"] for c in m["continents"]] == list(board.continents)
    assert sorted(t for c in m["continents"] for t in c["territories"]) == list(range(42))
    assert [c["bonus"] for c in m["continents"]] == list(board.continent_bonus)
    json.dumps(m)


# --- game logic ------------------------------------------------------------

def test_new_game_defaults_and_view():
    game = PracticeGame(seed=5, think_seconds=0.05, threads=1)
    assert game.kinds == ["you", "trainer", "continent_grabber", "aggressor"]
    assert game.names == ["You", "Trainer", "Grabber", "Aggressor"]
    view = game.view()
    json.dumps(view)                                   # everything is plain data
    assert len(view["owner"]) == 42 and sum(view["armies"]) == 4 * 30
    assert [p["name"] for p in view["players"]] == game.names
    assert all(p["alive"] and p["cards"] == 0 and p["income"] >= 3 for p in view["players"])
    assert view["phase"] == "reinforce" and view["pending"] >= 3 and not view["over"]
    assert view["your_turn"] == (view["current"] == 0)
    assert (view["legal"] is not None) == view["your_turn"]
    assert view["events"][0]["kind"] == "start" and view["last_event"] == len(view["events"])
    game.close()


def test_seats_are_named_and_checked():
    game = PracticeGame(players=6, opponents=["turtle", "turtle", "random", "trainer", "steady"],
                        seed=2, think_seconds=0.05, threads=1)
    assert game.names == ["You", "Turtle 1", "Turtle 2", "Mystery", "Trainer", "Steady"]
    game.close()
    assert PracticeGame(players=2, seed=1, threads=1).names == ["You", "Trainer"]
    for bad in (dict(players=7), dict(players=3, opponents=["turtle"]),
                dict(opponents=["turtle", "pirate", "steady"]), dict(think_seconds=0),
                dict(card_mode="wild")):
        with pytest.raises(ActionError):
            PracticeGame(**bad)


def test_legal_actions_are_exactly_the_engines_legal_moves():
    game = PracticeGame(players=4, opponents=PERSONAS, seed=11)
    stand_in = PersonaBot("aggressor", seed=3)
    seen = set()
    for _ in range(600):
        state = game.state
        if state.is_over:
            break
        legal = legal_actions(state)
        rows = state.legal_moves()
        assert legal["phase"] == state.phase_name
        assert len(legal["place"]) == sum(m.kind == k.MV_PLACE for m in rows)
        assert len(legal["trades"]) == sum(m.kind == k.MV_TRADE for m in rows)
        assert len(legal["attacks"]) == sum(m.kind == k.MV_ATTACK for m in rows)
        assert len(legal["fortifies"]) == sum(m.kind == k.MV_FORTIFY for m in rows)
        assert legal["can_end_attack"] == (state.phase_name == "attack")
        assert legal["can_end_turn"] == (state.phase_name == "fortify")
        assert (legal["occupy"] is not None) == (state.phase_name == "occupy")
        for attack in legal["attacks"]:
            assert attack["max_keep"] == state.armies[attack["from"]] - 1
            assert 1 <= attack["max_dice"] <= 3
        for place in legal["place"]:
            assert place["max"] == state.pending and state.owner[place["territory"]] == state.current_player
        seen.add(state.phase_name)
        if state.current_player == game.human:
            game.act(as_action(stand_in.choose(state)))
        else:
            game.step()
    assert seen == {"reinforce", "attack", "occupy", "fortify"}


def test_moves_by_the_person_are_applied_or_refused_with_a_reason():
    game = PracticeGame(players=3, opponents=["turtle", "aggressor"], seed=4)
    while game.state.current_player != game.human:
        assert game.step()
    assert not game.step()                              # bots wait for the person
    view = game.view()
    spot = view["legal"]["place"][0]["territory"]
    before = game.state.s.copy()
    for bad in ({"kind": "place", "territory": spot, "armies": view["pending"] + 1},
                {"kind": "place", "territory": spot}, {"kind": "end_turn"},
                {"kind": "fly"}, "place", {"kind": "blitz", "from": spot, "to": spot}):
        with pytest.raises(ActionError):
            game.act(bad)
        assert (game.state.s == before).all()
    game.act({"kind": "place", "territory": spot, "armies": view["pending"]})
    after = game.view(since=view["last_event"])
    assert after["armies"][spot] == view["armies"][spot] + view["pending"]
    assert after["phase"] == "attack" and after["legal"]["can_end_attack"]
    assert [e["kind"] for e in after["events"]] == ["place"]
    assert after["events"][0]["text"].startswith(f"You placed {view['pending']} on ")
    game.act({"kind": "end_attack"})
    game.act({"kind": "end_turn"})
    last = game.view(since=after["last_event"])
    assert not last["your_turn"] and last["events"][-1]["kind"] == "turn"
    with pytest.raises(ActionError, match="not your turn"):
        game.act({"kind": "end_turn"})


def test_a_whole_game_is_reported_move_by_move():
    game = PracticeGame(players=4, opponents=PERSONAS, seed=7)
    moves = play_out(game)
    assert game.state.is_over and moves > 100
    view = game.view()
    assert view["over"] and view["legal"] is None and not view["your_turn"]
    events = view["events"]
    assert [e["n"] for e in events] == list(range(1, len(events) + 1))
    kinds = {e["kind"] for e in events}
    assert {"start", "turn", "place", "blitz", "occupy", "fortify", "end_turn", "trade",
            "eliminated", "over"} <= kinds
    assert sum(e["kind"] == "eliminated" for e in events) == 3
    assert events[-1]["kind"] == "over" and events[-1]["player"] == view["winner"]
    battles = [e for e in events if e["kind"] == "blitz"]
    assert all({"from", "to", "lost", "killed", "captured", "defender"} <= set(e) for e in battles)
    assert any(e["captured"] for e in battles)
    assert any("earned a card" in e["text"].lower() for e in events)
    assert game.view(since=len(events) - 2)["events"] == events[-2:]
    places = sorted(p["place"] for p in view["players"])
    assert places == [1, 2, 3, 4]
    with pytest.raises(ActionError, match="over"):
        game.act({"kind": "end_turn"})
    assert not game.step()


def test_same_seed_same_game_and_cards_are_only_shown_to_their_owner():
    first = PracticeGame(players=3, opponents=["turtle", "aggressor"], seed=21)
    second = PracticeGame(players=3, opponents=["turtle", "aggressor"], seed=21)
    play_out(first, limit=150)
    play_out(second, limit=150)
    assert first.view() == second.view()
    view = first.view()
    assert [c["id"] for c in view["hand"]] == first.state.hand(first.human)
    assert "hand" not in view["players"][1] and isinstance(view["players"][1]["cards"], int)


def test_the_trainer_plays_within_its_time_limit_and_says_what_it_sees():
    warm_up()                                           # compile first, so timings are real
    game = PracticeGame(players=3, opponents=["trainer", "trainer"], seed=3,
                        think_seconds=0.15, threads=2, human_seat=2)
    stand_in = PersonaBot("turtle", seed=1)
    for _ in range(40):
        if game.state.is_over:
            break
        if game.state.current_player == game.human:
            game.act(as_action(stand_in.choose(game.state)))
        else:
            game.step()
    trainer = game.bots[0]
    assert trainer.stats.decisions > 3 and trainer.stats.slowest < 1.5
    assert any("chance of winning" in e.get("note", "") for e in game.events)
    game.close()


# --- the server ------------------------------------------------------------

def test_app_answers_requests():
    app = PracticeApp(threads=1, seed=9)
    setup = app.setup()
    assert setup["defaults"]["players"] == 4 and not setup["playing"]
    assert {c["kind"] for c in setup["seats"]} >= {"trainer", "turtle", "random"}
    assert app.state() == {"playing": False}
    with pytest.raises(ActionError):
        app.step()
    view = app.new({"players": 3, "opponents": ["turtle", "aggressor"], "think_seconds": 0.5})
    assert view["playing"] and len(view["players"]) == 3 and view["seed"] == 9
    for bad in ({"players": "many"}, {"players": 3, "opponents": "turtle"}, {"players": 9}, []):
        with pytest.raises(ActionError):
            app.new(bad)
    assert app.state()["seed"] == 9                      # a refused request leaves the game alone
    while not app.state()["your_turn"]:
        app.step()
    here = app.state()
    spot = here["legal"]["place"][0]["territory"]
    after = app.act({"kind": "place", "territory": spot, "armies": 1}, since=here["last_event"])
    assert len(after["events"]) == 1 and after["pending"] == here["pending"] - 1
    assert app.new({})["seed"] != 9                      # the fixed seed is for the first game only
    app.close()


@pytest.fixture
def served():
    server, app = make_server(0, PracticeApp(threads=1, seed=3))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://{HOST}:{server.server_address[1]}"
    server.shutdown()
    server.server_close()
    app.close()


def fetch(url, body=None, headers=None):
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(url, data=data, headers=headers or {})
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, response.read(), response.headers.get("Content-Type")
    except urllib.error.HTTPError as err:
        return err.code, err.read(), err.headers.get("Content-Type")


def test_server_serves_the_page_and_the_game_on_this_computer_only(served):
    assert HOST == "127.0.0.1"
    status, body, kind = fetch(served + "/")
    assert status == 200 and b"Practice board" in body and kind.startswith("text/html")
    for name, expected in (("board.js", "text/javascript"), ("play.js", "text/javascript"),
                           ("style.css", "text/css")):
        status, body, kind = fetch(f"{served}/{name}")
        assert status == 200 and len(body) > 500 and kind.startswith(expected)
    for path in ("/../session.py", "/..%2Fserver.py", "/nothing.js", "/api/nothing"):
        assert fetch(served + path)[0] == 404

    status, body, _ = fetch(served + "/api/setup")
    assert status == 200 and len(json.loads(body)["map"]["territories"]) == 42
    assert json.loads(fetch(served + "/api/state")[1]) == {"playing": False}

    status, body, _ = fetch(served + "/api/step", {})
    assert status == 400 and "no game" in json.loads(body)["error"]
    status, body, _ = fetch(served + "/api/new", {"players": 2, "opponents": ["turtle"]})
    view = json.loads(body)
    assert status == 200 and view["playing"] and len(view["players"]) == 2
    status, body, _ = fetch(served + "/api/new", {"players": 2, "opponents": ["pirate"]})
    assert status == 400 and "pirate" in json.loads(body)["error"]

    while not view["your_turn"]:
        view = json.loads(fetch(served + "/api/step", {"since": view["last_event"]})[1])
    status, body, _ = fetch(served + "/api/act", {"action": {"kind": "end_turn"}})
    assert status == 400 and json.loads(body)["error"]
    spot = view["legal"]["place"][0]["territory"]
    status, body, _ = fetch(served + "/api/act", {
        "action": {"kind": "place", "territory": spot, "armies": view["pending"]},
        "since": view["last_event"]})
    after = json.loads(body)
    assert status == 200 and after["phase"] == "attack" and len(after["events"]) == 1
    assert json.loads(fetch(f"{served}/api/state?since={after['last_event']}")[1])["events"] == []

    # Another web site must not be able to drive the game.
    status, _, _ = fetch(served + "/api/new", {}, {"Origin": "https://example.com"})
    assert status == 403
    status, _, _ = fetch(served + "/api/new", {"players": 2, "opponents": ["turtle"]},
                         {"Origin": served})
    assert status == 200
    assert fetch(served + "/api/new", None, {"Content-Type": "application/json"})[0] == 404  # a GET


# --- saved games -------------------------------------------------------------

def test_a_game_is_saved_move_by_move_and_replays_exactly(tmp_path):
    from risk_trainer.play import record

    game = PracticeGame(players=4, opponents=PERSONAS, seed=7, save_dir=tmp_path)
    for _ in range(5):                                   # part-way: already on disk
        if game.state.current_player == game.human:
            game.act(as_action(PersonaBot("steady", seed=1).choose(game.state)))
        else:
            game.step()
    [path] = record.saved_games(tmp_path)
    assert path == game.save_path and "4p-seed7" in path.name
    early = record.load(path)
    assert len(early["moves"]) == 5 and not early["over"] and early["winner"] is None

    play_out(game)
    saved = record.load(path)
    assert record.saved_games(tmp_path) == [path]        # one file per game, no leftovers
    assert saved["over"] and saved["winner"] == game.state.winner
    assert saved["seats"] == ["you"] + PERSONAS and saved["human"] == 0
    assert saved["events"] == game.view()["events"]
    assert sorted(saved["places"]) == [1, 2, 3, 4]

    # Replaying the file gives the very same game: same dice, same cards.
    steps = list(record.replay(saved))
    assert len(steps) == len(saved["moves"]) == len(game.moves)
    first, _ = steps[0]
    assert first.turn == 1 and first.armies.sum() == 4 * 30
    last, move = steps[-1]
    last.apply(move)
    assert last.is_over and last.winner == game.state.winner
    assert last.owner.tolist() == game.state.owner.tolist()
    assert [last.hand(p) for p in range(4)] == [game.state.hand(p) for p in range(4)]

    saved["moves"] = saved["moves"][:-1]                 # a damaged file is noticed
    with pytest.raises(ValueError, match="do not lead"):
        list(record.replay(saved))


def test_games_are_not_saved_unless_asked_and_a_bad_folder_does_not_stop_play(tmp_path):
    from risk_trainer.play import record

    quiet = PracticeGame(players=3, opponents=["turtle", "aggressor"], seed=3)
    play_out(quiet, limit=20)
    assert quiet.save_path is None and len(quiet.moves) == 20

    blocked = tmp_path / "not-a-folder"
    blocked.write_text("in the way")
    game = PracticeGame(players=3, opponents=["turtle", "aggressor"], seed=3, save_dir=blocked)
    play_out(game, limit=20)                             # carries on regardless
    assert len(game.moves) == 20 and record.saved_games(tmp_path) == []

    app = PracticeApp(seed=5, save_dir=tmp_path / "games")
    app.new({"players": 3, "opponents": ["turtle", "aggressor"]})
    while not app.state()["your_turn"]:                  # the bots may be dealt the first turn
        app.step()
    spot = app.state()["legal"]["place"][0]
    app.act({"kind": "place", "territory": spot["territory"], "armies": 1})
    [path] = record.saved_games(tmp_path / "games")
    assert record.load(path)["moves"][-1] == [k.MV_PLACE, spot["territory"], 0, 1]


# --- watching ----------------------------------------------------------------

def test_a_game_can_be_watched_with_a_bot_in_every_seat(tmp_path):
    from risk_trainer.play import record

    seats = ["turtle", "aggressor", "steady"]
    game = PracticeGame(players=3, opponents=seats, human_seat=None, seed=4, save_dir=tmp_path)
    view = game.view()
    assert view["human"] is None and not view["your_turn"] and view["legal"] is None
    assert view["hand"] == [] and [p["kind"] for p in view["players"]] == seats
    assert [p["name"] for p in view["players"]] == ["Turtle", "Aggressor", "Steady"]
    with pytest.raises(ActionError, match="watching"):
        game.act({"kind": "end_turn"})

    steps = 0
    while game.step():                                   # nobody to wait for: runs to the end
        steps += 1
        assert steps < 20_000
    view = game.view()
    assert view["over"] and view["players"][view["winner"]]["place"] == 1
    assert not any(e["text"].startswith("You") for e in view["events"])
    [path] = record.saved_games(tmp_path)
    saved = record.load(path)
    assert saved["human"] is None and saved["seats"] == seats
    assert len(list(record.replay(saved))) == steps

    assert len(PracticeGame(players=6, human_seat=None, seed=1).view()["players"]) == 6
    with pytest.raises(ActionError, match="needs 3 seats"):
        PracticeGame(players=3, opponents=["turtle", "aggressor"], human_seat=None)

    app = PracticeApp(seed=5)
    state = app.new({"players": 3, "watch": True, "opponents": seats})
    assert state["human"] is None and not state["your_turn"]
    assert app.step(state["last_event"])["last_event"] > state["last_event"]
    with pytest.raises(ActionError, match="needs 3 seats"):
        app.new({"players": 3, "watch": True, "opponents": seats[:2]})


def test_smart_seats_are_personas_that_look_ahead():
    from risk_trainer.bots import PRESETS
    from risk_trainer.play.session import SEAT_CHOICES, SMART
    from risk_trainer.search import MonteCarloBot

    kinds = [choice["kind"] for choice in SEAT_CHOICES]
    assert len(kinds) == len(set(kinds)) and set(SMART) <= set(kinds)
    assert "smart_steady" not in SMART                        # that one is the trainer
    game = PracticeGame(players=4, opponents=["smart_spiteful", "trainer", "spiteful"], seed=9,
                        think_seconds=0.2, playouts=40, threads=1)
    view = game.view()
    assert [p["name"] for p in view["players"]] == ["You", "Smart Spiteful", "Trainer", "Spiteful"]
    smart, trainer, plain = game.bots[1:]
    assert isinstance(smart, MonteCarloBot) and isinstance(trainer, MonteCarloBot)
    assert smart.style == PRESETS["spiteful"] and trainer.style == PRESETS["steady"]
    assert isinstance(plain, PersonaBot)
    game.close()


# --- staying up to date ------------------------------------------------------

def test_a_saved_game_can_be_carried_on_exactly(tmp_path):
    from risk_trainer.play import record

    seats = ["trainer", "turtle", "aggressor"]
    game = PracticeGame(players=3, opponents=seats, human_seat=None, seed=12, save_dir=tmp_path,
                        think_seconds=0.2, playouts=40, threads=1)
    for _ in range(90):
        assert game.step()
    game.close()
    again = PracticeGame.resume(game.save_path, threads=1)
    assert again.state.owner.tolist() == game.state.owner.tolist()
    assert again.state.armies.tolist() == game.state.armies.tolist()
    assert again.state.turn == game.state.turn and again.moves == game.moves
    assert [again.state.hand(p) for p in range(3)] == [game.state.hand(p) for p in range(3)]
    assert again.view()["events"] == game.view()["events"] and again.names == game.names
    assert again.save_path == game.save_path and again.think_seconds == 0.2
    model = again.bots[0].model                          # the trainer has re-read the others
    assert model is not None and model.seen[1] > 5 and model.seen[2] > 5

    assert again.step()                                  # and the game simply goes on
    saved = record.load(game.save_path)
    assert len(saved["moves"]) == 91 and len(list(record.replay(saved))) == 91
    again.close()

    person = PracticeGame(players=3, opponents=["turtle", "aggressor"], seed=3, save_dir=tmp_path)
    play_out(person, limit=30)
    back = PracticeGame.resume(person.save_path)
    assert back.human == 0 and back.kinds == person.kinds and back.view() == person.view()


def test_the_board_hands_over_to_a_newer_version_at_a_safe_moment(tmp_path):
    from risk_trainer.play import updates

    ready, resume = tmp_path / "ready.json", tmp_path / "resume.json"
    app = PracticeApp(seed=5, save_dir=tmp_path / "games", ready_file=ready, resume_file=resume)
    assert app.setup()["version"] == app.version and set(app.version) == {"id", "when"}
    assert not app.update_ready() and not app.hand_over() and not app.restarting

    updates.write_note(ready, dict(app.version))         # "ready": the version already running
    assert not app.update_ready()
    app.new({"players": 3, "watch": True, "opponents": ["turtle", "aggressor", "steady"]})
    assert app.state()["update_ready"] is False and not app.idle()

    updates.write_note(ready, {"id": "newer", "when": "2026-01-01T00:00:00+00:00"})
    assert app.update_ready() and app.step()["update_ready"] is True
    assert not app.restarting                            # mid-game: only noted, not acted on
    assert app.hand_over() and app.restarting
    assert updates.read_note(resume) == {"game": str(app.game.save_path)}

    carried = PracticeApp(save_dir=tmp_path / "games", resume=app.game.save_path)
    assert carried.game is not None and carried.game.moves == app.game.moves
    lost = PracticeApp(resume=tmp_path / "no-such-game.json")     # a bad file is not fatal
    assert lost.game is None
    fresh = PracticeApp(ready_file=ready, resume_file=resume)     # a new game: nothing to carry on
    assert fresh.hand_over(keep_game=False) and updates.read_note(resume) == {"game": None}


def test_the_server_tells_the_page_and_stops_when_it_hands_over(tmp_path):
    from risk_trainer.play import updates

    ready = tmp_path / "ready.json"
    app = PracticeApp(ready_file=ready, resume_file=tmp_path / "resume.json")
    server, app = make_server(0, app)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://{HOST}:{server.server_address[1]}"
    try:
        status, body, _ = fetch(base + "/api/setup")
        data = json.loads(body)
        assert status == 200 and "map" in data and "updating" not in data
        updates.write_note(ready, {"id": "newer", "when": None})
        status, body, _ = fetch(base + "/api/setup")     # as when the page is refreshed
        assert status == 200 and json.loads(body) == {"updating": True}
        thread.join(timeout=5)
        assert not thread.is_alive() and app.restarting
    finally:
        server.server_close()
        app.close()


# --- games left unfinished ---------------------------------------------------

def test_leaving_a_hand_played_game_counts_as_a_loss(tmp_path):
    from risk_trainer.play import record

    game = PracticeGame(players=3, opponents=["turtle", "aggressor"], seed=3, save_dir=tmp_path)
    play_out(game, limit=4)
    assert game.concede() is None and game.conceded_to is None     # barely started: no result
    assert record.result(record.load(game.save_path)) is None
    while game.state.turn <= 6 and not game.state.is_over:
        play_out(game, limit=1)
    game.value = None                                              # judge by the board alone
    seat = game.concede()
    counts = game.state.territory_counts
    assert seat in (1, 2) and counts[seat] == max(counts[1], counts[2])
    saved = record.load(game.save_path)
    assert saved["conceded_to"] == seat and not saved["over"] and saved["winner"] is None
    assert record.result(saved) == seat
    assert PracticeGame.resume(game.save_path).conceded_to == seat

    won = PracticeGame(players=3, opponents=["turtle", "aggressor"], seed=3, save_dir=tmp_path)
    play_out(won)
    assert won.concede() is None                                   # a finished game stands
    assert record.result(record.load(won.save_path)) == won.state.winner
    watched = PracticeGame(players=3, opponents=["turtle", "aggressor", "steady"],
                           human_seat=None, seed=3)
    for _ in range(80):
        watched.step()
    assert watched.concede() is None                               # nobody to lose it


def test_dealing_a_new_game_concedes_the_one_in_progress(tmp_path):
    from risk_trainer.play import record

    app = PracticeApp(seed=5, save_dir=tmp_path)
    app.new({"players": 3, "opponents": ["turtle", "aggressor"]})
    first = app.game
    while first.state.turn <= 6 and not first.state.is_over:
        play_out(first, limit=1)
    app.new({"players": 3, "opponents": ["turtle", "aggressor"]})
    assert app.game is not first
    left = record.load(first.save_path)
    assert left["conceded_to"] in (1, 2) and record.result(left) == left["conceded_to"]
