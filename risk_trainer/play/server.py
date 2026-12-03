"""The practice board's web server: serves the page and runs one game.

It listens on this computer only (127.0.0.1), so nothing is reachable from
the network.  Standard library only.

    GET  /                 the page
    GET  /api/setup        the choices for a new game, and how to draw the map
    GET  /api/state        the current game (?since=N to get only newer events)
    POST /api/new          start a game: {"players", "opponents", "think_seconds", "card_mode"}
    POST /api/act          the person's move, e.g. {"kind": "place", "territory": 3, "armies": 5}
    POST /api/step         one move by the bot whose turn it is
"""
from __future__ import annotations

import json
import os
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Optional
from urllib.parse import parse_qs, urlparse

from ..engine.board import Board
from . import updates
from .session import DEFAULT_OPPONENTS, SEAT_CHOICES, ActionError, PracticeGame, board_map

WEB_DIR = Path(__file__).resolve().parent / "web"
CONTENT_TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
                 ".css": "text/css; charset=utf-8", ".svg": "image/svg+xml"}
HOST = "127.0.0.1"


class PracticeApp:
    """The one game being played, plus the answers to each request.  Kept
    apart from the HTTP plumbing so it can be tested directly."""

    def __init__(self, threads: Optional[int] = None, seed: Optional[int] = None,
                 save_dir: Optional[os.PathLike] = None,
                 ready_file: Optional[os.PathLike] = None,
                 resume_file: Optional[os.PathLike] = None,
                 resume: Optional[os.PathLike] = None):
        self.threads = threads
        self.save_dir = save_dir         # where games are written; None = not saved
        self.seed = seed                 # fixes the first game's deal and dice (for tests)
        self.game: Optional[PracticeGame] = None
        self.lock = threading.Lock()
        self._map = board_map(Board.classic())
        # Staying up to date (see updates.py).  `version` is what this process runs.
        self.version = updates.current_version()
        self.ready_file = ready_file     # where the minder says a newer version is ready
        self.resume_file = resume_file   # where this board says which game to carry on
        self.restarting = False          # set once this board has decided to hand over
        if resume:
            try:
                self.game = PracticeGame.resume(resume, threads=threads)
            except (OSError, ValueError, KeyError, ActionError) as err:
                print(f"Could not carry on the game in {resume}: {err}", flush=True)

    def update_ready(self) -> bool:
        """True when a newer version than the one running has been checked
        and is waiting to be started."""
        ready = updates.read_note(self.ready_file).get("id")
        return bool(ready) and ready != self.version["id"]

    def hand_over(self, keep_game: bool = True) -> bool:
        """If a newer version is ready, note which game it should carry on and
        mark this board as restarting.  Returns True if it is handing over."""
        if self.restarting:
            return True
        if not self.update_ready():
            return False
        with self.lock:
            path = self.game.save_path if (keep_game and self.game is not None) else None
            if self.resume_file:
                updates.write_note(self.resume_file, {"game": str(path) if path else None})
            self.restarting = True
        return True

    def idle(self) -> bool:
        """True when no game is under way, so a restart interrupts nothing."""
        return self.game is None or self.game.state.is_over

    def setup(self) -> dict:
        return {
            "map": self._map,
            "seats": SEAT_CHOICES,
            "defaults": {"players": 4, "opponents": list(DEFAULT_OPPONENTS),
                         "think_seconds": 1.0, "card_mode": "fixed"},
            "playing": self.game is not None,
            "version": self.version,
        }

    def state(self, since: int = 0) -> dict:
        with self.lock:
            if self.game is None:
                return {"playing": False}
            return {"playing": True, "update_ready": self.update_ready(),
                    **self.game.view(since)}

    def new(self, options: dict) -> dict:
        if not isinstance(options, dict):
            raise ActionError("the game options must be a group of named values")
        try:
            players = int(options.get("players", 4))
            think = float(options.get("think_seconds", 1.0))
        except (TypeError, ValueError):
            raise ActionError("players and thinking time must be numbers") from None
        opponents = options.get("opponents")
        if opponents is not None and not isinstance(opponents, list):
            raise ActionError("opponents must be a list")
        with self.lock:
            game = PracticeGame(players=players, opponents=opponents, think_seconds=think,
                                card_mode=str(options.get("card_mode", "fixed")),
                                seed=self.seed, threads=self.threads,
                                human_seat=None if options.get("watch") else 0,
                                save_dir=self.save_dir)
            self.seed = None
            if self.game is not None:
                self.game.concede()         # leaving a hand-played game unfinished is a loss
                self.game.close()
            self.game = game
            return {"playing": True, **game.view(0)}

    def act(self, action: dict, since: int = 0) -> dict:
        with self.lock:
            game = self._need_game()
            game.act(action)
            return {"playing": True, "update_ready": self.update_ready(), **game.view(since)}

    def step(self, since: int = 0) -> dict:
        with self.lock:
            game = self._need_game()
            game.step()
            return {"playing": True, "update_ready": self.update_ready(), **game.view(since)}

    def _need_game(self) -> PracticeGame:
        if self.game is None:
            raise ActionError("no game has been started")
        return self.game

    def close(self) -> None:
        with self.lock:
            if self.game is not None:
                self.game.close()
                self.game = None


def make_handler(app: PracticeApp):
    class Handler(BaseHTTPRequestHandler):
        server_version = "PracticeBoard/1"

        def log_message(self, *args) -> None:       # keep the terminal quiet
            pass

        def _send(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, data: dict, status: int = HTTPStatus.OK) -> None:
            self._send(status, json.dumps(data).encode("utf-8"), "application/json")

        def _since(self, query: dict, body: Optional[dict] = None) -> int:
            try:
                if body and "since" in body:
                    return max(0, int(body["since"]))
                return max(0, int(query.get("since", ["0"])[0]))
            except (TypeError, ValueError):
                return 0

        def _updating(self) -> None:
            """Tell the page a newer version is taking over, then stop this
            board so the minder can start it (see updates.py)."""
            self._json({"updating": True})
            threading.Thread(target=self.server.shutdown, daemon=True).start()

        def do_GET(self) -> None:
            url = urlparse(self.path)
            if url.path == "/api/setup":            # the page has just been opened or refreshed
                if app.hand_over():
                    return self._updating()
                return self._json(app.setup())
            if url.path == "/api/state":
                if app.idle() and app.hand_over():
                    return self._updating()
                return self._json(app.state(self._since(parse_qs(url.query))))
            name = "index.html" if url.path in ("/", "") else url.path.lstrip("/")
            target = (WEB_DIR / name).resolve()
            if WEB_DIR not in target.parents or not target.is_file() \
                    or target.suffix not in CONTENT_TYPES:
                return self._json({"error": "Not found."}, HTTPStatus.NOT_FOUND)
            self._send(HTTPStatus.OK, target.read_bytes(), CONTENT_TYPES[target.suffix])

        def do_POST(self) -> None:
            url = urlparse(self.path)
            # Only this page may post here: refuse requests sent by other web sites.
            origin = self.headers.get("Origin")
            if origin and urlparse(origin).hostname not in ("127.0.0.1", "localhost"):
                return self._json({"error": "Not allowed."}, HTTPStatus.FORBIDDEN)
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length) or b"{}") if length else {}
            except (ValueError, json.JSONDecodeError):
                return self._json({"error": "That request was not valid JSON."},
                                  HTTPStatus.BAD_REQUEST)
            if not isinstance(body, dict):
                return self._json({"error": "That request was not valid."}, HTTPStatus.BAD_REQUEST)
            since = self._since({}, body)
            try:
                if url.path == "/api/new":
                    if app.hand_over(keep_game=False):  # start the new game on the new version
                        return self._updating()
                    return self._json(app.new(body))
                if url.path == "/api/update":           # "load it now", asked for mid-game
                    if app.hand_over():
                        return self._updating()
                    return self._json(app.state(since))
                if url.path == "/api/act":
                    return self._json(app.act(body.get("action"), since))
                if url.path == "/api/step":
                    return self._json(app.step(since))
            except ActionError as err:
                return self._json({"error": str(err)}, HTTPStatus.BAD_REQUEST)
            self._json({"error": "Not found."}, HTTPStatus.NOT_FOUND)

    return Handler


def make_server(port: int = 8765, app: Optional[PracticeApp] = None,
                tries: int = 20) -> tuple[ThreadingHTTPServer, PracticeApp]:
    """A server on this computer only.  If the port is taken, the next free
    one is used (port 0 = let the system choose)."""
    app = app or PracticeApp()
    last: Optional[OSError] = None
    for candidate in ([0] if port == 0 else range(port, port + tries)):
        try:
            server = ThreadingHTTPServer((HOST, candidate), make_handler(app))
        except OSError as err:
            last = err
            continue
        server.daemon_threads = True
        return server, app
    raise OSError(f"no free port from {port} to {port + tries - 1}") from last
