"""Start the practice board and open it in the browser.

    python -m risk_trainer.play [--port 8765] [--no-browser] [--no-save] [--no-update]

Every game is saved move by move in the project's saved_games folder, so the
trainer can study it later.  The board keeps itself on the latest version of
the project: when a new one is ready it restarts itself at the next safe
moment and carries the same game on (see updates.py).  Stop the board with
Ctrl+C in this window.
"""
from __future__ import annotations

import argparse
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import webbrowser
from pathlib import Path

from . import updates
from .record import default_dir
from .server import HOST, PracticeApp, make_server
from .session import warm_up


def parse() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8765)))
    ap.add_argument("--no-browser", action="store_true", help="do not open the page automatically")
    ap.add_argument("--threads", type=int, default=None,
                    help="CPU cores for the trainer's search (default: all)")
    ap.add_argument("--no-save", action="store_true", help="do not keep a file of each game")
    ap.add_argument("--no-update", action="store_true",
                    help="do not move to new versions while running")
    ap.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--resume", default=None, help=argparse.SUPPRESS)
    return ap.parse_args()


def serve(args: argparse.Namespace, announce: bool) -> int:
    """Run the board itself until it is stopped or asks to be restarted."""
    save_dir = None if args.no_save else default_dir()
    if announce:
        print("Getting ready (the first start after an update takes up to a minute)...", flush=True)
    warm_up()
    app = PracticeApp(threads=args.threads, save_dir=save_dir,
                      ready_file=os.environ.get(updates.READY_FILE_ENV),
                      resume_file=os.environ.get(updates.RESUME_FILE_ENV),
                      resume=args.resume)
    server, app = make_server(args.port, app, tries=1 if args.child else 20)
    url = f"http://{HOST}:{server.server_address[1]}/"
    if announce:
        print(f"Practice board running at {url}")
        if save_dir is not None:
            print(f"Each game is saved in {save_dir}")
        print("Leave this window open while you play.  Press Ctrl+C here to stop.", flush=True)
        if not args.no_browser:
            threading.Timer(0.4, webbrowser.open, args=(url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        if not args.child:
            print("\nStopped.")
    finally:
        server.server_close()
        app.close()
    return updates.RESTART if app.restarting else 0


def free_port(first: int, tries: int = 20) -> int:
    for port in range(first, first + tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                probe.bind((HOST, port))
            except OSError:
                continue
            return port
    raise OSError(f"no free port from {first} to {first + tries - 1}")


def _answers(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(0.2)
        return probe.connect_ex((HOST, port)) == 0


def mind(args: argparse.Namespace) -> int:
    """Run the board as a child process and keep it on the latest version."""
    port = free_port(args.port)
    notes = Path(tempfile.mkdtemp(prefix="risk-board-"))
    ready_file, resume_file = notes / "ready.json", notes / "resume.json"
    env = dict(os.environ, **{updates.READY_FILE_ENV: str(ready_file),
                              updates.RESUME_FILE_ENV: str(resume_file)})
    base = [sys.executable, "-m", "risk_trainer.play", "--child", "--port", str(port)]
    base += ["--no-save"] if args.no_save else []
    base += ["--threads", str(args.threads)] if args.threads else []

    running = updates.current_version()
    stop = threading.Event()

    def watch() -> None:
        """Look for a new version; check it starts; leave the 'ready' note."""
        checked = running["id"]
        while not stop.wait(4.0):
            found = updates.current_version()
            if not found["id"] or found["id"] == checked:
                continue
            ok, problem = updates.starts_cleanly()
            if stop.is_set():
                return
            if updates.current_version()["id"] != found["id"]:
                continue                        # it moved on while being checked: look again
            checked = found["id"]
            if ok:
                updates.write_note(ready_file, found)
                print(f"A newer {updates.describe(found)} is ready; "
                      "the board will move to it at the next safe moment.", flush=True)
            else:
                print(f"A newer {updates.describe(found)} did not start cleanly ({problem}); "
                      "staying on the current one.", flush=True)

    url = f"http://{HOST}:{port}/"
    print("Getting ready (the first start after an update takes up to a minute)...", flush=True)
    child = subprocess.Popen(base, cwd=updates.PROJECT, env=env)
    threading.Thread(target=watch, daemon=True).start()
    announced = False
    resume = None               # the saved game the next child should carry on
    moved = None                # when the board last moved to a new version
    try:
        while True:
            while child.poll() is None:
                if not announced and _answers(port):
                    announced = True
                    print(f"Practice board running at {url}  ({updates.describe(running)})")
                    if not args.no_save:
                        print(f"Each game is saved in {default_dir()}")
                    print("It keeps itself up to date.  Leave this window open while you play; "
                          "press Ctrl+C here to stop.", flush=True)
                    if not args.no_browser:
                        webbrowser.open(url)
                time.sleep(0.3)
            if child.returncode == updates.RESTART:
                resume = updates.read_note(resume_file).get("game")
                moved = time.monotonic()
            elif child.returncode != 0 and moved is not None and time.monotonic() - moved < 120:
                # The version it just moved to fell over.  Its game is still on
                # disk: wait for the next version and carry on with that.
                print(f"That version stopped with an error (code {child.returncode}); "
                      "waiting for the next one...", flush=True)
                failed = running["id"]
                while updates.read_note(ready_file).get("id") in (None, failed):
                    time.sleep(2.0)
            else:
                return child.returncode
            # The note has done its job.  Leaving it would send the new board
            # straight back here if the project has moved on again meanwhile.
            ready_file.unlink(missing_ok=True)
            running = updates.current_version()
            print(f"Moving to {updates.describe(running)}...", flush=True)
            child = subprocess.Popen(base + (["--resume", resume] if resume else []),
                                     cwd=updates.PROJECT, env=env)
    except KeyboardInterrupt:
        print("\nStopped.")
        return 0
    finally:
        stop.set()
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()
        for note in (ready_file, resume_file):
            note.unlink(missing_ok=True)
        try:
            notes.rmdir()
        except OSError:
            pass


def main() -> None:
    args = parse()
    if args.child:
        sys.exit(serve(args, announce=False))
    if args.no_update:
        sys.exit(serve(args, announce=True))
    sys.exit(mind(args))


if __name__ == "__main__":
    main()
