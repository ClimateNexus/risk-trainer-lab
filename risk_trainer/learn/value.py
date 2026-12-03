"""The trained network in use: who is likely to win from a position.

    value = Value.load()                 # models/value.npz
    value.of_state(state)                # each seat's chance of winning, summing to 1

The network is trained with PyTorch (see model.py and train.py) but saved as
plain arrays in a single file, so using it needs only NumPy: the practice
board and the trainer can load it without PyTorch installed.

The file holds the layers' weights and a short description: the encoding's
size, the layer sizes, what it was trained on and how well it did.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional

import numpy as np

from ..engine.state import GameState
from .encoding import SEATS, Encoder

MODEL_FILE = Path(__file__).resolve().parents[2] / "models" / "value.npz"
ALIVE = 1               # index of "still alive" within a seat's features (see encoding.py)
_OFF = -1e9             # logit given to seats that cannot win: empty or eliminated


def alive_seats(x: np.ndarray, layout: dict, seat_features: int) -> np.ndarray:
    """Which relative seats are still in the game, read back from feature rows."""
    seats = x[:, layout["seats"]].reshape(len(x), SEATS, seat_features)
    return seats[:, :, ALIVE] > 0.5


_latest: dict = {}          # path -> (file's time stamp, the network read from it)


def latest(path: Optional[os.PathLike] = None) -> Optional["Value"]:
    """The network in the model file as it is right now, or None if there is
    no usable file.  The file is read again whenever it changes, so a freshly
    trained network is picked up without restarting anything."""
    path = Path(path) if path is not None else MODEL_FILE
    try:
        stamp = path.stat().st_mtime_ns
    except OSError:
        return None
    if _latest.get(path, (None, None))[0] != stamp:
        try:
            value = Value.load(path)
        except (OSError, ValueError, KeyError):
            value = None                # half-written or from another encoding: no estimate
        _latest[path] = (stamp, value)
    return _latest[path][1]


class Value:
    """A trained value network: feature rows in, win chances out."""

    def __init__(self, weights: list[tuple[np.ndarray, np.ndarray]], meta: Optional[dict] = None,
                 encoder: Optional[Encoder] = None):
        self.weights = [(np.asarray(w, np.float32), np.asarray(b, np.float32)) for w, b in weights]
        self.meta = dict(meta or {})
        if encoder is None:                 # tell the layouts apart by their size
            encoder = Encoder()
            for version in (2, 3):
                other = Encoder.version_of(version)
                if self.weights[0][0].shape[1] == other.size:
                    encoder = other
        self.encoder = encoder
        self.styles = self.encoder.styles   # True: it takes every seat's style as an input
        self.thinks = self.encoder.thinks   # True: ...and which seats look ahead
        self.version = self.encoder.version
        self._encoders: dict = {}           # one per set of rules met in of_state
        if self.weights[0][0].shape[1] != self.encoder.size:
            raise ValueError(f"this network reads {self.weights[0][0].shape[1]} numbers per "
                             f"position but the encoding gives {self.encoder.size}")

    # --- files -------------------------------------------------------------------

    def save(self, path: Optional[os.PathLike] = None) -> Path:
        path = Path(path) if path is not None else MODEL_FILE
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {"meta": np.array(json.dumps(self.meta))}
        for i, (w, b) in enumerate(self.weights):
            arrays[f"w{i}"] = w
            arrays[f"b{i}"] = b
        partial = path.with_name(path.name + ".part.npz")
        np.savez_compressed(partial, **arrays)
        os.replace(partial, path)
        return path

    @classmethod
    def load(cls, path: Optional[os.PathLike] = None) -> "Value":
        path = Path(path) if path is not None else MODEL_FILE
        with np.load(path) as data:
            meta = json.loads(str(data["meta"]))
            layers = len([name for name in data.files if name.startswith("w")])
            weights = [(data[f"w{i}"], data[f"b{i}"]) for i in range(layers)]
        return cls(weights, meta)

    @staticmethod
    def available(path: Optional[os.PathLike] = None) -> bool:
        return (Path(path) if path is not None else MODEL_FILE).exists()

    # --- predictions ---------------------------------------------------------------

    def chances(self, x: np.ndarray) -> np.ndarray:
        """Win chances by relative seat (batch x 6) for feature rows `x`.
        Seats that are empty or eliminated get exactly 0; each row sums to 1."""
        x = np.asarray(x, np.float32)
        h = x
        for w, b in self.weights[:-1]:
            h = np.maximum(h @ w.T + b, 0.0)
        w, b = self.weights[-1]
        logits = h @ w.T + b
        live = alive_seats(x, self.encoder.layout, self.encoder.seat_features)
        logits = np.where(live, logits, _OFF)
        logits -= logits.max(axis=1, keepdims=True)
        p = np.exp(logits) * live
        return p / p.sum(axis=1, keepdims=True)

    def of_state(self, state: GameState, me: Optional[int] = None, dials=None,
                 thinks=None) -> np.ndarray:
        """Each seat's chance of winning from this position, as `me` sees it
        (default: the player to move).  Uses only what that player can see.
        `dials` (6 x N_DIALS by seat, NaN = not known) tells a styles network
        who is playing; without them it treats every style as unknown."""
        players = state.rules.settings.players
        if state.is_over:
            out = np.zeros(players)
            out[state.winner] = 1.0
            return out
        me = state.current_player if me is None else int(me)
        if not state.is_alive(me):
            me = state.current_player
        key = id(state.rules)
        if key not in self._encoders:
            self._encoders[key] = Encoder.version_of(self.version, state.rules)
        relative = self.chances(
            self._encoders[key].encode(state.s, players, me, dials, thinks))[0]
        out = np.zeros(players)
        for seat in range(players):
            out[(me + seat) % players] = relative[seat]
        return out
