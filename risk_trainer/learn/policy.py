"""The style network: the trainer's second network.

The value network (value.py) judges a position.  This one says how to play
it: given a position from the mover's point of view, it gives a weight to
every row of a fixed table of persona styles, and the dials to play with are
the weighted mix.  The trainer uses it for the players it imagines looking
ahead (itself above all): inside an imagined game their style follows the
position turn by turn instead of staying fixed (``MonteCarloBot(policy=...)``).

It learns from the trainer's own searched moves (learn/decisions.py): the
styles that would have made the moves the search chose get the weight.

    policy = Policy.load("models/policy.npz")
    policy.dials(state)             # six dials for the player to move
    policy.weights_for(x)           # batch x styles, for feature rows x (layout version 1)

A saved policy is one small ``.npz`` file holding the layers, the style table
and a note of how it was trained.  Nothing here needs PyTorch.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional

import numpy as np

from ..bots.persona_kernel import N_DIALS
from ..engine.state import GameState
from .encoding import Encoder
from .value import MODEL_FILE

POLICY_FILE = MODEL_FILE.with_name("policy.npz")


class Policy:
    """A trained style network: layers as (weights, biases) pairs, the table
    of styles its outputs refer to, and how it was made."""

    def __init__(self, weights: list[tuple[np.ndarray, np.ndarray]], styles: np.ndarray,
                 meta: Optional[dict] = None):
        self.weights = [(np.asarray(w, np.float32), np.asarray(b, np.float32)) for w, b in weights]
        self.styles = np.ascontiguousarray(styles, np.float64).reshape(-1, N_DIALS)
        self.meta = dict(meta or {})
        self.encoder = Encoder()                # layout version 1: the board only
        if self.weights[0][0].shape[1] != self.encoder.size:
            raise ValueError(f"this style network reads {self.weights[0][0].shape[1]} numbers "
                             f"per position, the encoder gives {self.encoder.size}")
        if self.weights[-1][0].shape[0] != len(self.styles):
            raise ValueError("the style network's outputs and its style table differ in number")
        self._encoders: dict = {}

    # --- files ---------------------------------------------------------------------

    def save(self, path: Optional[os.PathLike] = None) -> Path:
        path = Path(path) if path is not None else POLICY_FILE
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {"meta": np.array(json.dumps(self.meta)), "styles": self.styles}
        for i, (w, b) in enumerate(self.weights):
            arrays[f"w{i}"] = w
            arrays[f"b{i}"] = b
        partial = path.with_name(path.name + ".part.npz")
        np.savez_compressed(partial, **arrays)
        os.replace(partial, path)
        return path

    @classmethod
    def load(cls, path: Optional[os.PathLike] = None) -> "Policy":
        path = Path(path) if path is not None else POLICY_FILE
        with np.load(path) as data:
            meta = json.loads(str(data["meta"]))
            layers = sum(1 for name in data.files if name.startswith("w"))
            weights = [(data[f"w{i}"], data[f"b{i}"]) for i in range(layers)]
            return cls(weights, data["styles"], meta)

    # --- answers -------------------------------------------------------------------

    def weights_for(self, x: np.ndarray) -> np.ndarray:
        """The weight on each table style (batch x styles, rows sum to 1) for
        feature rows `x` (layout version 1, seen by the player to move)."""
        h = np.asarray(x, np.float32)
        for w, b in self.weights[:-1]:
            h = np.maximum(h @ w.T + b, 0.0)
        w, b = self.weights[-1]
        logits = (h @ w.T + b).astype(np.float64)
        logits -= logits.max(axis=1, keepdims=True)
        p = np.exp(logits)
        return p / p.sum(axis=1, keepdims=True)

    def scores_for(self, x: np.ndarray) -> np.ndarray:
        """The network's raw score for each table style (batch x styles)."""
        h = np.asarray(x, np.float32)
        for w, b in self.weights[:-1]:
            h = np.maximum(h @ w.T + b, 0.0)
        w, b = self.weights[-1]
        return (h @ w.T + b).astype(np.float64)

    def dials_for(self, x: np.ndarray, mode: Optional[str] = None) -> np.ndarray:
        """The dials to play with (batch x N_DIALS) for feature rows `x`:
        the weighted mix of the styles ("mix") or the top-scoring one ("best").
        The default is the way this network was trained to be used."""
        mode = mode or self.meta.get("mode", "mix")
        if mode == "best":
            return self.styles[self.scores_for(x).argmax(axis=1)]
        return self.weights_for(x) @ self.styles

    def dials(self, state: GameState, me: Optional[int] = None,
              mode: Optional[str] = None) -> np.ndarray:
        """The dials for player `me` (default: the player to move) in `state`."""
        me = state.current_player if me is None else int(me)
        key = id(state.rules)
        if key not in self._encoders:
            self._encoders[key] = Encoder(state.rules)
        x = self._encoders[key].encode(state.s, state.rules.settings.players, me)
        return self.dials_for(x, mode)[0]
