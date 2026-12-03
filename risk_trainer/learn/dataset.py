"""Training data on disk: folders of labelled positions, and batches from them.

    data = Dataset("training_data")
    data.add(games)                       # a selfplay.Games batch -> one more shard file
    for x, win, place in data.batches("train", batch_size=4096):
        ...                               # feature rows and what to predict

A dataset is a folder of "shards" (compressed .npz files, a few thousand
games each) and a small ``manifest.json`` listing them.  A shard stores the
engine's raw positions, not feature rows, so the encoding can be changed
later without playing the games again.

Games are divided into a training part and a validation part by game, never
by position: every position of a game lands on the same side, so the
validation score is not flattered by near-copies of training positions.

Practice-board games (``saved_games/``) convert to the same form with
``practice_games``; ``Dataset.set_practice`` keeps them in one shard of
their own that is rewritten each time.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Iterable, Iterator, Mapping, Optional, Sequence

import numpy as np

from ..bots import PRESETS
from ..bots import persona_kernel as pk
from ..engine import kernel as k
from .encoding import Encoder, targets
from .selfplay import SOURCE_NAMES, SOURCE_PRACTICE, Games, compact, concat

FORMAT = 1
PRACTICE_FILE = "practice.npz"
_GOLDEN = np.uint64(0x9E3779B97F4A7C15)
_MIX = np.uint64(0xBF58476D1CE4E5B9)


def default_dir() -> Path:
    """Where training data is kept: the project's ``training_data`` folder,
    or the folder named by the RISK_TRAINER_DATA setting."""
    named = os.environ.get("RISK_TRAINER_DATA")
    return Path(named) if named else Path(__file__).resolve().parents[2] / "training_data"


def save_games(path: os.PathLike, games: Games) -> None:
    """Write a batch to one compressed file (whole, or not at all)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    with open(partial, "wb") as out:
        np.savez_compressed(out, **games.arrays())
    os.replace(partial, path)


def load_games(path: os.PathLike) -> Games:
    with np.load(path) as data:           # older files have no "looked ahead" flags: nobody did
        return Games(**{name: data[name] for name in Games.FIELDS if name in data.files})


def validation_games(games: Games, fraction: float, seed: int = 0) -> np.ndarray:
    """True for the games that belong to the validation part.  The choice
    depends only on the game itself (its seed, size and source), so it is the
    same every time and a game can never be on both sides."""
    with np.errstate(over="ignore"):
        x = games.g_seed.astype(np.uint64) * _GOLDEN
        x ^= (games.g_players.astype(np.uint64) << np.uint64(8)) \
            ^ games.g_source.astype(np.uint64) ^ (np.uint64(seed) << np.uint64(16))
        x = (x ^ (x >> np.uint64(30))) * _MIX
        x ^= x >> np.uint64(31)
    return (x >> np.uint64(11)).astype(np.float64) / float(1 << 53) < fraction


class Dataset:
    """A folder of shards.  Created empty if it does not exist yet.

    `card_mode` and `max_turns` describe how the self-play games were made;
    they are fixed when the first shard is added and checked after that.
    """

    def __init__(self, folder: Optional[os.PathLike] = None):
        self.folder = Path(folder) if folder is not None else default_dir()
        self._manifest_path = self.folder / "manifest.json"
        if self._manifest_path.exists():
            self.manifest = json.loads(self._manifest_path.read_text())
            if self.manifest.get("format") != FORMAT:
                raise ValueError(f"{self.folder}: not a dataset this version can read")
        else:
            self.manifest = {"format": FORMAT, "state_size": None, "settings": {},
                             "next_seed": None, "shards": []}

    # --- what is there -------------------------------------------------------

    @property
    def shards(self) -> list[dict]:
        return self.manifest["shards"]

    @property
    def games(self) -> int:
        return sum(s["games"] for s in self.shards)

    @property
    def samples(self) -> int:
        return sum(s["samples"] for s in self.shards)

    def bytes_on_disk(self) -> int:
        return sum((self.folder / s["file"]).stat().st_size for s in self.shards)

    def load(self, index: int) -> Games:
        return load_games(self.folder / self.shards[index]["file"])

    # --- adding to it --------------------------------------------------------

    def _save_manifest(self) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        partial = self._manifest_path.with_name("manifest.json.part")
        partial.write_text(json.dumps(self.manifest, indent=1))
        os.replace(partial, self._manifest_path)

    def _entry(self, name: str, games: Games) -> dict:
        size = int(games.raw.shape[1])
        if self.manifest["state_size"] not in (None, size):
            raise ValueError("these positions are for a different map than the dataset's")
        self.manifest["state_size"] = size
        sources = sorted({SOURCE_NAMES[int(s)] for s in np.unique(games.g_source)})
        if not sources:
            sources = ["selfplay"]
        return {"file": name, "games": games.games, "samples": games.samples,
                "finished": int((games.g_winner >= 0).sum()),
                "players": sorted(int(p) for p in np.unique(games.g_players)),
                "source": "+".join(sources)}

    def check_settings(self, **settings) -> None:
        """Remember how the games are made, or refuse to mix two ways."""
        known = self.manifest["settings"]
        for name, value in settings.items():
            if known.setdefault(name, value) != value:
                raise ValueError(f"this dataset was made with {name} = {known[name]!r}, "
                                 f"not {value!r}; use another folder")

    def add(self, games: Games, next_seed: Optional[int] = None) -> Path:
        """Store a batch as the next numbered shard.  `next_seed` records
        where a later run should carry on so that no game is played twice."""
        number = 1 + max((int(s["file"][6:12]) for s in self.shards
                          if s["file"].startswith("shard-")), default=-1)
        name = f"shard-{number:06d}.npz"
        entry = self._entry(name, games)
        save_games(self.folder / name, games)
        self.shards.append(entry)
        if next_seed is not None:
            self.manifest["next_seed"] = int(next_seed)
        self._save_manifest()
        return self.folder / name

    def set_practice(self, games: Optional[Games]) -> None:
        """Replace the shard of practice-board games (None or empty removes it)."""
        self.manifest["shards"] = [s for s in self.shards if s["file"] != PRACTICE_FILE]
        if games is not None and games.games:
            entry = self._entry(PRACTICE_FILE, games)
            save_games(self.folder / PRACTICE_FILE, games)
            self.shards.append(entry)
        elif (self.folder / PRACTICE_FILE).exists():
            (self.folder / PRACTICE_FILE).unlink()
        self._save_manifest()

    # --- reading it for training ---------------------------------------------

    def batches(self, part: str = "train", batch_size: int = 4096, *,
                validation: float = 0.1, split_seed: int = 0, views: str = "alive",
                shuffle: bool = True, seed: int = 0, encoder: Optional[Encoder] = None,
                sources: Optional[Sequence[int]] = None, style_mask: float = 0.0,
                ) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Yield (features, win, place) batches; see encoding.py for all three.

        part        "train", "validation" or "all"
        views       "alive": each position once from every surviving player's
                    point of view; "mover": only the player to move; "human":
                    only the person's seat (practice games)
        shuffle     mix the shards' order and the rows inside each shard
        sources     keep only games from these sources (see selfplay.SOURCE_*)
        style_mask  for a styles encoder: the chance that a seat's style is
                    hidden from the network in a row (and, half as often, that
                    every seat's is), so it also learns to judge positions
                    without knowing who is playing.  1 hides them all.
        Only games with a known winner are used.  The last batch of a shard
        may be short.
        """
        if part not in ("train", "validation", "all"):
            raise ValueError("part must be 'train', 'validation' or 'all'")
        if views not in ("alive", "mover", "human"):
            raise ValueError("views must be 'alive', 'mover' or 'human'")
        encoder = encoder or Encoder()
        rng = np.random.default_rng(seed)
        order = rng.permutation(len(self.shards)) if shuffle else np.arange(len(self.shards))
        for index in order:
            games = self.load(int(index))
            rows, me = _views(games, part, validation, split_seed, views, sources)
            if shuffle:
                mix = rng.permutation(len(rows))
                rows, me = rows[mix], me[mix]
            for lo in range(0, len(rows), batch_size):
                r, m = rows[lo: lo + batch_size], me[lo: lo + batch_size]
                g = games.game[r]
                players = games.g_players[g]
                if encoder.styles:
                    dials = games.g_dials[g].astype(np.float32)
                    if style_mask > 0:
                        hide = rng.random(dials.shape[:2]) < style_mask
                        hide |= (rng.random(len(dials)) < style_mask / 2)[:, None]
                        dials[hide] = np.nan
                    x = encoder.encode(games.raw[r], players, m, dials,
                                       games.g_thinks[g] if encoder.thinks else None)
                else:
                    x = encoder.encode(games.raw[r], players, m)
                win, place = targets(games.g_winner[g], games.g_placings[g], players, m)
                yield x, win, place

    def count(self, part: str = "train", **options) -> int:
        """How many rows ``batches`` would yield in total (reads every shard)."""
        options = {name: options[name] for name in ("validation", "split_seed", "views", "sources")
                   if name in options}
        return sum(len(_views(self.load(i), part, options.get("validation", 0.1),
                              options.get("split_seed", 0), options.get("views", "alive"),
                              options.get("sources"))[0])
                   for i in range(len(self.shards)))


def _views(games: Games, part: str, validation: float, split_seed: int, views: str,
           sources: Optional[Sequence[int]]) -> tuple[np.ndarray, np.ndarray]:
    """The (position row, point-of-view seat) pairs a shard contributes."""
    use = games.g_winner >= 0
    if part != "all":
        held_out = validation_games(games, validation, split_seed)
        use &= held_out if part == "validation" else ~held_out
    if sources is not None:
        use &= np.isin(games.g_source, np.asarray(list(sources)))
    rows = np.flatnonzero(use[games.game])
    if views == "mover":
        return rows, games.mover[rows].astype(np.int64)
    if views == "human":
        seat = games.g_human[games.game[rows]].astype(np.int64)
        return rows[seat >= 0], seat[seat >= 0]
    owned = games.raw[rows, k.S_TERR: k.S_TERR + k.MAX_PLAYERS] > 0     # row x seat
    which, seat = np.nonzero(owned)
    return rows[which], seat.astype(np.int64)


# ===========================================================================
# Practice-board games
# ===========================================================================

def practice_games(paths: Optional[Iterable[os.PathLike]] = None,
                   results: Optional[Mapping[str, int]] = None) -> Optional[Games]:
    """Saved practice games (default: everything in ``saved_games/``) as a
    batch: the position at the start of every turn of every game, labelled
    with the result and marked with the person's seat.

    A hand-played game that was left unfinished counts as the person's loss
    to the seat it was conceded to (see play/record.py).  Any other game not
    played to the end is left out unless `results` names its winner: a mapping
    from the file's name (or its seed, as text) to the winning seat.  The
    seats still in at that point get no placing, only the winner does.
    Returns None when there is nothing to convert.
    """
    from ..play import record       # here, not at the top: play/ pulls in the whole trainer

    paths = [Path(p) for p in (paths if paths is not None else record.saved_games())]
    results = dict(results or {})
    parts = []
    for path in paths:
        saved = record.load(path)
        players = len(saved["seats"])
        winner = saved["winner"] if saved["over"] else None
        placings = np.full(k.MAX_PLAYERS, -1, np.int8)
        placings[:players] = saved["places"]
        if winner is None:
            claimed = results.get(path.name, results.get(str(saved["seed"])))
            if claimed is None:
                claimed = saved.get("conceded_to")
            if claimed is None:
                continue
            winner = int(claimed)
            if not 0 <= winner < players or (0 < placings[winner] != 1):
                raise ValueError(f"{path.name}: seat {winner} cannot be the winner")
            placings[winner] = 1
        rows = []
        turn_seen = -1
        last = None
        for state, move in record.replay(saved):
            last = state
            if state.turn != turn_seen:
                turn_seen = state.turn
                rows.append(state.s.copy())
        if not rows:
            continue
        raw = compact(np.stack(rows))
        dials = np.full((k.MAX_PLAYERS, pk.N_DIALS), np.nan, np.float32)
        for seat, kind in enumerate(saved["seats"]):
            base = "steady" if kind == "trainer" else kind.removeprefix("smart_")
            if base in PRESETS:                 # a thinker's dials are its base style's
                dials[seat] = PRESETS[base].dials
        human = saved["human"]
        thinks = np.zeros(k.MAX_PLAYERS, np.int8)       # a person, the trainer, a smart seat
        for seat, kind in enumerate(saved["seats"]):
            thinks[seat] = kind in ("you", "trainer") or kind.startswith("smart_")
        parts.append(Games(
            raw=raw,
            game=np.zeros(len(raw), np.int32),
            mover=raw[:, k.S_CUR].astype(np.int8),
            g_seed=np.array([saved["seed"]], np.int64),
            g_players=np.array([players], np.int8),
            g_winner=np.array([winner], np.int8),
            g_placings=placings[None],
            g_dials=dials[None],
            g_turns=np.array([last.turn], np.int32),
            g_source=np.array([SOURCE_PRACTICE], np.int8),
            g_human=np.array([-1 if human is None else human], np.int8),
            g_thinks=thinks[None],
        ))
    return concat(parts) if parts else None
