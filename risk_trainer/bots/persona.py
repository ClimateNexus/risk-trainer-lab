"""Human-like opponents: one bot whose character is set by six dials.

    from risk_trainer.bots import PersonaBot, PRESETS, random_persona, persona_games

    bots = [PersonaBot(PRESETS["turtle"], seed=p) for p in range(5)]
    result = play_game(rules, bots, seed=1)

    games = persona_games(rules, ["aggressor", "turtle", "spiteful", "random", "random"], 2000)
    print(games.win_rates())

The decisions themselves are compiled code in ``persona_kernel.py``.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, fields
from typing import Optional, Sequence, Union

import numpy as np

from ..engine import kernel as k
from ..engine.state import GameState, Move, Ruleset
from . import persona_kernel as pk

DIAL_NAMES = ("aggression", "caution", "continent_focus", "spite", "opportunism", "card_hoarding")
STAT_NAMES = (
    "turns", "attacks", "attack_turns", "captures", "armies_lost", "armies_killed",
    "provoked_turns", "retaliations", "long_shots", "continent_turns", "turns_with_continent",
    "trades", "cards_at_trade", "kills", "attacks_on_weakest", "armies_kept_back",
    "choice_attacks",
)
assert len(DIAL_NAMES) == pk.N_DIALS and len(STAT_NAMES) == pk.N_STATS


@dataclass(frozen=True)
class Persona:
    """A character.  Every dial runs from 0 (not at all) to 1 (as much as possible)."""
    name: str = "balanced"
    aggression: float = 0.5        # how readily it attacks
    caution: float = 0.5           # how much it keeps back to defend borders
    continent_focus: float = 0.5   # how hard it chases and holds whole continents
    spite: float = 0.5             # how strongly it retaliates against whoever attacked it
    opportunism: float = 0.5       # how keenly it goes after weak or nearly-dead players
    card_hoarding: float = 0.5     # how long it sits on cards before trading

    def __post_init__(self) -> None:
        for dial in DIAL_NAMES:
            value = getattr(self, dial)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{dial} must be between 0 and 1, got {value}")

    @property
    def dials(self) -> np.ndarray:
        """The dials as the array the compiled code reads."""
        return np.array([getattr(self, dial) for dial in DIAL_NAMES], np.float64)

    @classmethod
    def from_dials(cls, dials: Sequence[float], name: str = "custom") -> "Persona":
        return cls(name, *(float(x) for x in dials))

    def describe(self) -> str:
        return f"{self.name}: " + ", ".join(
            f"{dial.replace('_', ' ')} {getattr(self, dial):.2f}" for dial in DIAL_NAMES)


PRESETS = {
    p.name: p for p in (
        Persona("balanced"),
        Persona("aggressor", aggression=0.90, caution=0.15, continent_focus=0.30,
                spite=0.30, opportunism=0.50, card_hoarding=0.20),
        Persona("turtle", aggression=0.10, caution=0.95, continent_focus=0.40,
                spite=0.15, opportunism=0.15, card_hoarding=0.85),
        Persona("continent_grabber", aggression=0.50, caution=0.50, continent_focus=0.95,
                spite=0.20, opportunism=0.30, card_hoarding=0.50),
        Persona("spiteful", aggression=0.50, caution=0.35, continent_focus=0.40,
                spite=0.95, opportunism=0.30, card_hoarding=0.40),
        Persona("opportunist", aggression=0.55, caution=0.40, continent_focus=0.35,
                spite=0.15, opportunism=0.95, card_hoarding=0.60),
        # The strongest fixed style found against random personas; the trainer's base style.
        Persona("steady", aggression=0.25, caution=0.72, continent_focus=0.62,
                spite=0.15, opportunism=0.10, card_hoarding=0.15),
    )
}
assert [f.name for f in fields(Persona)][1:] == list(DIAL_NAMES)


def random_persona(seed: Union[int, np.random.Generator, None] = None,
                   name: str = "random") -> Persona:
    """A persona with every dial drawn at random between 0 and 1."""
    rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
    return Persona.from_dials(rng.random(pk.N_DIALS), name)


def as_persona(who: Union[Persona, str]) -> Persona:
    """A Persona from a Persona or a preset name."""
    if isinstance(who, Persona):
        return who
    try:
        return PRESETS[who]
    except KeyError:
        raise KeyError(f"unknown persona {who!r}; presets are {', '.join(PRESETS)}") from None


def bot_rng(seed: int) -> np.ndarray:
    """The bots' random number generator for game `seed`, as ``persona_games`` seeds it."""
    rng = np.zeros(1, np.uint64)
    pk.seed_bot_rng(rng, int(seed) & ((1 << 63) - 1))
    return rng


class PersonaBot:
    """Plays one persona through the Python API (``choose(state) -> Move``).

    Grudges live in the game state, which records every attack as moves are
    applied, so the bot itself remembers nothing between calls.  Bots that
    share one ``rng`` made by ``bot_rng(seed)`` play exactly the game the
    compiled ``persona_games`` plays for that seed.
    """

    def __init__(self, persona: Union[Persona, str] = "balanced", seed: int = 0,
                 rng: Optional[np.ndarray] = None):
        self.persona = as_persona(persona)
        self.name = self.persona.name
        self.dials = self.persona.dials
        self.rng = rng if rng is not None else bot_rng(seed)
        self._mv = np.zeros(4, np.int32)
        self._w: Optional[np.ndarray] = None

    def choose(self, state: GameState) -> Move:
        table = state.rules.table
        if self._w is None or self._w.size != pk.workspace_size(table):
            self._w = np.zeros(pk.workspace_size(table), np.int32)
        pk.persona_move(table, state.s, self.rng, self.dials, state.mem, self._w, self._mv)
        return Move(*self._mv.tolist())


# ===========================================================================
# Many games at once
# ===========================================================================

@dataclass
class PersonaGames:
    """Results of ``persona_games``.  Arrays have one row per game; the
    per-player ones have one column per seat."""
    lineup: list                 # the entries that were seated: Persona, or "random"
    seed: int
    max_turns: int
    winners: np.ndarray          # winning seat, -1 if the turn limit was reached
    turns: np.ndarray
    moves: np.ndarray            # negative = a checked game failed
    ranks: np.ndarray            # final placing per seat (1 = winner, 0 = still in at the limit)
    entry: np.ndarray            # which lineup entry sat in each seat
    dials: np.ndarray            # the dials each seat played with
    stats: np.ndarray            # behaviour counts per seat (columns: STAT_NAMES); may be empty

    @property
    def games(self) -> int:
        return len(self.winners)

    @property
    def finished(self) -> np.ndarray:
        return self.winners >= 0

    @property
    def names(self) -> list[str]:
        return [e if isinstance(e, str) else e.name for e in self.lineup]

    def wins(self) -> np.ndarray:
        """Games won by each lineup entry."""
        done = self.finished
        winner_entry = self.entry[done, self.winners[done]]
        return np.bincount(winner_entry, minlength=len(self.lineup))

    def win_rates(self) -> np.ndarray:
        """Share of finished games won by each lineup entry."""
        return self.wins() / max(1, int(self.finished.sum()))

    def mean_rank(self) -> np.ndarray:
        """Average final placing of each lineup entry over finished games."""
        done = self.finished
        total = np.zeros(len(self.lineup))
        np.add.at(total, self.entry[done], self.ranks[done])
        return total / max(1, int(done.sum()))

    def stat_totals(self) -> np.ndarray:
        """Behaviour counts summed per lineup entry (entries x N_STATS)."""
        total = np.zeros((len(self.lineup), pk.N_STATS), np.int64)
        if self.stats.shape[0]:
            np.add.at(total, self.entry, self.stats)
        return total


def persona_games(
    rules: Ruleset,
    lineup: Sequence[Union[Persona, str]],
    games: int,
    first_seed: int = 0,
    max_turns: int = 3000,
    check: bool = False,
    threads: int = 1,
    shuffle_seats: bool = True,
    stats: bool = True,
) -> PersonaGames:
    """Play many games between personas, entirely in compiled code.

    `lineup` has one entry per player: a Persona, a preset name, or
    ``"random"`` for a fresh random persona every game.  Seats are shuffled
    each game unless `shuffle_seats` is off, so no entry gains from turn
    order.  Game i uses seed first_seed + i whatever the thread count.
    """
    players = rules.settings.players
    if len(lineup) != players:
        raise ValueError(f"need {players} lineup entries, got {len(lineup)}")
    entries = [e if e == "random" else as_persona(e) for e in lineup]

    setup = np.random.default_rng([int(first_seed) & ((1 << 63) - 1), 0x5EA7])
    by_entry = np.empty((games, players, pk.N_DIALS), np.float64)
    for i, e in enumerate(entries):
        by_entry[:, i] = setup.random((games, pk.N_DIALS)) if isinstance(e, str) else e.dials
    entry = np.tile(np.arange(players, dtype=np.int32), (games, 1))
    if shuffle_seats:
        entry = setup.permuted(entry, axis=1)
    dials = np.ascontiguousarray(np.take_along_axis(by_entry, entry[:, :, None], axis=1))

    winners = np.full(games, -1, np.int32)
    turns = np.zeros(games, np.int32)
    moves = np.zeros(games, np.int64)
    ranks = np.zeros((games, players), np.int32)
    counts = np.zeros((games if stats else 0, players, pk.N_STATS), np.int32)

    def run(lo: int, hi: int) -> None:
        pk.persona_games(rules.table, int(first_seed) + lo, max_turns, check, dials[lo:hi],
                         winners[lo:hi], turns[lo:hi], moves[lo:hi], ranks[lo:hi], counts[lo:hi])

    threads = max(1, min(threads, games))
    if threads == 1:
        run(0, games)
    else:
        # Chunks of at least two games: a one-game slice of `dials` would be
        # read as "the same table for every game", which is the same thing.
        chunk = max(2, games // (threads * 8))
        spans = [(lo, min(lo + chunk, games)) for lo in range(0, games, chunk)]
        with ThreadPoolExecutor(threads) as pool:
            list(pool.map(lambda span: run(*span), spans))
    return PersonaGames(entries, int(first_seed), max_turns, winners, turns, moves, ranks,
                        entry, dials, counts)
