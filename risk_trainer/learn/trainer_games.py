"""Training games from strong play: tables that mix look-ahead players
("thinkers": the trainer's search with its current network) with plain
personas.

The first network learned only from personas playing each other, so it judges
a position as if everyone will play on by habit.  These games show it what
happens when some of the players look ahead: who really wins from here when
the strong ones keep playing well.  Tables have 2 to 6 seats, because a
network that has never seen a one-on-one game misjudges one badly (the first
gave the player to move 97% in a dead-even two-player start).  Each game keeps
positions at turn starts,
the result, every seat's dials and which seats were thinkers.

    games = play_tables(first_seed=0, count=200, workers=8, network="models/trainer.npz")
    Dataset("training_data").add(games)

Games are played in separate processes, because the Python part of a thinker
cannot share a core.  Python code should normally use
``scripts/make_trainer_games.py``.
"""
from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Callable, Optional

import numpy as np

from ..bots import PRESETS, PersonaBot
from ..bots import persona_kernel as pk
from ..bots.persona import Persona
from ..engine import Ruleset
from ..engine import kernel as k
from ..search import MonteCarloBot
from .selfplay import SOURCE_TRAINER, Games, compact, concat
from .value import Value

TABLE_SIZES = (2, 3, 4, 5, 6)      # every size the person plays, one-on-one included
SIZE_WEIGHTS = (0.15, 0.20, 0.25, 0.22, 0.18)
THINKER_SHARE = 0.5         # chance that a seat is a thinker (every table has at least one)
PRESET_SHARE = 0.4          # chance that a seat's base style is a named preset
_PRESET_DIALS = np.stack([p.dials for p in PRESETS.values()])


def table_for(seed: int) -> tuple[int, np.ndarray, np.ndarray]:
    """Who sits at the table for this game: (players, dials per seat, which
    seats are thinkers).  Depends only on the seed."""
    rng = np.random.default_rng([int(seed), 0x7AB1E])
    players = int(rng.choice(TABLE_SIZES, p=SIZE_WEIGHTS))
    dials = rng.random((players, pk.N_DIALS))
    named = rng.random(players) < PRESET_SHARE
    dials[named] = _PRESET_DIALS[rng.integers(0, len(_PRESET_DIALS), int(named.sum()))]
    thinks = rng.random(players) < THINKER_SHARE
    if not thinks.any():
        thinks[rng.integers(players)] = True
    return players, dials, thinks


_rules: dict[int, Ruleset] = {}
_network: dict[str, Optional[Value]] = {}
_policy: dict = {}
_SCORED = (k.PH_REINFORCE, k.PH_ATTACK, k.PH_FORTIFY)     # phases whose moves show a style


def _load_policy(path: Optional[str]):
    if path not in _policy:
        from .policy import Policy
        _policy[path] = Policy.load(path) if path else None
    return _policy[path]


def _load(path: Optional[str]) -> Optional[Value]:
    if path not in _network:
        _network[path] = Value.load(path) if path else None
    return _network[path]


def play_table(seed: int, network: Optional[str] = None, horizon: int = 10,
               playouts: int = 300, time_limit: float = 2.0, per_game: int = 24,
               max_turns: int = 1500, decisions: bool = False,
               policy: Optional[str] = None, policy_mode: Optional[str] = None,
               thinker_style: Optional[str] = None) -> dict:
    """Play one table to the end.  Returns its kept positions and result as
    plain arrays (see ``play_tables``).

    With `decisions`, every move a thinker chose in the reinforce, attack and
    fortify phases is kept too, with the position and grudge record it was
    made from (the "d_" entries): what the style network learns from (see
    learn/decisions.py).  `policy` is a style network file the thinkers look
    ahead with (None: their fixed styles).  `thinker_style` names one preset
    for every thinker to have as its base style, instead of a style each: the
    style network should learn from the trainer as it actually plays."""
    players, dials, thinks = table_for(seed)
    if thinker_style:
        dials = dials.copy()
        dials[thinks] = PRESETS[thinker_style].dials
    rules = _rules.setdefault(players, Ruleset.classic(players=players))
    value = _load(network)
    guide = _load_policy(policy)
    bots = []
    for seat in range(players):
        style = Persona.from_dials(dials[seat], f"seat{seat}")
        if thinks[seat]:
            bots.append(MonteCarloBot(playouts=playouts, time_limit=time_limit, threads=1,
                                      style=style, seed=7919 * seed + seat + 1, value=value,
                                      horizon=horizon if value is not None else 0,
                                      policy=guide, policy_mode=policy_mode))
        else:
            bots.append(PersonaBot(style, seed=1000 * seed + seat))
    watchers = [bot for bot in bots if isinstance(bot, MonteCarloBot)]
    state = rules.new_game(seed)
    rows = []
    d_raw, d_mem, d_move, d_base = [], [], [], []
    seen_turn = 0
    while not state.is_over and state.turn <= max_turns:
        if state.turn != seen_turn:
            seen_turn = state.turn
            rows.append(state.s.copy())
        mover = bots[state.current_player]
        move = mover.choose(state)
        if decisions and thinks[state.current_player] and state.s[k.S_PHASE] in _SCORED:
            d_raw.append(state.s.copy())
            d_mem.append(state.mem.astype(np.float32))
            d_move.append(tuple(move))
            d_base.append(tuple(mover.last.moves[0]) == tuple(move))
        for bot in watchers:
            if bot is not mover:
                bot.observe(state, move)
        state.apply(move)
    for bot in watchers:
        bot.close()
    if len(rows) > per_game:                    # keep an even spread over the game
        keep = np.unique(np.linspace(0, len(rows) - 1, per_game).round().astype(int))
        rows = [rows[i] for i in keep]
    table = {"seed": seed, "players": players, "dials": dials, "thinks": thinks,
             "raw": np.stack(rows), "winner": state.winner if state.is_over else -1,
             "ranks": list(state.ranks), "turns": state.turn}
    if decisions:
        size = rules.state_size
        table["d_raw"] = compact(np.array(d_raw, np.int32).reshape(-1, size))
        table["d_mem"] = np.array(d_mem, np.float32).reshape(-1, len(state.mem))
        table["d_move"] = np.array(d_move, np.int16).reshape(-1, 4)
        table["d_base"] = np.array(d_base, bool)
    return table


def _play_many(job: tuple) -> list[dict]:
    seeds, options = job
    return [play_table(seed, **options) for seed in seeds]


def as_games(tables: list[dict]) -> Games:
    """Finished tables as one batch in the dataset's format."""
    parts = []
    for t in tables:
        players = t["players"]
        raw = compact(t["raw"])
        placings = np.full(k.MAX_PLAYERS, -1, np.int8)
        placings[:players] = t["ranks"]
        dials = np.full((k.MAX_PLAYERS, pk.N_DIALS), np.nan, np.float32)
        dials[:players] = t["dials"]
        thinks = np.zeros(k.MAX_PLAYERS, np.int8)
        thinks[:players] = t["thinks"]
        parts.append(Games(
            raw=raw,
            game=np.zeros(len(raw), np.int32),
            mover=raw[:, k.S_CUR].astype(np.int8),
            g_seed=np.array([t["seed"]], np.int64),
            g_players=np.array([players], np.int8),
            g_winner=np.array([t["winner"]], np.int8),
            g_placings=placings[None],
            g_dials=dials[None],
            g_turns=np.array([t["turns"]], np.int32),
            g_source=np.array([SOURCE_TRAINER], np.int8),
            g_human=np.array([-1], np.int8),
            g_thinks=thinks[None],
        ))
    return concat(parts)


def play_tables(first_seed: int, count: int, workers: int = 4,
                network: Optional[os.PathLike] = None,
                log: Optional[Callable[[str], None]] = None, **options) -> Games:
    """Play `count` tables (seeds first_seed ...) on `workers` processes and
    return them as one batch.  `options` go to ``play_table``.  `log` is told
    the pace after the first games and at each tenth of the way."""
    return as_games(play_tables_raw(first_seed, count, workers, network, log, **options))


def play_tables_raw(first_seed: int, count: int, workers: int = 4,
                    network: Optional[os.PathLike] = None,
                    log: Optional[Callable[[str], None]] = None, **options) -> list[dict]:
    """``play_tables`` without the last step: each table as ``play_table``
    returned it (with its decisions, if asked for)."""
    options = dict(options, network=str(network) if network else None)
    if options.get("policy"):
        options["policy"] = str(options["policy"])
    seeds = list(range(int(first_seed), int(first_seed) + int(count)))
    size = max(1, min(8, count // (workers * 4) or 1))
    jobs = [(seeds[i: i + size], options) for i in range(0, count, size)]
    tables: list[dict] = []
    started = time.perf_counter()
    told = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for done in pool.map(_play_many, jobs):
            tables.extend(done)
            step = max(1, count // 10)
            if log and (told == 0 and len(tables) >= min(count, 2 * workers)
                        or len(tables) // step > told // step and told > 0):
                spent = time.perf_counter() - started
                rate = len(tables) / spent
                log(f"  {len(tables):>6,} / {count:,} tables  {rate * 3600:,.0f} an hour  "
                    f"about {(count - len(tables)) / rate / 60:.0f} min left")
            told = len(tables)
    return tables
