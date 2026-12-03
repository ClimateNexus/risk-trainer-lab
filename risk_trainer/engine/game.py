"""Running whole games: bots against each other, replays, and bulk random games."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Optional, Protocol, Sequence

import numpy as np

from . import kernel as k
from .state import GameState, Move, Ruleset


class Bot(Protocol):
    def choose(self, state: GameState) -> Move:
        """Pick a move for state.current_player."""


@dataclass
class GameResult:
    seed: int
    winner: int                 # -1 if the turn limit was reached
    ranks: list[int]            # final placing per player (1 = winner, 0 = still in at the limit)
    turns: int
    moves: int
    state: GameState            # the final position
    log: list[Move] = field(default_factory=list)   # every move, if recorded

    @property
    def finished(self) -> bool:
        return self.winner >= 0


def play_game(
    rules: Ruleset,
    bots: Sequence[Bot],
    seed: int = 0,
    max_turns: int = 5000,
    check: bool = False,
    record: bool = False,
    state: Optional[GameState] = None,
) -> GameResult:
    """Play one game with bots[p] moving for player p.

    `seed` fixes the deal and every dice roll.  `check` verifies the position
    after every move (slow; for tests).  `record` keeps the move list so the
    game can be replayed with ``replay``.
    """
    if len(bots) != rules.settings.players:
        raise ValueError(f"need {rules.settings.players} bots, got {len(bots)}")
    if state is None:
        state = rules.new_game(seed)
    log: list[Move] = []
    moves = 0
    watchers = [bot for bot in bots if hasattr(bot, "observe")]
    while not state.is_over and state.turn <= max_turns:
        mover = bots[state.current_player]
        move = mover.choose(state)
        for bot in watchers:                # bots that learn from what the others do
            if bot is not mover:
                bot.observe(state, move)
        state.apply(move)
        moves += 1
        if record:
            log.append(Move(*move))
        if check:
            state.check()
    return GameResult(seed, state.winner, state.ranks, state.turn, moves, state, log)


def replay(rules: Ruleset, seed: int, moves: Sequence[Move]) -> GameState:
    """Rebuild a position from a seed and the moves played."""
    state = rules.new_game(seed)
    for move in moves:
        state.apply(move)
    return state


def random_games(
    rules: Ruleset,
    games: int,
    first_seed: int = 0,
    max_turns: int = 5000,
    check: bool = False,
    threads: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Play many all-random games in compiled code.

    Returns (winners, turns, moves), one entry per game; game i uses seed
    first_seed + i whatever the thread count, and is the same game as
    ``rules.new_game(first_seed + i).play_random()``.  winner is -1 where the
    turn limit was hit.
    """
    winners = np.full(games, -1, np.int32)
    turns = np.zeros(games, np.int32)
    moves = np.zeros(games, np.int64)

    def run(lo: int, hi: int) -> None:
        k.random_games(rules.table, int(first_seed) + lo, max_turns, check,
                       winners[lo:hi], turns[lo:hi], moves[lo:hi])

    threads = max(1, min(threads, games))
    if threads == 1:
        run(0, games)
    else:
        chunk = max(1, games // (threads * 8))
        spans = [(lo, min(lo + chunk, games)) for lo in range(0, games, chunk)]
        with ThreadPoolExecutor(threads) as pool:
            list(pool.map(lambda span: run(*span), spans))
    return winners, turns, moves
