"""Fast Risk game engine."""
from . import kernel, memory
from .board import Board
from .kernel import (
    MV_ATTACK, MV_BLITZ, MV_END_ATTACK, MV_END_TURN, MV_FORTIFY, MV_OCCUPY, MV_PLACE, MV_TRADE,
    PH_ATTACK, PH_FORTIFY, PH_GAME_OVER, PH_OCCUPY, PH_REINFORCE,
)
from .settings import Settings
from .state import GameState, IllegalMove, IllegalState, LegalMove, Move, Ruleset
from .game import GameResult, play_game, random_games, replay

__all__ = [
    "Board", "GameResult", "GameState", "IllegalMove", "IllegalState", "LegalMove", "Move", "Ruleset",
    "Settings", "kernel", "memory", "play_game", "random_games", "replay",
    "MV_ATTACK", "MV_BLITZ", "MV_END_ATTACK", "MV_END_TURN", "MV_FORTIFY", "MV_OCCUPY",
    "MV_PLACE", "MV_TRADE",
    "PH_ATTACK", "PH_FORTIFY", "PH_GAME_OVER", "PH_OCCUPY", "PH_REINFORCE",
]
