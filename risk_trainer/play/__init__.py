"""Practice board: play one seat against the trainer and persona bots.

    python -m risk_trainer.play
"""
from .session import ActionError, PracticeGame, board_map, legal_actions, snapshot, warm_up

__all__ = ["ActionError", "PracticeGame", "board_map", "legal_actions", "snapshot", "warm_up"]
