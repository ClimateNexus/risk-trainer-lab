"""Learning: training data now, the neural network later.

    selfplay   play persona games in compiled code and keep labelled positions
    encoding   positions as fixed-size rows of numbers, from one player's view
    dataset    shards of positions on disk and batches for training

Nothing here needs PyTorch.
"""
from .dataset import Dataset, load_games, practice_games, save_games, validation_games
from .encoding import FEATURES, LAYOUT, Encoder, targets
from .selfplay import (
    SOURCE_PRACTICE, SOURCE_SELFPLAY, Games, compact, concat, random_lineups, sample_games,
)

__all__ = [
    "Dataset", "Encoder", "FEATURES", "Games", "LAYOUT", "SOURCE_PRACTICE", "SOURCE_SELFPLAY",
    "compact", "concat", "load_games", "practice_games", "random_lineups", "sample_games",
    "save_games", "targets", "validation_games",
]
