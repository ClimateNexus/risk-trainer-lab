"""Bots.  A bot is anything with ``choose(state) -> Move``."""
from .persona import (
    DIAL_NAMES, PRESETS, STAT_NAMES, Persona, PersonaBot, PersonaGames, as_persona, bot_rng,
    persona_games, random_persona,
)
from .random_bot import RandomBot

__all__ = [
    "DIAL_NAMES", "PRESETS", "STAT_NAMES", "Persona", "PersonaBot", "PersonaGames", "RandomBot",
    "as_persona", "bot_rng", "persona_games", "random_persona",
]
