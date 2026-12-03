"""Game settings.  Defaults target classic mode in "Risk: Global Domination",
following the developer's rules wiki (smgstudio.freshdesk.com, HOW TO PLAY).
Dice are real dice: in the app that is the "True Random" setting, not
"Balanced Blitz"."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional

# Classic starting armies per player, by number of players.
CLASSIC_STARTING_ARMIES = {2: 40, 3: 35, 4: 30, 5: 25, 6: 20}


@dataclass(frozen=True)
class Settings:
    players: int = 5

    # --- setup ---
    starting_armies: Optional[int] = None   # per player; None = classic for the player count
    random_first_player: bool = True        # False = player 0 always starts

    # --- reinforcements: max(min_reinforcements, territories // territories_per_army) ---
    min_reinforcements: int = 3
    territories_per_army: int = 3
    continent_bonuses: Optional[Mapping[str, int]] = None   # overrides the map file, by name

    # --- fortify: "connected" (any path through your territories) or "adjacent" ---
    fortify: str = "connected"

    # --- cards ---
    card_mode: str = "fixed"                # "fixed" or "escalating"
    fixed_infantry: int = 4                 # three infantry
    fixed_cavalry: int = 6                  # three cavalry
    fixed_artillery: int = 8                # three artillery
    fixed_mixed: int = 10                   # one of each
    fixed_flat: Optional[int] = None        # if set, every set pays this much
    escalating_values: tuple[int, ...] = (4, 6, 8, 10, 12, 15)
    escalating_step: int = 5                # added per trade after the list runs out
    territory_bonus: int = 2                # for a traded card showing a territory you own
    territory_bonus_max_cards: int = 1      # cards per trade that can earn it (the first one listed)
    forced_trade_at: int = 5                # must trade when starting a turn with this many cards
    elimination_trade_at: int = 6           # must trade mid-turn if an elimination leaves this many,
                                            # and keep trading until below forced_trade_at

    def __post_init__(self) -> None:
        if not 2 <= self.players <= 6:
            raise ValueError("players must be 2 to 6")
        if self.fortify not in ("connected", "adjacent"):
            raise ValueError("fortify must be 'connected' or 'adjacent'")
        if self.card_mode not in ("fixed", "escalating"):
            raise ValueError("card_mode must be 'fixed' or 'escalating'")
        if not self.escalating_values:
            raise ValueError("escalating_values must not be empty")
        if self.forced_trade_at < 5:
            # Five cards always contain a set; fewer might not.
            raise ValueError("forced_trade_at must be at least 5")
        if self.elimination_trade_at < self.forced_trade_at:
            raise ValueError("elimination_trade_at must be at least forced_trade_at")
        if self.territories_per_army < 1:
            raise ValueError("territories_per_army must be at least 1")

    @property
    def start_armies(self) -> int:
        if self.starting_armies is not None:
            return self.starting_armies
        return CLASSIC_STARTING_ARMIES[self.players]

    @property
    def fixed_table(self) -> tuple[int, int, int, int]:
        """Fixed payouts in engine order: infantry, cavalry, artillery, mixed."""
        if self.fixed_flat is not None:
            return (self.fixed_flat,) * 4
        return (self.fixed_infantry, self.fixed_cavalry, self.fixed_artillery, self.fixed_mixed)
