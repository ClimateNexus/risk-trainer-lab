"""Python-facing API: ``Ruleset`` (map + settings), ``GameState`` and ``Move``."""
from __future__ import annotations

import threading
from typing import Iterable, NamedTuple, Optional, Sequence

import numpy as np

from . import kernel as k
from . import memory as mem
from .board import Board
from .settings import Settings

PHASE_NAMES = ("reinforce", "attack", "occupy", "fortify", "game_over")
KIND_NAMES = ("trade", "place", "attack", "blitz", "end_attack", "occupy", "fortify", "end_turn")

ERROR_MESSAGES = {
    k.E_GAME_OVER: "the game is over",
    k.E_PHASE: "that move is not allowed in this phase",
    k.E_KIND: "unknown move kind",
    k.E_RANGE: "territory or card id out of range",
    k.E_OWNER: "wrong owner for that territory",
    k.E_ADJACENT: "those territories are not adjacent",
    k.E_ARMIES: "bad army or dice count",
    k.E_CARDS: "those cards are not a valid set from the player's hand",
    k.E_MUST_TRADE: "the player must trade cards first",
    k.E_NO_TRADE: "trading cards is not allowed right now",
    k.E_NO_PATH: "no connected path between those territories",
}

CHECK_MESSAGES = {
    1: "bad phase", 2: "bad current player", 3: "territory owner out of range",
    4: "bad army count on a territory", 5: "bad card location",
    6: "territory counts out of sync", 7: "hand counts out of sync",
    8: "placing inconsistent with territories held", 9: "alive count out of sync",
    10: "current player has no territories", 11: "negative armies to place",
    12: "winner / game-over flags inconsistent", 13: "armies to place inconsistent with phase",
    14: "bad pending occupy",
}

_MASK63 = (1 << 63) - 1


class IllegalMove(ValueError):
    def __init__(self, code: int, move: "Move"):
        super().__init__(f"{ERROR_MESSAGES.get(code, code)}: {move}")
        self.code = code
        self.move = move


class IllegalState(AssertionError):
    pass


class Move(NamedTuple):
    """One move: (kind, a, b, c).  Use the constructors below."""
    kind: int
    a: int = 0
    b: int = 0
    c: int = 0

    @staticmethod
    def trade(c1: int, c2: int, c3: int) -> "Move":
        return Move(k.MV_TRADE, c1, c2, c3)

    @staticmethod
    def place(territory: int, armies: int) -> "Move":
        return Move(k.MV_PLACE, territory, 0, armies)

    @staticmethod
    def attack(src: int, dst: int, dice: int = 0) -> "Move":
        """One roll.  dice = 0 rolls as many as allowed."""
        return Move(k.MV_ATTACK, src, dst, dice)

    @staticmethod
    def blitz(src: int, dst: int, stop: int = 1) -> "Move":
        """Roll until the territory falls or only `stop` armies are left on
        `src`.  Like the app's blitz slider: armies - stop are committed."""
        return Move(k.MV_BLITZ, src, dst, stop)

    @staticmethod
    def end_attack() -> "Move":
        return Move(k.MV_END_ATTACK)

    @staticmethod
    def occupy(armies: int) -> "Move":
        return Move(k.MV_OCCUPY, 0, 0, armies)

    @staticmethod
    def fortify(src: int, dst: int, armies: int) -> "Move":
        return Move(k.MV_FORTIFY, src, dst, armies)

    @staticmethod
    def end_turn() -> "Move":
        return Move(k.MV_END_TURN)

    def describe(self, board: Board) -> str:
        t = board.territories
        if self.kind == k.MV_TRADE:
            return "trade " + ", ".join(board.card_name(c) for c in (self.a, self.b, self.c))
        if self.kind == k.MV_PLACE:
            return f"place {self.c} on {t[self.a]}"
        if self.kind == k.MV_ATTACK:
            dice = f"{self.c} dice" if self.c else "max dice"
            return f"attack {t[self.a]} -> {t[self.b]} ({dice})"
        if self.kind == k.MV_BLITZ:
            return f"blitz {t[self.a]} -> {t[self.b]} (keep {max(self.c, 1)} back)"
        if self.kind == k.MV_OCCUPY:
            return f"move {self.c} armies in"
        if self.kind == k.MV_FORTIFY:
            return f"fortify {self.c} from {t[self.a]} to {t[self.b]}"
        return KIND_NAMES[self.kind].replace("_", " ")


class LegalMove(NamedTuple):
    """A family of legal moves: the move's count may be anything in lo..hi.

    For a trade (a, b, c) are the cards and lo = hi = armies paid.
    """
    kind: int
    a: int
    b: int
    c: int
    lo: int
    hi: int

    def move(self, n: Optional[int] = None) -> Move:
        """The concrete move with count n (default: the largest allowed)."""
        if self.kind == k.MV_TRADE:
            return Move(self.kind, self.a, self.b, self.c)
        if n is None:
            n = self.hi
        if not self.lo <= n <= self.hi:
            raise ValueError(f"count {n} outside {self.lo}..{self.hi}")
        return Move(self.kind, self.a, self.b, n)


class Ruleset:
    """A map plus settings, compiled into the table the engine reads."""

    def __init__(self, board: Optional[Board] = None, settings: Optional[Settings] = None):
        self.board = board or Board.classic()
        self.settings = settings or Settings()
        self.table = self._compile()
        self.table.setflags(write=False)
        self.state_size = k.S_OWNER + 2 * self.board.n_territories + self.board.n_cards
        if self.board.n_territories ** 2 + k.MAX_TRADE_ROWS > k.LEGAL_ROWS:
            raise ValueError("map too large for the legal-move buffer (raise kernel.LEGAL_ROWS)")
        self._local = threading.local()

    def __reduce__(self):
        return (Ruleset, (self.board, self.settings))

    @property
    def _buf(self) -> np.ndarray:
        """Scratch space for listing legal moves (one per thread)."""
        try:
            return self._local.buf
        except AttributeError:
            buf = self._local.buf = np.zeros((k.LEGAL_ROWS, k.LEGAL_COLS), np.int32)
            return buf

    @classmethod
    def classic(cls, **settings) -> "Ruleset":
        """Classic map with the given settings, e.g. Ruleset.classic(players=4)."""
        return cls(Board.classic(), Settings(**settings))

    def _compile(self) -> np.ndarray:
        b, s = self.board, self.settings
        n = b.n_territories
        if n < s.players:
            raise ValueError("more players than territories")
        bonuses = list(b.continent_bonus)
        for name, value in (s.continent_bonuses or {}).items():
            bonuses[b.cid(name)] = int(value)
        maxdeg = max(len(ns) for ns in b.neighbours)
        deg = [len(ns) for ns in b.neighbours]
        nbr = np.full((n, maxdeg), -1, np.int32)
        for t, ns in enumerate(b.neighbours):
            nbr[t, : len(ns)] = ns
        cstart = np.cumsum([0] + [len(m) for m in b.continent_members])
        cmem = [t for m in b.continent_members for t in m]
        sym = list(b.card_symbol) + [k.SYM_WILD] * b.wild_cards

        head = np.zeros(k.R_HEADER, np.int32)
        head[k.R_N] = n
        head[k.R_C] = len(b.continents)
        head[k.R_K] = b.n_cards
        head[k.R_MAXDEG] = maxdeg
        head[k.R_P] = s.players
        head[k.R_FORTIFY_CONNECTED] = 1 if s.fortify == "connected" else 0
        head[k.R_CARD_MODE] = k.CARDS_ESCALATING if s.card_mode == "escalating" else k.CARDS_FIXED
        head[k.R_FORCE_AT] = s.forced_trade_at
        head[k.R_ELIM_AT] = s.elimination_trade_at
        head[k.R_TERR_BONUS] = s.territory_bonus
        head[k.R_TERR_BONUS_MAX] = s.territory_bonus_max_cards
        head[k.R_MIN_REINF] = s.min_reinforcements
        head[k.R_TERR_DIV] = s.territories_per_army
        head[k.R_FIXED : k.R_FIXED + 4] = s.fixed_table
        head[k.R_ESC_LEN] = len(s.escalating_values)
        head[k.R_ESC_STEP] = s.escalating_step
        head[k.R_START] = s.start_armies
        head[k.R_RANDOM_FIRST] = 1 if s.random_first_player else 0

        parts = [head]
        offset = k.R_HEADER
        for slot, values in (
            (k.R_O_DEG, deg), (k.R_O_NBR, nbr.ravel()), (k.R_O_CSTART, cstart),
            (k.R_O_CMEM, cmem), (k.R_O_CBONUS, bonuses), (k.R_O_SYM, sym),
            (k.R_O_ESC, s.escalating_values), (k.R_O_TCONT, b.continent_of),
        ):
            arr = np.asarray(values, np.int32)
            head[slot] = offset
            offset += arr.size
            parts.append(arr)
        return np.concatenate(parts)

    # --- creating positions ------------------------------------------------

    def new_game(self, seed: int = 0) -> "GameState":
        """Deal a new game.  The same seed always gives the same game."""
        state = GameState(self, np.zeros(self.state_size, np.int32), _rng_array(seed))
        k.setup_game(self.table, state.s, state.rng)
        return state

    def make_state(
        self,
        owner: Sequence[int],
        armies: Sequence[int],
        current_player: int = 0,
        phase: str = "reinforce",
        hands: Optional[Sequence[Iterable[int]]] = None,
        discards: Iterable[int] = (),
        trades: int = 0,
        pending: Optional[int] = None,
        turn: int = 1,
        seed: int = 0,
    ) -> "GameState":
        """Build a position by hand (for tests, puzzles and coach mode).

        `owner` and `armies` are per territory.  Players with no territories
        count as eliminated.  In the reinforce phase `pending` defaults to the
        player's normal reinforcements.
        """
        n = self.board.n_territories
        players = self.settings.players
        if len(owner) != n or len(armies) != n:
            raise ValueError(f"owner and armies need {n} entries each")
        s = np.zeros(self.state_size, np.int32)
        s[k.S_OWNER : k.S_OWNER + n] = owner
        s[k.S_OWNER + n : k.S_OWNER + 2 * n] = armies
        cards = s[k.S_OWNER + 2 * n :]
        cards[:] = k.CARD_PILE
        for c in discards:
            cards[c] = k.CARD_DISCARD
        for p, hand in enumerate(hands or ()):
            for c in hand:
                cards[c] = p
        for p in range(players):
            s[k.S_TERR + p] = int(np.count_nonzero(np.asarray(owner) == p))
            s[k.S_HAND + p] = int(np.count_nonzero(cards == p))
        alive = [p for p in range(players) if s[k.S_TERR + p] > 0]
        for i, p in enumerate(p for p in range(players) if s[k.S_TERR + p] == 0):
            s[k.S_RANK + p] = players - i
        s[k.S_ALIVE] = len(alive)
        s[k.S_CUR] = current_player
        s[k.S_TURN] = turn
        s[k.S_TRADES] = trades
        s[k.S_WINNER] = -1
        s[k.S_OCC_FROM] = -1
        s[k.S_OCC_TO] = -1
        s[k.S_PHASE] = PHASE_NAMES.index(phase)
        if phase == "reinforce":
            if pending is None:
                pending = int(k.reinforcements(self.table, s, current_player))
            s[k.S_PENDING] = pending
        elif phase == "game_over" or len(alive) == 1:
            s[k.S_PHASE] = k.PH_GAME_OVER
            s[k.S_WINNER] = alive[0]
            s[k.S_RANK + alive[0]] = 1
            s[k.S_CUR] = alive[0]
        elif phase == "occupy":
            raise ValueError("cannot build a position in the middle of a capture")
        state = GameState(self, s, _rng_array(seed))
        state.check()
        return state


def _rng_array(seed: int) -> np.ndarray:
    rng = np.zeros(1, np.uint64)
    k.seed_rng(rng, int(seed) & _MASK63)
    return rng


class GameState:
    """One position.  ``copy()`` is cheap: three small array copies.

    ``s`` is the raw position array and ``rng`` the dice generator (see
    kernel.py for the layout).  ``owner`` and ``armies`` are live views.
    ``mem`` is the record of who has hurt whom (see memory.py); ``apply``
    keeps it up to date, and the persona bots read it to hold grudges.
    """

    __slots__ = ("rules", "s", "rng", "mem")

    def __init__(self, rules: Ruleset, s: np.ndarray, rng: np.ndarray,
                 mem_array: Optional[np.ndarray] = None):
        self.rules = rules
        self.s = s
        self.rng = rng
        self.mem = mem_array if mem_array is not None else np.zeros(mem.MEM_SIZE, np.float64)

    def copy(self, seed: Optional[int] = None) -> "GameState":
        """Independent copy.  Without `seed` the copy will roll exactly the
        same dice as the original; give simulations their own seed."""
        rng = self.rng.copy() if seed is None else _rng_array(seed)
        return GameState(self.rules, self.s.copy(), rng, self.mem.copy())

    # --- reading the position ---------------------------------------------

    @property
    def phase(self) -> int:
        return int(self.s[k.S_PHASE])

    @property
    def phase_name(self) -> str:
        return PHASE_NAMES[self.s[k.S_PHASE]]

    @property
    def current_player(self) -> int:
        return int(self.s[k.S_CUR])

    @property
    def turn(self) -> int:
        return int(self.s[k.S_TURN])

    @property
    def pending(self) -> int:
        """Armies the current player still has to place."""
        return int(self.s[k.S_PENDING])

    @property
    def trades(self) -> int:
        """Sets traded in so far, by anyone."""
        return int(self.s[k.S_TRADES])

    @property
    def is_over(self) -> bool:
        return self.s[k.S_PHASE] == k.PH_GAME_OVER

    @property
    def winner(self) -> int:
        """Winning player, or -1 while the game is still going."""
        return int(self.s[k.S_WINNER])

    @property
    def owner(self) -> np.ndarray:
        n = self.rules.board.n_territories
        return self.s[k.S_OWNER : k.S_OWNER + n]

    @property
    def armies(self) -> np.ndarray:
        n = self.rules.board.n_territories
        return self.s[k.S_OWNER + n : k.S_OWNER + 2 * n]

    @property
    def card_location(self) -> np.ndarray:
        """Per card: the holder, or -1 (draw pile) / -2 (discards)."""
        return self.s[k.S_OWNER + 2 * self.rules.board.n_territories :]

    @property
    def territory_counts(self) -> list[int]:
        return self.s[k.S_TERR : k.S_TERR + self.rules.settings.players].tolist()

    @property
    def hand_sizes(self) -> list[int]:
        return self.s[k.S_HAND : k.S_HAND + self.rules.settings.players].tolist()

    @property
    def ranks(self) -> list[int]:
        """Final placing per player: 1 = winner, 0 = still playing."""
        return self.s[k.S_RANK : k.S_RANK + self.rules.settings.players].tolist()

    @property
    def last_losses(self) -> tuple[int, int]:
        """(attacker, defender) armies lost in the most recent attack or blitz."""
        return int(self.s[k.S_LAST_ATT_LOSS]), int(self.s[k.S_LAST_DEF_LOSS])

    @property
    def pending_occupy(self) -> Optional[tuple[int, int, int]]:
        """(from, to, minimum armies) while a capture awaits an occupy move."""
        if self.s[k.S_PHASE] != k.PH_OCCUPY:
            return None
        return int(self.s[k.S_OCC_FROM]), int(self.s[k.S_OCC_TO]), int(self.s[k.S_OCC_MIN])

    def hand(self, player: int) -> list[int]:
        """Card ids held by a player."""
        return np.flatnonzero(self.card_location == player).tolist()

    def is_alive(self, player: int) -> bool:
        return self.s[k.S_TERR + player] > 0

    def reinforcements(self, player: int) -> int:
        """Armies the player would get at the start of a turn, before cards."""
        return int(k.reinforcements(self.rules.table, self.s, int(player)))

    def continents_held(self, player: int) -> list[int]:
        owner = self.owner
        return [
            c for c, members in enumerate(self.rules.board.continent_members)
            if all(owner[t] == player for t in members)
        ]

    def grudge(self, victim: int, attacker: int) -> float:
        """How much `victim` currently holds against `attacker` (0 = nothing).
        Roughly: armies lost to them lately, plus extra for territories and
        continent bonuses lost, minus whatever was paid back."""
        return float(self.mem[victim * k.MAX_PLAYERS + attacker])

    def must_trade(self) -> bool:
        return self.s[k.S_PHASE] == k.PH_REINFORCE and bool(k.must_trade(self.rules.table, self.s))

    # --- moves ---------------------------------------------------------------

    def legal_array(self) -> np.ndarray:
        """Legal moves as an array of (kind, a, b, c, lo, hi) rows."""
        buf = self.rules._buf
        n = k.legal_moves(self.rules.table, self.s, buf)
        return buf[:n].copy()

    def legal_moves(self) -> list[LegalMove]:
        return [LegalMove(*row) for row in self.legal_array().tolist()]

    def apply(self, move: Move) -> "GameState":
        """Play a move in place.  Raises IllegalMove (position untouched)."""
        kind, a, b, c = move
        code = mem.apply_tracked(self.rules.table, self.s, self.rng, self.mem,
                                 int(kind), int(a), int(b), int(c))
        if code != k.OK:
            raise IllegalMove(code, Move(kind, a, b, c))
        return self

    def check(self) -> None:
        """Raise IllegalState if the position is internally inconsistent."""
        code = k.check_state(self.rules.table, self.s)
        if code:
            raise IllegalState(CHECK_MESSAGES.get(code, str(code)))

    def play_random(self, max_turns: int = 100_000, check: bool = False) -> int:
        """Finish the game with uniformly random moves, entirely in compiled
        code.  Returns the number of moves played.  (Random playouts do not
        update the grudge record.)"""
        n = k.play_random(self.rules.table, self.s, self.rng, self.rules._buf, max_turns, check)
        if n < 0:
            raise IllegalState(f"random play failed with code {n}")
        return int(n)

    def summary(self) -> str:
        b = self.rules.board
        lines = [
            f"turn {self.turn}, player {self.current_player} to move, phase {self.phase_name}"
            + (f", {self.pending} to place" if self.pending else "")
        ]
        for p in range(self.rules.settings.players):
            mine = np.flatnonzero(self.owner == p)
            lines.append(
                f"  P{p}: {len(mine)} territories, {int(self.armies[mine].sum())} armies, "
                f"{self.hand_sizes[p]} cards"
                + ("" if len(mine) else f" (out, placed {self.ranks[p]})")
            )
            for t in mine:
                lines.append(f"      {b.territories[t]}: {self.armies[t]}")
        return "\n".join(lines)
