"""The trainer, version 1: choose each move by simulating the rest of the game.

    from risk_trainer.search import MonteCarloBot

    trainer = MonteCarloBot(playouts=2000, time_limit=3.0, threads=8)
    move = trainer.choose(state)
    print(trainer.last.describe(rules.board))     # every option with its estimated win chance

At each decision the bot lists a handful of sensible moves, plays many quick
games to the end after each of them, and compares how often each one won.
The playouts are split over the moves by *successive halving*: every move
gets a first batch, the worse half is dropped, the survivors get a bigger
batch, and so on, so most of the effort goes into telling the best few apart.

The first move on the list is always the one the trainer's base style would
play, and it is never dropped.  Another move is chosen only if it beat that
one by a clear margin over the very same playouts; a lead that could easily
be luck is not enough.  So look-ahead can only improve on the base style.
"""
from __future__ import annotations

import math
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Optional, Sequence, Union

import numpy as np

from ..bots import persona_kernel as pk
from ..bots.persona import PRESETS, Persona, as_persona, bot_rng
from ..engine import kernel
from ..engine.board import Board
from ..engine.state import GameState, Move
from . import mc_kernel as mk
from . import policy_kernel as pok
from . import value_kernel as vk
from .opponents import OpponentModel, style_table

OBJECTIVES = {"win": mk.OBJ_WIN, "place": mk.OBJ_PLACE}
POLICY_MODES = {"mix": pok.MIX, "draw": pok.DRAW, "best": pok.BEST}
POOL_ROWS = 48          # styles drawn from the belief about each opponent, per decision
_MASK62 = (1 << 62) - 1


@dataclass
class Decision:
    """What the last search looked at: every candidate move with its score."""
    player: int
    moves: list[Move]
    scores: np.ndarray          # average playout score per move (win chance for objective "win")
    halts: np.ndarray           # 1 where the move was scored as "this attack, then stop"
    playouts: np.ndarray        # playouts spent on each move
    chosen: int                 # index of the move played
    seconds: float
    voices: tuple = ()          # per move: the style it was scored as playing on with
                                # ("" = the trainer's current style)
    switched: str = ""          # the style the trainer changed to with this move, if it did

    @property
    def move(self) -> Move:
        return self.moves[self.chosen]

    def describe(self, board: Board) -> str:
        lines = []
        for i in np.argsort(-self.scores, kind="stable"):
            mark = "->" if i == self.chosen else "  "
            score = f"{self.scores[i]:6.1%}" if self.playouts[i] else "     -"
            how = ", then stop" if self.halts[i] else ""
            if self.voices and self.voices[i]:
                how += f", playing on like {self.voices[i]}"
            lines.append(f"{mark} {score}  {self.moves[i].describe(board)}{how}  "
                         f"({self.playouts[i]} playouts)")
        return "\n".join(lines)


@dataclass
class SearchStats:
    """Running totals for one bot."""
    decisions: int = 0              # moves chosen
    searched: int = 0               # ...of which needed a search (more than one option)
    playouts: int = 0
    seconds: float = 0.0
    slowest: float = 0.0            # longest single decision
    turn_seconds: dict = field(default_factory=dict)    # turn number -> time spent in it

    @property
    def turns(self) -> int:
        return len(self.turn_seconds)


class MonteCarloBot:
    """Flat Monte Carlo search with successive halving.

    playouts     total playouts per decision (shared among the candidate moves)
    time_limit   seconds per decision; the search stops early when it runs out
    threads      CPU cores to spread the playouts over
    style        the persona that makes the trainer's own later moves inside
                 playouts (and supplies the first candidate at every decision)
    objective    "win" = chance of winning the game; "place" = best average placing
    opponents    None = every opponent dial drawn between 0 and 1 in each
                 playout; or a (low, high) pair of players x dials arrays to
                 narrow that down for particular opponents
    confidence   how clearly another move must beat the base style's own move
                 to be chosen, in standard errors of the difference (0 = just
                 take whichever scored best)
    read_opponents  learn each opponent's style from the moves they make (pass
                 them to ``observe``) and imagine them playing that way, instead
                 of as random characters.  Has no effect until moves are observed.
    halt_attacks  score each attack as "this attack, then stop for the turn"
                 rather than with the base style carrying the turn on
    value, horizon  a trained value network (learn.value.Value) and how many
                 player-turns to play before asking it.  With both set, playouts
                 stop after `horizon` more turns and are scored with the
                 network's chance of winning from there, instead of being played
                 to the end.  Off unless both are given.
    policy       a trained style network (learn.policy.Policy).  With one, the
                 trainer's style is no longer fixed: at every decision the
                 network picks the dials for the position (they supply the first
                 candidate and carry the present turn on), and inside playouts it
                 picks them afresh at the start of each later turn, for the
                 trainer and, with `policy_opponents`, for opponents no style
                 explains (off by default: it cost many games when measured).  `policy_mode` "mix" plays the weighted mix of the
                 network's styles, "draw" one style drawn by weight per turn,
                 "best" the style it scores highest (default: whichever the
                 network's own notes say it was trained for).
                 None = the fixed `style`, exactly as before.
    plan         compare whole-turn styles before each of the trainer's turns: a
                 number of styles (the first rows of the style table) or a table
                 of dials.  At the start of a turn each is scored as "play this
                 turn in that style" over `plan_playouts` playouts on the same
                 dice, and the best becomes the trainer's style for the turn (it
                 supplies the first candidate at each decision and carries the
                 turn on in playouts); later turns are imagined in the base
                 style, or as `policy` says.  The move-by-move search then works
                 from that plan.  None = no planning.
    advisors     other styles to consult at every decision (names or Personas).
                 Each offers the move it would make, scored as "make that move
                 and play on like that".  If one clearly beats the trainer's
                 current style, the trainer plays the move and takes that style
                 as its own from then on, so its character can change during a
                 game.  None = keep to `style` throughout.
    """

    name = "trainer"

    def __init__(
        self,
        playouts: int = 2000,
        time_limit: float = 3.0,
        threads: int = 1,
        style: Union[Persona, str] = "steady",
        objective: str = "win",
        seed: int = 0,
        opponents: Optional[tuple[np.ndarray, np.ndarray]] = None,
        confidence: float = 1.5,
        turn_limit: int = 600,
        min_playouts: int = 8,
        read_opponents: bool = True,
        halt_attacks: bool = True,
        advisors: Optional[Sequence[Union[Persona, str]]] = None,
        value=None,
        horizon: int = 0,
        policy=None,
        policy_mode: Optional[str] = None,
        policy_opponents: bool = False,
        plan=None,
        plan_playouts: int = 128,
    ):
        if objective not in OBJECTIVES:
            raise ValueError(f"objective must be one of {sorted(OBJECTIVES)}")
        if playouts < 1 or threads < 1 or time_limit <= 0:
            raise ValueError("playouts, threads and time_limit must be positive")
        self.playouts = int(playouts)
        self.time_limit = float(time_limit)
        self.threads = int(threads)
        self.style = as_persona(style)
        self.dials = self.style.dials
        self.objective = objective
        self.opponents = opponents
        self.confidence = float(confidence)
        self.turn_limit = int(turn_limit)
        self.min_playouts = int(min_playouts)
        self.read_opponents = bool(read_opponents)
        self.halt_attacks = bool(halt_attacks)
        self.advisors = [as_persona(a) for a in advisors] if advisors else []
        self.switches = 0               # times it has changed style this game
        self.value = value
        self.horizon = int(horizon) if value is not None else 0
        self._net, self._shape = vk.pack(value.weights) if value is not None else vk.no_network()
        self._thinks = np.zeros(kernel.MAX_PLAYERS)     # who looks ahead, as far as it can tell
        if policy_mode is None:             # the way the network was trained to be used
            policy_mode = policy.meta.get("mode", "mix") if policy is not None else "mix"
        if policy_mode not in POLICY_MODES:
            raise ValueError(f"policy_mode must be one of {sorted(POLICY_MODES)}")
        self.policy = policy
        self.policy_mode = POLICY_MODES[policy_mode]
        self.policy_opponents = bool(policy_opponents)
        if policy is not None:
            self._pnet, self._pshape = pok.pack(policy.weights)
            self._ptable = np.ascontiguousarray(policy.styles, np.float64)
        else:
            self._pnet, self._pshape, self._ptable = pok.no_policy()
        self._plan_table: Optional[np.ndarray] = None   # styles compared before each turn
        self.plan_playouts = int(plan_playouts)
        self.plans = 0                  # turns planned
        self.plan_changes = 0           # ...in which another style than the base one was taken
        if plan is not None:
            table = (style_table(random_styles=max(0, int(plan) - len(PRESETS)))[: int(plan)]
                     if np.isscalar(plan) else np.asarray(plan, np.float64))
            self._plan_table = np.ascontiguousarray(table.reshape(-1, pk.N_DIALS))
            if policy is None:
                # Later turns in the base style: a "style network" that always says so.
                from ..learn.encoding import FEATURES
                constant = [(np.zeros((1, FEATURES), np.float32), np.zeros(1, np.float32)),
                            (np.zeros((1, 1), np.float32), np.zeros(1, np.float32))]
                self._pnet, self._pshape = pok.pack(constant)
                self._ptable = np.array(self.style.dials, np.float64).reshape(1, pk.N_DIALS)
                self.policy_mode = pok.BEST
        self._planned: tuple = (-1, -1, None)           # (turn, player, dials) of the last plan
        self._pscratch = None                           # scratch arrays for the style network
        self._drives = np.zeros(kernel.MAX_PLAYERS)     # whose style the network picks in playouts
        self._told = np.array(self.style.dials, np.float64)    # my style, as the value network hears it
        self._drawn: tuple = (-1, -1, None)             # (turn, player, dials) of the last draw
        self.model: Optional[OpponentModel] = None      # what it believes about each player
        self.stats = SearchStats()
        self.last: Optional[Decision] = None
        self._seed = (int(seed) * 1_000_003 + 12345) & _MASK62
        self._rng = bot_rng(seed)
        room = mk.MAX_CANDIDATES + 1 + len(self.advisors)
        self._cands = np.zeros((room, 4), np.int32)
        self._halt = np.zeros(room, np.int32)
        self._styles = np.zeros((room, pk.N_DIALS))     # the style played on with, per move
        self._work: Optional[np.ndarray] = None
        self._pool: Optional[ThreadPoolExecutor] = None

    # --- watching the others ---------------------------------------------------

    def observe(self, state: GameState, move: Move) -> None:
        """Tell the trainer about a move anyone made; `state` is the position
        it was made from.  This is how it learns how each opponent plays."""
        if not self.read_opponents:
            return
        if self.model is None or self.model.players != state.rules.settings.players:
            self.model = OpponentModel(state.rules.settings.players, seed=self._seed)
        self.model.observe(state, move)

    # --- the search ----------------------------------------------------------

    def choose(self, state: GameState) -> Move:
        started = time.perf_counter()
        table = state.rules.table
        me = state.current_player
        if self._work is None or self._work.size != pk.workspace_size(table):
            self._work = np.zeros(pk.workspace_size(table), np.int32)
        C = self._cands
        if self.policy is not None:
            self.dials = self._style_for(state, me)
        if self._plan_table is not None:
            self.dials = self._plan_for(state, me)
        k = int(mk.candidates(table, state.s, self._rng, self.dials, state.mem, self._work,
                              C[:mk.MAX_CANDIDATES]))
        # The first move is the base style's own, scored with the base style
        # carrying the turn on.  Every attack is also scored as "this attack and
        # no more this turn": see mc_kernel.evaluate.
        halt = self._halt
        halt[:] = 0
        if self.halt_attacks and k > 1:
            attacks = (C[:k, 0] == kernel.MV_BLITZ) | (C[:k, 0] == kernel.MV_ATTACK)
            halt[1:k] = attacks[1:]
            if attacks[0]:
                C[k] = C[0]
                halt[k] = 1
                k += 1
        self._styles[:] = self.dials
        voices = [""] * k
        advisor_of: dict[int, Persona] = {}
        if k > 1:                               # a real choice: hear the other styles out
            for advisor in self.advisors:
                if np.array_equal(advisor.dials, self.dials):
                    continue
                pk.persona_move(table, state.s, self._rng, advisor.dials, state.mem,
                                self._work, C[k])
                self._styles[k] = advisor.dials
                halt[k] = 0
                advisor_of[k] = advisor
                voices.append(advisor.name)
                k += 1
        moves = [Move(*row) for row in C[:k].tolist()]
        sums = np.zeros(k)
        counts = np.zeros(k, np.int64)
        chosen = 0
        if k > 1:
            chosen = self._halving(state, me, C, k, sums, counts, started + self.time_limit)
        seconds = time.perf_counter() - started
        scores = np.divide(sums, counts, out=np.zeros(k), where=counts > 0)
        switched = ""
        if chosen in advisor_of:                # that style clearly did better: adopt it
            self.style = advisor_of[chosen]
            self.dials = self.style.dials
            self.switches += 1
            switched = self.style.name
        self.last = Decision(me, moves, scores, halt[:k].copy(), counts, chosen, seconds,
                             tuple(voices), switched)
        st = self.stats
        st.decisions += 1
        st.searched += k > 1
        st.playouts += int(counts.sum())
        st.seconds += seconds
        st.slowest = max(st.slowest, seconds)
        st.turn_seconds[state.turn] = st.turn_seconds.get(state.turn, 0.0) + seconds
        return moves[chosen]

    def _style_for(self, state: GameState, me: int) -> np.ndarray:
        """The dials the style network gives `me` here.  When drawing, one
        style is drawn at the start of a turn and kept for the whole turn."""
        table = state.rules.table
        if self._pscratch is None or self._pscratch[0].size != vk.feature_count(table, 1):
            self._pscratch = pok.scratch(table, self._pshape)
        kept = self.policy_mode != pok.MIX      # one style for the whole turn
        if kept and self._drawn[:2] == (state.turn, me):
            return self._drawn[2]
        out = np.zeros(pk.N_DIALS)
        u = 0.0
        if self.policy_mode == pok.DRAW:
            u = float(np.random.default_rng([self._seed, state.turn, 0x57E1]).random())
        x, a, b = self._pscratch
        pok.style_dials(table, state.s, me, self._pnet, self._pshape, self._ptable,
                        self.policy_mode, u, x, a, b, out)
        if kept:
            self._drawn = (state.turn, me, out)
        return out

    def _plan_for(self, state: GameState, me: int) -> np.ndarray:
        """The style for this turn: the best of the plan table's styles (and
        the style the trainer would otherwise play, row 0) over playouts of
        "this turn in that style".  Worked out once, at the turn's first
        decision."""
        if self._planned[:2] == (state.turn, me):
            return self._planned[2]
        table = state.rules.table
        base = np.array(self.dials if self.policy is not None else self.style.dials, np.float64)
        styles = np.vstack([base[None], self._plan_table])
        k = len(styles)
        C = np.zeros((k, 4), np.int32)
        for row in range(k):                    # each style's own first move, same inner noise
            pk.persona_move(table, state.s, bot_rng(self._seed & 0x3FFFFFFF), styles[row],
                            state.mem, self._work, C[row])
        lo, hi, pool, pool_rows = self._beliefs(state, me)
        sums, gaps = np.zeros(k), np.zeros(k)
        seed = self._seed
        self._seed = (self._seed + 1_000_003 * 104_729) & _MASK62
        self._run(state, me, C, np.arange(k, dtype=np.int32), lo, hi, pool, pool_rows, seed,
                  self.plan_playouts, OBJECTIVES[self.objective], sums, gaps,
                  halt=np.zeros(k, np.int32), styles=styles)
        best = int(np.argmax(sums))
        self.plans += 1
        self.plan_changes += best != 0 and sums[best] > sums[0]
        self.stats.playouts += k * self.plan_playouts
        chosen = styles[best] if sums[best] > sums[0] else base
        self._planned = (state.turn, me, chosen)
        return chosen

    def _beliefs(self, state, me):
        """What the playouts assume about the others: the range or pool of
        styles each opponent is drawn from, and who looks ahead."""
        players = state.rules.settings.players
        if self.opponents is None:
            lo = np.zeros((players, pk.N_DIALS))
            hi = np.ones((players, pk.N_DIALS))
        else:
            lo = np.ascontiguousarray(self.opponents[0], np.float64)
            hi = np.ascontiguousarray(self.opponents[1], np.float64)
        # What is believed about each opponent, as rows of dials to draw from.
        pool = np.zeros((players, POOL_ROWS, pk.N_DIALS))
        pool_rows = np.zeros(players, np.int64)
        if self.model is not None and self.opponents is None:
            draw = np.random.default_rng(self._seed)
            for q in range(players):
                if q != me and self.model.known(q):
                    pool[q] = self.model.draw(q, POOL_ROWS, draw)
                    pool_rows[q] = POOL_ROWS
        # Who looks ahead, for a network that takes it: the trainer itself, and
        # any opponent whose play no style explains (see OpponentModel.unreadable).
        self._thinks[:] = 0.0
        self._thinks[me] = 1.0
        if self.model is not None:
            for q in range(players):
                if q != me and self.model.unreadable(q):
                    self._thinks[q] = 1.0
        self._drives[:] = 0.0
        if self.policy is not None or self._plan_table is not None:
            self._drives[me] = 1.0
            if self.policy is not None and self.policy_opponents:
                self._drives[:players] = self._thinks[:players]
        return lo, hi, pool, pool_rows

    def _halving(self, state, me, C, k, sums, counts, deadline) -> int:
        lo, hi, pool, pool_rows = self._beliefs(state, me)
        objective = OBJECTIVES[self.objective]
        gaps = np.zeros(k)
        alive = np.arange(k, dtype=np.int32)        # alive[0] is always the reference, move 0
        rounds = max(1, math.ceil(math.log2(k)))
        seed = self._seed
        self._seed = (self._seed + 1_000_003 * 7919) & _MASK62
        out_of_time = False
        for _ in range(rounds):
            n = max(self.min_playouts, self.playouts // (rounds * len(alive)))
            wave = max(4, 256 // len(alive)) * self.threads     # playouts between clock checks
            done = 0
            while done < n:
                step = min(wave, n - done)
                self._run(state, me, C, alive, lo, hi, pool, pool_rows, seed + done, step,
                          objective, sums, gaps)
                done += step
                if time.perf_counter() > deadline:
                    out_of_time = True
                    break
            counts[alive] += done
            seed += done
            if out_of_time or len(alive) <= 2:
                break
            # Keep the better half of the challengers (ties: the earlier one).
            rivals = alive[1:]
            rivals = rivals[np.argsort(-sums[rivals] / counts[rivals], kind="stable")]
            keep = np.sort(rivals[: (len(rivals) + 1) // 2])
            alive = np.concatenate(([0], keep)).astype(np.int32)
        # The best challenger still standing has seen exactly the same playouts
        # as the reference since it and the reference were both in every round.
        rivals = alive[1:]
        best = int(rivals[np.argmax(sums[rivals] / counts[rivals])])
        n = counts[best]
        lead = (sums[best] - sums[0] * n / counts[0]) / n
        if counts[0] == n:
            spread = math.sqrt(max(gaps[best] / n - lead * lead, 0.0) / n)
        else:       # out of time mid-way: fall back on a cautious estimate
            spread = math.sqrt(0.5 / n)
        return best if lead > self.confidence * spread and lead > 0 else 0

    def _run(self, state, me, C, alive, lo, hi, pool, pool_rows, seed, n, objective, sums,
             gaps, halt=None, styles=None) -> None:
        table = state.rules.table
        halt = self._halt if halt is None else halt
        styles = self._styles if styles is None else styles

        def work(first: int, count: int, out: np.ndarray, out_gaps: np.ndarray) -> None:
            mk.evaluate_guided(table, state.s, state.mem, me, C, halt, alive, styles, lo, hi,
                               pool, pool_rows, first, count, self.turn_limit, objective,
                               self.horizon, self._net, self._shape, self._thinks,
                               self._pnet, self._pshape, self._ptable, self.policy_mode,
                               self._drives, self._told, out, out_gaps)

        threads = min(self.threads, n)
        if threads <= 1:
            work(seed, n, sums, gaps)
            return
        if self._pool is None:
            self._pool = ThreadPoolExecutor(self.threads)
        share, extra = divmod(n, threads)
        parts = []
        first = seed
        for i in range(threads):
            count = share + (i < extra)
            parts.append((first, count, np.zeros(len(sums)), np.zeros(len(sums))))
            first += count
        list(self._pool.map(lambda part: work(*part), parts))
        for _, _, out, out_gaps in parts:
            sums += out
            gaps += out_gaps

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown()
            self._pool = None


def trainer_style() -> Persona:
    """The persona the trainer plays as inside its own playouts by default."""
    return PRESETS["steady"]
