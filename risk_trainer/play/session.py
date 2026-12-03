"""One practice game: a person in one seat, bots in the others.

This is the game logic behind the practice board, with no web code in it:
it knows whose turn it is, which moves the person may make, how to make one
bot move at a time, and how to describe everything that happened in plain
words.  The engine applies every rule and rolls every die.

    game = PracticeGame(players=4, opponents=["trainer", "turtle", "aggressor"])
    view = game.view()            # everything a page needs to draw the board
    game.act({"kind": "place", "territory": 3, "armies": 5})    # the person's move
    game.step()                   # one move by whichever bot is to play

Coach mode can reuse ``board_map`` (how to draw the map), ``snapshot`` (a
position as plain data) and ``legal_actions``.
"""
from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Optional, Sequence, Union

import numpy as np

from ..bots import PRESETS, PersonaBot, random_persona
from ..engine import GameState, IllegalMove, Move, Ruleset
from ..engine import kernel as k
from ..engine.board import DATA_DIR, SYMBOLS, Board
from ..engine.state import KIND_NAMES
from ..learn.value import MODEL_FILE, Value, latest as latest_value
from ..search import MonteCarloBot
from ..search.explain import explain
from . import record as records

HUMAN = "you"
TRAINER = "trainer"
RANDOM = "random"
DEFAULT_OPPONENTS = ("trainer", "continent_grabber", "aggressor", "turtle", "spiteful")
DEFAULT_WATCHED = DEFAULT_OPPONENTS + ("steady",)      # the seats when nobody plays by hand

# The network the trainer (and the Smart seats) look ahead with: instead of playing every
# imagined game to the end, they play SEARCH_HORIZON turns on and ask this network who is
# winning.  Over 800 tournament games that won 83% against 73% without it, in a third of the
# time.  If the file is missing they play every imagined game out, as before.
SEARCH_MODEL = MODEL_FILE.with_name("trainer.npz")     # replaced by scripts/improve.py
SEARCH_HORIZON = 10
# Before each of its turns the trainer also compares this many whole-turn styles ("press",
# "hold", "go for the continent"...) over a few imagined games each, and plays the turn in the
# best one.  Head to head over 600 tournament games that won 271 against 195 without it, and
# 216 for the same trainer given half as much thinking again (research/LOG.md, E5).  The
# Smart seats do not plan: each keeps the character it is named for.
SEARCH_PLAN = 24
PLAYOUTS_PER_SECOND = 40_000        # the most imagined games per second of thinking time

SEAT_LABELS = {
    TRAINER: "Trainer", RANDOM: "Mystery", "steady": "Steady", "balanced": "Balanced",
    "aggressor": "Aggressor", "turtle": "Turtle", "continent_grabber": "Grabber",
    "spiteful": "Spiteful", "opportunist": "Opportunist",
}
# "Smart" seats: a persona's character with the trainer's look-ahead on top.  (The
# trainer itself is the smart version of Steady.)
SMART = {f"smart_{name}": name for name in
         ("spiteful", "aggressor", "continent_grabber", "turtle", "opportunist", "balanced")}
SEAT_LABELS.update({kind: f"Smart {SEAT_LABELS[name]}" for kind, name in SMART.items()})
SEAT_CHOICES = [
    {"kind": TRAINER, "label": "Trainer",
     "about": "Steady's style, looking ahead by simulating the rest of the game"},
    *({"kind": kind, "label": SEAT_LABELS[kind],
       "about": f"{SEAT_LABELS[name]}'s character, but it looks ahead like the trainer"}
      for kind, name in SMART.items()),
    {"kind": "steady", "label": "Steady", "about": "Careful all-rounder; the strongest fixed style"},
    {"kind": "continent_grabber", "label": "Grabber", "about": "Chases and guards whole continents"},
    {"kind": "turtle", "label": "Turtle", "about": "Builds up, attacks only on good odds"},
    {"kind": "aggressor", "label": "Aggressor", "about": "Attacks often and accepts poor odds"},
    {"kind": "spiteful", "label": "Spiteful", "about": "Hits back hard at whoever attacked it"},
    {"kind": "opportunist", "label": "Opportunist", "about": "Picks on the weak, hunts for cards"},
    {"kind": "balanced", "label": "Balanced", "about": "Middling on everything"},
    {"kind": RANDOM, "label": "Mystery", "about": "A random character, different every game"},
]


class ActionError(ValueError):
    """The person asked for something that is not allowed; the message says why."""


# ===========================================================================
# Pieces coach mode can reuse
# ===========================================================================

def board_map(board: Board) -> dict:
    """How to draw a map: each territory's outline and where its army count
    sits, which territories touch (by land, or by a sea link), and the
    continents.  The drawing comes from data/<map name>_shapes.json, which
    scripts/build_map.py makes."""
    shapes = json.loads((DATA_DIR / f"{board.name}_shapes.json").read_text(encoding="utf-8"))
    territories = []
    for t, name in enumerate(board.territories):
        spot = shapes["territories"][t]
        if spot["name"] != name:
            raise ValueError(f"{board.name}_shapes.json does not match the map's territories")
        territories.append({
            "id": t, "name": name, "label": spot.get("label", name),
            "x": spot["x"], "y": spot["y"], "continent": board.continent_of[t],
            "path": spot["path"],
        })
    links = {(link["a"], link["b"]): link for link in shapes["sea_links"]}
    borders = []
    for a, neighbours in enumerate(board.neighbours):
        for b in neighbours:
            if a < b:
                # A sea link is drawn as a dashed line between two shores; the one
                # that would cross the whole map runs off both edges instead.
                link = links.get((a, b))
                border = {"a": a, "b": b, "wraps": bool(link and link["wraps"]),
                          "sea": link is not None}
                if link:
                    border["from"], border["to"] = link["from"], link["to"]
                borders.append(border)
    continents = []
    for c, name in enumerate(board.continents):
        spot = shapes["continents"][c]
        continents.append({
            "id": c, "name": name, "bonus": board.continent_bonus[c],
            "x": spot["x"], "y": spot["y"], "tint": spot["tint"],
            "territories": list(board.continent_members[c]), "outline": spot["outline"],
        })
    return {"name": board.name, "width": shapes["width"], "height": shapes["height"],
            "territories": territories, "borders": borders, "continents": continents,
            "credit": shapes.get("credit", "")}


def card_info(board: Board, card: int) -> dict:
    if card >= board.n_territories:
        return {"id": card, "name": "Wild", "symbol": "wild", "territory": None}
    return {"id": card, "name": board.territories[card],
            "symbol": SYMBOLS[board.card_symbol[card]], "territory": card}


def snapshot(state: GameState) -> dict:
    """A position as plain data: the board, the turn and the public numbers."""
    players = state.rules.settings.players
    owner = state.owner
    armies = state.armies
    return {
        "owner": owner.tolist(),
        "armies": armies.tolist(),
        "turn": state.turn,
        "current": state.current_player,
        "phase": state.phase_name,
        "pending": state.pending,
        "trades": state.trades,
        "over": bool(state.is_over),
        "winner": state.winner,
        "players": [{
            "territories": int(state.territory_counts[p]),
            "armies": int(armies[owner == p].sum()),
            "cards": int(state.hand_sizes[p]),
            "income": state.reinforcements(p) if state.is_alive(p) else 0,
            "continents": state.continents_held(p),
            "alive": bool(state.is_alive(p)),
            "place": int(state.ranks[p]),
        } for p in range(players)],
    }


def legal_actions(state: GameState) -> dict:
    """What the player to move may do, grouped for clicking."""
    board = state.rules.board
    out: dict = {"phase": state.phase_name, "place": [], "trades": [], "attacks": [],
                 "fortifies": [], "occupy": None, "can_end_attack": False,
                 "can_end_turn": False, "must_trade": bool(state.must_trade())}
    blitz = {}
    for kind, a, b, c, lo, hi in state.legal_array().tolist():
        if kind == k.MV_PLACE:
            out["place"].append({"territory": a, "max": hi})
        elif kind == k.MV_TRADE:
            out["trades"].append({"cards": [a, b, c], "value": lo,
                                  "names": [card_info(board, x)["name"] for x in (a, b, c)]})
        elif kind == k.MV_ATTACK:
            out["attacks"].append({"from": a, "to": b, "max_dice": hi, "max_keep": 1})
        elif kind == k.MV_BLITZ:
            blitz[a, b] = hi
        elif kind == k.MV_OCCUPY:
            out["occupy"] = {"from": a, "to": b, "min": lo, "max": hi}
        elif kind == k.MV_FORTIFY:
            out["fortifies"].append({"from": a, "to": b, "max": hi})
        elif kind == k.MV_END_ATTACK:
            out["can_end_attack"] = True
        elif kind == k.MV_END_TURN:
            out["can_end_turn"] = True
    for attack in out["attacks"]:
        attack["max_keep"] = blitz[attack["from"], attack["to"]]
    return out


def warm_up() -> None:
    """Run every compiled routine once.  The first use after the code has
    changed compiles it, which takes the better part of a minute; doing that
    here means the first move of a real game is not kept waiting."""
    rules = Ruleset.classic(players=3)
    state = rules.new_game(1)
    snapshot(state)
    legal_actions(state)
    PersonaBot("steady", seed=1).choose(state)
    trainer = MonteCarloBot(playouts=64, time_limit=60.0, threads=1, seed=1)
    for _ in range(6):                  # the trainer plays whoever is to move
        state.apply(trainer.choose(state))
    trainer.close()


# ===========================================================================
# The game
# ===========================================================================

class PracticeGame:
    """A game with a person in seat `human_seat` and bots everywhere else.

    opponents      what plays each other seat, in seat order: "trainer", a
                   persona preset name, or "random"
    human_seat     the person's seat, or None to watch: then every seat is a
                   bot and `opponents` names all of them
    think_seconds  the trainer's time limit per move
    threads        CPU cores for the trainer's search (default: all of them)
    playouts       the most simulated games per trainer move (default: 40,000
                   per second of thinking time)
    """

    def __init__(
        self,
        players: int = 4,
        opponents: Optional[Sequence[str]] = None,
        think_seconds: float = 1.0,
        card_mode: str = "fixed",
        seed: Optional[int] = None,
        threads: Optional[int] = None,
        playouts: Optional[int] = None,
        human_seat: Optional[int] = 0,
        save_dir: Optional[os.PathLike] = None,
    ):
        if not 2 <= players <= 6:
            raise ActionError("a game needs 2 to 6 players")
        watching = human_seat is None        # every seat is a bot; the person only watches
        if opponents is None:
            opponents = DEFAULT_WATCHED[:players] if watching else DEFAULT_OPPONENTS[: players - 1]
        opponents = [str(o).strip().lower() for o in opponents]
        if watching and len(opponents) != players:
            raise ActionError(f"watching {players} players needs {players} seats chosen, "
                              f"got {len(opponents)}")
        if not watching and len(opponents) != players - 1:
            raise ActionError(f"{players} players means {players - 1} opponents, got {len(opponents)}")
        for kind in opponents:
            if kind not in SEAT_LABELS:
                raise ActionError(f"unknown opponent {kind!r}; choose from {', '.join(SEAT_LABELS)}")
        if not 0.05 <= think_seconds <= 60:
            raise ActionError("the trainer's thinking time must be between 0.05 and 60 seconds")
        if card_mode not in ("fixed", "escalating"):
            raise ActionError("cards must be 'fixed' or 'escalating'")
        if not watching and not 0 <= human_seat < players:
            raise ActionError("no such seat")

        self.seed = int.from_bytes(os.urandom(6), "big") if seed is None else int(seed)
        self.think_seconds = float(think_seconds)
        self.card_mode = card_mode
        self.human = human_seat
        self.rules = Ruleset.classic(players=players, card_mode=card_mode)
        self.state = self.rules.new_game(self.seed)
        self.kinds: list[str] = list(opponents)
        if not watching:
            self.kinds.insert(human_seat, HUMAN)

        chooser = np.random.default_rng([self.seed, 0x5EA7])
        threads = threads or os.cpu_count() or 1
        if playouts is None:
            playouts = max(2000, int(PLAYOUTS_PER_SECOND * self.think_seconds))
        network = latest_value(SEARCH_MODEL)
        self.bots: list = []
        self.names: list[str] = []
        used: dict[str, int] = {}
        for seat, kind in enumerate(self.kinds):
            if kind == HUMAN:
                self.bots.append(None)
                self.names.append("You")
                continue
            if kind == TRAINER or kind in SMART:
                bot = MonteCarloBot(playouts=playouts, time_limit=self.think_seconds,
                                    threads=threads, seed=self.seed + seat,
                                    style=SMART.get(kind, "steady"),
                                    value=network, horizon=SEARCH_HORIZON if network else 0,
                                    plan=SEARCH_PLAN if kind == TRAINER else None)
            elif kind == RANDOM:
                bot = PersonaBot(random_persona(chooser), seed=self.seed + seat)
            else:
                bot = PersonaBot(PRESETS[kind], seed=self.seed + seat)
            self.bots.append(bot)
            used[kind] = used.get(kind, 0) + 1
            label = SEAT_LABELS[kind]
            self.names.append(label if opponents.count(kind) == 1 else f"{label} {used[kind]}")

        # The trained network that estimates who is winning.  "latest" = whatever
        # is in the model file at the moment it is asked; tests may set a Value or None.
        self.value: Union[Value, None, str] = "latest"

        # A hand-played game that is left unfinished counts as a loss: this is
        # the seat it was conceded to (see concede), or None.
        self.conceded_to: Optional[int] = None

        # Every move made, in order: with the seed, enough to replay the game.
        self.moves: list[list[int]] = []
        self.started = datetime.now()
        self.save_path: Optional[Path] = None
        if save_dir is not None:
            self.save_path = Path(save_dir) / (
                f"{self.started:%Y-%m-%d-%H%M%S}-{players}p-seed{self.seed}.json")

        self.events: list[dict] = []
        self._say(None, "start", f"New game: {players} players. "
                  f"{self.names[self.state.current_player]} "
                  f"{'go' if self.state.current_player == self.human else 'goes'} first.")

    # --- what the page shows -------------------------------------------------

    def view(self, since: int = 0) -> dict:
        """Everything needed to draw the game.  `since` = the last event number
        the page has already shown; only newer events are sent."""
        state = self.state
        board = self.rules.board
        data = snapshot(state)
        for p, entry in enumerate(data["players"]):
            entry["name"] = self.names[p]
            entry["kind"] = self.kinds[p]
        data.update({
            "seed": self.seed,
            "human": self.human,                 # None when the person is only watching
            "think_seconds": self.think_seconds,
            "card_mode": self.card_mode,
            "your_turn": not state.is_over and state.current_player == self.human,
            "hand": [] if self.human is None else
                    [card_info(board, c) for c in state.hand(self.human)],
            "legal": legal_actions(state) if (
                not state.is_over and state.current_player == self.human) else None,
            "events": [e for e in self.events if e["n"] > since],
            "last_event": len(self.events),
            "chances": self.chances(),
        })
        return data

    def chances(self) -> Optional[list[float]]:
        """The network's estimate of each seat's chance of winning, using only
        what the person (or, in a watched game, the player to move) can see.
        None if no network has been trained."""
        value = latest_value() if self.value == "latest" else self.value
        if value is None:
            return None
        return [round(float(c), 3) for c in value.of_state(self.state, self.human)]

    # --- moves ---------------------------------------------------------------

    def act(self, action: dict) -> None:
        """Make the person's move.  Raises ActionError if it is not allowed."""
        state = self.state
        if state.is_over:
            raise ActionError("the game is over")
        if self.human is None:
            raise ActionError("you are watching this game, not playing in it")
        if state.current_player != self.human:
            raise ActionError("it is not your turn")
        self._apply(self._to_move(action), None)

    def step(self) -> bool:
        """Let the bot to move make one move.  Returns False if there was
        nothing to do (the game is over, or it is the person's turn)."""
        state = self.state
        if state.is_over or state.current_player == self.human:
            return False
        bot = self.bots[state.current_player]
        move = bot.choose(state)
        note = why = None
        if isinstance(bot, MonteCarloBot) and bot.last is not None:
            seen = bot.last
            if seen.playouts[seen.chosen] >= 30:
                note = f"sees a {seen.scores[seen.chosen]:.0%} chance of winning"
            try:        # the reasons behind the move, in words (see search/explain.py)
                why = explain(state, move, seen, bot.model, self.names)
            except Exception:       # an explanation must never be able to stop a game
                why = None
        self._apply(move, note, why)
        return True

    @classmethod
    def resume(cls, path: os.PathLike, threads: Optional[int] = None) -> "PracticeGame":
        """Pick a saved game up where it stopped (see record.py), and keep
        saving it to the same file.  The trainers are shown every move again,
        so they come back knowing how the others have played."""
        saved = records.load(path)
        human = saved["human"]
        seats = [kind for kind in saved["seats"] if kind != HUMAN]
        game = cls(players=len(saved["seats"]), opponents=seats,
                   think_seconds=saved["think_seconds"], card_mode=saved["card_mode"],
                   seed=saved["seed"], threads=threads, human_seat=human)
        watchers = [(seat, bot) for seat, bot in enumerate(game.bots)
                    if isinstance(bot, MonteCarloBot)]
        for kind, a, b, c in saved["moves"]:
            move = Move(kind, a, b, c)
            mover = game.state.current_player
            for seat, bot in watchers:
                if seat != mover:
                    bot.observe(game.state, move)
            game.state.apply(move)
            game.moves.append([kind, a, b, c])
        game.events = list(saved["events"])
        game.conceded_to = saved.get("conceded_to")
        game.started = datetime.fromisoformat(saved["started"])
        game.save_path = Path(path)
        return game

    def record(self) -> dict:
        """The game so far as plain data: see record.py for what is in it."""
        state = self.state
        return {
            "format": records.FORMAT,
            "started": self.started.isoformat(timespec="seconds"),
            "saved": datetime.now().isoformat(timespec="seconds"),
            "seed": self.seed,
            "card_mode": self.card_mode,
            "think_seconds": self.think_seconds,
            "human": self.human,
            "seats": list(self.kinds),
            "names": list(self.names),
            "moves": self.moves,
            "over": bool(state.is_over),
            "winner": int(state.winner) if state.is_over else None,
            "conceded_to": self.conceded_to,
            "places": [int(r) for r in state.ranks],
            "owner": state.owner.tolist(),
            "armies": state.armies.tolist(),
            "events": self.events,
        }

    def leader(self, among: Optional[Sequence[int]] = None) -> int:
        """The seat most likely to win from here, among the given seats
        (default: everyone still in): the network's favourite if there is a
        network, otherwise whoever holds the most territories and armies."""
        state = self.state
        seats = [p for p in (range(len(self.names)) if among is None else among)
                 if state.is_alive(p)]
        chances = self.chances()
        if chances is not None:
            return max(seats, key=lambda p: chances[p])
        armies = state.armies
        return max(seats, key=lambda p: (state.territory_counts[p],
                                         int(armies[state.owner == p].sum())))

    def concede(self) -> Optional[int]:
        """The person is leaving this game unfinished.  If it had properly
        begun (two full rounds played) it is recorded as their loss, to the
        opponent then most likely to win.  Returns that seat, or None if the
        game does not count: finished, watched, or barely started."""
        state = self.state
        players = len(self.names)
        if self.human is None or state.is_over or state.turn <= 2 * players:
            return None
        others = [p for p in range(players) if p != self.human and state.is_alive(p)]
        if not others:
            return None
        self.conceded_to = self.leader(others)
        self.save()
        return self.conceded_to

    def save(self) -> None:
        """Write the game to its file, if it has one.  A full disk or a
        locked folder must not stop the game, so a failure is only noted."""
        if self.save_path is None:
            return
        try:
            records.write(self.save_path, self.record())
        except OSError as err:
            if not getattr(self, "_save_failed", False):
                self._save_failed = True
                print(f"Could not save the game to {self.save_path}: {err}", flush=True)

    def close(self) -> None:
        for bot in self.bots:
            if isinstance(bot, MonteCarloBot):
                bot.close()

    def _to_move(self, action: dict) -> Move:
        if not isinstance(action, dict):
            raise ActionError("a move must be a group of named values")
        kind = action.get("kind")
        try:
            if kind == "place":
                return Move.place(int(action["territory"]), int(action["armies"]))
            if kind == "trade":
                c1, c2, c3 = (int(c) for c in action["cards"])
                return Move.trade(c1, c2, c3)
            if kind == "attack":
                return Move.attack(int(action["from"]), int(action["to"]), int(action.get("dice", 0)))
            if kind == "blitz":
                return Move.blitz(int(action["from"]), int(action["to"]), int(action.get("keep", 1)))
            if kind == "occupy":
                return Move.occupy(int(action["armies"]))
            if kind == "fortify":
                return Move.fortify(int(action["from"]), int(action["to"]), int(action["armies"]))
            if kind == "end_attack":
                return Move.end_attack()
            if kind == "end_turn":
                return Move.end_turn()
        except (KeyError, TypeError, ValueError):
            raise ActionError(f"the {kind} move is missing something or has a bad number") from None
        raise ActionError(f"unknown kind of move: {kind!r}")

    def _apply(self, move: Move, note: Optional[str], why: Optional[str] = None) -> None:
        state = self.state
        board = self.rules.board
        T = board.territories
        p = state.current_player
        who = self.names[p]
        you = p == self.human
        kind = move.kind
        hands = state.hand_sizes
        mine_before = set(state.hand(p))
        alive_before = [state.is_alive(q) for q in range(len(self.names))]
        defender = int(state.owner[move.b]) if kind in (k.MV_ATTACK, k.MV_BLITZ) and \
            0 <= move.b < board.n_territories else -1
        armies_before = state.armies.copy()
        pending_before = state.pending
        occupy_before = state.pending_occupy
        before = state.copy()
        try:
            state.apply(move)
        except IllegalMove as err:
            raise ActionError(str(err).split(":")[0].capitalize() + ".") from None
        for seat, bot in enumerate(self.bots):          # trainers learn how the others play
            if seat != p and isinstance(bot, MonteCarloBot):
                bot.observe(before, move)
        self.moves.append([int(x) for x in move])

        extra: dict = {}
        if kind == k.MV_PLACE:
            text = f"{who} placed {move.c} on {T[move.a]}."
            extra = {"to": move.a}
        elif kind == k.MV_TRADE:
            gained = state.pending - pending_before
            text = f"{who} traded three cards for {gained} armies."
            bonus = np.flatnonzero(state.armies > armies_before)
            if len(bonus):
                text += f" Two extra went straight onto {T[int(bonus[0])]}."
                extra = {"to": int(bonus[0])}
        elif kind in (k.MV_ATTACK, k.MV_BLITZ):
            lost, killed = state.last_losses
            captured = state.owner[move.b] == p
            verb = "blitzed" if kind == k.MV_BLITZ else "attacked"
            text = (f"{who} {verb} {T[move.b]} ({self.names[defender]}) from {T[move.a]}: "
                    f"lost {lost}, killed {killed}.")
            if captured:
                text += " Captured."
            extra = {"from": move.a, "to": move.b, "lost": lost, "killed": killed,
                     "captured": bool(captured), "defender": defender}
        elif kind == k.MV_OCCUPY:
            text = f"{who} moved {move.c} into {T[occupy_before[1]]}."
            extra = {"from": occupy_before[0], "to": occupy_before[1]}
        elif kind == k.MV_FORTIFY:
            text = f"{who} moved {move.c} from {T[move.a]} to {T[move.b]} and ended the turn."
            extra = {"from": move.a, "to": move.b}
        elif kind == k.MV_END_ATTACK:
            text = f"{who} stopped attacking."
        else:
            text = f"{who} ended the turn."
        if kind in (k.MV_FORTIFY, k.MV_END_TURN) and state.hand_sizes[p] > hands[p]:
            drawn = sorted(set(state.hand(p)) - mine_before)
            if you and drawn:
                text += f" You earned a card: {card_info(board, drawn[0])['name']}."
            else:
                text += " Earned a card."
        if note:
            extra["note"] = note
        if why:
            extra["why"] = why
        self._say(p, KIND_NAMES[kind], text, **extra)

        for q, was_alive in enumerate(alive_before):
            if was_alive and not state.is_alive(q):
                taken = hands[q]
                cards = f" and took {'their' if q != self.human else 'your'} " \
                        f"{taken} card{'s' if taken != 1 else ''}" if taken else ""
                gone = "You are" if q == self.human else f"{self.names[q]} is"
                self._say(p, "eliminated", f"{gone} out of the game. {who} knocked "
                          f"{'you' if q == self.human else 'them'} out{cards}.", out=q)
        if state.is_over:
            won = "You win" if state.winner == self.human else f"{self.names[state.winner]} wins"
            self._say(state.winner, "over", f"{won} the game.")
        elif state.current_player != p:
            nxt = state.current_player
            turn = "Your turn" if nxt == self.human else f"{self.names[nxt]}'s turn"
            self._say(nxt, "turn", f"{turn}: {state.pending} armies to place.")
        self.save()

    def _say(self, player: Optional[int], kind: str, text: str, **extra) -> None:
        event = {"n": len(self.events) + 1, "player": player, "kind": kind, "text": text,
                 "turn": self.state.turn}
        event.update(extra)
        self.events.append(event)
