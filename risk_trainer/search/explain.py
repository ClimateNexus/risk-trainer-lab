"""Why the trainer made a move, in one to three plain sentences.

    explain(state, move, trainer.last, trainer.model, names)
    -> "Attacks Peru from Brazil, 67 against 6: almost certain to take it.
        Taking it would complete South America (+2 a turn).  Its look-ahead
        gives 46% to win this way, against 36% for stopping."

The trainer does not have intentions: it plays each option out many times
and takes the one that won most often.  So nothing here is a motive.  Every
sentence is either a fact about the position (the odds of the battle, a
continent completed or broken, a card earned, the enemy stack next door, how
it has seen an opponent play) or the look-ahead's own numbers for the move
and for the alternative it rated next.  The facts are the things a person
would weigh; the numbers are what actually decided it.

`state` is the position the move was made from.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from ..bots import persona_kernel as pk
from ..engine import kernel as k
from ..engine.state import GameState, Move

WORD_LIMIT = 45         # the whole explanation stays under about this many words
ENOUGH_PLAYOUTS = 30    # fewer than this and a look-ahead figure means little
TRUSTED_READ = 0.60     # how often the best style must match a player before a read is quoted
HIGH, LOW = 0.65, 0.40  # dial values that count as "clearly so" and "clearly not"


# --- small words -------------------------------------------------------------------

def _is_you(names: Sequence[str], q: int) -> bool:
    return names[q] == "You"


def _whose(names: Sequence[str], q: int) -> str:
    return "your" if _is_you(names, q) else f"{names[q]}'s"


def _who(names: Sequence[str], q: int) -> str:
    return "you" if _is_you(names, q) else names[q]


def _their(names: Sequence[str], q: int) -> str:
    return "your" if _is_you(names, q) else "their"


def _count(n: int, one: str, many: str) -> str:
    return f"{n} {one if n == 1 else many}"


def _odds(p: float) -> str:
    if p >= 0.995:
        return "almost certain to take it"
    if p < 0.005:
        return "almost no chance of taking it"
    return f"about {p:.0%} to take it"


def _words(text: str) -> int:
    return len(text.split())


# --- facts about a position ----------------------------------------------------------

def _threat(state: GameState, t: int, me: int, owner: Optional[np.ndarray] = None):
    """The biggest enemy stack next to territory t: (armies, territory, player), or None."""
    owner = state.owner if owner is None else owner
    best = None
    for u in state.rules.board.neighbours[t]:
        if owner[u] != me and (best is None or state.armies[u] > best[0]):
            best = (int(state.armies[u]), int(u), int(owner[u]))
    return best


def _facing(state, t, me, names, owner=None) -> str:
    """'facing Turtle's 21 in North Africa', or 'with no enemy beside it'."""
    threat = _threat(state, t, me, owner)
    if threat is None:
        return "with no enemy beside it"
    armies, where, q = threat
    return f"facing {_whose(names, q)} {armies} in {state.rules.board.territories[where]}"


def _holder(state: GameState, continent: int, owner: Optional[np.ndarray] = None) -> int:
    """The player who owns all of a continent, or -1."""
    owner = state.owner if owner is None else owner
    members = state.rules.board.continent_members[continent]
    first = int(owner[members[0]])
    return first if all(owner[t] == first for t in members) else -1


def _owned_in(state: GameState, continent: int, me: int) -> tuple[int, int]:
    members = state.rules.board.continent_members[continent]
    return sum(1 for t in members if state.owner[t] == me), len(members)


def _read(model, names: Sequence[str], q: int) -> str:
    """What the trainer has made of player q from their moves, if it has seen
    enough and its best-fitting style really does predict them."""
    if model is None or q >= model.players or not model.known(q):
        return ""
    if model.agreement(q) < TRUSTED_READ:
        return ""
    dials = model.estimate(q)
    who = _who(names, q)
    if dials[pk.D_SPITE] >= HIGH:
        return f"It reads {who} as one to hit back hard."
    if dials[pk.D_AGGRESSION] >= HIGH:
        return f"It reads {who} as quick to attack."
    if dials[pk.D_CAUTION] >= HIGH and dials[pk.D_AGGRESSION] <= LOW:
        return f"It reads {who} as cautious, unlikely to hit back."
    if dials[pk.D_CONTINENT] >= HIGH:
        return f"It reads {who} as set on holding continents."
    if dials[pk.D_OPPORTUNISM] >= HIGH:
        return f"It reads {who} as one to pick on the weak."
    return ""


# --- the look-ahead's own numbers ------------------------------------------------------

def _same_choice(a: Move, b: Move) -> bool:
    """Two candidates a reader would call the same move (a blitz with a
    different keep-back, a placement of a different size on one territory)."""
    if a.kind != b.kind:
        return False
    if a.kind in (k.MV_BLITZ, k.MV_ATTACK):
        return a.a == b.a and a.b == b.b
    if a.kind == k.MV_PLACE:
        return a.a == b.a
    return tuple(a) == tuple(b)


def _short(state: GameState, move: Move, chosen: Move) -> str:
    """An alternative, in a few words, as it reads next to the chosen move."""
    T = state.rules.board.territories
    kind = move.kind
    if kind == k.MV_END_ATTACK:
        return "stopping"
    if kind in (k.MV_BLITZ, k.MV_ATTACK):
        if chosen.kind in (k.MV_BLITZ, k.MV_ATTACK) and chosen.b == move.b:
            return f"attacking it from {T[move.a]}"
        return f"attacking {T[move.b]}"
    if kind == k.MV_PLACE:
        return f"placing on {T[move.a]}"
    if kind == k.MV_OCCUPY:
        return f"moving {move.c} in"
    if kind == k.MV_FORTIFY:
        if chosen.kind == k.MV_FORTIFY and chosen.a == move.a:
            return f"sending them to {T[move.b]}" if chosen.b != move.b else f"moving {move.c}"
        return f"moving {move.c} from {T[move.a]} to {T[move.b]}"
    if kind == k.MV_END_TURN:
        return "moving nothing"
    return "trading cards"


def _lookahead(state: GameState, decision, brief: bool = False) -> str:
    """The look-ahead's verdict: this move's win rate in its simulated games
    next to the best other move that got the same amount of testing.  `brief`
    leaves the other move out."""
    if decision is None:
        return ""
    if len(decision.moves) < 2:
        return "It weighed no other move here."
    i = int(decision.chosen)
    chosen = decision.moves[i]
    if decision.playouts[i] < ENOUGH_PLAYOUTS:
        return ""
    mine = f"{decision.scores[i]:.0%}"
    # Move 0 is always the base style's own; the same move may appear again,
    # scored as "then stop", and is still its default to anyone watching.
    default = tuple(decision.moves[0]) == tuple(chosen)
    # Weak options are dropped early, after few simulated games, so their
    # figures are rough: compare only with moves tested as much as this one.
    rivals = [j for j, m in enumerate(decision.moves)
              if j != i and not _same_choice(m, chosen)
              and decision.playouts[j] >= max(ENOUGH_PLAYOUTS, 0.9 * decision.playouts[i])]
    if brief or not rivals:
        return f"Its default move: {mine} to win in its look-ahead." if default else \
            f"Its look-ahead gives {mine} to win this way."
    best = max(rivals, key=lambda j: decision.scores[j])
    theirs = f"{decision.scores[best]:.0%}"
    other = _short(state, decision.moves[best], chosen)
    if not default:
        return f"Its look-ahead gives {mine} to win this way, against {theirs} for {other}."
    if decision.scores[best] > decision.scores[i]:
        return (f"Its default move; nothing else was clearly better ({mine} to win, "
                f"{theirs} for {other}).")
    return f"Its default move, and the look-ahead agrees: {mine} to win, {theirs} for {other}."


# --- one explainer per kind of move ---------------------------------------------------

def _attack(state, move, me, names, reasons_max):
    board = state.rules.board
    T = board.territories
    a, b = move.a, move.b
    q = int(state.owner[b])
    mine, theirs = int(state.armies[a]), int(state.armies[b])
    if move.kind == k.MV_BLITZ:
        keep = max(1, int(move.c))
        sent = mine - keep
        using = f"{sent} against {theirs}" if keep == 1 else \
            f"{sent} against {theirs}, keeping {keep} back"
        main = (f"Attacks {T[b]} from {T[a]}, {using}: "
                f"{_odds(float(pk.win_prob(sent, theirs)))}.")
    else:
        main = (f"Rolls once at {T[b]} from {T[a]}, {mine} against {theirs}: "
                f"{_odds(float(pk.win_prob(mine - 1, theirs)))} if it kept going.")

    reasons = []
    if state.s[k.S_TERR + q] == 1:
        cards = int(state.hand_sizes[q])
        prize = f" and win {_their(names, q)} {_count(cards, 'card', 'cards')}" if cards else ""
        reasons.append(f"knock {_who(names, q)} out{prize}")
    c = board.continent_of[b]
    have, size = _owned_in(state, c, me)
    bonus = board.continent_bonus[c]
    if have == size - 1:
        reasons.append(f"complete {board.continents[c]} (+{bonus} a turn)")
    if _holder(state, c) == q:
        reasons.append(f"break {_whose(names, q)} hold on {board.continents[c]} "
                       f"({_their(names, q)} +{bonus} a turn)")
    if state.s[k.S_CAPTURED] == 0:
        reasons.append("earn this turn's card")
    if have < size - 1 and have >= 1:
        reasons.append(f"give it {have + 1} of {size} in {board.continents[c]}")
    reasons = reasons[:reasons_max]
    why = f"Taking it would {' and '.join(reasons)}." if reasons else ""
    return main, why, q


def _place(state, move, me, names, reasons_max):
    board = state.rules.board
    T = board.territories
    a, n = move.a, int(move.c)
    after = int(state.armies[a]) + n
    main = (f"Places {n} on {T[a]}, making {after} there, {_facing(state, a, me, names)}.")
    extra = ""
    c = board.continent_of[a]
    if _holder(state, c) == me:
        extra = f"{T[a]} guards its {board.continents[c]} (+{board.continent_bonus[c]} a turn)."
    else:
        for u in board.neighbours[a]:
            if state.owner[u] == me:
                continue
            cu = board.continent_of[u]
            have, size = _owned_in(state, cu, me)
            holder = _holder(state, cu)
            if have == size - 1:
                extra = (f"{T[u]} next door is the last territory it lacks in "
                         f"{board.continents[cu]} (+{board.continent_bonus[cu]} a turn).")
                break
            if holder >= 0 and holder != me and not extra:
                extra = (f"{T[u]} next door is part of {_whose(names, holder)} "
                         f"{board.continents[cu]} (+{board.continent_bonus[cu]} a turn).")
    threat = _threat(state, a, me)
    return main, (extra if reasons_max else ""), (threat[2] if threat else -1)


def _trade(state, move, me, names, reasons_max):
    T = state.rules.board.territories
    held = int(state.hand_sizes[me])
    forced = state.must_trade()
    after = state.copy()
    after.apply(move)
    gained = int(after.pending - state.pending)
    main = f"Trades three of its {held} cards for {gained} armies"
    main += ", as the rules require with that many." if forced else \
        ", though it could have held them."
    extra = ""
    grown = np.flatnonzero(after.armies > state.armies)
    if len(grown):
        extra = f"Two more go straight onto {T[int(grown[0])]}, which one of the cards shows."
    return main, (extra if reasons_max else ""), -1


def _occupy(state, move, me, names, reasons_max):
    T = state.rules.board.territories
    src, dst, least = state.pending_occupy
    n = int(move.c)
    left = int(state.armies[src]) - n
    least_note = " (the fewest allowed)" if n == least and left > 1 else ""
    main = (f"Moves {n} into {T[dst]}{least_note}, {_facing(state, dst, me, names)}, "
            f"and leaves {left} in {T[src]}, {_facing(state, src, me, names)}.")
    return main, "", -1


def _fortify(state, move, me, names, reasons_max):
    T = state.rules.board.territories
    a, b, n = move.a, move.b, int(move.c)
    left = int(state.armies[a]) - n
    after = int(state.armies[b]) + n
    main = (f"Moves {n} from {T[a]} (keeping {left} there, {_facing(state, a, me, names)}) "
            f"to {T[b]}, making {after}, {_facing(state, b, me, names)}.")
    threat = _threat(state, b, me)
    return main, "", (threat[2] if threat else -1)


def _end_attack(state, move, me, names, reasons_max):
    T = state.rules.board.territories
    blitzes = [(a, b) for kind, a, b, c, lo, hi in state.legal_array().tolist()
               if kind == k.MV_BLITZ]
    if not blitzes:
        return "Has no attack it can make.", "", -1
    main = "Stops attacking, with this turn's card already earned." if state.s[k.S_CAPTURED] \
        else "Stops attacking without a capture, so it earns no card this turn."
    best = max(blitzes, key=lambda ab: float(pk.win_prob(int(state.armies[ab[0]]) - 1,
                                                         int(state.armies[ab[1]]))))
    a, b = best
    sent, theirs = int(state.armies[a]) - 1, int(state.armies[b])
    extra = (f"Its best odds left were {T[a]} into {T[b]}, {sent} against {theirs}: "
             f"{_odds(float(pk.win_prob(sent, theirs)))}.")
    return main, (extra if reasons_max else ""), -1


def _end_turn(state, move, me, names, reasons_max):
    can_move = any(kind == k.MV_FORTIFY for kind, *_ in state.legal_array().tolist())
    if not can_move:
        return "Ends the turn: it has no armies it could move.", "", -1
    return "Ends the turn without moving any armies between its territories.", "", -1


_EXPLAINERS = {
    k.MV_TRADE: _trade, k.MV_PLACE: _place, k.MV_ATTACK: _attack, k.MV_BLITZ: _attack,
    k.MV_END_ATTACK: _end_attack, k.MV_OCCUPY: _occupy, k.MV_FORTIFY: _fortify,
    k.MV_END_TURN: _end_turn,
}


def explain(state: GameState, move: Move, decision=None, model=None,
            names: Optional[Sequence[str]] = None) -> str:
    """One to three sentences on the move `move` made from `state`.

    decision   the trainer's ``last`` Decision for this move (its candidate
               moves and their look-ahead scores), or None
    model      its OpponentModel (what it believes about each player), or None
    names      what to call each seat (default "Player 1" ...); the seat named
               "You" is addressed as "you"
    """
    move = Move(*(int(x) for x in move))
    me = state.current_player
    if names is None:
        names = [f"Player {p + 1}" for p in range(state.rules.settings.players)]
    build = _EXPLAINERS[move.kind]
    # Say as much as fits: drop the read of the opponent first, then the
    # supporting facts one at a time, then the look-ahead's alternative.
    for reasons_max, with_read, brief in ((2, True, False), (2, False, False), (1, False, False),
                                          (0, False, False), (0, False, True)):
        main, why, about = build(state, move, me, names, reasons_max)
        read = _read(model, names, about) if with_read and about >= 0 else ""
        look = _lookahead(state, decision, brief)
        text = " ".join(part for part in (main, why, read, look) if part)
        if _words(text) <= WORD_LIMIT:
            return text
    return main
