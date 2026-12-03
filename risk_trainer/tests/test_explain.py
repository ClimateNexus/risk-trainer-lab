"""The trainer's reasons for a move, in words: every sentence must be a fact
about the position or the look-ahead's own numbers."""
import re

import numpy as np
import pytest

from risk_trainer.bots import PRESETS, PersonaBot
from risk_trainer.engine import Board, Move, Ruleset
from risk_trainer.engine import kernel as k
from risk_trainer.play import PracticeGame
from risk_trainer.search import Decision
from risk_trainer.search.explain import WORD_LIMIT, explain

BOARD = Board.classic()
T = BOARD.tid
NAMES = ["Trainer", "Turtle", "Aggressor"]


def position(mine, theirs, armies=None, third=("Japan",), phase="attack", hands=None, **more):
    """Three players on the classic map: player 0 owns `mine`, player 2 owns
    `third`, player 1 owns `theirs`; everything else is player 1's too."""
    owner = [1] * BOARD.n_territories
    for name in mine:
        owner[T(name)] = 0
    for name in third:
        owner[T(name)] = 2
    for name in theirs:
        owner[T(name)] = 1
    count = [3] * BOARD.n_territories
    for name, n in (armies or {}).items():
        count[T(name)] = n
    rules = Ruleset.classic(players=3)
    return rules.make_state(owner, count, current_player=0, phase=phase, hands=hands, **more)


def decide(moves, scores, chosen, playouts=None):
    n = len(moves)
    playouts = np.full(n, 400) if playouts is None else np.array(playouts)
    return Decision(0, list(moves), np.array(scores, float), np.zeros(n, np.int32), playouts,
                    chosen, 0.1)


def percents(text):
    return re.findall(r"(\d+)% (?:to win|for)", text)


# --- facts about attacks -------------------------------------------------------------

def test_a_capture_that_completes_a_continent_says_so_with_the_bonus():
    state = position(["Venezuela", "Brazil", "Argentina"], ["Peru"],
                     {"Brazil": 9, "Peru": 2})
    text = explain(state, Move.blitz(T("Brazil"), T("Peru"), 1), names=NAMES)
    bonus = BOARD.continent_bonus[BOARD.cid("South America")]
    assert f"complete South America (+{bonus} a turn)" in text
    assert "Attacks Peru from Brazil, 8 against 2" in text
    assert "earn this turn's card" in text                    # nothing captured yet this turn
    assert "break" not in text and "knock" not in text

    # Two short of the continent: progress is reported, completion is not.
    state = position(["Venezuela", "Brazil"], ["Peru", "Argentina"], {"Brazil": 9})
    text = explain(state, Move.blitz(T("Brazil"), T("Peru"), 3), names=NAMES)
    assert "complete" not in text and "give it 3 of 4 in South America" in text
    assert "6 against 3, keeping 3 back" in text


def test_breaking_a_continent_and_knocking_a_player_out_are_said():
    held = ["Venezuela", "Peru", "Brazil", "Argentina"]
    state = position(["North Africa"], held, {"North Africa": 12, "Brazil": 2})
    text = explain(state, Move.blitz(T("North Africa"), T("Brazil"), 1), names=NAMES)
    assert "break Turtle's hold on South America (their +2 a turn)" in text

    state = position(["Kamchatka"], [], {"Kamchatka": 10, "Japan": 1}, third=("Japan",),
                     hands=[[], [], [T("Peru"), T("Brazil")]])
    move = Move.blitz(T("Kamchatka"), T("Japan"), 1)
    assert "knock Aggressor out and win their 2 cards" in explain(state, move, names=NAMES)
    you = explain(state, move, names=["Trainer", "Turtle", "You"])
    assert "knock you out and win your 2 cards" in you and "Aggressor" not in you
    assert "almost certain to take it" in you                 # 9 against 1


# --- the look-ahead's numbers ----------------------------------------------------------

def test_the_percentages_are_the_decisions_own_scores():
    state = position(["Venezuela", "Brazil", "Argentina"], ["Peru"], {"Brazil": 9, "Peru": 2})
    attack = Move.blitz(T("Brazil"), T("Peru"), 1)
    decision = decide([Move.end_attack(), attack], [0.3571, 0.4612], chosen=1)
    text = explain(state, attack, decision, names=NAMES)
    assert "Its look-ahead gives 46% to win this way, against 36% for stopping." in text
    assert percents(text) == ["46", "36"]
    # The same attack with a different keep-back is not offered as "the alternative".
    twin = Move.blitz(T("Brazil"), T("Peru"), 4)
    decision = decide([Move.end_attack(), attack, twin], [0.20, 0.50, 0.90], chosen=1)
    assert percents(explain(state, attack, decision, names=NAMES)) == ["50", "20"]


def test_a_default_move_with_nothing_clearly_better_says_so():
    state = position(["Venezuela", "Brazil", "Argentina"], ["Peru"], {"Brazil": 9, "Peru": 2})
    attack = Move.blitz(T("Brazil"), T("Peru"), 1)
    stop = Move.end_attack()
    close = explain(state, stop, decide([stop, attack], [0.41, 0.44], chosen=0), names=NAMES)
    assert "Its default move; nothing else was clearly better (41% to win, 44% for attacking Peru)" in close
    agreed = explain(state, stop, decide([stop, attack], [0.41, 0.30], chosen=0), names=NAMES)
    assert "Its default move, and the look-ahead agrees: 41% to win, 30% for attacking Peru." in agreed
    # The default move chosen in its "then stop" form is still the default.
    again = decide([attack, stop, attack], [0.40, 0.30, 0.45], chosen=2)
    assert "Its default move" in explain(state, attack, again, names=NAMES)
    alone = explain(state, stop, decide([stop], [0.5], chosen=0), names=NAMES)
    assert alone.endswith("It weighed no other move here.")


def test_rough_figures_are_left_out():
    state = position(["Venezuela", "Brazil", "Argentina"], ["Peru"], {"Brazil": 9, "Peru": 2})
    attack, stop = Move.blitz(T("Brazil"), T("Peru"), 1), Move.end_attack()
    few = explain(state, attack, decide([stop, attack], [0.2, 0.9], 1, playouts=[10, 10]),
                  names=NAMES)
    assert "%" not in few.split(":", 1)[1].split(".", 1)[1]    # only the battle odds remain
    # A rival dropped early, after far fewer simulated games, is not quoted.
    other = Move.blitz(T("Brazil"), T("Peru"), 1)._replace(a=T("Venezuela"))
    text = explain(state, attack, decide([stop, attack, other], [0.30, 0.50, 0.99], 1,
                                         playouts=[400, 400, 40]), names=NAMES)
    assert percents(text) == ["50", "30"]


# --- what it has made of an opponent -------------------------------------------------------

class Read:
    """Stands in for an OpponentModel with one fixed belief."""
    players = 3

    def __init__(self, dials, agreement=0.9, known=True):
        self._dials, self._agreement, self._known = np.array(dials, float), agreement, known

    def known(self, q):
        return self._known

    def agreement(self, q):
        return self._agreement

    def estimate(self, q):
        return self._dials


def test_a_read_of_the_opponent_is_quoted_only_when_it_can_be_trusted():
    state = position(["Venezuela", "Brazil", "Argentina"], ["Peru"], {"Brazil": 9, "Peru": 2})
    attack = Move.blitz(T("Brazil"), T("Peru"), 1)
    cautious = PRESETS["turtle"].dials
    assert "It reads Turtle as cautious, unlikely to hit back." in \
        explain(state, attack, None, Read(cautious), NAMES)
    assert "It reads Turtle as one to hit back hard." in \
        explain(state, attack, None, Read(PRESETS["spiteful"].dials), NAMES)
    assert "reads" not in explain(state, attack, None, Read(cautious, agreement=0.5), NAMES)
    assert "reads" not in explain(state, attack, None, Read(cautious, known=False), NAMES)
    assert "reads" not in explain(state, attack, None, Read([0.5] * 6), NAMES)


# --- placing, trading and the rest ------------------------------------------------------------

def test_placing_names_the_threat_and_what_the_territory_guards():
    mine = ["Venezuela", "Peru", "Brazil", "Argentina"]
    state = position(mine, [], {"Brazil": 4, "North Africa": 11}, phase="reinforce")
    text = explain(state, Move.place(T("Brazil"), 3), names=NAMES)
    assert "Places 3 on Brazil, making 7 there, facing Turtle's 11 in North Africa." in text
    assert "Brazil guards its South America (+2 a turn)." in text

    state = position(["Venezuela", "Brazil", "Argentina"], ["Peru"], {"Brazil": 4},
                     phase="reinforce")
    text = explain(state, Move.place(T("Brazil"), 3), names=NAMES)
    assert "Peru next door is the last territory it lacks in South America (+2 a turn)." in text


def test_a_trade_says_what_it_paid_and_whether_it_was_forced():
    cards = [T("Alaska"), T("Alberta"), T("Ontario"), T("Peru"), T("Brazil")]
    same = [c for c in cards if BOARD.card_symbol[c] == BOARD.card_symbol[cards[0]]]
    state = position(["Brazil"], [], phase="reinforce", hands=[cards, [], []])
    trade = next(m.move() for m in state.legal_moves() if m.kind == k.MV_TRADE)
    text = explain(state, trade, names=NAMES)
    after = state.copy().apply(trade)
    assert f"Trades three of its 5 cards for {after.pending - state.pending} armies" in text
    assert "as the rules require" in text and same is not None
    state = position(["Brazil"], [], phase="reinforce", hands=[cards[:4], [], []])
    trades = [m.move() for m in state.legal_moves() if m.kind == k.MV_TRADE]
    if trades:
        assert "though it could have held them" in explain(state, trades[0], names=NAMES)


def test_every_kind_of_move_gets_a_short_true_to_form_explanation():
    """Follow real games: every move is explained, briefly, with and without
    look-ahead figures."""
    rules = Ruleset.classic(players=4)
    rng = np.random.default_rng(0)
    seen = set()
    for seed in range(3):
        state = rules.new_game(seed)
        bots = [PersonaBot(PRESETS["aggressor"], seed=10 * seed + p) for p in range(4)]
        for _ in range(700):
            if state.is_over:
                break
            move = bots[state.current_player].choose(state)
            plain = explain(state, move)
            others = [m.move() for m in state.legal_moves()][:6]
            decision = decide([move] + others, rng.random(len(others) + 1),
                              chosen=0)
            scored = explain(state, move, decision)
            for text in (plain, scored):
                assert text and text[0].isupper() and text.endswith(".")
                assert len(text.split()) <= WORD_LIMIT
            seen.add(move.kind)
            state.apply(move)
    assert seen == {k.MV_TRADE, k.MV_PLACE, k.MV_BLITZ, k.MV_END_ATTACK, k.MV_OCCUPY,
                    k.MV_FORTIFY, k.MV_END_TURN}


def test_moving_in_and_fortifying_say_what_each_side_faces():
    state = position(["Venezuela", "Brazil", "Argentina"], ["Peru"],
                     {"Brazil": 9, "Peru": 1, "North Africa": 6, "Central America": 4})
    state.apply(Move.blitz(T("Brazil"), T("Peru"), 1))
    assert state.phase == k.PH_OCCUPY
    src, dst, least = state.pending_occupy
    left = int(state.armies[src]) - least
    text = explain(state, Move.occupy(least), names=NAMES)
    assert f"Moves {least} into Peru" in text and f"leaves {left} in Brazil" in text
    assert "facing Turtle's 6 in North Africa" in text

    state = position(["Venezuela", "Peru", "Brazil", "Argentina"], [],
                     {"Argentina": 5, "Brazil": 2, "North Africa": 6}, phase="fortify")
    text = explain(state, Move.fortify(T("Argentina"), T("Brazil"), 4), names=NAMES)
    assert "Moves 4 from Argentina (keeping 1 there, with no enemy beside it)" in text
    assert "to Brazil, making 6, facing Turtle's 6 in North Africa." in text


# --- on the practice board ----------------------------------------------------------------------

def test_a_watched_game_gives_reasons_for_trainer_moves_only():
    game = PracticeGame(players=3, opponents=["trainer", "turtle", "aggressor"], human_seat=None,
                        seed=6, think_seconds=0.2, playouts=120, threads=1)
    for _ in range(150):
        if not game.step():
            break
    events = game.view()["events"]
    moves = {"trade", "place", "attack", "blitz", "end_attack", "occupy", "fortify", "end_turn"}
    by_trainer = [e for e in events if e["player"] == 0 and e["kind"] in moves]
    by_others = [e for e in events if e["player"] != 0 and e["kind"] in moves]
    assert len(by_trainer) > 10 and len(by_others) > 10
    assert all(e.get("why") for e in by_trainer)
    assert not any("why" in e for e in by_others)
    assert not any("why" in e for e in events if e["kind"] not in moves)
    assert all(len(e["why"].split()) <= WORD_LIMIT for e in by_trainer)
    assert game.record()["events"] == events                  # the reasons are saved with the game
    game.close()
