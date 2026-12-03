"""Persona bots: each dial does what it says, and whole games stay legal."""
import hashlib
import os
import subprocess
import sys

import numpy as np
import pytest

from risk_trainer.bots import (
    DIAL_NAMES, PRESETS, STAT_NAMES, Persona, PersonaBot, as_persona, bot_rng, persona_games,
    random_persona,
)
from risk_trainer.bots import persona_kernel as pk
from risk_trainer.engine import Move, Ruleset, play_game
from risk_trainer.engine import kernel as k
from risk_trainer.engine.odds import win_probability

from .conftest import cards, classic_position

SEEDS = range(25)       # decisions carry a little randomness, so each is tried with many seeds


def only(**dials) -> Persona:
    """A persona that is middling on everything except the dials given."""
    return Persona("test", **dials)


def choices(state, persona):
    """The move the persona picks in this position, once per seed."""
    return [PersonaBot(persona, seed=s).choose(state) for s in SEEDS]


# --- personas as data ------------------------------------------------------

def test_presets_and_dials():
    assert {"aggressor", "turtle", "continent_grabber", "spiteful", "opportunist"} <= set(PRESETS)
    for name, persona in PRESETS.items():
        assert persona.name == name and persona.dials.shape == (len(DIAL_NAMES),)
        assert as_persona(name) is persona
    assert len({tuple(p.dials) for p in PRESETS.values()}) == len(PRESETS)
    top = {dial: max(PRESETS.values(), key=lambda p: getattr(p, dial)).name for dial in DIAL_NAMES}
    assert top == {"aggression": "aggressor", "caution": "turtle", "spite": "spiteful",
                   "continent_focus": "continent_grabber", "opportunism": "opportunist",
                   "card_hoarding": "turtle"}
    assert Persona.from_dials(PRESETS["turtle"].dials, "turtle") == PRESETS["turtle"]
    with pytest.raises(ValueError):
        Persona("bad", aggression=1.5)
    with pytest.raises(KeyError):
        as_persona("pirate")


def test_random_persona_is_reproducible_and_in_range():
    a, b, c = random_persona(7), random_persona(7), random_persona(8)
    assert a == b and a != c
    assert all(0.0 <= x <= 1.0 for x in a.dials)
    rng = np.random.default_rng(1)
    assert random_persona(rng) != random_persona(rng)


def test_win_chance_table_matches_the_exact_odds():
    for attackers in (1, 2, 3, 5, 9, 17, 30):
        for defenders in (1, 2, 4, 8, 16, 30):
            assert pk.win_prob(attackers, defenders) == pytest.approx(
                win_probability(attackers + 1, defenders), abs=1e-12)
    assert pk.win_prob(0, 3) == 0.0 and pk.win_prob(3, 0) == 1.0
    assert pk.win_prob(400, 20) > 0.999 and pk.win_prob(20, 400) < 0.001
    assert 0.5 < pk.win_prob(300, 280) < pk.win_prob(300, 200)      # big battles are scaled down


# --- cards -----------------------------------------------------------------

def hand_position(rules, hand):
    return classic_position(rules, {"Japan": (0, 3)}, default=(1, 3), hands=[hand])


def test_card_hoarding_decides_when_to_trade(classic):
    low = cards(classic, "Siam", "New Guinea", "Mongolia")              # three infantry: 4 armies
    best = cards(classic, "Siam", "Madagascar", "Western Australia")    # one of each: 10 armies
    eager, middling, hoarder = only(card_hoarding=0.0), only(card_hoarding=0.5), only(card_hoarding=1.0)

    def trades(persona, hand):
        return PersonaBot(persona).choose(hand_position(classic, hand)).kind == k.MV_TRADE

    assert trades(eager, low)
    assert not trades(middling, low) and trades(middling, best)
    assert not trades(hoarder, low) and not trades(hoarder, best)
    assert not trades(hoarder, best + cards(classic, "Peru"))          # four cards: still sitting
    assert trades(hoarder, low + cards(classic, "Madagascar", "Western Australia"))   # five: forced


def test_forced_trade_picks_the_most_valuable_set(classic):
    hand = cards(classic, "Siam", "New Guinea", "Mongolia", "Madagascar", "Western Australia")
    state = hand_position(classic, hand)
    move = PersonaBot(only(card_hoarding=1.0)).choose(state)
    assert move.kind == k.MV_TRADE
    before = state.pending
    state.apply(move)
    assert state.pending == before + 10


def test_trade_lists_the_card_that_earns_the_territory_bonus_first(classic):
    state = hand_position(classic, cards(classic, "Siam", "Madagascar", "Japan"))
    move = PersonaBot(only(card_hoarding=0.0)).choose(state)
    assert move.kind == k.MV_TRADE and move.a == classic.board.tid("Japan")
    state.apply(move)
    assert state.armies[classic.board.tid("Japan")] == 3 + 2


# --- attacks ---------------------------------------------------------------

def spite_position(rules, grudge):
    """Player 0 has 8 armies in Western United States.  Player 1, who may have
    wronged them, sits next door with 8 (a losing fight); player 2 has a lone
    army in Alberta (an easy capture)."""
    state = classic_position(rules, {
        "Western United States": (0, 8), "Central America": (1, 8), "Alberta": (2, 1),
        "Venezuela": (1, 5), "Peru": (1, 5), "Brazil": (1, 5), "Argentina": (1, 5),
    }, default=(2, 3), phase="attack")
    state.mem[0 * k.MAX_PLAYERS + 1] = grudge
    return state


def test_spite_retaliates_at_bad_odds_with_everything(classic):
    b = classic.board
    src, offender, easy = b.tid("Western United States"), b.tid("Central America"), b.tid("Alberta")
    assert pk.win_prob(7, 8) < 0.5
    furious = spite_position(classic, grudge=8.0)
    for move in choices(furious, only(spite=1.0)):
        assert move == Move.blitz(src, offender, 1)        # all in, nothing kept back
    for move in choices(furious, only(spite=0.0)):
        assert move.kind == k.MV_BLITZ and move.b == easy  # no spite: takes the easy card
    for move in choices(spite_position(classic, grudge=0.0), only(spite=1.0)):
        assert move.b == easy                              # nothing to avenge: same


def test_opportunism_finishes_off_a_weak_player_for_their_cards(classic):
    b = classic.board
    state = classic_position(classic, {
        "Western United States": (0, 6), "Alberta": (2, 2), "Central America": (1, 1),
    }, default=(1, 3), phase="attack",
        hands=[[], [], cards(classic, "Siam", "Peru", "Japan", "Madagascar")])
    for move in choices(state, only(opportunism=1.0)):
        assert move.kind == k.MV_BLITZ and move.b == b.tid("Alberta")       # the kill
    for move in choices(state, only(opportunism=0.0)):
        assert move.kind == k.MV_BLITZ and move.b == b.tid("Central America")   # the easier fight


def test_continent_focus_goes_for_the_last_territory(classic):
    b = classic.board
    state = classic_position(classic, {
        "New Guinea": (0, 5), "Western Australia": (0, 5), "Eastern Australia": (0, 5),
        "Indonesia": (1, 3), "Ural": (0, 5), "Afghanistan": (1, 1),
    }, default=(1, 3), phase="attack")
    for move in choices(state, only(continent_focus=1.0)):
        assert move.kind == k.MV_BLITZ and move.b == b.tid("Indonesia")
    for move in choices(state, only(continent_focus=0.0)):
        assert move.kind == k.MV_BLITZ and move.b == b.tid("Afghanistan")


def test_caution_keeps_armies_back_and_wants_better_odds(classic):
    b = classic.board
    state = classic_position(classic, {
        "Western United States": (0, 10), "Alberta": (1, 1), "Central America": (2, 8),
    }, default=(2, 3), phase="attack")
    for move in choices(state, only(caution=1.0)):
        assert move.kind == k.MV_BLITZ and move.b == b.tid("Alberta") and move.c >= 5
    for move in choices(state, only(caution=0.0)):
        assert move.kind == k.MV_BLITZ and move.c == 1
    # An even fight: fine for the bold, not for the careful.
    even = classic_position(classic, {"Western United States": (0, 6)}, default=(1, 5), phase="attack")
    assert all(m.kind == k.MV_BLITZ for m in choices(even, only(caution=0.0, aggression=1.0)))
    assert all(m.kind == k.MV_END_ATTACK for m in choices(even, only(caution=1.0, aggression=1.0)))


def test_aggression_keeps_attacking_after_the_card_is_earned(classic):
    state = classic_position(classic, {"Western United States": (0, 12)}, default=(1, 2), phase="attack")
    state.s[k.S_CAPTURED] = 1
    assert all(m.kind == k.MV_BLITZ for m in choices(state, only(aggression=1.0, continent_focus=0.0)))
    assert all(m.kind == k.MV_END_ATTACK
               for m in choices(state, only(aggression=0.0, continent_focus=0.0)))


# --- placing, moving in, fortifying ----------------------------------------

def test_caution_reinforces_the_threatened_border_of_a_held_continent(classic):
    b = classic.board
    state = classic_position(classic, {
        "Indonesia": (0, 2), "New Guinea": (0, 1), "Western Australia": (0, 1),
        "Eastern Australia": (0, 1), "Siam": (1, 10), "Ural": (0, 4), "Afghanistan": (1, 1),
    }, default=(1, 3))
    assert state.pending == 5
    for move in choices(state, only(caution=1.0)):
        assert move == Move.place(b.tid("Indonesia"), 5)
    for move in choices(state, only(caution=0.0, continent_focus=0.0)):
        assert move == Move.place(b.tid("Ural"), 5)         # straight to the attacking stack


def test_occupy_moves_everything_forward_when_nothing_is_left_behind(classic):
    b = classic.board
    state = classic_position(classic, {
        "Eastern Australia": (0, 10), "Western Australia": (0, 1), "New Guinea": (1, 1),
    }, default=(1, 3), phase="attack", seed=2)
    state.apply(Move.blitz(b.tid("Eastern Australia"), b.tid("New Guinea")))
    assert state.phase_name == "occupy"
    most = state.armies[b.tid("Eastern Australia")] - 1
    assert PersonaBot("turtle").choose(state) == Move.occupy(most)


def test_occupy_sends_the_minimum_into_a_dead_end(classic):
    b = classic.board
    state = classic_position(classic, {
        "Western Australia": (0, 10), "New Guinea": (0, 3), "Eastern Australia": (1, 1),
    }, default=(1, 3), phase="attack", seed=2)
    state.apply(Move.blitz(b.tid("Western Australia"), b.tid("Eastern Australia")))
    assert state.phase_name == "occupy"
    assert PersonaBot("aggressor").choose(state) == Move.occupy(state.pending_occupy[2])


@pytest.mark.parametrize("fortify", ["connected", "adjacent"])
def test_fortify_brings_an_idle_stack_towards_the_border(fortify):
    rules = Ruleset.classic(fortify=fortify)
    b = rules.board
    state = classic_position(rules, {
        "Eastern Australia": (0, 9), "Western Australia": (0, 1), "New Guinea": (0, 1),
        "Indonesia": (0, 2),
    }, default=(1, 3), phase="fortify")
    for move in choices(state, "balanced"):
        assert move.kind == k.MV_FORTIFY and move.a == b.tid("Eastern Australia") and move.c == 8
        if fortify == "connected":
            assert move.b == b.tid("Indonesia")             # the only border
        else:
            assert move.b in (b.tid("Western Australia"), b.tid("New Guinea"))   # one step closer
        state.copy().apply(move)


def test_fortify_does_nothing_without_an_idle_stack(classic):
    state = classic_position(classic, {"Indonesia": (0, 9), "New Guinea": (0, 1)},
                             default=(1, 3), phase="fortify")
    assert PersonaBot("balanced").choose(state) == Move.end_turn()


# --- whole games -----------------------------------------------------------

def test_1000_random_persona_games_finish_cleanly(classic):
    """Every position is verified after every move."""
    games = persona_games(classic, ["random"] * 5, 1000, check=True)
    assert np.all(games.moves > 0), "a move was rejected or left a bad position"
    assert np.all(games.finished), "a game hit the turn limit"
    assert set(games.winners.tolist()) == set(range(5))
    assert np.all(np.sort(games.ranks, axis=1) == np.arange(1, 6))
    assert games.dials.min() >= 0.0 and games.dials.max() <= 1.0
    stats = dict(zip(STAT_NAMES, games.stats.reshape(-1, len(STAT_NAMES)).sum(axis=0)))
    assert stats["turns"] == int(games.turns.sum())
    assert stats["attacks"] >= stats["captures"] > 0 and stats["attacks"] >= stats["attack_turns"]
    assert stats["provoked_turns"] >= stats["retaliations"] > 0
    assert stats["choice_attacks"] >= stats["attacks_on_weakest"] > 0
    assert stats["kills"] == 3 * games.games          # all but the last elimination of each game


@pytest.mark.parametrize("settings", [
    dict(players=2), dict(players=3), dict(players=4), dict(players=6),
    dict(fortify="adjacent"), dict(card_mode="escalating"), dict(fixed_flat=10),
    dict(territory_bonus_max_cards=3), dict(elimination_trade_at=5),
    dict(players=6, starting_armies=40), dict(players=4, random_first_player=False),
])
def test_other_settings_finish_cleanly(settings):
    rules = Ruleset.classic(**settings)
    players = rules.settings.players
    for lineup in (["random"] * players, ["turtle"] * players):
        games = persona_games(rules, lineup, 150, first_seed=11, check=True)
        assert np.all(games.moves > 0) and np.all(games.finished)


def test_python_bots_play_the_same_game_as_compiled_code(classic):
    lineup = ["aggressor", "turtle", "continent_grabber", "spiteful", "opportunist"]
    for seed in (3, 21, 400):
        compiled = persona_games(classic, lineup, 1, first_seed=seed, shuffle_seats=False)
        shared = bot_rng(seed)
        result = play_game(classic, [PersonaBot(name, rng=shared) for name in lineup],
                           seed=seed, check=True)
        assert result.finished
        assert (result.winner, result.turns, result.moves) == (
            compiled.winners[0], compiled.turns[0], compiled.moves[0])
        assert result.ranks == compiled.ranks[0].tolist()


def test_threads_and_batches_do_not_change_results(classic):
    lineup = ["aggressor", "turtle", "random", "random", "spiteful"]
    one = persona_games(classic, lineup, 300, first_seed=40)
    four = persona_games(classic, lineup, 300, first_seed=40, threads=4)
    for name in ("winners", "turns", "moves", "ranks", "entry", "dials", "stats"):
        assert np.array_equal(getattr(one, name), getattr(four, name)), name
    again = persona_games(classic, lineup, 300, first_seed=40, stats=False)
    assert np.array_equal(one.winners, again.winners) and again.stats.shape[0] == 0
    assert not np.array_equal(one.winners, persona_games(classic, lineup, 300, first_seed=41).winners)


def test_results_are_reported_per_lineup_entry(classic):
    lineup = ["aggressor", "turtle", "continent_grabber", "spiteful", "opportunist"]
    games = persona_games(classic, lineup, 400, first_seed=9)
    assert games.names == lineup
    assert games.wins().sum() == games.games and games.win_rates().sum() == pytest.approx(1.0)
    assert games.mean_rank().sum() == pytest.approx(15.0)             # 1 + 2 + 3 + 4 + 5
    assert not np.array_equal(games.entry[0], games.entry[1]) or not np.array_equal(
        games.entry[1], games.entry[2])                               # seats are shuffled
    for g in range(5):                                                # dials follow the seating
        for seat in range(5):
            assert np.array_equal(games.dials[g, seat], PRESETS[lineup[games.entry[g, seat]]].dials)
    fixed = persona_games(classic, lineup, 5, shuffle_seats=False)
    assert np.all(fixed.entry == np.arange(5))
    with pytest.raises(ValueError):
        persona_games(classic, lineup[:4], 5)
    with pytest.raises(KeyError):
        persona_games(classic, lineup[:4] + ["pirate"], 5)


@pytest.fixture(scope="module")
def tournament(classic):
    lineup = ["aggressor", "turtle", "continent_grabber", "spiteful", "opportunist"]
    games = persona_games(classic, lineup, 4000, first_seed=1000, threads=4)
    totals = dict(zip(STAT_NAMES, games.stat_totals().astype(float).T))
    return games, {
        "attacks per turn": totals["attacks"] / totals["turns"],
        "long shots": totals["long_shots"] / totals["attacks"],
        "retaliation": totals["retaliations"] / totals["provoked_turns"],
        "continent turns": totals["turns_with_continent"] / totals["turns"],
        "cards at trade": totals["cards_at_trade"] / totals["trades"],
        "weakest": totals["attacks_on_weakest"] / totals["choice_attacks"],
        "kept back": totals["armies_kept_back"] / totals["attacks"],
    }


def test_each_preset_shows_its_character_in_a_mixed_tournament(tournament):
    """Phase 2 check: the presets visibly behave differently."""
    games, rate = tournament
    AGG, TUR, CON, SPI, OPP = range(5)
    assert np.all(games.finished)

    def others(values, i):
        return np.delete(values, i)

    attacks = rate["attacks per turn"]
    assert attacks[AGG] == attacks.max() and attacks[TUR] == attacks.min()
    assert attacks[AGG] > 1.5 * attacks[TUR]
    assert rate["retaliation"][SPI] > others(rate["retaliation"], SPI).max() + 0.08
    assert rate["long shots"][SPI] > 0.08 and rate["long shots"][TUR] < 0.01
    assert rate["continent turns"][CON] > others(rate["continent turns"], CON).max() + 0.04
    assert rate["weakest"][OPP] > others(rate["weakest"], OPP).max() + 0.04
    assert rate["cards at trade"][TUR] > others(rate["cards at trade"], TUR).max() + 0.3
    assert rate["kept back"][TUR] > 2 * others(rate["kept back"], TUR).max()
    assert rate["kept back"][AGG] < 0.05
    assert games.win_rates().min() > 0.05                 # nobody is a pushover


# --- without Numba ---------------------------------------------------------

SCRIPT = """
import hashlib
import numpy as np
from risk_trainer.bots import PRESETS, bot_rng
from risk_trainer.bots import persona_kernel as pk
from risk_trainer.engine import Ruleset, _jit
{check}
rules = Ruleset.classic()
state = rules.new_game(6)
names = ["aggressor", "turtle", "continent_grabber", "spiteful", "opportunist"]
dials = np.array([PRESETS[n].dials for n in names])
work = np.zeros(pk.workspace_size(rules.table), np.int32)
stats = np.zeros((5, pk.N_STATS), np.int32)
moves = pk.play_personas(rules.table, state.s, state.rng, bot_rng(6), dials, state.mem, work,
                         15, True, stats)
print(moves, hashlib.sha1(state.s.tobytes() + state.mem.tobytes() + stats.tobytes()).hexdigest())
"""


def run_script(no_jit: bool) -> str:
    env = dict(os.environ)
    env.pop("RISK_TRAINER_NO_JIT", None)
    if no_jit:
        env["RISK_TRAINER_NO_JIT"] = "1"
    check = "assert not _jit.USE_JIT" if no_jit else "assert _jit.USE_JIT"
    out = subprocess.run([sys.executable, "-W", "error::RuntimeWarning", "-c",
                          SCRIPT.format(check=check)],
                         env=env, capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr
    return out.stdout.strip()


def test_pure_python_fallback_plays_the_same_persona_game():
    compiled, plain = run_script(no_jit=False), run_script(no_jit=True)
    assert int(compiled.split()[0]) > 50
    assert compiled == plain
