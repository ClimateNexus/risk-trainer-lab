import numpy as np
import pytest

from risk_trainer.engine import IllegalMove, Move
from risk_trainer.engine import kernel as k

from .conftest import classic_position, mini_rules


def tid(rules, name):
    return rules.board.tid(name)


def test_legal_attacks(classic):
    state = classic_position(
        classic, {"Alaska": (0, 5), "Alberta": (0, 1), "Japan": (0, 2)}, phase="attack")
    alaska, japan = tid(classic, "Alaska"), tid(classic, "Japan")
    legal = state.legal_moves()
    attacks = {(m.a, m.b): m for m in legal if m.kind == k.MV_ATTACK}
    blitzes = {(m.a, m.b): m for m in legal if m.kind == k.MV_BLITZ}
    expected = {
        (alaska, tid(classic, "Northwest Territory")), (alaska, tid(classic, "Kamchatka")),
        (japan, tid(classic, "Kamchatka")), (japan, tid(classic, "Mongolia")),
    }   # Alberta has one army; Alaska - Alberta is not an attack
    assert set(attacks) == set(blitzes) == expected
    assert (attacks[alaska, tid(classic, "Kamchatka")].lo, attacks[alaska, tid(classic, "Kamchatka")].hi) == (1, 3)
    assert attacks[japan, tid(classic, "Mongolia")].hi == 1          # two armies: one die
    assert blitzes[alaska, tid(classic, "Kamchatka")].hi == 4        # keep back 1..4
    assert legal[-1].kind == k.MV_END_ATTACK


def test_illegal_attacks(classic):
    state = classic_position(
        classic, {"Alaska": (0, 3), "Alberta": (0, 1), "Ontario": (0, 9)}, phase="attack")
    a = lambda name: tid(classic, name)
    before = state.s.copy()
    cases = [
        (Move.attack(a("Alaska"), a("Alberta")), k.E_OWNER),          # my own territory
        (Move.attack(a("Kamchatka"), a("Alaska")), k.E_OWNER),        # not my army
        (Move.attack(a("Alaska"), a("Japan")), k.E_ADJACENT),
        (Move.attack(a("Alberta"), a("Northwest Territory")), k.E_ARMIES),   # one army
        (Move.attack(a("Alaska"), a("Kamchatka"), 3), k.E_ARMIES),    # three armies: two dice at most
        (Move.attack(a("Ontario"), a("Quebec"), 4), k.E_ARMIES),
        (Move.blitz(a("Alaska"), a("Kamchatka"), 3), k.E_ARMIES),     # nothing left to commit
        (Move.attack(a("Alaska"), 42), k.E_RANGE),
        (Move.occupy(1), k.E_PHASE),
        (Move.end_turn(), k.E_PHASE),
        (Move.place(a("Alaska"), 1), k.E_PHASE),
        (Move(99), k.E_KIND),
    ]
    for move, code in cases:
        with pytest.raises(IllegalMove) as err:
            state.apply(move)
        assert err.value.code == code, move
        assert np.array_equal(state.s, before)


@pytest.mark.parametrize("att, dfd, dice, compared", [
    (10, 5, 3, 2), (10, 5, 2, 2), (10, 5, 1, 1), (10, 1, 3, 1), (3, 4, 0, 2), (2, 4, 0, 1)])
def test_single_roll(classic, att, dfd, dice, compared):
    alaska, kam = tid(classic, "Alaska"), tid(classic, "Kamchatka")
    for seed in range(40):
        state = classic_position(
            classic, {"Alaska": (0, att), "Kamchatka": (2, dfd)}, phase="attack", seed=seed)
        state.apply(Move.attack(alaska, kam, dice))
        al, dl = state.last_losses
        assert al + dl == compared                       # one army lost per pair of dice compared
        if state.owner[kam] == 2:
            assert (state.armies[alaska], state.armies[kam]) == (att - al, dfd - dl)
        else:
            assert dl == dfd and al == 0
        state.check()


def test_blitz_runs_until_capture_or_one_army(classic):
    alaska, kam = tid(classic, "Alaska"), tid(classic, "Kamchatka")
    captured = failed = 0
    for seed in range(200):
        state = classic_position(
            classic, {"Alaska": (0, 8), "Kamchatka": (2, 6)}, phase="attack", seed=seed)
        state.apply(Move.blitz(alaska, kam))
        al, dl = state.last_losses
        if state.owner[kam] == 0:
            captured += 1
            assert dl == 6 and state.armies[alaska] + state.armies[kam] == 8 - al
        else:
            failed += 1
            assert state.armies[alaska] == 1 and al == 7 and state.armies[kam] == 6 - dl
            assert state.phase_name == "attack"
        state.check()
    assert captured > 50 and failed > 50


def test_blitz_keeps_armies_back(classic):
    alaska, kam = tid(classic, "Alaska"), tid(classic, "Kamchatka")
    stopped = 0
    for seed in range(200):
        state = classic_position(
            classic, {"Alaska": (0, 10), "Kamchatka": (2, 12)}, phase="attack", seed=seed)
        state.apply(Move.blitz(alaska, kam, 5))
        if state.owner[kam] == 2:
            stopped += 1
            assert state.armies[alaska] == 5             # exactly the armies kept back
        else:
            assert state.pending_occupy is None or state.pending_occupy[2] <= 3
    assert stopped > 100


def test_occupy_choice(classic):
    alaska, kam = tid(classic, "Alaska"), tid(classic, "Kamchatka")
    state = classic_position(classic, {"Alaska": (0, 40), "Kamchatka": (2, 2)}, phase="attack")
    terr_before = state.territory_counts
    state.apply(Move.blitz(alaska, kam))
    left = state.armies[alaska]
    assert state.phase_name == "occupy" and state.owner[kam] == 0 and state.armies[kam] == 0
    assert state.pending_occupy == (alaska, kam, 3)      # three dice were rolled
    assert state.legal_moves() == [(k.MV_OCCUPY, alaska, kam, 0, 3, left - 1)]
    assert state.territory_counts[0] == terr_before[0] + 1
    assert state.territory_counts[2] == terr_before[2] - 1
    state.check()
    for bad in (2, left, 0):
        with pytest.raises(IllegalMove):
            state.apply(Move.occupy(bad))
    with pytest.raises(IllegalMove):
        state.apply(Move.end_attack())                   # must occupy first
    state.apply(Move.occupy(left - 5))
    assert state.armies[alaska] == 5 and state.armies[kam] == left - 5
    assert state.phase_name == "attack" and state.pending_occupy is None
    state.check()


def test_occupy_minimum_is_dice_rolled(classic):
    alaska, kam = tid(classic, "Alaska"), tid(classic, "Kamchatka")
    for dice in (1, 2, 3):
        for seed in range(200):
            state = classic_position(
                classic, {"Alaska": (0, 9), "Kamchatka": (2, 1)}, phase="attack", seed=seed)
            state.apply(Move.attack(alaska, kam, dice))
            if state.owner[kam] == 0:
                assert state.pending_occupy == (alaska, kam, dice)
                break
        else:
            pytest.fail("no capture in 200 seeds")


def test_occupy_is_automatic_when_there_is_no_choice(classic):
    alaska, kam = tid(classic, "Alaska"), tid(classic, "Kamchatka")
    wins = 0
    for seed in range(100):
        state = classic_position(
            classic, {"Alaska": (0, 4), "Kamchatka": (2, 1)}, phase="attack", seed=seed)
        state.apply(Move.attack(alaska, kam, 3))
        if state.owner[kam] == 0:
            wins += 1
            assert state.phase_name == "attack"
            assert (state.armies[alaska], state.armies[kam]) == (1, 3)
            state.check()
    assert wins > 30


def test_end_attack_goes_to_fortify():
    rules = mini_rules(players=2)
    state = rules.make_state([0, 0, 1, 1, 1], [3] * 5, phase="attack")
    state.apply(Move.end_attack())
    assert state.phase_name == "fortify" and state.current_player == 0
