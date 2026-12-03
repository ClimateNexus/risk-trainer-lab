import pickle

import numpy as np
import pytest

from risk_trainer.bots import RandomBot
from risk_trainer.engine import Move, Ruleset, play_game, replay
from risk_trainer.engine import kernel as k
from risk_trainer.engine.settings import CLASSIC_STARTING_ARMIES


def armies_per_player(state):
    return [int(state.armies[state.owner == p].sum()) for p in range(state.rules.settings.players)]


def test_new_game_five_players(classic):
    for seed in range(50):
        state = classic.new_game(seed)
        state.check()
        assert sorted(state.territory_counts) == [8, 8, 8, 9, 9]
        assert armies_per_player(state) == [25] * 5
        assert state.armies.min() >= 1
        assert np.all(state.card_location == k.CARD_PILE)
        assert state.phase_name == "reinforce" and state.pending == 3 and state.turn == 1
        assert state.hand_sizes == [0] * 5 and state.trades == 0 and state.winner == -1
        assert state.ranks == [0] * 5


@pytest.mark.parametrize("players", [2, 3, 4, 5, 6])
def test_player_counts(players):
    rules = Ruleset.classic(players=players)
    state = rules.new_game(11)
    state.check()
    counts = state.territory_counts
    assert sum(counts) == 42 and max(counts) - min(counts) <= 1
    assert armies_per_player(state) == [CLASSIC_STARTING_ARMIES[players]] * players
    assert state.pending == max(3, counts[state.current_player] // 3)


def test_starting_armies_setting():
    state = Ruleset.classic(players=4, starting_armies=33).new_game(0)
    assert armies_per_player(state) == [33] * 4
    bare = Ruleset.classic(players=3, starting_armies=1).new_game(0)     # fewer than territories
    assert np.all(bare.armies == 1)


def test_deal_is_random_and_seeded(classic):
    a, b, c = classic.new_game(5), classic.new_game(5), classic.new_game(6)
    assert np.array_equal(a.s, b.s) and np.array_equal(a.rng, b.rng)
    assert not np.array_equal(a.s, c.s)
    starters = {classic.new_game(seed).current_player for seed in range(60)}
    nine = {p for seed in range(60) for p, n in enumerate(classic.new_game(seed).territory_counts) if n == 9}
    assert starters == nine == set(range(5))
    fixed = Ruleset.classic(random_first_player=False)
    assert {fixed.new_game(seed).current_player for seed in range(30)} == {0}


def test_copy_is_independent(classic):
    state = classic.new_game(1)
    snapshot = state.s.copy()
    twin = state.copy()
    twin.play_random(max_turns=20)
    assert np.array_equal(state.s, snapshot) and not np.array_equal(twin.s, snapshot)
    # Same generator state: a second copy rolls exactly the same game.
    twin2 = state.copy()
    twin2.play_random(max_turns=20)
    assert np.array_equal(twin.s, twin2.s)
    other = state.copy(seed=99)
    other.play_random(max_turns=20)
    assert not np.array_equal(other.s, twin.s)


def test_pickling_for_worker_processes(classic):
    state = classic.new_game(3)
    state.play_random(max_turns=30)
    clone = pickle.loads(pickle.dumps(state))
    assert np.array_equal(clone.s, state.s) and np.array_equal(clone.rng, state.rng)
    assert clone.rules.settings == classic.settings
    assert np.array_equal(clone.rules.table, classic.table)
    clone.play_random()
    state.play_random()
    assert np.array_equal(clone.s, state.s)


def test_numpy_integers_are_accepted_in_moves(classic):
    state = classic.new_game(3)
    t = np.flatnonzero(state.owner == state.current_player)[0]       # a NumPy integer
    state.apply(Move.place(t, np.int32(state.pending)))
    assert state.phase_name == "attack"


def test_state_is_small(classic):
    state = classic.new_game(0)
    assert state.s.dtype == np.int32 and state.s.size == 40 + 42 + 42 + 44
    assert state.owner.base is state.s and state.armies.base is state.s     # live views


def test_same_seeds_same_game(classic):
    def run():
        return play_game(classic, [RandomBot(seed=100 + p) for p in range(5)], seed=8, record=True)
    first, second = run(), run()
    assert first.finished and first.winner == second.winner and first.log == second.log
    assert np.array_equal(first.state.s, second.state.s)
    different = play_game(classic, [RandomBot(seed=100 + p) for p in range(5)], seed=9)
    assert not np.array_equal(different.state.s, first.state.s)


def test_replay_from_seed_and_moves(classic):
    game = play_game(classic, [RandomBot(seed=p) for p in range(5)], seed=21, record=True)
    assert game.finished and len(game.log) == game.moves
    again = replay(classic, 21, game.log)
    assert np.array_equal(again.s, game.state.s) and again.winner == game.winner
    halfway = replay(classic, 21, game.log[: game.moves // 2])
    assert not halfway.is_over
    halfway.check()
    for move in game.log[game.moves // 2:]:
        halfway.apply(move)
    assert np.array_equal(halfway.s, game.state.s)


def test_move_descriptions(classic):
    b = classic.board
    assert Move.place(b.tid("Peru"), 3).describe(b) == "place 3 on Peru"
    assert Move.blitz(b.tid("Alaska"), b.tid("Kamchatka")).describe(b) == "blitz Alaska -> Kamchatka (keep 1 back)"
    assert Move.trade(0, 42, 43).describe(b) == "trade Alaska (infantry), Wild, Wild"
    assert Move.end_turn().describe(b) == "end turn"
    assert "P0:" in classic.new_game(0).summary()
