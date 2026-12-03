"""The value network: training, saving, and using it without PyTorch."""
import numpy as np
import pytest

from risk_trainer.engine import Ruleset
from risk_trainer.learn import Dataset, Encoder, random_lineups, sample_games
from risk_trainer.learn.value import Value

torch = pytest.importorskip("torch")
from risk_trainer.learn.model import ValueNet, evaluate, to_value, train    # noqa: E402


@pytest.fixture(scope="module")
def small_data(tmp_path_factory):
    """A few hundred quick games of four and five players."""
    data = Dataset(tmp_path_factory.mktemp("data"))
    seed = 0
    for players in (4, 5, 4, 5):
        rules = Ruleset.classic(players=players)
        lineups = random_lineups(np.random.default_rng(seed), 150, players)
        games = sample_games(rules, lineups, seed, 8, 3000, 2).samples_of_finished()
        data.add(games, next_seed=seed + 150)
        seed += 150
    return data


@pytest.fixture(scope="module")
def trained(small_data):
    net, history = train(small_data, epochs=4, hidden=48, batch_size=512, threads=2,
                         log=lambda line: None)
    return net, history


def test_training_learns_to_tell_who_is_winning(small_data, trained):
    net, history = trained
    assert len(history) == 4 and history[-1]["train_loss"] < history[0]["train_loss"]
    report = evaluate(net, small_data)
    assert report["rows"] > 300
    assert report["loss"] < report["even_loss"] - 0.1         # far better than "all equal"
    assert report["accuracy"] > 0.45
    assert report["calibration"] and all(0 <= b["actual"] <= 1 for b in report["calibration"])
    assert sum(b["rows"] for b in report["calibration"]) == report["rows"]


def test_the_saved_network_gives_the_same_answers_without_pytorch(small_data, trained, tmp_path):
    net, _ = trained
    path = to_value(net, {"note": "test"}).save(tmp_path / "value.npz")
    value = Value.load(path)
    assert value.meta == {"note": "test"} and Value.available(path)
    assert not Value.available(tmp_path / "missing.npz")
    x, win, _ = next(small_data.batches("validation", 256, shuffle=False))
    with torch.no_grad():
        expected = torch.softmax(net(torch.from_numpy(x)), dim=1).numpy()
    got = value.chances(x)
    assert np.allclose(got, expected, atol=1e-5)
    assert np.allclose(got.sum(axis=1), 1.0, atol=1e-5)


def test_chances_go_only_to_players_still_in_the_game(trained):
    net, _ = trained
    value = to_value(net)
    rules = Ruleset.classic(players=4)
    state = rules.new_game(3)
    chances = value.of_state(state)
    assert chances.shape == (4,) and np.isclose(chances.sum(), 1.0) and chances.min() > 0
    # The same position seen from another seat gives each seat a similar chance.
    other = value.of_state(state, me=2)
    assert np.isclose(other.sum(), 1.0) and np.abs(other - chances).max() < 0.25

    state.play_random(max_turns=10_000)                       # to the end
    assert state.is_over
    final = value.of_state(state)
    assert final[state.winner] == 1.0 and final.sum() == 1.0

    # Rule out a seat by hand: a three-player game leaves seats 3 to 5 empty.
    three = Ruleset.classic(players=3).new_game(1)
    x = Encoder().encode(three.s, 3, three.current_player)
    relative = value.chances(x)[0]
    assert np.all(relative[3:] == 0) and np.isclose(relative[:3].sum(), 1.0)


def test_a_network_for_another_encoding_is_refused():
    net = ValueNet(features=10, hidden=8)
    with pytest.raises(ValueError, match="reads 10 numbers"):
        to_value(net)


def test_the_practice_board_reports_each_seats_chance(trained):
    from risk_trainer.play import PracticeGame

    net, _ = trained
    game = PracticeGame(players=3, opponents=["turtle", "aggressor"], seed=2)
    game.value = None
    assert game.view()["chances"] is None                     # no network, no estimate
    game.value = to_value(net)
    chances = game.view()["chances"]
    assert len(chances) == 3 and abs(sum(chances) - 1.0) < 0.01 and min(chances) > 0
    watched = PracticeGame(players=3, opponents=["turtle", "aggressor", "steady"],
                           human_seat=None, seed=2)
    watched.value = to_value(net)
    while watched.step():
        pass
    final = watched.view()["chances"]
    assert final[watched.state.winner] == 1.0 and sum(final) == 1.0


def test_the_newest_network_file_is_picked_up_without_restarting(trained, tmp_path):
    import os

    from risk_trainer.learn.value import latest

    net, _ = trained
    path = tmp_path / "value.npz"
    assert latest(path) is None                               # no file yet
    first = to_value(net, {"round": 1})
    first.save(path)
    assert latest(path).meta == {"round": 1} and latest(path) is latest(path)
    second = to_value(net, {"round": 2})
    second.save(path)
    os.utime(path, ns=(path.stat().st_atime_ns, path.stat().st_mtime_ns + 1_000_000))
    assert latest(path).meta == {"round": 2}                  # replaced: read again
    path.write_bytes(b"not a network")
    os.utime(path, ns=(path.stat().st_atime_ns, path.stat().st_mtime_ns + 2_000_000))
    assert latest(path) is None                               # unreadable: no estimate, no crash


def test_a_styles_network_trains_saves_and_is_told_apart_by_its_size(small_data, tmp_path):
    from risk_trainer.bots import persona_kernel as pk

    net, history = train(small_data, epochs=2, hidden=32, batch_size=512, threads=2,
                         log=lambda line: None, styles=True)
    assert net.features == Encoder(styles=True).size
    known = evaluate(net, small_data, bins=0)
    blind = evaluate(net, small_data, bins=0, style_mask=1.0)
    assert known["rows"] == blind["rows"] > 300
    assert known["loss"] < known["even_loss"] and blind["loss"] < blind["even_loss"]

    path = to_value(net, {"encoding": 2}).save(tmp_path / "styled.npz")
    value = Value.load(path)
    assert value.styles and value.encoder.size == net.features
    state = Ruleset.classic(players=4).new_game(3)
    dials = np.full((6, pk.N_DIALS), np.nan)
    dials[:4] = 0.5
    told, untold = value.of_state(state, dials=dials), value.of_state(state)
    assert np.isclose(told.sum(), 1.0) and np.isclose(untold.sum(), 1.0)
    assert not np.allclose(told, untold)                      # the "known" flags matter
