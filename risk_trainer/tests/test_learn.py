"""Learning data: self-play samples, the position encoding and datasets on disk."""
import numpy as np
import pytest

from risk_trainer.bots import PRESETS, Persona, PersonaBot, bot_rng
from risk_trainer.engine import Ruleset
from risk_trainer.engine import kernel as k
from risk_trainer.learn import (
    FEATURES, LAYOUT, SOURCE_PRACTICE, SOURCE_SELFPLAY, Dataset, Encoder, Games, compact, concat,
    load_games, practice_games, random_lineups, sample_games, save_games, targets,
    validation_games,
)
from risk_trainer.learn.encoding import SEATS, TERRITORY_FEATURES
from risk_trainer.play import PracticeGame, record


def turn_starts(rules, dials, seed, max_turns=3000):
    """Play one persona game through the Python API and return the position
    at the start of every turn, plus the finished game."""
    state = rules.new_game(seed)
    shared = bot_rng(seed)
    bots = [PersonaBot(Persona.from_dials(d), rng=shared) for d in dials]
    starts, seen = [], -1
    while not state.is_over and state.turn <= max_turns:
        if state.turn != seen:
            seen = state.turn
            starts.append(state.s.copy())
        state.apply(bots[state.current_player].choose(state))
    return np.stack(starts), state


# --- self-play samples -------------------------------------------------------

def test_samples_are_the_turn_starts_of_the_real_game_with_the_right_result():
    rules = Ruleset.classic(players=4)
    dials = random_lineups(np.random.default_rng(3), 3, 4)
    everything = sample_games(rules, dials, first_seed=100, per_game=5000)
    assert everything.games == 3 and (everything.g_winner >= 0).all()
    for g in range(3):
        starts, final = turn_starts(rules, dials[g], 100 + g)
        mine = everything.raw[everything.game == g]
        assert np.array_equal(mine, starts)                 # every turn start, in order
        assert everything.g_winner[g] == final.winner
        assert everything.g_placings[g, :4].tolist() == final.ranks
        assert everything.g_placings[g, 4:].tolist() == [-1, -1]
        assert everything.g_turns[g] == final.turn and everything.g_seed[g] == 100 + g
    assert np.allclose(everything.g_dials[:, :4], dials) and np.isnan(everything.g_dials[:, 4:]).all()
    assert (everything.g_source == SOURCE_SELFPLAY).all() and (everything.g_human == -1).all()

    few = sample_games(rules, dials, first_seed=100, per_game=6)
    assert np.bincount(few.game).tolist() == [6, 6, 6]
    for g in range(3):
        whole = {row.tobytes() for row in everything.raw[everything.game == g]}
        picked = [row.tobytes() for row in few.raw[few.game == g]]
        assert set(picked) <= whole and len(set(picked)) == 6    # six different turn starts
    for row in few.raw.astype(np.int32):
        assert k.check_state(rules.table, row) == 0
        assert row[k.S_PHASE] == k.PH_REINFORCE and row[k.S_CAPTURED] == 0
        assert row[k.S_PENDING] == k.reinforcements(rules.table, row, row[k.S_CUR])
    assert np.array_equal(few.mover, few.raw[:, k.S_CUR])
    # Spread over the game, not just its opening.
    late = [few.raw[few.game == g][:, k.S_TURN].max() > everything.g_turns[g] / 2 for g in range(3)]
    assert sum(late) >= 2


def test_sampling_is_the_same_whatever_the_thread_count_and_drops_nothing_silently():
    rules = Ruleset.classic(players=6)
    dials = random_lineups(np.random.default_rng(8), 40, 6)
    one = sample_games(rules, dials, first_seed=7, per_game=4, threads=1)
    three = sample_games(rules, dials, first_seed=7, per_game=4, threads=3)
    for name in Games.FIELDS:
        assert np.array_equal(getattr(one, name), getattr(three, name), equal_nan=True), name
    assert one.raw.dtype == np.int16 and one.samples == 160

    cut = sample_games(rules, dials[:6], first_seed=7, per_game=4, max_turns=12)
    assert (cut.g_winner == -1).all() and cut.samples == 24      # unfinished games are flagged...
    assert cut.samples_of_finished().samples == 0                 # ...and easy to leave out
    assert compact(np.array([[40_000, 1]])).dtype == np.int32
    with pytest.raises(ValueError, match="dials must be"):
        sample_games(rules, dials[:, :5], 0)


def test_random_lineups_mix_presets_with_random_characters():
    dials = random_lineups(np.random.default_rng(0), 400, 5, preset_share=0.5)
    assert dials.shape == (400, 5, 6) and dials.min() >= 0 and dials.max() <= 1
    presets = np.stack([p.dials for p in PRESETS.values()])
    is_preset = (dials[:, :, None, :] == presets).all(axis=3).any(axis=2)
    assert 0.4 < is_preset.mean() < 0.6
    assert not (random_lineups(np.random.default_rng(0), 50, 5, 0.0)[:, :, None, :]
                == presets).all(axis=3).any()


# --- the encoding ------------------------------------------------------------

def test_encoding_layout_and_values_match_the_position():
    rules = Ruleset.classic(players=5)
    enc = Encoder(rules)
    assert enc.size == FEATURES == 405
    assert [LAYOUT[name].stop - LAYOUT[name].start for name in
            ("territories", "seats", "table", "mine")] == [294, 90, 15, 6]
    state = rules.new_game(11)
    bots = [PersonaBot("steady", seed=p) for p in range(5)]
    for _ in range(400):
        if state.is_over:
            break
        state.apply(bots[state.current_player].choose(state))
    assert not state.is_over
    me = 2
    x = enc.encode(state.s, 5, me)[0]
    terr = x[LAYOUT["territories"]].reshape(42, TERRITORY_FEATURES)
    seats = x[LAYOUT["seats"]].reshape(SEATS, -1)
    table, mine = x[LAYOUT["table"]], x[LAYOUT["mine"]]
    for t in range(42):
        assert terr[t, :SEATS].argmax() == (state.owner[t] - me) % 5 and terr[t, :SEATS].sum() == 1
        assert terr[t, SEATS] == pytest.approx(np.log1p(state.armies[t]) / 5)
    total = state.armies.sum()
    for r in range(5):
        p = (me + r) % 5
        owned = state.owner == p
        assert seats[r, 0] == 1 and seats[r, 1] == state.is_alive(p)
        assert seats[r, 2] == pytest.approx(owned.sum() / 42)
        assert seats[r, 3] == pytest.approx(state.armies[owned].sum() / total)
        expected = state.reinforcements(p) / 30 if state.is_alive(p) else 0
        assert seats[r, 5] == pytest.approx(expected)
        assert seats[r, 6] == pytest.approx(len(state.hand(p)) / 6)
        assert seats[r, 7] == (p == state.current_player)
        assert seats[r, 9:].nonzero()[0].tolist() == state.continents_held(p)
    assert not seats[5].any()                                # no sixth player
    assert table[3:8].tolist() == [0, 0, 0, 1, 0]            # five players
    assert table[8 + state.phase] == 1 and table[8:12].sum() == 1
    assert table[2] == pytest.approx(sum(state.is_alive(p) for p in range(5)) / 6)
    hand = state.hand(me)
    symbols = rules.table[rules.table[k.R_O_SYM] + np.array(hand, int)] if hand else np.array([], int)
    assert (mine[:4] * 5).round().tolist() == np.bincount(symbols, minlength=4).tolist()
    assert mine[4] * 5 == pytest.approx(sum(c < 42 and state.owner[c] == me for c in hand))
    # Another player's cards never show: moving them around changes nothing I can see.
    other = state.copy()
    cards = other.s[k.S_OWNER + 84:]
    theirs = np.flatnonzero((cards != me) & (cards >= 0))
    pile = np.flatnonzero(cards == k.CARD_PILE)
    if len(theirs) and len(pile):
        cards[pile[0]], cards[theirs[0]] = cards[theirs[0]], cards[pile[0]]
        assert np.array_equal(enc.encode(other.s, 5, me)[0], x)


def test_the_same_position_from_each_seat_differs_only_by_rotation():
    enc = Encoder()
    for players in range(2, 7):
        rules = Ruleset.classic(players=players)
        games = sample_games(rules, random_lineups(np.random.default_rng(players), 4, players),
                             first_seed=50, per_game=6)
        raw = games.raw
        views = [enc.encode(raw, players, me) for me in range(players)]
        assert all(v.shape == (len(raw), FEATURES) and np.isfinite(v).all() for v in views)
        for me in range(players):
            nxt = views[(me + 1) % players]
            a = views[me][:, LAYOUT["territories"]].reshape(len(raw), 42, TERRITORY_FEATURES)
            b = nxt[:, LAYOUT["territories"]].reshape(len(raw), 42, TERRITORY_FEATURES)
            # the next player sees everyone one seat nearer (and me in the last used seat)
            assert np.array_equal(np.roll(a[:, :, :players], -1, axis=2), b[:, :, :players])
            assert np.array_equal(a[:, :, SEATS], b[:, :, SEATS])
            assert not a[:, :, players:SEATS].any()
            sa = views[me][:, LAYOUT["seats"]].reshape(len(raw), SEATS, -1)
            sb = nxt[:, LAYOUT["seats"]].reshape(len(raw), SEATS, -1)
            assert np.array_equal(np.roll(sa[:, :players], -1, axis=1), sb[:, :players])
            assert not sa[:, players:].any()
            assert np.array_equal(views[me][:, LAYOUT["table"]], nxt[:, LAYOUT["table"]])
        # Targets turn the same way.
        g = games.game
        wins = [targets(games.g_winner[g], games.g_placings[g], players, me) for me in range(players)]
        for me in range(players):
            win, place = wins[me]
            assert (win.sum(axis=1) == 1).all() and not win[:, players:].any()
            assert np.array_equal(np.roll(win[:, :players], -1, axis=1),
                                  wins[(me + 1) % players][0][:, :players])
            assert (place[:, players:] == -1).all()
            assert np.allclose(np.sort(place[:, :players], axis=1),
                               np.linspace(0, 1, players)[None])
            assert (place[win == 1] == 1).all()
    with pytest.raises(ValueError):
        enc.encode(raw, 6, 6)
    unknown = targets([-1], [[0, 0, 1, 0, -1, -1]], 4, 1)
    assert not unknown[0].any() and unknown[1][0].tolist() == [-1, 1, -1, -1, -1, -1]


# --- datasets on disk --------------------------------------------------------

def make_batch(players, games, seed):
    rules = Ruleset.classic(players=players)
    return sample_games(rules, random_lineups(np.random.default_rng(seed), games, players),
                        first_seed=seed, per_game=5).samples_of_finished()


def test_shards_round_trip_and_a_dataset_can_be_added_to(tmp_path):
    batch = make_batch(4, 30, 1000)
    save_games(tmp_path / "one.npz", batch)
    back = load_games(tmp_path / "one.npz")
    for name in Games.FIELDS:
        assert np.array_equal(getattr(batch, name), getattr(back, name), equal_nan=True), name
        assert getattr(batch, name).dtype == getattr(back, name).dtype
    assert not list(tmp_path.glob("*.part"))

    data = Dataset(tmp_path / "set")
    data.check_settings(card_mode="fixed", per_game=5)
    data.add(batch, next_seed=1030)
    data.add(make_batch(6, 20, 1030), next_seed=1050)
    again = Dataset(tmp_path / "set")                       # as a later run would find it
    assert [s["file"] for s in again.shards] == ["shard-000000.npz", "shard-000001.npz"]
    assert again.games == 50 and again.samples == data.samples == 250
    assert again.manifest["next_seed"] == 1050 and again.shards[1]["players"] == [6]
    assert again.bytes_on_disk() > 0
    with pytest.raises(ValueError, match="card_mode"):
        again.check_settings(card_mode="escalating")
    again.add(make_batch(5, 10, 1050))
    assert Dataset(tmp_path / "set").shards[-1]["file"] == "shard-000002.npz"

    both = concat([batch, back])
    assert both.games == 60 and both.game.max() == 59 and both.samples == 2 * batch.samples


def test_batches_cover_every_view_and_never_split_a_game(tmp_path):
    data = Dataset(tmp_path)
    for i, players in enumerate((4, 5, 6)):
        data.add(make_batch(players, 60, 5000 + 100 * i))
    options = dict(validation=0.25, shuffle=False)
    sides = {}
    for part in ("train", "validation", "all"):
        xs, wins, places = zip(*data.batches(part, batch_size=128, **options))
        assert all(x.shape[1] == FEATURES and x.dtype == np.float32 for x in xs)
        assert max(len(x) for x in xs) <= 128
        sides[part] = (np.concatenate(xs), np.concatenate(wins), np.concatenate(places))
        assert len(sides[part][0]) == data.count(part, **options)
    n_train, n_valid = len(sides["train"][0]), len(sides["validation"][0])
    assert n_train + n_valid == len(sides["all"][0]) and 0 < n_valid < n_train

    # By game: a game's seed is on one side only, in every shard.
    for i in range(len(data.shards)):
        games = data.load(i)
        held = validation_games(games, 0.25)
        assert 0 < held.sum() < games.games
        assert np.array_equal(held, validation_games(games, 0.25))          # the same every time
        # each position appears once per surviving player
        alive = (games.raw[:, k.S_TERR:k.S_TERR + 6] > 0).sum(axis=1)
        assert alive.min() >= 1
    expected = sum(int((data.load(i).raw[:, k.S_TERR:k.S_TERR + 6] > 0).sum())
                   for i in range(len(data.shards)))
    assert len(sides["all"][0]) == expected
    x, win, place = sides["all"]
    assert (win.sum(axis=1) == 1).all() and np.isfinite(x).all()
    assert (x[:, LAYOUT["seats"]].reshape(len(x), SEATS, -1)[:, 0, 1] == 1).all()    # "me" is alive

    movers = np.concatenate([b[0] for b in data.batches("all", views="mover", shuffle=False)])
    assert len(movers) == data.samples
    assert (movers[:, LAYOUT["seats"]].reshape(len(movers), SEATS, -1)[:, 0, 7] == 1).all()

    first = [b[0] for b in data.batches("train", batch_size=64, seed=1, validation=0.25)]
    second = [b[0] for b in data.batches("train", batch_size=64, seed=1, validation=0.25)]
    other = [b[0] for b in data.batches("train", batch_size=64, seed=2, validation=0.25)]
    assert all(np.array_equal(a, b) for a, b in zip(first, second))
    assert sum(len(b) for b in other) == n_train
    assert not all(np.array_equal(a, b) for a, b in zip(first, other))
    with pytest.raises(ValueError):
        next(data.batches("test"))


# --- practice-board games ----------------------------------------------------

def play_out(game, limit=20_000):
    stand_in = PersonaBot("steady", seed=1)
    names = {k.MV_PLACE: "place", k.MV_TRADE: "trade", k.MV_ATTACK: "attack", k.MV_BLITZ: "blitz",
             k.MV_OCCUPY: "occupy", k.MV_FORTIFY: "fortify", k.MV_END_ATTACK: "end_attack",
             k.MV_END_TURN: "end_turn"}
    moves = 0
    while not game.state.is_over and moves < limit:
        if game.state.current_player == game.human:
            kind, a, b, c = stand_in.choose(game.state)
            game.act({"kind": names[kind], "territory": a, "armies": c, "cards": [a, b, c],
                      "from": a, "to": b, "dice": c, "keep": c})
        else:
            game.step()
        moves += 1


def test_saved_practice_games_become_training_samples(tmp_path):
    saves = tmp_path / "saves"
    done = PracticeGame(players=3, opponents=["turtle", "aggressor"], seed=21, save_dir=saves)
    play_out(done)
    watched = PracticeGame(players=4, opponents=["steady", "turtle", "aggressor", "balanced"],
                           human_seat=None, seed=22, save_dir=saves)
    while watched.step():
        pass
    stopped = PracticeGame(players=3, opponents=["turtle", "aggressor"], seed=23, save_dir=saves)
    play_out(stopped, limit=60)
    assert done.state.is_over and watched.state.is_over and not stopped.state.is_over

    games = practice_games(record.saved_games(saves))
    assert games.games == 2 and (games.g_source == SOURCE_PRACTICE).all()      # unfinished one left out
    by_seed = {int(s): i for i, s in enumerate(games.g_seed)}
    g = by_seed[21]
    assert games.g_human[g] == 0 and games.g_players[g] == 3
    assert games.g_winner[g] == done.state.winner
    assert games.g_placings[g].tolist() == done.state.ranks + [-1, -1, -1]
    assert np.isnan(games.g_dials[g, 0]).all()                                  # the person: no dials
    assert np.allclose(games.g_dials[g, 1], PRESETS["turtle"].dials)
    rows = games.raw[games.game == g]
    turns = rows[:, k.S_TURN]
    assert turns.tolist() == sorted(set(turns.tolist())) and turns[0] == 1      # one per turn, in order
    assert games.g_turns[g] == done.state.turn >= turns[-1]
    assert (rows[:, k.S_PHASE] == k.PH_REINFORCE).all()
    w = by_seed[22]
    assert games.g_human[w] == -1 and games.g_winner[w] == watched.state.winner

    # An abandoned game counts once somebody says who was winning.
    name = stopped.save_path.name
    with_result = practice_games(record.saved_games(saves), results={name: 1})
    assert with_result.games == 3
    s = int(np.flatnonzero(with_result.g_seed == 23)[0])
    assert with_result.g_winner[s] == 1 and with_result.g_placings[s, 1] == 1
    assert practice_games([]) is None

    data = Dataset(tmp_path / "set")
    data.add(make_batch(3, 20, 300))
    data.set_practice(with_result)
    data.set_practice(games)                                # converting again replaces, never doubles
    assert [s["file"] for s in data.shards] == ["shard-000000.npz", "practice.npz"]
    assert data.shards[1]["games"] == 2 and data.shards[1]["source"] == "practice"
    seen = np.concatenate([b[0] for b in data.batches(
        "all", views="human", sources=[SOURCE_PRACTICE], shuffle=False)])
    assert len(seen) == int((games.game == g).sum())        # only the game a person played
    data.set_practice(None)
    assert [s["file"] for s in Dataset(tmp_path / "set").shards] == ["shard-000000.npz"]
    assert not (tmp_path / "set" / "practice.npz").exists()


# --- version 2 of the layout: everyone's style as inputs -----------------------

def test_the_styles_block_tells_the_network_who_is_playing():
    from risk_trainer.bots import persona_kernel as pk
    from risk_trainer.learn.encoding import STYLE_FEATURES, UNKNOWN_DIAL

    plain, styled = Encoder(), Encoder(styles=True)
    assert not plain.styles and styled.styles
    assert styled.size == plain.size + 6 * STYLE_FEATURES == 447
    assert styled.layout["styles"] == slice(plain.size, styled.size)
    assert {name: styled.layout[name] for name in plain.layout} == plain.layout

    rules = Ruleset.classic(players=4)
    state = rules.new_game(3)
    dials = np.full((6, pk.N_DIALS), np.nan, np.float32)
    dials[:4] = np.random.default_rng(0).random((4, pk.N_DIALS))
    dials[2] = np.nan                                          # seat 2: style not known
    for me in range(4):
        row = styled.encode(state.s, 4, me, dials)[0]
        assert np.array_equal(row[: plain.size], plain.encode(state.s, 4, me)[0])
        block = row[styled.layout["styles"]].reshape(6, STYLE_FEATURES)
        for seat in range(4):
            mine = block[(seat - me) % 4]
            if seat == 2:
                assert mine[0] == 0 and np.all(mine[1:] == UNKNOWN_DIAL)
            else:
                assert mine[0] == 1 and np.allclose(mine[1:], dials[seat])
        assert np.all(block[4:] == 0)                          # the two empty seats
    blind = styled.encode(state.s, 4, 0)[0][styled.layout["styles"]].reshape(6, STYLE_FEATURES)
    assert np.all(blind[:4, 0] == 0) and np.all(blind[:4, 1:] == UNKNOWN_DIAL)
    assert np.all(plain.encode(state.s, 4, 0, dials) == plain.encode(state.s, 4, 0))


def test_training_batches_can_hide_styles(tmp_path):
    from risk_trainer.learn.encoding import STYLE_FEATURES

    data = Dataset(tmp_path)
    rules = Ruleset.classic(players=4)
    lineups = random_lineups(np.random.default_rng(1), 60, 4)
    data.add(sample_games(rules, lineups, 0, 8, 3000, 2).samples_of_finished(), next_seed=60)
    styled = Encoder(styles=True)

    def known(mask):
        x, _, _ = next(data.batches("all", 4096, encoder=styled, style_mask=mask, shuffle=False))
        return x[:, styled.layout["styles"]].reshape(len(x), 6, STYLE_FEATURES)[:, :4, 0]

    assert known(0.0).min() == 1                               # every seat's style given
    assert known(1.0).max() == 0                               # every one hidden
    some = known(0.3)
    assert 0.3 < some.mean() < 0.75 and (some.sum(axis=1) == 0).any()
    plain_x, _, _ = next(data.batches("all", 4096, shuffle=False))
    assert plain_x.shape[1] == Encoder().size                  # the old layout is unchanged
