"""The style network: its arithmetic, its place in the playouts, the recorded
decisions it learns from, and its training."""
import numpy as np
import pytest

from risk_trainer.bots import PRESETS, PersonaBot, random_persona
from risk_trainer.bots import persona_kernel as pk
from risk_trainer.bots.persona import bot_rng
from risk_trainer.engine import Ruleset, play_game
from risk_trainer.engine import kernel as k
from risk_trainer.learn import Encoder
from risk_trainer.learn import decisions as dec
from risk_trainer.learn.policy import Policy
from risk_trainer.learn.trainer_games import play_table
from risk_trainer.search import MonteCarloBot, style_table
from risk_trainer.search import mc_kernel as mk
from risk_trainer.search import policy_kernel as pok
from risk_trainer.search import value_kernel as vk
from risk_trainer.search.reading_kernel import SLIP

STEADY = PRESETS["steady"].dials
NAMES = list(PRESETS)


def random_policy(styles=None, hidden=(24, 16), seed=0, scale=0.3) -> Policy:
    styles = style_table(random_styles=20) if styles is None else styles
    rng = np.random.default_rng(seed)
    sizes = [Encoder().size, *hidden, len(styles)]
    weights = [(rng.normal(0, scale, (sizes[i + 1], sizes[i])).astype(np.float32),
                rng.normal(0, scale, sizes[i + 1]).astype(np.float32))
               for i in range(len(sizes) - 1)]
    return Policy(weights, styles)


def always(name: str) -> Policy:
    """A style network that answers with one named preset whatever the position."""
    styles = style_table(random_styles=5)
    sizes = [Encoder().size, 8, len(styles)]
    weights = [(np.zeros((sizes[i + 1], sizes[i]), np.float32), np.zeros(sizes[i + 1], np.float32))
               for i in range(2)]
    weights[-1][1][NAMES.index(name)] = 60.0
    return Policy(weights, styles)


def positions(players: int, seed: int, every: int = 9):
    rules = Ruleset.classic(players=players)
    rng = np.random.default_rng(seed)
    bots = [PersonaBot(random_persona(rng), seed=seed * 10 + p) for p in range(players)]
    state = rules.new_game(seed)
    step = 0
    while not state.is_over and step < 3000:
        if step % every == 0:
            yield rules, state.copy()
        state.apply(bots[state.current_player].choose(state))
        step += 1


def test_a_policy_survives_saving_and_gives_dials_between_0_and_1(tmp_path):
    policy = random_policy(seed=3)
    policy.meta = {"note": "test"}
    again = Policy.load(policy.save(tmp_path / "p.npz"))
    assert again.meta == {"note": "test"} and np.array_equal(again.styles, policy.styles)
    state = Ruleset.classic(players=4).new_game(1)
    x = Encoder().encode(state.s, 4, state.current_player)
    w = again.weights_for(x)
    assert w.shape == (1, len(policy.styles)) and abs(w.sum() - 1.0) < 1e-9
    d = again.dials(state)
    assert np.allclose(d, policy.dials(state)) and d.shape == (pk.N_DIALS,)
    assert d.min() >= 0.0 and d.max() <= 1.0
    with pytest.raises(ValueError):
        Policy(policy.weights, policy.styles[:-1])


def test_the_compiled_style_network_matches_the_python_one():
    policy = random_policy(seed=5)
    net, shape = pok.pack(policy.weights)
    table = np.ascontiguousarray(policy.styles)
    checked = 0
    worst = 0.0
    for players in (2, 4, 6):
        for rules, state in positions(players, players):
            x, a, b = pok.scratch(rules.table, shape)
            out = np.zeros(pk.N_DIALS)
            for me in range(players):
                if not state.is_alive(me):
                    continue
                pok.style_dials(rules.table, state.s, me, net, shape, table, pok.MIX, 0.0,
                                x, a, b, out)
                worst = max(worst, float(np.abs(out - policy.dials(state, me)).max()))
                checked += 1
                # Drawing gives one row of the table, the likelier the more weight it has.
                weights = policy.weights_for(Encoder(rules).encode(state.s, players, me))[0]
                pok.style_dials(rules.table, state.s, me, net, shape, table, pok.DRAW, 0.0,
                                x, a, b, out)
                assert np.array_equal(out, table[0])
                top = int(np.argmax(weights))
                middle = float(np.cumsum(weights)[top] - weights[top] / 2)
                pok.style_dials(rules.table, state.s, me, net, shape, table, pok.DRAW,
                                middle, x, a, b, out)
                assert np.array_equal(out, table[top])
    assert checked > 100 and worst < 1e-4


def evaluate(state, C, n, seed, policy=None, drives=None, styles=None, told=STEADY,
             value=None, horizon=0, mode=pok.MIX):
    players = state.rules.settings.players
    net, shape = vk.pack(value.weights) if value is not None else vk.no_network()
    if policy is not None:
        pnet, pshape = pok.pack(policy.weights)
        ptable = np.ascontiguousarray(policy.styles)
    else:
        pnet, pshape, ptable = pok.no_policy()
    sums, gaps = np.zeros(len(C)), np.zeros(len(C))
    mk.evaluate_guided(
        state.rules.table, state.s, state.mem, state.current_player, C,
        np.zeros(len(C), np.int32), np.arange(len(C), dtype=np.int32),
        np.tile(STEADY, (len(C), 1)) if styles is None else styles,
        np.zeros((players, pk.N_DIALS)), np.ones((players, pk.N_DIALS)),
        np.zeros((players, 1, pk.N_DIALS)), np.zeros(players, np.int64), seed, n, 600,
        mk.OBJ_WIN, horizon, net, shape, np.zeros(k.MAX_PLAYERS), pnet, pshape, ptable, mode,
        np.zeros(k.MAX_PLAYERS) if drives is None else drives, np.asarray(told, np.float64),
        sums, gaps)
    return sums


def some_candidates(state, most=4):
    table = state.rules.table
    C = np.zeros((mk.MAX_CANDIDATES, 4), np.int32)
    W = np.zeros(pk.workspace_size(table), np.int32)
    n = mk.candidates(table, state.s, bot_rng(0), STEADY, state.mem, W, C)
    return C[:min(n, most)].copy()


def test_playouts_without_a_style_network_are_unchanged():
    state = Ruleset.classic(players=4).new_game(11)
    C = some_candidates(state)
    plain, gaps = np.zeros(len(C)), np.zeros(len(C))
    mk.evaluate(state.rules.table, state.s, state.mem, state.current_player, C,
                np.zeros(len(C), np.int32), np.arange(len(C), dtype=np.int32),
                np.tile(STEADY, (len(C), 1)), np.zeros((4, pk.N_DIALS)), np.ones((4, pk.N_DIALS)),
                np.zeros((4, 1, pk.N_DIALS)), np.zeros(4, np.int64), 5, 40, 600, mk.OBJ_WIN, 0,
                *vk.no_network(), np.zeros(k.MAX_PLAYERS), plain, gaps)
    assert np.array_equal(plain, evaluate(state, C, 40, 5))
    # A network is there but drives nobody: still the same playouts.
    assert np.array_equal(plain, evaluate(state, C, 40, 5, policy=always("turtle")))


def test_a_style_network_changes_the_style_of_the_players_it_drives():
    state = Ruleset.classic(players=4).new_game(11)
    me = state.current_player
    C = some_candidates(state)
    mine = np.zeros(k.MAX_PLAYERS)
    mine[me] = 1.0
    plain = evaluate(state, C, 60, 5)
    # A network that always says "steady" replays the fixed-style playouts exactly...
    assert np.array_equal(plain, evaluate(state, C, 60, 5, policy=always("steady"), drives=mine))
    # ...and one that says "aggressor" plays my later turns differently.
    other = evaluate(state, C, 60, 5, policy=always("aggressor"), drives=mine)
    assert not np.array_equal(plain, other)
    # It takes over from the turn after this one: the same as playing this turn
    # steady would be if my style were aggressor from the next turn on, which a
    # fixed aggressor style is not.
    fixed = evaluate(state, C, 60, 5, styles=np.tile(PRESETS["aggressor"].dials, (len(C), 1)))
    assert not np.array_equal(fixed, other)
    # Driving the opponents too changes things again, and drawing gives the
    # same playouts as mixing when all the weight is on one style.
    everyone = np.ones(k.MAX_PLAYERS)
    assert not np.array_equal(
        other, evaluate(state, C, 60, 5, policy=always("aggressor"), drives=everyone))
    assert np.array_equal(
        other, evaluate(state, C, 60, 5, policy=always("aggressor"), drives=mine, mode=pok.DRAW))


def test_the_value_network_is_told_the_starting_styles_not_the_driven_ones():
    from .test_value_kernel import random_value

    state = Ruleset.classic(players=3).new_game(8)
    me = state.current_player
    C = some_candidates(state, most=3)
    value = random_value(2, seed=9)
    mine = np.zeros(k.MAX_PLAYERS)
    mine[me] = 1.0
    # With a horizon of 0 turns the playout stops at the next turn start, so a
    # style network that takes over only then cannot change the moves played;
    # the scores then differ only if the value network heard different styles.
    plain = evaluate(state, C, 30, 2, value=value, horizon=1)
    driven = evaluate(state, C, 30, 2, value=value, horizon=1, policy=always("aggressor"),
                      drives=mine)
    assert np.allclose(plain, driven)


def test_the_trainer_plays_a_whole_game_with_a_style_network_and_repeats_itself():
    rules = Ruleset.classic(players=3)

    def game(policy, mode="mix"):
        bots = [MonteCarloBot(playouts=40, time_limit=5.0, seed=1, policy=policy,
                              policy_mode=mode, policy_opponents=False),
                PersonaBot("turtle", seed=2), PersonaBot("aggressor", seed=3)]
        result = play_game(rules, bots, seed=21, max_turns=400)
        bots[0].close()
        return result.ranks, result.turns

    guided = game(random_policy(seed=2, scale=1.0))
    assert guided == game(random_policy(seed=2, scale=1.0))
    assert game(always("steady")) == game(None)         # the default style, by another road
    assert game(random_policy(seed=2, scale=1.0), "draw")[1] > 0
    with pytest.raises(ValueError):
        MonteCarloBot(policy_mode="sometimes")


def test_decisions_are_recorded_scored_and_grouped_by_turn(tmp_path):
    tables = [play_table(seed, playouts=24, decisions=True, thinker_style="steady")
              for seed in (20_000_003, 20_000_004)]
    assert all(len(t["d_raw"]) == len(t["d_move"]) == len(t["d_mem"]) == len(t["d_base"]) > 0
               for t in tables)
    batch = dec.from_tables(tables)
    assert len(batch) == sum(len(t["d_raw"]) for t in tables)
    # Only thinkers' moves are kept, and only in the phases that show a style.
    for i, t in enumerate(tables):
        rows = batch.table == i
        assert t["thinks"][batch.mover[rows]].all()
        assert np.allclose(t["dials"][t["thinks"]], STEADY)
    assert set(np.unique(batch.raw[:, k.S_PHASE])) <= {k.PH_REINFORCE, k.PH_ATTACK, k.PH_FORTIFY}
    again = dec.load(dec.save(dec.next_file(tmp_path), batch))
    assert np.array_equal(again.raw, batch.raw) and np.array_equal(again.move, batch.move)
    assert len(dec.load_all(tmp_path)) == len(batch)

    styles = style_table(random_styles=9)
    agree = dec.agreements(batch, styles, threads=2)
    assert agree.shape == (len(batch), len(styles)) and agree.min() >= 0 and agree.max() <= 1
    # Scoring one set of dials per row is the same sum, a column at a time.
    steady = NAMES.index("steady")
    own = dec.agreement_of(batch, np.tile(styles[steady], (len(batch), 1)))
    assert np.allclose(own, agree[:, steady])
    # The trainer mostly plays its base style's move, so Steady fits it well.
    assert batch.base.mean() > 0.5 and agree[:, steady].mean() > 0.5

    per_move = dec.log_chance(agree)
    assert np.isclose(per_move.max(), 0.0) and per_move.min() >= np.log(SLIP) - 1e-6
    target = dec.rest_of_turn(batch, agree)
    key = batch.turn_key
    last = np.append(key[1:] != key[:-1], True)
    assert np.allclose(target[last], per_move[last])
    first = int(np.flatnonzero(~last)[0])
    assert np.allclose(target[first], per_move[first] + target[first + 1])
    best, dials = dec.best_single_style(per_move, styles)
    assert np.array_equal(dials, styles[best])

    train, check = dec.split(dec.concat([batch, batch]), 0.5, seed=1)
    both = dec.concat([batch, batch])
    assert len(train) + len(check) == len(both)
    assert not set(both.table[train]) & set(both.table[check])
    assert dec.features(batch).shape == (len(batch), Encoder().size)


def test_training_puts_the_weight_on_the_styles_that_made_the_moves():
    pytest.importorskip("torch")
    from risk_trainer.learn.policy_model import evaluate as loss_over, fixed_loss, to_policy, train

    rng = np.random.default_rng(0)
    styles = style_table(random_styles=1)           # the 7 presets and one more
    rows = 3000
    x = np.zeros((rows, Encoder().size), np.float32)
    kind = rng.integers(0, 2, rows)
    x[np.arange(rows), kind] = 1.0                  # a made-up feature that says which case it is
    x[:, 10:40] = rng.random((rows, 30))
    # In case 0 only "turtle" reproduces the move, in case 1 only "aggressor".
    agree = np.zeros((rows, len(styles)), np.float32)
    agree[kind == 0, NAMES.index("turtle")] = 1.0
    agree[kind == 1, NAMES.index("aggressor")] = 1.0
    target = dec.log_chance(agree)
    order = np.arange(rows)
    net, history = train(x, target, order[:2500], order[2500:], epochs=12, hidden=16,
                         batch_size=256, lr=5e-3, threads=1, log=lambda line: None)
    assert history[-1]["check"] < history[0]["check"]
    assert loss_over(net, x, target, order[2500:]) < 0.5 * fixed_loss(target, order[2500:])
    policy = to_policy(net, styles)
    weights = policy.weights_for(x[2500:])
    top = weights.argmax(axis=1)
    want = np.where(kind[2500:] == 0, NAMES.index("turtle"), NAMES.index("aggressor"))
    assert (top == want).mean() > 0.95
    dials = policy.dials_for(x[2500:])
    assert np.abs(dials[kind[2500:] == 0] - PRESETS["turtle"].dials).max() < 0.15


def test_planning_a_turn_takes_the_style_that_scores_best_and_never_a_worse_one():
    rules = Ruleset.classic(players=4)
    state = rules.new_game(5)
    table = np.vstack([PRESETS[name].dials for name in ("aggressor", "turtle", "opportunist")])
    bot = MonteCarloBot(playouts=60, time_limit=5.0, seed=3, plan=table, plan_playouts=40)
    bot.choose(state)
    assert bot.plans == 1
    chosen = bot.dials
    assert any(np.array_equal(chosen, row) for row in np.vstack([STEADY[None], table]))
    assert bot.plan_changes == int(not np.array_equal(chosen, STEADY))
    bot.choose(state)                               # same turn: the plan is kept, not redone
    assert bot.plans == 1 and np.array_equal(bot.dials, chosen)
    bot.close()
    # A plan table holding only the base style changes nothing about the play.
    def game(plan):
        bots = [MonteCarloBot(playouts=40, time_limit=5.0, seed=1, plan=plan, plan_playouts=8),
                PersonaBot("turtle", seed=2), PersonaBot("aggressor", seed=3)]
        result = play_game(Ruleset.classic(players=3), bots, seed=21, max_turns=400)
        bots[0].close()
        return result.ranks, result.turns, bots[0].plan_changes
    ranks, turns, changes = game(STEADY[None])
    assert changes == 0 and turns > 0
    assert game(8)[1] > 0                           # a number means the first rows of the table


def test_style_values_score_a_turn_in_each_style_over_the_same_dice():
    from risk_trainer.learn.style_values import always as always_dials
    from risk_trainer.learn.style_values import style_values, turn_starts
    from .test_value_kernel import random_value

    tables = [play_table(seed, playouts=24, decisions=True, thinker_style="steady")
              for seed in (20_000_003, 20_000_004)]
    batch = dec.from_tables(tables)
    starts = turn_starts(batch)
    key = batch.turn_key
    assert len(starts) == len(np.unique(key))                   # one per turn...
    assert (batch.raw[starts, k.S_PHASE] == k.PH_REINFORCE).all()
    assert all(i == 0 or key[i - 1] != key[i] for i in starts)  # ...and it is the turn's first row
    rows = batch.take(starts[:12])
    styles = style_table(random_styles=2)
    value = random_value(2, seed=4)
    q = style_values(rows, styles, value, playouts=16, horizon=4, threads=2)
    assert q.shape == (12, len(styles)) and q.min() >= 0.0 and q.max() <= 1.0
    assert np.array_equal(q, style_values(rows, styles, value, playouts=16, horizon=4))
    assert not np.array_equal(q, style_values(rows, styles, value, playouts=16, horizon=4, seed=9))
    # The same style twice gets the same score: every style sees the same dice.
    twice = style_values(rows, np.vstack([styles[:3], styles[:3]]), value, playouts=16, horizon=4)
    assert np.array_equal(twice[:, :3], twice[:, 3:])
    # Following a network that always says "steady" afterwards is the default.
    same = style_values(rows, styles, value, playouts=16, horizon=4, policy=always_dials(STEADY))
    assert np.array_equal(q, same)
    other = style_values(rows, styles, value, playouts=16, horizon=4,
                         policy=always_dials(PRESETS["aggressor"].dials))
    assert not np.array_equal(q, other)


def test_training_on_measured_values_learns_to_pick_the_style_that_wins():
    pytest.importorskip("torch")
    from risk_trainer.learn.policy_model import advantages, to_policy, train_values

    rng = np.random.default_rng(1)
    styles = style_table(random_styles=1)
    rows = 4000
    x = np.zeros((rows, Encoder().size), np.float32)
    kind = rng.integers(0, 2, rows)
    x[np.arange(rows), kind] = 1.0
    x[:, 10:40] = rng.random((rows, 30))
    # Case 0: turtle wins 6 points more often than the rest; case 1: aggressor does.
    q = np.full((rows, len(styles)), 0.30, np.float32)
    q[kind == 0, NAMES.index("turtle")] += 0.06
    q[kind == 1, NAMES.index("aggressor")] += 0.06
    q += rng.normal(0, 0.03, q.shape).astype(np.float32)        # measured, so noisy
    assert abs(float(advantages(q).mean())) < 1e-6
    order = np.arange(rows)
    net, history = train_values(x, q, order[:3400], order[3400:], epochs=15, hidden=16,
                                batch_size=256, lr=5e-3, threads=1, log=lambda line: None)
    policy = to_policy(net, styles, {"mode": "best"})
    picks = policy.scores_for(x[3400:]).argmax(axis=1)
    want = np.where(kind[3400:] == 0, NAMES.index("turtle"), NAMES.index("aggressor"))
    assert (picks == want).mean() > 0.95
    assert np.array_equal(policy.dials_for(x[3400:]), styles[picks])     # "best" is its own default
    assert min(h["check"] for h in history) < history[0]["check"]
