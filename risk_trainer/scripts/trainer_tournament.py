"""The Monte Carlo trainer against persona opponents: win rate and thinking time.

    python -m risk_trainer.scripts.trainer_tournament [--games 500] [--playouts 1000]
        [--opponents random turtle presets ...]

Each line-up given to --opponents is played as its own tournament:

    random            every opponent gets fresh random dials each game (the default)
    presets           every opponent is one of the five named presets, drawn at random
    <preset name>     every opponent is that preset, e.g. turtle
    a,b,c,d           exactly these opponents, e.g. aggressor,turtle,spiteful,random
    smart:<preset>    in any of the above, that preset with the trainer's look-ahead,
                      e.g. smart:spiteful or smart:spiteful,turtle,turtle,random
                      (--opponent-value gives those seats a network of their own)

The trainer's seat rotates from game to game so turn order evens out.
"""
from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from risk_trainer.bots import PersonaBot, as_persona, random_persona
from risk_trainer.engine import Ruleset, play_game
from risk_trainer.scripts.tournament import wilson
from risk_trainer.search import MonteCarloBot

NAMED = ("aggressor", "turtle", "continent_grabber", "spiteful", "opportunist")
ADVISORS = NAMED + ("balanced", "steady")


def opponents_for(lineup: str, count: int, rng: np.random.Generator) -> list:
    """The opponent personas for one game of this line-up."""
    if lineup == "presets":
        names = [NAMED[i] for i in rng.integers(0, len(NAMED), count)]
    elif "," in lineup:
        names = [n.strip() for n in lineup.split(",")]
        if len(names) != count:
            raise ValueError(f"line-up {lineup!r} needs exactly {count} opponents")
        names = [names[i] for i in rng.permutation(count)]
    else:
        names = [lineup] * count
    return [random_persona(rng) if n == "random" else
            ("smart", as_persona(n[len("smart:"):])) if n.startswith("smart:") else as_persona(n)
            for n in names]


def play_one(rules, lineup: str, game: int, seed: int, args, searching: bool):
    """One game; returns (trainer's final place or 0 if unfinished, turns, search stats)."""
    players = rules.settings.players
    seat = game % players
    rng = np.random.default_rng([seed, 0xD1A15])
    others = opponents_for(lineup, players - 1, rng)
    trainer = None
    if searching:
        me = trainer = MonteCarloBot(
            playouts=getattr(args, "my_playouts", 0) or args.playouts,
            time_limit=args.time_limit, threads=args.search_threads,
            style=args.style, objective=args.objective, confidence=args.confidence, seed=seed,
            read_opponents=not args.no_reading, halt_attacks=not args.no_halt,
            advisors=ADVISORS if args.advisors else None,
            value=args.network,
            horizon=args.horizon if getattr(args, "my_horizon", None) is None else args.my_horizon,
            policy=getattr(args, "policy_network", None),
            policy_mode=getattr(args, "policy_mode", None),
            policy_opponents=not getattr(args, "policy_self_only", True),
            plan=getattr(args, "plan", None) or None,
            plan_playouts=getattr(args, "plan_playouts", 128))
    else:
        me = PersonaBot(args.style, seed=1000 * seed + seat)
    bots = []
    for i, other in enumerate(others):
        if isinstance(other, tuple):            # a preset that looks ahead like the trainer
            bots.append(MonteCarloBot(
                playouts=args.playouts, time_limit=args.time_limit, threads=args.search_threads,
                style=other[1], objective=args.objective, confidence=args.confidence,
                seed=7919 * seed + i + 1, read_opponents=not args.no_reading,
                halt_attacks=not args.no_halt,
                value=getattr(args, "opponent_network", None),
                horizon=args.horizon if getattr(args, "opponent_network", None) else 0,
                plan=getattr(args, "opponent_plan", None) or None))
        else:
            bots.append(PersonaBot(other, seed=1000 * seed + i))
    thinkers = [bot for bot in bots if isinstance(bot, MonteCarloBot)]
    bots.insert(seat, me)
    result = play_game(rules, bots, seed=seed, max_turns=args.max_turns)
    for bot in thinkers + ([trainer] if trainer is not None else []):
        bot.close()
    return result.ranks[seat], result.turns, (trainer.stats if trainer else None)


def run_lineup(rules, lineup: str, args) -> dict:
    players = rules.settings.players
    print(f"\n=== opponents: {lineup} ===", flush=True)
    started = time.perf_counter()
    places, lengths, stats = [], [], []
    with ThreadPoolExecutor(args.parallel) as pool:
        jobs = [pool.submit(play_one, rules, lineup, g, args.seed + g, args, True)
                for g in range(args.games)]
        for i, job in enumerate(jobs, 1):
            place, turns, st = job.result()
            places.append(place)
            lengths.append(turns)
            stats.append(st)
            if i == min(2 * args.parallel, args.games) and i < args.games:
                spent = time.perf_counter() - started
                print(f"  first {i} games took {spent:.0f}s: expect about "
                      f"{spent * args.games / i / 60:.0f} minutes for all {args.games}", flush=True)
            if i % max(1, args.games // 5) == 0:
                wins = places.count(1)
                print(f"  {i:>5} games: {wins} wins ({wins / i:.1%})   "
                      f"{time.perf_counter() - started:.0f}s", flush=True)
    elapsed = time.perf_counter() - started

    places = np.array(places)
    finished = places > 0
    wins = int(np.count_nonzero(places == 1))
    lo, hi = wilson(wins, args.games)
    print(f"{args.games} games in {elapsed:.0f}s ({args.parallel} at a time); "
          f"{int(np.count_nonzero(~finished))} hit the turn limit; "
          f"average length {np.mean(lengths):.0f} player-turns")
    print(f"  trainer wins:   {wins} of {args.games} = {wins / args.games:.1%}   "
          f"(95% range {lo:.1%} - {hi:.1%}; an even share would be {1 / players:.1%})")
    print(f"  average place:  {places[finished].mean():.2f} of {players}")

    turn_times = np.array([t for st in stats for t in st.turn_seconds.values()])
    decisions = sum(st.decisions for st in stats)
    searched = sum(st.searched for st in stats)
    seconds = sum(st.seconds for st in stats)
    playouts = sum(st.playouts for st in stats)
    slowest = max(st.slowest for st in stats)
    print(f"  time per turn:  {turn_times.mean():.2f}s on average, "
          f"{np.percentile(turn_times, 95):.2f}s at the 95th percentile, {turn_times.max():.2f}s at most")
    print(f"  per decision:   {seconds / max(1, searched):.3f}s on average, {slowest:.2f}s at most "
          f"(limit {args.time_limit:g}s); {decisions / len(turn_times):.1f} decisions per turn, "
          f"{playouts / max(1, searched):.0f} playouts each, "
          f"{playouts / max(seconds, 1e-9):.0f} playouts/s per core")

    row = dict(lineup=lineup, games=args.games, wins=wins, rate=wins / args.games, lo=lo, hi=hi,
               place=float(places[finished].mean()), turn=float(turn_times.mean()),
               slowest=slowest, base=None)
    if args.baseline_games:
        with ThreadPoolExecutor(args.parallel) as pool:
            base = list(pool.map(
                lambda g: play_one(rules, lineup, g, args.seed + g, args, False)[0],
                range(args.baseline_games)))
        row["base"] = base.count(1) / len(base)
        blo, bhi = wilson(base.count(1), len(base))
        print(f"  for comparison, the same style without look-ahead wins {row['base']:.1%} "
              f"(95% range {blo:.1%} - {bhi:.1%}, {len(base)} games)")
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--games", type=int, default=500, help="games per line-up")
    ap.add_argument("--opponents", nargs="+", default=["random"], metavar="LINEUP",
                    help="one or more line-ups: random, presets, a preset name, or a,b,c,d")
    ap.add_argument("--players", type=int, default=5)
    ap.add_argument("--playouts", type=int, default=1000, help="playouts per decision")
    ap.add_argument("--time-limit", type=float, default=1.0, help="seconds per decision")
    ap.add_argument("--parallel", type=int, default=os.cpu_count() or 1,
                    help="games played at the same time")
    ap.add_argument("--search-threads", type=int, default=1, help="cores per search")
    ap.add_argument("--style", default="steady", help="the trainer's base persona")
    ap.add_argument("--objective", choices=["win", "place"], default="win")
    ap.add_argument("--confidence", type=float, default=1.5,
                    help="how clearly a move must beat the base style's move to be chosen")
    ap.add_argument("--value", default=None, metavar="FILE",
                    help="a trained value network (e.g. models/value.npz) to score playouts with")
    ap.add_argument("--horizon", type=int, default=0,
                    help="with --value: player-turns to play before asking the network "
                         "(0 = play every playout to the end, as without a network)")
    ap.add_argument("--opponent-value", default=None, metavar="FILE",
                    help="the network the smart: opponents look ahead with, at the same "
                         "--horizon (default: none, they play every playout to the end); lets "
                         "a new network be played against the current trainer")
    ap.add_argument("--policy", default=None, metavar="FILE",
                    help="a style network (e.g. models/policy.npz) that picks the trainer's "
                         "style from the position, at every decision and inside its playouts; "
                         "the smart: opponents do not get it")
    ap.add_argument("--policy-mode", choices=["mix", "draw", "best"], default=None,
                    help="with --policy: play the weighted mix of its styles, or draw one a turn")
    ap.add_argument("--policy-opponents", action="store_true",
                    help="with --policy: also imagine opponents no style explains as "
                         "following it (measured worse; off by default)")
    ap.add_argument("--plan", type=int, default=0, metavar="STYLES",
                    help="before each of its turns the trainer compares this many whole-turn "
                         "styles and plays the turn in the best (0 = no planning)")
    ap.add_argument("--plan-playouts", type=int, default=128,
                    help="with --plan: playouts per style")
    ap.add_argument("--advisors", action="store_true",
                    help="consult every preset style at each decision and adopt one that is "
                         "clearly better (the trainer's style can change during a game)")
    ap.add_argument("--no-halt", action="store_true",
                    help="score attacks with the base style carrying the turn on (the older trainer)")
    ap.add_argument("--no-reading", action="store_true",
                    help="do not learn each opponent's style from their moves (the older trainer)")
    ap.add_argument("--card-mode", choices=["fixed", "escalating"], default="fixed")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-turns", type=int, default=3000)
    ap.add_argument("--baseline-games", type=int, default=3000,
                    help="games per line-up for the same style without search (0 to skip)")
    args = ap.parse_args()
    args.network = None
    if args.value:
        from risk_trainer.learn.value import Value
        args.network = Value.load(args.value)
        if args.horizon <= 0:
            ap.error("--value needs --horizon (player-turns to play before asking the network)")
        print(f"value network {args.value}: asked after {args.horizon} player-turns "
              f"({'told' if args.network.styles else 'not told'} the players' styles)")

    args.policy_self_only = not args.policy_opponents
    args.policy_network = None
    if args.policy:
        from risk_trainer.learn.policy import Policy
        args.policy_network = Policy.load(args.policy)
        print(f"style network {args.policy}: {len(args.policy_network.styles)} styles, "
              f"{args.policy_mode}")

    args.opponent_network = None
    if args.opponent_value:
        from risk_trainer.learn.value import Value
        if args.horizon <= 0:
            ap.error("--opponent-value needs --horizon")
        args.opponent_network = Value.load(args.opponent_value)
        print(f"smart opponents look ahead with {args.opponent_value}")

    rules = Ruleset.classic(players=args.players, card_mode=args.card_mode)
    for lineup in args.opponents:                       # fail early on a bad line-up
        opponents_for(lineup, args.players - 1, np.random.default_rng(0))
    warm = argparse.Namespace(**{**vars(args), "playouts": 16})
    play_one(rules, "random", 0, 0, warm, True)         # compiles (or loads the cache)
    print(f"trainer: style {args.style}, {args.playouts} playouts or {args.time_limit:g}s per "
          f"decision, objective {args.objective}, {args.card_mode} cards, "
          f"{args.games} games per line-up", flush=True)

    rows = [run_lineup(rules, lineup, args) for lineup in args.opponents]

    width = max(20, max(len(r["lineup"]) for r in rows) + 2)
    print(f"\nSummary (an even share would be {1 / args.players:.1%})")
    print(f"  {'opponents':<{width}}{'games':>6}{'win rate':>10}   {'95% range':<16}"
          f"{'avg place':>10}{'no look-ahead':>15}{'s per turn':>12}")
    for r in rows:
        base = f"{r['base']:.1%}" if r["base"] is not None else "-"
        span = f"{r['lo']:.1%} - {r['hi']:.1%}"
        print(f"  {r['lineup']:<{width}}{r['games']:>6}{r['rate']:>10.1%}   {span:<16}"
              f"{r['place']:>10.2f}{base:>15}{r['turn']:>12.2f}")


if __name__ == "__main__":
    main()
