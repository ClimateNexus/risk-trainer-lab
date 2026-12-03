# Tasks

The goal is the strongest Risk player we can build on modest hardware (ordinary multi-core
machines, no GPU cluster; a full game takes a few seconds). Risk is a hard case for the
usual methods: up to six players, a great deal of luck, long games, turns made of many
moves, and results that depend on who the other players choose to attack.

## How to work

- Change one thing. Say what you expect and why.
- Measure it with the exam (see `research/README.md`) against `research/baseline.json`:
  same deals, same dice, same seat, same opponents. Report counts, not only percentages:
  games won by each side and the games where exactly one of the two won.
- Control what could fool you: the number of imagined games or the thinking time (give the
  baseline the same budget), the seat (the first player has a large advantage, above all
  with two players), the opponents at the table, and stopping a test early by eye. Use the
  exam's own stopping rule.
- A result that an idea does not work is as welcome as one that it does. Write it down.
- Keep the engine fast and do not change its design (compiled code over flat arrays).
- Everything new must be off by default, and with it off the same seeded games must play
  move for move as before. There are tests that show how to check this.

## Open questions

1. **A judge that makes the player stronger.** The judging network predicts winners
   reasonably well. Find a way of training or using an evaluation that wins more games,
   not one that only predicts better. Consider what it is trained on, what it is asked to
   predict, and how far into the imagined game it is consulted.
2. **Search that understands chance.** The trainer plays out whole imagined games with
   scripted players in every seat. Try a proper search with chance nodes and a learned
   policy and value (the AlphaZero and Stochastic MuZero family, or sampled and Gumbel
   variants for the large number of moves), within the hardware above.
3. **Who sits in the imagined games.** The imagined opponents are scripted personas. Do
   stronger, more varied or learned opponent models make the trainer play better, and
   against which real opponents? Methods from poker (a population of continuation
   strategies), from league training and from human-regularised search are all fair game.
4. **Whole-turn options.** Before each turn the trainer compares a fixed menu of styles.
   Build better menus (goals made from the position, sequences over several turns, a
   learned short-list) and measure them.
5. **Two players, moving second.** Between equal players the one who moves first wins
   most games. Find what the second player should do differently, and prove it with games.
6. **Your own idea.** Anything that might be a real step forward for this kind of game.
   Unusual ideas are welcome if they come with a test that could show them wrong.

## Reporting back

Open an issue or a pull request with: the claim in one sentence, what was changed, the
exact commands, the exam's output, and what you controlled for. If you add code, add tests.
