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

## Three big ones

The open questions further down are safe, useful work. These three are the ambitious ones.
Each needs a lot of games, which is what a large machine is for, and each could matter
beyond Risk. Each has a result that would count as failure; report that too.

### A. The league: find what beats the trainer, automatically

Nobody knows the trainer's blind spots until a person stumbles on one. Build a searcher
that looks for opponents which beat it: start from the scripted personas (six style dials,
plus any rules you add), and use evolution or any other optimiser to find the settings,
alone and as a table of several opponents acting together, that drive the trainer's win
rate lowest. Then close the loop: let the trainer imagine and train against what was found,
and search again. This is league training with exploiters, in miniature.

- Done when: you can show opponents the first trainer loses to clearly, a second trainer
  that no longer does, and that the second trainer is no worse against the original
  opponents and against opponents held back from the search.
- Failure looks like: the exploiters only win by ganging up in ways no single opponent
  can, or the improved trainer has merely memorised them (it loses to the held-back set).

### B. The ecology of styles: what survives at a table of six?

Risk with more than two players has no single best way to play: what wins depends on who
else is at the table. So ask what a population settles into. Seat many tables from a
population of styles, let the styles that win more become more common, and repeat for
many generations. One dial is spite: taking revenge on whoever attacked you, at a cost to
yourself.

- Questions: does the population settle, cycle or drift? Does spite survive, and does it
  need to be common before it pays? Does a style that leaves a rival's weakly held
  continent alone (letting others pay to break it) invade a population that always breaks?
  Does the answer change with three, four and six players?
- Done when: there is a clear picture of the long-run population with its uncertainty,
  from several independent runs, and a trainer that imagines that evolved population is
  compared with the baseline against opponents neither was built for.
- Failure looks like: the result depends on the starting population or the mutation
  settings, with no stable picture.

### C. The truth table: teach the judge from replayed positions, not from who won

Twice now a judge that predicted winners better made the trainer no stronger. One
suspicion: "who won this game" mostly teaches who is ahead, and is drowned in dice. What a
player needs is which of its options is better here. So build the data that says so:
collect a few thousand positions, and for each one replay the rest of the game many times
after each of the main options, on the same dice across options, to get each option's
true worth with the luck averaged out. That set is valuable twice: as a benchmark that
scores any judge or search by the quality of its decisions in minutes, and as training
targets.

- Done when: the benchmark exists with error bars on every option; the current judge and
  search are scored on it; a judge trained on these targets (or on differences between
  sibling options) scores better on held-back positions and, in the exam, wins more games.
- Failure looks like: the better benchmark score does not turn into wins. Then say why:
  that would be worth knowing in itself.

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
