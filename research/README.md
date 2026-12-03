# Research

| File | What it is |
| --- | --- |
| `LOG.md` | Made by the queue: every experiment it runs, with its numbers and verdict. |
| [baseline.json](baseline.json) | The trainer every experiment is measured against. |
| `queue/` | One file per experiment: what is claimed, what to test, and the verdict once run. |
| `results/` | Every exam game ever played: won or lost, by game number. |

## How experiments are run

### The exam

An experiment asks one question: does this change make the trainer stronger than the
baseline? The exam answers it by having both play the same games: the same deal, the same
dice, the same seat, the same opponents. Only the trainer differs.

It plays 30 games at a time and looks at the games where exactly one of the two won. A
game both won or both lost says nothing about which is better. After each batch it gives
one of three answers:

- **BETTER**: the candidate has won clearly more of those games than the baseline. It is a
  candidate for release. Nothing is released automatically.
- **NOT BETTER**: the candidate is not winning them by the margin asked for. The exam stops
  and the idea is set aside as it stands.
- **UNDECIDED**: the full series ended with no clear answer either way.

"Better" means winning 60% of the games the two differ in. An equal candidate is called
BETTER by luck at most 1 time in 20. A candidate that really is that much better is turned
away at most 1 time in 10. This is the same test chess-engine developers use.

Stopping early is where the time is saved: a clear difference is usually settled within
the first 120 to 210 games of a 600-game series.

Each game is stored the moment it is played, under an id made from the trainer's options,
its network files and the code that plays the games. A stored game is never played again,
so the baseline's games, half the cost of every comparison, are paid for once. If the code
or a network file changes, the id changes and old results are not mixed with new ones.

### The tables

| Name | Who is at the table | Games in a full series |
| --- | --- | --- |
| `b` | Head to head: two look-ahead Steady players and two personas | 600 |
| `c` | Four Smart personas (spiteful, aggressor, turtle, opportunist) | 200 |
| `d` | One on one against a look-ahead Steady player | 300 |
| `a.random` `a.turtle` `a.steady` `a.opportunist` (all four: `a`) | Four personas of that kind | 200 each |
| `s2` `s3` (both: `small`) | One persona; two personas | 200 each |

The first table an experiment names decides its verdict. If that table says NOT BETTER the
others are skipped.

### Examining one change by hand

    python -m risk_trainer.scripts.exam run --candidate '{"plan": 12}' --tables b

The candidate is written out in full: every option that is not at its default. The options
and their defaults are listed at the top of `risk_trainer/learn/exam.py`. The defaults are
the trainer with no planning, so a candidate that should plan must say so (`"plan": 24`),
even though the baseline plans. The exam's first line says how the candidate differs from
the baseline, so a slip shows at once. A misspelt option is refused.

    python -m risk_trainer.scripts.exam show        # what the results store holds

### The queue

To line an experiment up:

    python -m risk_trainer.scripts.experiments add --id plan-12 \
        --title "Planning with 12 styles" \
        --claim "Half as many styles plans as well as 24." \
        --candidate '{"plan": 12}' --tables b

An experiment is measured against `baseline.json` as it stands when it runs, unless it is
added with `--baseline another-file.json`; either way its file records what it was measured
against.

An idea that needs new code is written on its own git branch and added with
`--branch name-of-branch`; its games are then played by that branch's code and the
baseline's by the released code.

To run what is queued, in order, on this computer:

    python -m risk_trainer.scripts.experiments run --workers 8

Each experiment's verdict is written into its file in `queue/`, and a dated entry marked
"(auto)" is added to the end of LOG.md.

    python -m risk_trainer.scripts.experiments list      # the queue and its verdicts
    python -m risk_trainer.scripts.experiments report    # the finished ones in full

### Running on a second computer

A machine that never sleeps is the place for a long queue:

    python -m risk_trainer.scripts.experiments run --host user@second-machine --workers 10
    python -m risk_trainer.scripts.experiments status --host user@second-machine
    python -m risk_trainer.scripts.experiments collect --host user@second-machine

`run --host` copies this folder to `~/risk-trainer-exp` on that machine and starts the queue
there. It carries on if the first computer sleeps or is closed. `collect` brings back the games
played and the verdicts and writes the log entries. Collect before sending more.

### What the queue never does

It does not change the trainer on the practice board, and it does not change the
baseline. A BETTER verdict is a recommendation. Releasing a change, and then updating
`baseline.json` to match, is done by hand.
