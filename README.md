# Risk trainer

A computer player for the board game Risk (classic world-domination rules, two to six
players, real dice, fixed or escalating card sets), built to be a strong sparring partner
and, in time, a coach. It only ever plays inside this program. It does not connect to, or
send moves to, any other game or app.

This repository is a working copy for independent experiments. The task list is in
[TASKS.md](TASKS.md).

## What is here

| Folder | What it is |
| --- | --- |
| `risk_trainer/engine` | The rules of the game, compiled for speed (Numba over flat integer arrays). |
| `risk_trainer/bots` | Scripted players ("personas") with six style dials: aggression, caution, continent focus, spite, opportunism, card hoarding. |
| `risk_trainer/search` | The trainer: it looks ahead by playing out many imagined games, with a small network judging positions ten turns in, and before each turn compares about 25 whole-turn options on the same imagined dice. |
| `risk_trainer/learn` | Training data, the judging network, the improvement loop, and the exam. |
| `risk_trainer/play` | A practice board that runs in a web browser on your own computer. |
| `risk_trainer/scripts` | Command-line tools: tournaments, the exam, the experiment queue. |
| `models` | The trained networks the trainer uses. |
| `research` | How experiments are run, and the baseline every idea is measured against. |

## Setting up

Python 3.11 or newer.

    python -m venv .venv
    .venv/bin/pip install -e ".[dev]"          # add ",learn" to train networks (PyTorch)
    .venv/bin/python -m pytest -q              # the first run compiles the engine; allow a few minutes

To play against it:

    .venv/bin/python -m risk_trainer.play

## Testing an idea

Every claim here is settled the same way: the changed trainer and the baseline play the
same games (same deal, same dice, same seat, same opponents) and only the games where one
won and the other lost are counted. The exam stops as soon as the answer is clear.

    .venv/bin/python -m risk_trainer.scripts.exam run --candidate '{"plan": 12}' --tables b

[research/README.md](research/README.md) explains the exam, the tables and the queue.

## Notes

The map is drawn from public-domain Natural Earth outlines. Nothing here uses the artwork,
visual style or branding of any commercial edition of the game.

No licence has been chosen yet. Until one is added, the code is published for reading and
for the experiments described in TASKS.md.
