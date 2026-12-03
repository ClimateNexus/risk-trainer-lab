"""The engine must give identical results without Numba (just slower)."""
import hashlib
import os
import subprocess
import sys

from risk_trainer.engine import Ruleset

SCRIPT = """
import hashlib
from risk_trainer.engine import Ruleset, _jit
assert not _jit.USE_JIT
state = Ruleset.classic().new_game(4)
state.play_random(max_turns=12, check=True)
print(hashlib.sha1(state.s.tobytes()).hexdigest(), int(state.rng[0]))
"""


def test_pure_python_fallback_plays_the_same_game():
    env = dict(os.environ, RISK_TRAINER_NO_JIT="1")
    out = subprocess.run([sys.executable, "-W", "error::RuntimeWarning", "-c", SCRIPT],
                         env=env, capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr
    state = Ruleset.classic().new_game(4)
    state.play_random(max_turns=12, check=True)
    expected = f"{hashlib.sha1(state.s.tobytes()).hexdigest()} {int(state.rng[0])}"
    assert out.stdout.strip() == expected
