"""Numba shim.

All hot game logic is written as plain Python functions over NumPy arrays and
compiled with Numba.  If Numba is missing (or ``RISK_TRAINER_NO_JIT=1``) the
same functions run uncompiled: identical results, just far slower.

Compiled code is cached on disk so start-up is fast.  Numba's cache does not
notice when a *different* source file changes, so the cache directory is keyed
on a hash of every source file in the package; any edit gives a fresh cache.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np

_PKG = Path(__file__).resolve().parent.parent

USE_JIT = os.environ.get("RISK_TRAINER_NO_JIT", "") != "1"
if USE_JIT:
    try:
        import numba
    except ImportError:  # pragma: no cover - depends on the environment
        USE_JIT = False


def _source_hash() -> str:
    h = hashlib.sha1()
    for path in sorted(_PKG.rglob("*.py")):
        if "tests" in path.parts or "scripts" in path.parts:
            continue
        h.update(path.name.encode())
        h.update(path.read_bytes())
    return h.hexdigest()[:16]


def _cache_dir() -> Path:
    root = os.environ.get("RISK_TRAINER_CACHE")
    candidates = [Path(root)] if root else [_PKG.parent / ".numba_cache"]
    candidates.append(Path(tempfile.gettempdir()) / "risk_trainer_numba_cache")
    tag = _source_hash()
    for base in candidates:
        target = base / tag
        try:
            target.mkdir(parents=True, exist_ok=True)
        except OSError:
            continue
        for old in base.iterdir():  # drop caches of older source versions
            if old.is_dir() and old.name != tag:
                shutil.rmtree(old, ignore_errors=True)
        return target
    raise OSError("no writable directory for the compiled-code cache")


if USE_JIT:
    numba.config.CACHE_DIR = str(_cache_dir())

    def njit(fn):
        return numba.njit(cache=True, nogil=True)(fn)

else:
    # Unsigned 64-bit wrap-around is intended in the random number generator.
    np.seterr(over="ignore")

    def njit(fn):
        return fn
