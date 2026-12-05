"""Deterministic randomness.

The draft's evaluator (``paper/code/evaluate.mjs``, function ``generator``) uses a
32-bit linear congruential generator. :class:`LCG` reproduces that stream exactly,
so that the Python port regenerates the same populations and fixtures for the
same seed (Appendix A, "Population recipe" and "Fixture recipe").
"""

from __future__ import annotations

import os
import random

import numpy as np

_MASK32 = 0xFFFFFFFF
_MULTIPLIER = 1664525
_INCREMENT = 1013904223
_TWO_32 = 4294967296.0


class LCG:
    """32-bit LCG: ``state = (1664525 * state + 1013904223) mod 2**32``.

    ``random()`` returns ``state / 2**32`` in [0, 1). Ported from ``generator`` in
    ``paper/code/evaluate.mjs``; ``Math.imul`` followed by ``>>> 0`` is arithmetic
    modulo 2**32, which is what the mask does here.
    """

    def __init__(self, seed: int) -> None:
        self.state = int(seed) & _MASK32
        self.calls = 0

    def random(self) -> float:
        self.state = (self.state * _MULTIPLIER + _INCREMENT) & _MASK32
        self.calls += 1
        return self.state / _TWO_32

    def randint_below(self, n: int) -> int:
        """``Math.floor(n * random())`` as used by the scaffold's ``pick``."""
        if n <= 0:
            raise ValueError("n must be positive")
        return int(n * self.random())


def seed_everything(seed: int) -> None:
    """Seed Python, numpy and (if installed) torch. The core method uses only :class:`LCG`."""
    random.seed(seed)
    np.random.seed(seed % (2**32))
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:  # torch is an optional extra and is not used by the core method
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass
