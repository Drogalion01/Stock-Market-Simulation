"""sim/rng — seeded RNG factory.

The whole simulator uses exactly one ``numpy.random.Generator`` per run.
Threading a single generator through every component is what makes the run
reproducible (see ``tests/test_reproducibility.py``).
"""

from __future__ import annotations

import numpy as np


def make_generator(seed: int) -> np.random.Generator:
    """Create a fresh seeded ``Generator`` using PCG64 (default since NumPy 1.17).

    Using a single ``Generator`` (rather than the legacy ``RandomState``) gives
    us the modern API and identical seeds → identical streams.
    """
    return np.random.default_rng(seed)