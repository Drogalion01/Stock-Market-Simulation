"""tests/conftest — shared fixtures.

A single seeded generator is exposed so every test exercises the same
determinism property the simulator relies on.
"""

from __future__ import annotations

import numpy as np
import pytest

from sim.jumps import JumpConfig
from sim.price_engine import PriceEngine, PriceEngineConfig
from sim.regime import RegimeConfig
from sim.rng import make_generator
from sim.types import RegimeState


@pytest.fixture
def seeded_rng() -> np.random.Generator:
    """A fresh, deterministic generator for each test."""
    return make_generator(seed=20260531)


@pytest.fixture
def small_engine_config() -> PriceEngineConfig:
    """A small, fast config suitable for unit tests.

    ``n_ticks`` is intentionally *not* set here — this config only describes
    the engine itself. Tests should drive the engine for as many steps as
    they need.
    """
    return PriceEngineConfig(
        s0=100.0,
        mu=0.05,
        sigma_base=0.01,  # small base vol so regimes are visible
        jump=JumpConfig(lambda_j=0.0, mu_j=0.0, sigma_j=0.02),  # jumps off by default
        regime=RegimeConfig(
            initial=RegimeState.SIDEWAYS,
            vols={
                RegimeState.BULL: 0.5,
                RegimeState.BEAR: 2.0,
                RegimeState.SIDEWAYS: 1.0,
            },
            transition_matrix={
                RegimeState.BULL: {
                    RegimeState.BULL: 0.98,
                    RegimeState.BEAR: 0.01,
                    RegimeState.SIDEWAYS: 0.01,
                },
                RegimeState.BEAR: {
                    RegimeState.BULL: 0.02,
                    RegimeState.BEAR: 0.96,
                    RegimeState.SIDEWAYS: 0.02,
                },
                RegimeState.SIDEWAYS: {
                    RegimeState.BULL: 0.03,
                    RegimeState.BEAR: 0.03,
                    RegimeState.SIDEWAYS: 0.94,
                },
            },
        ),
    )


@pytest.fixture
def engine_for_fat_tails(seeded_rng: np.random.Generator) -> PriceEngine:
    """An engine configured to actually exhibit fat tails for the test."""
    cfg = PriceEngineConfig(
        s0=100.0,
        mu=0.0,               # drift off → stats are cleaner to check
        sigma_base=0.005,
        jump=JumpConfig(lambda_j=0.01, mu_j=0.0, sigma_j=0.04),  # ~4 jumps/day
        regime=RegimeConfig(
            initial=RegimeState.SIDEWAYS,
            vols={
                RegimeState.BULL: 0.8,
                RegimeState.BEAR: 1.2,
                RegimeState.SIDEWAYS: 1.0,
            },
            transition_matrix={
                RegimeState.BULL: {
                    RegimeState.BULL: 0.98,
                    RegimeState.BEAR: 0.01,
                    RegimeState.SIDEWAYS: 0.01,
                },
                RegimeState.BEAR: {
                    RegimeState.BULL: 0.02,
                    RegimeState.BEAR: 0.96,
                    RegimeState.SIDEWAYS: 0.02,
                },
                RegimeState.SIDEWAYS: {
                    RegimeState.BULL: 0.03,
                    RegimeState.BEAR: 0.03,
                    RegimeState.SIDEWAYS: 0.94,
                },
            },
        ),
    )
    return PriceEngine(cfg, seeded_rng)
