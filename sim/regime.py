"""sim/regime — discrete Markov chain over volatility regimes.

Three states: bull, bear, sideways. Per-state multipliers on the base
volatility are looked up at every step and the chain transitions according
to the configured transition matrix.

This is intentionally a thin wrapper so the math in ``price_engine.py``
stays readable.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sim.types import RegimeState


@dataclass(frozen=True)
class RegimeConfig:
    """Static configuration for the Markov chain.

    ``vols`` maps each regime to a per-tick volatility scalar. The price
    engine multiplies this by ``sigma_base`` to get the current tick vol.

    ``transition_matrix`` is rows = current state, cols = next state and
    must be row-stochastic.
    """

    initial: RegimeState
    vols: dict[RegimeState, float]
    transition_matrix: dict[RegimeState, dict[RegimeState, float]]

    def matrix(self) -> np.ndarray:
        """Return the transition matrix as a 3x3 numpy array in enum order."""
        order = [RegimeState.BULL, RegimeState.BEAR, RegimeState.SIDEWAYS]
        return np.array(
            [
                [self.transition_matrix[order[i]][order[j]] for j in range(3)]
                for i in range(3)
            ],
            dtype=float,
        )

    def validate(self) -> None:
        """Raise if the matrix isn't row-stochastic or ``vols`` is incomplete."""
        order = [RegimeState.BULL, RegimeState.BEAR, RegimeState.SIDEWAYS]
        for r in order:
            row = [self.transition_matrix[r][c] for c in order]
            if any(p < 0 for p in row):
                raise ValueError(f"Negative probability in row {r}")
            if not np.isclose(sum(row), 1.0, atol=1e-9):
                raise ValueError(f"Row {r} sums to {sum(row)}, expected 1.0")
        for r in order:
            if r not in self.vols or self.vols[r] < 0:
                raise ValueError(f"Missing or negative vol for regime {r}")


class MarkovRegime:
    """Mutable per-run Markov chain over the three regime states."""

    def __init__(self, config: RegimeConfig, rng: np.random.Generator):
        config.validate()
        self._config = config
        self._rng = rng
        self._state: RegimeState = config.initial
        self._matrix = config.matrix()

    @property
    def state(self) -> RegimeState:
        return self._state

    @property
    def vol_multiplier(self) -> float:
        """Current regime's per-tick vol multiplier (sigma scale, not absolute)."""
        return self._config.vols[self._state]

    def step(self) -> RegimeState:
        """Transition to the next state and return the new state."""
        i = list(RegimeState).index(self._state)
        j = int(self._rng.choice(3, p=self._matrix[i]))
        self._state = list(RegimeState)[j]
        return self._state