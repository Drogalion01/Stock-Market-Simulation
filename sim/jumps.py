"""sim/jumps — Merton-style Poisson log-jump sampler.

The engine mixes a small number of large jumps into the continuous diffusive
path. Heavy tails and kurtosis > 3 emerge from this without GARCH machinery.

Convention
----------
- Returns are simple: r = (S_t - S_{t-1}) / S_{t-1}.
- The jump component adds a multiplicative factor exp(J) to the period return,
  where J ~ Normal(mu_j, sigma_j) log-jump size, i.e. we work in log space:
      log S_t = log S_{t-1} + drift + diffusive_vol + (n_jumps > 0 ? sum(J_k) : 0)
- A Bernoulli sample per tick decides whether a jump occurs (mean rate
  lambda_j per tick); n_jumps in a tick is ``Poisson(lambda_j)`` (``n>=0``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class JumpConfig:
    """Merton jump parameters.

    ``lambda_j`` is the tick-frequency jump intensity. For ~one daily jump
    on the 390-tick timeline, set ``lambda_j = 1/390 ≈ 0.00256``.
    """

    lambda_j: float
    mu_j: float
    sigma_j: float


def sample_jump_log_return(
    rng: np.random.Generator,
    config: JumpConfig,
) -> float:
    """Return the log-return contribution from jumps this tick.

    Sum of N jump log-sizes, where N ~ Poisson(lambda_j) and each
    J_k ~ Normal(mu_j, sigma_j). With ``lambda_j`` very small the typical
    tick sees 0 or 1 jump; the sum handles the rare multi-jump tick cleanly.
    """
    if config.lambda_j <= 0:
        return 0.0
    n_jumps = int(rng.poisson(config.lambda_j))
    if n_jumps == 0:
        return 0.0
    js = rng.normal(loc=config.mu_j, scale=config.sigma_j, size=n_jumps)
    return float(js.sum())