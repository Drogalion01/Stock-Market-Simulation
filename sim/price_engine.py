"""sim/price_engine — fundamental mid-price generator.

Combines a discrete GBM diffusive path with two stochastic overlays:

1. A regime-switching volatility multiplier driven by ``MarkovRegime``.
2. Merton-style Poisson log-jumps drawn from ``sim.jumps``.

Plus a GARCH(1,1) conditional-volatility layer that drives within-regime
volatility clustering.

Volatility convention
---------------------
``sigma_base`` is an **annualized** volatility scalar, in the same units
``mu`` (annualized drift) is in. The per-tick log-return is::

    r_t = (mu - 0.5*sigma_t^2) * dt + sigma_t * sqrt(dt) * z + J_t

where ``sigma_t = sigma_base * regime_mult * sqrt(garch_state_t)`` and
``z ~ N(0, 1)``. Steady-state behavior when the regime is sideways
(multiplier = 1) and GARCH is at its long-run mean (``garch_state = 1``)::

    std(r_t)  ->  sigma_base * sqrt(dt)

The GARCH recursion operates on the annualized conditional variance::

    sigma2_{t+1} = omega + alpha * (r_t^2 / dt) + beta * sigma2_t

so the steady-state annualized variance is ``omega / (1 - alpha - beta)``,
matching ``sigma_base^2`` in the sideways regime by default.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from sim.jumps import JumpConfig, sample_jump_log_return
from sim.regime import MarkovRegime, RegimeConfig
from sim.types import RegimeState


@dataclass(frozen=True)
class PriceEngineConfig:
    """Static configuration for the fundamental price path.

    Parameters
    ----------
    s0 : float
        Initial fundamental mid price.
    mu : float
        Annualized drift.
    sigma_base : float
        Annualized volatility baseline used in the sideways regime.
    jump : JumpConfig
        Merton-jump parameters.
    regime : RegimeConfig
        Markov regime config (states, vols, transition matrix).
    dt : float, default=1/390
        Fraction of a trading day represented by one tick (one simulated minute).
    garch_omega : float | None, default=None
        Constant term in the GARCH(1,1) recursion on annualized variance.
        If ``None`` (default), it is auto-computed as
        ``sigma_base**2 * (1 - alpha - beta)`` so the steady-state
        annualized variance in sideways matches ``sigma_base**2``.
    garch_alpha : float, default=0.15
        Reaction of conditional variance to last tick's squared return.
    garch_beta : float, default=0.75
        Persistence of conditional variance (target: alpha + beta ≈ 0.9).
    """

    s0: float
    mu: float
    sigma_base: float
    jump: JumpConfig
    regime: RegimeConfig
    dt: float = 1.0 / 390.0
    garch_omega: float | None = None
    garch_alpha: float = 0.15
    garch_beta: float = 0.75

    def __post_init__(self) -> None:
        if self.garch_omega is None:
            object.__setattr__(
                self,
                "garch_omega",
                float(self.sigma_base ** 2 * (1.0 - self.garch_alpha - self.garch_beta)),
            )

    def validate(self) -> None:
        if self.s0 <= 0:
            raise ValueError("s0 must be positive")
        if self.sigma_base < 0:
            raise ValueError("sigma_base must be non-negative")
        if self.dt <= 0:
            raise ValueError("dt must be positive")
        if not (self.garch_alpha + self.garch_beta < 1.0):
            raise ValueError(
                f"GARCH persistence alpha+beta must be < 1 (got "
                f"{self.garch_alpha + self.garch_beta:.4f})"
            )
        if self.garch_omega < 0:
            raise ValueError("garch_omega must be non-negative")
        self.regime.validate()


class PriceEngine:
    """Mutable per-run fundamental price engine.

    Usage::

        cfg = PriceEngineConfig(s0=100, mu=0.08, sigma_base=0.015, ...)
        engine = PriceEngine(cfg, rng)
        for _ in range(n_ticks):
            s_t = engine.step()
        history = engine.history()
    """

    def __init__(self, config: PriceEngineConfig, rng: np.random.Generator):
        config.validate()
        self._cfg = config
        self._rng = rng
        self._regime = MarkovRegime(config.regime, rng)
        self._log_s = np.log(config.s0)
        self._ticks: list[int] = []
        self._prices: list[float] = []
        self._regimes: list[RegimeState] = []
        # GARCH state: annualized conditional variance. Initialized to the
        # sideways-regime unconditional variance (assumes garch_state = 1
        # and regime multiplier is its starting value).
        initial_mult = config.regime.vols[config.regime.initial]
        self._sigma2 = (config.sigma_base ** 2) * (initial_mult ** 2)
        self._ticks.append(0)
        self._prices.append(float(config.s0))
        self._regimes.append(self._regime.state)

    # ------------------------------------------------------------------ accessors

    @property
    def fundamental_mid(self) -> float:
        return float(np.exp(self._log_s))

    @property
    def regime(self) -> RegimeState:
        return self._regime.state

    def history(self) -> pd.DataFrame:
        """Return a tidy frame with columns ``price`` and ``regime``.

        Index is the tick number. Useful for plotting and for the
        stylized-fact tests.
        """
        return pd.DataFrame(
            {"price": self._prices, "regime": self._regimes},
            index=pd.Index(self._ticks, name="tick"),
        )

    # -------------------------------------------------------------------- stepping

    def step(self) -> float:
        """Advance one tick and return the new fundamental mid.

        Order of operations per tick:

          1. Compute current annualized vol ``sigma_t`` from GARCH and regime.
          2. Draw Brownian ``z`` and Poisson log-jumps.
          3. Compose log-return and update ``_log_s``.
          4. Update GARCH state with the realized squared return (annualized).
          5. Transition regime (affects next tick's unconditional target).
          6. Record.
        """
        cfg = self._cfg
        regime_mult = self._regime.vol_multiplier

        # 1. Current annualized vol (GARCH-driven, regime-scaled).
        sigma_t = float(np.sqrt(self._sigma2))

        # 2. Draw components.
        z = self._rng.standard_normal()
        drift = (cfg.mu - 0.5 * sigma_t * sigma_t) * cfg.dt
        diffusion = sigma_t * np.sqrt(cfg.dt) * z
        jump = sample_jump_log_return(self._rng, cfg.jump)

        # 3. Compose log-return and apply to log-price.
        log_return = drift + diffusion + jump
        self._log_s += log_return

        # 4. GARCH(1,1) update on annualized variance. omega is scaled by
        # regime^2 so each regime has its own unconditional variance target.
        # The squared-return input is rescaled to annualized units by /dt.
        omega_t = cfg.garch_omega * (regime_mult ** 2)
        realized2_annualized = (log_return ** 2) / cfg.dt
        self._sigma2 = float(
            omega_t
            + cfg.garch_alpha * realized2_annualized
            + cfg.garch_beta * self._sigma2
        )

        # 5. Transition regime for the next tick.
        self._regime.step()

        # 6. Record.
        new_tick = self._ticks[-1] + 1
        new_price = float(np.exp(self._log_s))
        self._ticks.append(new_tick)
        self._prices.append(new_price)
        self._regimes.append(self._regime.state)
        return new_price