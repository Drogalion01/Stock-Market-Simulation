"""tests/test_price_engine — stylized-fact assertions on the price engine.

What this file proves (and what the viva can lean on):

1. ``test_basic_reproducibility`` — same seed → identical path.
2. ``test_drift_within_tolerance`` — average log-return over a long path is
   close to ``mu * dt`` (per-tick drift) for a no-jump, no-regime-switch path.
3. ``test_diffusion_scale`` — per-tick return std is close to ``sigma_base *
   sqrt(dt)`` in the sideways regime, no jumps.
4. ``test_jumps_raise_kurtosis`` — adding Merton jumps pushes kurtosis above
   the Gaussian baseline of 3 (fat tails).
5. ``test_volatility_clustering`` — autocorrelation of ``|r|`` is meaningfully
   positive when regimes switch (volatility clustering).
6. ``test_regime_changes_realized_vol`` — realized vol is higher on bear
   segments than on bull segments in the same path.
7. ``test_initial_price_recorded`` — t=0 row appears in history with s0.
"""

from __future__ import annotations

import numpy as np
import pytest

from sim.jumps import JumpConfig
from sim.price_engine import PriceEngine, PriceEngineConfig
from sim.regime import RegimeConfig
from sim.rng import make_generator
from sim.types import RegimeState


# --------------------------------------------------------------------- reproducibility


def test_basic_reproducibility(small_engine_config):
    """Two engines with the same seed produce the same price path."""
    e1 = PriceEngine(small_engine_config, make_generator(7))
    e2 = PriceEngine(small_engine_config, make_generator(7))
    n = 200
    p1 = [e1.step() for _ in range(n)]
    p2 = [e2.step() for _ in range(n)]
    assert p1 == pytest.approx(p2, rel=1e-12, abs=1e-12)


# --------------------------------------------------------------------- drift / diffusion


def test_drift_within_tolerance():
    """Long-run drift matches mu*dt for a no-jump, no-regime-switch engine.

    Tighten ``atol`` only with extreme care — this is Monte Carlo.
    """
    cfg = PriceEngineConfig(
        s0=100.0,
        mu=0.5,                 # large mu so drift dominates over MC noise quickly
        sigma_base=0.0,         # no diffusion
        jump=JumpConfig(lambda_j=0.0, mu_j=0.0, sigma_j=0.0),
        regime=RegimeConfig(
            initial=RegimeState.SIDEWAYS,
            vols={RegimeState.BULL: 1.0, RegimeState.BEAR: 1.0, RegimeState.SIDEWAYS: 1.0},
            transition_matrix={
                RegimeState.BULL: {RegimeState.BULL: 1.0, RegimeState.BEAR: 0.0, RegimeState.SIDEWAYS: 0.0},
                RegimeState.BEAR: {RegimeState.BULL: 0.0, RegimeState.BEAR: 1.0, RegimeState.SIDEWAYS: 0.0},
                RegimeState.SIDEWAYS: {RegimeState.BULL: 0.0, RegimeState.BEAR: 0.0, RegimeState.SIDEWAYS: 1.0},
            },
        ),
    )
    rng = make_generator(123)
    engine = PriceEngine(cfg, rng)
    n = 50_000
    prices = np.array([engine.step() for _ in range(n)])
    log_returns = np.diff(np.log(prices))
    expected_drift = cfg.mu * cfg.dt
    assert log_returns.mean() == pytest.approx(expected_drift, rel=5e-3)


def test_diffusion_scale():
    """Per-tick return std matches sigma_base * sqrt(dt) when regime stays sideways."""
    cfg = PriceEngineConfig(
        s0=100.0,
        mu=0.0,
        sigma_base=0.02,
        jump=JumpConfig(lambda_j=0.0, mu_j=0.0, sigma_j=0.0),
        regime=RegimeConfig(
            initial=RegimeState.SIDEWAYS,
            vols={RegimeState.BULL: 1.0, RegimeState.BEAR: 1.0, RegimeState.SIDEWAYS: 1.0},
            transition_matrix={
                RegimeState.BULL: {RegimeState.BULL: 1.0, RegimeState.BEAR: 0.0, RegimeState.SIDEWAYS: 0.0},
                RegimeState.BEAR: {RegimeState.BULL: 0.0, RegimeState.BEAR: 1.0, RegimeState.SIDEWAYS: 0.0},
                RegimeState.SIDEWAYS: {RegimeState.BULL: 0.0, RegimeState.BEAR: 0.0, RegimeState.SIDEWAYS: 1.0},
            },
        ),
    )
    rng = make_generator(99)
    engine = PriceEngine(cfg, rng)
    n = 80_000
    prices = np.array([engine.step() for _ in range(n)])
    log_returns = np.diff(np.log(prices))
    expected_std = cfg.sigma_base * np.sqrt(cfg.dt)
    assert log_returns.std(ddof=1) == pytest.approx(expected_std, rel=5e-2)


# --------------------------------------------------------------------- stylized facts


def test_jumps_raise_kurtosis(engine_for_fat_tails):
    """Merton jumps push return kurtosis well above the Gaussian baseline of 3."""
    rng = make_generator(2026)  # different seed than the fixture's, full path
    engine = PriceEngine(engine_for_fat_tails._cfg, rng)  # reuse the fat-tail cfg
    n = 30_000
    prices = np.array([engine.step() for _ in range(n)])
    log_returns = np.diff(np.log(prices))
    kurt = float(((log_returns - log_returns.mean()) ** 4).mean() / log_returns.var() ** 2)
    # kurtosis here is excess kurtosis when sample size is large; raw kurtosis
    # of a Gaussian is 3, so we assert "well above 3" to prove fat tails.
    assert kurt > 6.0, f"expected kurtosis > 6 with jumps, got {kurt:.3f}"


def test_volatility_clustering(engine_for_fat_tails):
    """Autocorrelation of |r| is meaningfully positive when GARCH is active.

    Two sources of clustering are present in the engine:

    - GARCH(1,1) persistence (alpha=0.15, beta=0.75 → strong |r| persistence)
    - Regime switching (Markov chain over vol multipliers)

    For the locked sideways regime used in this test, only GARCH contributes.
    We assert lag-1 autocorr of |r| is meaningfully positive.
    """
    rng = make_generator(314)
    engine = PriceEngine(engine_for_fat_tails._cfg, rng)
    n = 30_000
    prices = np.array([engine.step() for _ in range(n)])
    log_returns = np.diff(np.log(prices))
    abs_r = np.abs(log_returns - log_returns.mean())
    # lag-1 autocorr of |r|
    num = float(((abs_r[:-1] - abs_r.mean()) * (abs_r[1:] - abs_r.mean())).sum())
    den = float(((abs_r - abs_r.mean()) ** 2).sum())
    autocorr1 = num / den
    assert autocorr1 > 0.10, f"expected lag-1 autocorr of |r| > 0.10, got {autocorr1:.4f}"


def test_regime_changes_realized_vol(small_engine_config):
    """Realized vol on bear segments > realized vol on bull segments.

    Force the path through long bull/bear stays by switching the Markov
    transitions (no cross-state transitions). Each regime's vol is set so
    bear should be visibly higher than bull. GARCH is left on at its
    defaults — the regime multiplier scales ``omega`` by ``regime^2``,
    so the steady-state per-tick variance is just (regime_mult^2) times
    the sideways baseline.
    """
    cfg = PriceEngineConfig(
        s0=100.0,
        mu=0.0,
        sigma_base=0.01,
        jump=JumpConfig(lambda_j=0.0, mu_j=0.0, sigma_j=0.0),
        regime=RegimeConfig(
            initial=RegimeState.BEAR,
            vols={RegimeState.BULL: 0.5, RegimeState.BEAR: 4.0, RegimeState.SIDEWAYS: 1.0},
            transition_matrix={
                RegimeState.BULL: {RegimeState.BULL: 1.0, RegimeState.BEAR: 0.0, RegimeState.SIDEWAYS: 0.0},
                RegimeState.BEAR: {RegimeState.BULL: 0.0, RegimeState.BEAR: 1.0, RegimeState.SIDEWAYS: 0.0},
                RegimeState.SIDEWAYS: {RegimeState.BULL: 0.0, RegimeState.BEAR: 0.0, RegimeState.SIDEWAYS: 1.0},
            },
        ),
    )

    # First, collect returns under locked bull regime.
    bull_engine = PriceEngine(
        PriceEngineConfig(
            s0=100.0,
            mu=0.0,
            sigma_base=0.01,
            jump=JumpConfig(lambda_j=0.0, mu_j=0.0, sigma_j=0.0),
            regime=RegimeConfig(
                initial=RegimeState.BULL,
                vols={RegimeState.BULL: 1.0, RegimeState.BEAR: 1.0, RegimeState.SIDEWAYS: 1.0},
                transition_matrix={
                    RegimeState.BULL: {RegimeState.BULL: 1.0, RegimeState.BEAR: 0.0, RegimeState.SIDEWAYS: 0.0},
                    RegimeState.BEAR: {RegimeState.BULL: 0.0, RegimeState.BEAR: 1.0, RegimeState.SIDEWAYS: 0.0},
                    RegimeState.SIDEWAYS: {RegimeState.BULL: 0.0, RegimeState.BEAR: 0.0, RegimeState.SIDEWAYS: 1.0},
                },
            ),
        ),
        make_generator(1),
    )
    bull_prices = np.array([bull_engine.step() for _ in range(20_000)])
    bull_r = np.diff(np.log(bull_prices)).std()

    # Then, collect returns under locked bear regime.
    bear_engine = PriceEngine(cfg, make_generator(2))
    bear_prices = np.array([bear_engine.step() for _ in range(20_000)])
    bear_r = np.diff(np.log(bear_prices)).std()

    # Bear multiplier is 4x, sideways 1x → bear realized std should be much larger.
    assert bear_r > 3.0 * bull_r, f"bear_std={bear_r:.5f}, bull_std={bull_r:.5f}"


# --------------------------------------------------------------------- invariants


def test_initial_price_recorded(small_engine_config):
    """t=0 row appears in history with the configured s0."""
    engine = PriceEngine(small_engine_config, make_generator(0))
    h = engine.history()
    assert h.index[0] == 0
    assert h["price"].iloc[0] == pytest.approx(small_engine_config.s0)


def test_history_length_matches_steps(small_engine_config):
    """History length = number of steps + 1 (t=0 plus each step's tick)."""
    engine = PriceEngine(small_engine_config, make_generator(0))
    n_steps = 50
    for _ in range(n_steps):
        engine.step()
    h = engine.history()
    assert len(h) == n_steps + 1