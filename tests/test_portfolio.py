"""tests/test_portfolio — invariants on the long-only ledger and metrics.

We test the locked decisions explicitly:

1. ``test_apply_buy_debits_cash_and_adds_shares`` — cash goes down, shares up.
2. ``test_apply_sell_credits_cash_and_reduces_shares`` — symmetric.
3. ``test_oversell_clamps_to_zero`` — long-only v1: sell beyond position is clamped.
4. ``test_equity_marks_to_market`` — equity = cash + shares * price.
5. ``test_daily_returns_use_last_tick_per_day`` — locked resampling rule.
6. ``test_sharpe_annualization_uses_sqrt_252`` — locked annualization.
7. ``test_max_drawdown_returns_positive_fraction`` — peak-to-trough.
8. ``test_empty_history_returns_empty_array`` — edge case.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from portfolio.ledger import Portfolio
from portfolio.metrics import (
    annualized_vol,
    daily_returns_from_equity,
    max_drawdown,
    sharpe_ratio,
)
from sim.types import Fill


def _buy(order_id: str, agent_id: str, price: float, qty: int, tick: int = 0) -> Fill:
    return Fill(
        order_id=order_id, agent_id=agent_id, counterparty_id="mm",
        side="buy", price=price, quantity=qty, tick=tick,
    )


def _sell(order_id: str, agent_id: str, price: float, qty: int, tick: int = 0) -> Fill:
    return Fill(
        order_id=order_id, agent_id=agent_id, counterparty_id="mm",
        side="sell", price=price, quantity=qty, tick=tick,
    )


# --------------------------------------------------------------------- ledger


def test_apply_buy_debits_cash_and_adds_shares() -> None:
    p = Portfolio(agent_id="a1", cash=10_000.0)
    p.apply_fill(_buy("o1", "a1", price=100.0, qty=10))
    assert p.cash == pytest.approx(9_000.0)
    assert p.position_size() == 10


def test_apply_sell_credits_cash_and_reduces_shares() -> None:
    p = Portfolio(agent_id="a1", cash=10_000.0)
    p.apply_fill(_buy("o1", "a1", price=100.0, qty=10))
    p.apply_fill(_sell("o2", "a1", price=110.0, qty=4))
    assert p.cash == pytest.approx(9_000.0 + 4 * 110.0)
    assert p.position_size() == 6


def test_oversell_clamps_to_zero() -> None:
    """v1 long-only: a sell beyond available shares is clamped to flat."""
    p = Portfolio(agent_id="a1", cash=10_000.0)
    p.apply_fill(_buy("o1", "a1", price=100.0, qty=5))
    cash_before = p.cash
    # Try to sell 10 shares when we only hold 5.
    p.apply_fill(_sell("o2", "a1", price=120.0, qty=10))
    # Position clamped to zero.
    assert p.position_size() == 0
    # Only 5 shares were actually credited at 120 each.
    assert p.cash == pytest.approx(cash_before + 5 * 120.0)


def test_equity_marks_to_market() -> None:
    p = Portfolio(agent_id="a1", cash=10_000.0)
    p.apply_fill(_buy("o1", "a1", price=100.0, qty=10))
    # Mark to 110 → cash 9000 + 10 * 110 = 10100.
    assert p.equity({"SYM": 110.0}) == pytest.approx(10_100.0)


# --------------------------------------------------------------------- metrics


def test_daily_returns_use_last_tick_per_day() -> None:
    """Locked convention: last tick per 390-tick day wins."""
    # Simulate two days: day 0 has ticks 0..389, day 1 has ticks 390..779.
    # Use a flat $100 → $200 equity path (100% return on day 1).
    history: list[tuple[int, float]] = []
    # Day 0: ending equity 100
    for t in (0, 100, 200, 389):
        history.append((t, 100.0))
    # Day 1: ending equity 200
    for t in (390, 500, 779):
        history.append((t, 200.0))
    rets = daily_returns_from_equity(history, ticks_per_day=390)
    assert rets.shape == (1,)
    assert rets[0] == pytest.approx(1.0)


def test_sharpe_annualization_uses_sqrt_252() -> None:
    """Confirms the √252 factor is applied exactly once, not squared or omitted.

    Uses a deterministic series with non-zero std and known mean so we can
    derive the expected Sharpe analytically: a series whose mean is r and
    std is σ_d has Sharpe = (r / σ_d) × √252.
    """
    # Constant mean = 0.01, alternating ±0.01 around it → std = 0.01.
    rets = np.array([0.0 if i % 2 == 0 else 0.02 for i in range(252)])
    # Mean = 0.01, std = 0.01 (population; ddof=1 gives same since n is large).
    s = sharpe_ratio(rets)
    expected = (0.01 / np.std(rets, ddof=1)) * math.sqrt(252.0)
    assert s == pytest.approx(expected, rel=1e-9)
    # Sanity: with mean=std=0.01, Sharpe should be close to √252.
    assert math.isclose(s, math.sqrt(252.0), abs_tol=0.05)


def test_max_drawdown_returns_positive_fraction() -> None:
    # Peak 120 → trough 90 → drawdown = 0.25.
    eq = np.array([100.0, 120.0, 110.0, 90.0, 95.0, 130.0])
    assert max_drawdown(eq) == pytest.approx(0.25)


def test_empty_history_returns_empty_array() -> None:
    assert daily_returns_from_equity([]).size == 0
    assert sharpe_ratio(np.empty(0)) == 0.0
    assert max_drawdown(np.empty(0)) == 0.0


def test_annualized_vol_scales_by_sqrt_252() -> None:
    rets = np.full(252, 0.01)
    # Daily std ≈ 0 (constant). Realistic case: noisy series.
    rng = np.random.default_rng(seed=1)
    rets = rng.normal(loc=0.0, scale=0.01, size=252)
    v = annualized_vol(rets)
    daily_std = float(np.std(rets, ddof=1))
    assert v == pytest.approx(daily_std * math.sqrt(252.0), rel=1e-9)