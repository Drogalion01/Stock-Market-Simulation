"""portfolio/metrics — risk and performance metrics on equity curves.

Per the locked decision in ``docs/decisions.md``:

- Equity series is per-tick (one simulated minute).
- Resample to one return per trading day using the *last tick of each day*
  (390 ticks / day). Days that did not close are dropped.
- Annualize via √252 (standard finance convention).

We provide:

- ``daily_returns_from_equity(ticks_per_day=390)`` — given a ``pnl_history``
  list of ``(tick, equity)`` tuples, return a numpy array of simple daily
  returns aligned to the last-tick-of-day convention.
- ``sharpe_ratio(daily_returns, rf_per_day=0.0, trading_days=252)`` —
  annualized Sharpe; ``rf_per_day`` defaults to zero so the function
  remains testable without injecting a risk-free series.
- ``max_drawdown(equity_array)`` — peak-to-trough drawdown as a fraction
  (positive number; 0 = no drawdown).
- ``annualized_vol(daily_returns, trading_days=252)`` — std of daily
  returns × √252.
"""

from __future__ import annotations

import numpy as np


def daily_returns_from_equity(
    pnl_history: list[tuple[int, float]],
    ticks_per_day: int = 390,
) -> np.ndarray:
    """Convert per-tick equity history into simple daily returns.

    Steps
    -----
    1. Bucket every ``(tick, equity)`` by ``tick // ticks_per_day``.
    2. Within each bucket, keep the *last* observation.
    3. Compute simple returns between consecutive bucket ends.
       ``r_d = (E_d - E_{d-1}) / E_{d-1}``.
    4. Return as a 1-D ``np.ndarray`` of length ``n_days - 1``.

    Days that never closed (i.e. never had a tick) are silently dropped.
    """
    if not pnl_history:
        return np.empty(0, dtype=float)
    # Bucket by day index, keep last equity per day.
    last_by_day: dict[int, float] = {}
    for tick, equity in pnl_history:
        d = tick // ticks_per_day
        last_by_day[d] = equity  # overwrites; last wins because ticks are ascending
    if len(last_by_day) < 2:
        return np.empty(0, dtype=float)
    days_sorted = sorted(last_by_day)
    equities = np.asarray([last_by_day[d] for d in days_sorted], dtype=float)
    prev = equities[:-1]
    curr = equities[1:]
    # Guard against zero or negative equity (numerically degenerate).
    safe = prev > 0
    rets = np.zeros_like(curr)
    rets[safe] = (curr[safe] - prev[safe]) / prev[safe]
    return rets


def annualized_vol(daily_returns: np.ndarray, trading_days: int = 252) -> float:
    """Standard deviation of daily returns × √trading_days."""
    if daily_returns.size < 2:
        return 0.0
    return float(np.std(daily_returns, ddof=1)) * float(np.sqrt(trading_days))


def sharpe_ratio(
    daily_returns: np.ndarray,
    rf_per_day: float = 0.0,
    trading_days: int = 252,
) -> float:
    """Annualized Sharpe ratio: ``mean(excess) / std(daily) * √252``.

    Returns 0.0 if there are fewer than 2 daily returns or zero variance.
    """
    if daily_returns.size < 2:
        return 0.0
    excess = daily_returns - rf_per_day
    std = float(np.std(daily_returns, ddof=1))
    if std <= 0.0:
        return 0.0
    return float(np.mean(excess) / std * np.sqrt(trading_days))


def max_drawdown(equity_array: np.ndarray) -> float:
    """Largest peak-to-trough drawdown as a positive fraction.

    Example: equity peaks at 120, troughs at 90 → drawdown = 0.25.
    """
    if equity_array.size == 0:
        return 0.0
    peaks = np.maximum.accumulate(equity_array)
    # Avoid division by zero — degenerate paths give zero drawdown.
    safe = peaks > 0
    dd = np.zeros_like(equity_array, dtype=float)
    dd[safe] = (peaks[safe] - equity_array[safe]) / peaks[safe]
    return float(np.max(dd))
