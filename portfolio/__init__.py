"""portfolio — position/equity tracking and risk metrics.

v1 is **long-only cash** — no leverage, no shorting, no borrowing. The
Sharpe-ratio convention in ``metrics.py`` is daily-resampled returns with
√252 annualization; see ``docs/decisions.md``.
"""

from __future__ import annotations

from portfolio.ledger import Portfolio
from portfolio.metrics import (
    annualized_vol,
    daily_returns_from_equity,
    max_drawdown,
    sharpe_ratio,
)

__all__: list[str] = [
    "Portfolio",
    "annualized_vol",
    "daily_returns_from_equity",
    "max_drawdown",
    "sharpe_ratio",
]