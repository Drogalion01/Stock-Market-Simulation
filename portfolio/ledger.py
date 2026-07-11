"""portfolio/ledger — long-only cash position tracking.

v1 is **long-only cash**, no leverage, no shorting, no borrowing. The
ledger records fills against cash and a per-symbol share count, and can
mark-to-market equity against a provided price series.

Design:

- ``Portfolio`` is the **single source of truth** for an agent's position
  across the simulation. Agents read it via the ``portfolio`` argument
  passed to ``act``; they do not mutate it directly.
- The orchestrator (Step 5) calls ``portfolio.apply_fill(fill)`` once per
  fill event after matching completes each tick.
- Per ``docs/decisions.md``, sells below the current share count are
  permitted (in this v1 we allow *going flat* but not negative — a sell
  that would overshoot is **clamped to the available shares** by the
  ledger, not rejected, so the simulation can keep running).
- ``equity(prices)`` marks the portfolio against a price series; prices is
  a dict ``{symbol: price_per_share}``. Equity = cash + sum(shares[s] * price).
- ``pnl_history`` records (tick, equity) so ``metrics.py`` can compute the
  Sharpe ratio from the equity curve.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from sim.types import Fill


@dataclass
class Portfolio:
    """Long-only cash ledger for one agent across one simulation run."""

    agent_id: str
    cash: float = 0.0
    shares: dict[str, int] = field(default_factory=dict)
    pnl_history: list[tuple[int, float]] = field(default_factory=list)

    # ----- fills ----------------------------------------------------------

    def apply_fill(self, fill: Fill) -> None:
        """Apply one fill to the ledger.

        Sign convention: a *buy* costs cash (debit) and adds shares; a *sell*
        credits cash and reduces shares. v1 is long-only — sells that would
        drive the position negative are clamped to flat. The unsold shares
        receive no cash credit (they were never sold).
        """
        if fill.side == "buy":
            self.cash -= fill.price * fill.quantity
            current = self.shares.get("SYM", 0)
            self.shares["SYM"] = current + fill.quantity
        else:  # sell
            current = self.shares.get("SYM", 0)
            # Actual shares we can sell = min(requested, current position).
            actual_qty = min(fill.quantity, current)
            self.cash += fill.price * actual_qty
            self.shares["SYM"] = current - actual_qty

    # ----- mark-to-market -------------------------------------------------

    def position_size(self, symbol: str = "SYM") -> int:
        return self.shares.get(symbol, 0)

    def equity(self, prices: dict[str, float]) -> float:
        """Mark-to-market equity at the given per-symbol prices."""
        return self.cash + sum(
            self.shares.get(sym, 0) * prices.get(sym, 0.0)
            for sym in self.shares
        )

    def record_pnl(self, tick: int, prices: dict[str, float]) -> None:
        """Snapshot mark-to-market equity at ``tick`` for later metrics."""
        self.pnl_history.append((tick, self.equity(prices)))
