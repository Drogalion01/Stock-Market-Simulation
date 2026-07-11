"""agents/momentum — short-horizon trend follower.

The momentum agent estimates the direction of recent price changes using an
exponential moving average of log returns and submits a small market order
when the signal exceeds a threshold.

Design:

- Maintains an internal EMA of the *traded mid* with span ``half_life`` ticks.
- Each tick it observes ``snapshot.traded_mid`` (or ``fundamental_mid`` as
  fallback when the book is empty), updates the EMA, and computes the
  sign of the deviation of the current mid from the EMA.
- If the deviation is larger than ``threshold`` (in log space), submit a
  market order of size ``trade_size`` in that direction.
- Otherwise submit nothing.

The EMA is updated only when a new price is available. On the very first
tick the EMA is seeded to the current mid, so no trade fires.
"""

from __future__ import annotations

from dataclasses import dataclass

from agents.base import Agent
from sim.types import Order, TickSnapshot


@dataclass
class MomentumAgent(Agent):
    """Short-horizon trend follower using an EMA of traded mid."""

    agent_id: str
    half_life: int = 60          # EMA half-life in ticks (~10 minutes)
    threshold: float = 0.0015    # log-deviation threshold (≈ 0.15%)
    trade_size: int = 5          # shares per signal

    def __post_init__(self) -> None:
        # Track previous mid for log-return computations.
        self._prev_mid: float | None = None
        # EMA of mid, seeded on first observation.
        self._ema: float | None = None
        # alpha = 1 - exp(-ln(2)/half_life). Standard EMA gain.
        self._alpha: float = 1.0 - 2.0 ** (-1.0 / max(self.half_life, 1))

    def _current_mid(self, snapshot: TickSnapshot) -> float | None:
        # Prefer the traded mid; fall back to fundamental if book is empty.
        if snapshot.traded_mid is not None:
            return snapshot.traded_mid
        return snapshot.fundamental_mid

    def act(self, snapshot: TickSnapshot, portfolio) -> list[Order]:
        mid = self._current_mid(snapshot)
        if mid is None or mid <= 0:
            return []
        if self._ema is None:
            self._ema = mid
            self._prev_mid = mid
            return []
        # Update EMA toward current mid.
        self._ema = self._alpha * mid + (1.0 - self._alpha) * self._ema
        # Deviation in log space — symmetric for up and down.
        import math
        log_dev = math.log(mid) - math.log(self._ema) if self._ema > 0 else 0.0
        self._prev_mid = mid
        if abs(log_dev) < self.threshold:
            return []
        side = "buy" if log_dev > 0 else "sell"
        order_id = f"{self.agent_id}_t{snapshot.tick}"
        return [Order(
            order_id=order_id,
            agent_id=self.agent_id,
            side=side,
            type="market",
            price=None,
            quantity=self.trade_size,
            submission_index=0,
        )]
