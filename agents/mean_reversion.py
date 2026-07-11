"""agents/mean_reversion — counter-trend trader.

The mean-reversion agent does the *opposite* of momentum in spirit: it sells
after a large up-tick and buys after a large down-tick, betting on a quick
snap-back. It uses the same EMA infrastructure as MomentumAgent but flips
the side decision.

Same lookback / threshold vocabulary as the momentum agent so that two of
them coexist on either side of the trend without code duplication.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from agents.base import Agent
from sim.types import Order, TickSnapshot


@dataclass
class MeanReversionAgent(Agent):
    """Counter-trend trader: fades large deviations from a slow EMA."""

    agent_id: str
    half_life: int = 240          # slower EMA (≈ 40 minutes)
    threshold: float = 0.003      # larger threshold (less twitchy)
    trade_size: int = 5

    def __post_init__(self) -> None:
        self._ema: float | None = None
        self._alpha: float = 1.0 - 2.0 ** (-1.0 / max(self.half_life, 1))

    def _current_mid(self, snapshot: TickSnapshot) -> float | None:
        if snapshot.traded_mid is not None:
            return snapshot.traded_mid
        return snapshot.fundamental_mid

    def act(self, snapshot: TickSnapshot, portfolio) -> list[Order]:
        mid = self._current_mid(snapshot)
        if mid is None or mid <= 0:
            return []
        if self._ema is None:
            self._ema = mid
            return []
        self._ema = self._alpha * mid + (1.0 - self._alpha) * self._ema
        log_dev = math.log(mid) - math.log(self._ema) if self._ema > 0 else 0.0
        if abs(log_dev) < self.threshold:
            return []
        # Mean-reversion: sell when above EMA, buy when below.
        side = "sell" if log_dev > 0 else "buy"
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
