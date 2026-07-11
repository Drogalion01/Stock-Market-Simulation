"""agents/buy_and_hold — passive baseline investor.

Buys a single fixed total quantity of shares once at the start, then sits
the rest of the simulation. Useful as a slow-moving demand source that the
market maker reacts to.

Implementation:

- Tracks ``_bought`` flag and ``_remaining`` shares internally.
- On the first tick where the book has liquidity, submits a single market buy
  for ``min(target_qty, max_fill_per_tick)`` shares so we don't try to take
  the whole book in one go.
- Continues chunking buys across ticks until the target is reached.
- Never sells.
"""

from __future__ import annotations

from dataclasses import dataclass

from agents.base import Agent
from sim.types import Order, TickSnapshot


@dataclass
class BuyAndHoldAgent(Agent):
    """Buys ``target_qty`` shares in chunks across the first few ticks, then halts."""

    agent_id: str
    target_qty: int = 200
    max_fill_per_tick: int = 50  # chunk size to avoid single-tick dominance

    def __post_init__(self) -> None:
        self._bought: int = 0

    def act(self, snapshot: TickSnapshot, portfolio) -> list[Order]:
        if self._bought >= self.target_qty:
            return []
        # Wait until the book has liquidity to trade against.
        if snapshot.best_ask is None:
            return []
        remaining = self.target_qty - self._bought
        qty = min(self.max_fill_per_tick, remaining)
        order_id = f"{self.agent_id}_t{snapshot.tick}"
        order = Order(
            order_id=order_id,
            agent_id=self.agent_id,
            side="buy",
            type="market",
            price=None,
            quantity=qty,
            submission_index=0,
        )
        # Reserve the chunk optimistically; the ledger will correct on shortfall.
        self._bought += qty
        return [order]
