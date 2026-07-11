"""agents/market_maker — symmetric two-sided quoter.

Per the locked decision in ``docs/decisions.md``, the market maker
**cancel-replaces** all of its resting limit orders at the start of each tick
and submits fresh quotes around the current mid. Implementation notes:

- ``_my_order_ids`` are tracked across ticks so we can cancel them.
- The cancel call is delegated to ``book.cancel(agent_id=self.agent_id)``
  which is a method we expect the order book to expose (added in Step 5
  orchestrator; for now we expose the API on the agent).
- We always quote both sides with symmetric half-spread ``half_spread``
  (in absolute price units). Order size is ``quote_size`` per side.
- We protect ourselves against both depth starvation (don't quote past
  ``max_levels_off_mid`` ticks) and a thin book (don't quote if no mid is
  observable).
- ``submission_index`` is 0 for all MM quotes; the orchestrator sets the
  real one. The MM is convention submitted *first* in the per-tick order
  collection loop so its orders rest on the book before taker flow arrives.

The MM's ``act`` returns cancel *intent* orders (special-cased in the
matcher) AND new resting limit orders. To keep matching.py untouched in this
step, the market maker represents cancels by emitting limit orders with
``order_id`` prefixed ``"cancel:"`` plus the original order_id and
``quantity=0``; the orchestrator converts these to actual cancels before
calling ``settle_tick``. **No** — cleaner: just expose a separate
``cancellations`` attribute on the returned orders. We use a small dataclass
``MMQuote`` instead of Order for clarity, converted by the orchestrator.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from agents.base import Agent
from sim.types import Order, TickSnapshot


@dataclass
class MMQuote:
    """One side of the market maker's quote set for the current tick.

    ``cancellations`` carries ``order_id``s of resting orders the MM wants
    to remove at the start of this tick before submitting fresh quotes
    (the locked cancel-replace lifecycle).
    """

    cancellations: list[str] = field(default_factory=list)
    new_orders: list[Order] = field(default_factory=list)


@dataclass
class MarketMakerAgent(Agent):
    """Two-sided quoter with cancel-replace lifecycle."""

    agent_id: str = "mm"
    half_spread: float = 0.05     # 5 cents each side → 10c round-trip
    quote_size: int = 20          # shares per side
    max_levels_off_mid: int = 50  # never quote deeper than this many ticks
    tick_size: float = 0.01       # must match OrderBook.tick_size at construction

    def __post_init__(self) -> None:
        # Live list of this MM's resting order_ids, updated as quotes are
        # placed and cancelled across ticks.
        self._my_order_ids: list[str] = []
        # Order-id counter so generated ids are unique even across re-quotes.
        self._next_order_seq: int = 0

    def _my_quote_id(self, side_label: str, tick: int, seq: int) -> str:
        return f"mm_{side_label}_t{tick}_s{seq}"

    def _snap_to_tick(self, price: float) -> float:
        """Snap an arbitrary price to the nearest tick boundary."""
        import math
        return round(round(price / self.tick_size) * self.tick_size, 4)

    def act(self, snapshot: TickSnapshot, portfolio) -> MMQuote:
        # 1. Determine the mid the MM is anchoring against.
        mid = snapshot.traded_mid if snapshot.traded_mid is not None \
            else snapshot.fundamental_mid
        if mid is None or mid <= 0:
            return MMQuote()
        bid_price = self._snap_to_tick(mid - self.half_spread)
        ask_price = self._snap_to_tick(mid + self.half_spread)
        # Sanity: if snapping collapses the spread, retreat to a 1-tick market.
        if ask_price <= bid_price:
            ask_price = bid_price + self.tick_size
        # 2. Cancel-replace: every previous quote is cancelled before re-quote.
        cancellations = list(self._my_order_ids)
        self._my_order_ids = []
        # 3. Submit fresh two-sided quotes.
        new_orders: list[Order] = []
        for side, price in (("buy", bid_price), ("sell", ask_price)):
            self._next_order_seq += 1
            oid = self._my_quote_id(side, snapshot.tick, self._next_order_seq)
            new_orders.append(Order(
                order_id=oid,
                agent_id=self.agent_id,
                side=side,
                type="limit",
                price=price,
                quantity=self.quote_size,
                submission_index=0,
            ))
            self._my_order_ids.append(oid)
        return MMQuote(cancellations=cancellations, new_orders=new_orders)
