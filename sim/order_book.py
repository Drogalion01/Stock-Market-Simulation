"""sim/order_book — price-time-priority L2 limit order book.

Design
------
- Two internal sorted structures: bids (descending price, ascending time) and
  asks (ascending price, ascending time). Each entry is a
  ``_BookEntry`` carrying price, total size at that level, and the
  earliest ``submission_index`` for FIFO tie-breaks within a price.
- ``bootstrap`` produces a parametric depth profile (geometric decay)
  seeded by an ``np.random.Generator`` — deterministic given the seed.
- ``submit_resting`` places a non-crossing limit order (no-op if it would
  cross — that path is owned by ``sim.matching``).
- ``walk_against(side, qty)`` removes liquidity against the book in FIFO
  order, returning a list of price-level consumption events
  (``(price, size_consumed)``). Used by both limit-crossing and market
  orders during matching.
- ``snapshot`` is O(L) over the configured depth.

The book itself does **not** validate trade direction or know about agents —
that's the matcher's job. The book is a passive container.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import numpy as np

from sim.types import BookLevel, BookSnapshot


@dataclass
class _BookEntry:
    """A resting order at one price level on one side."""

    price: float
    size: int
    submission_index: int  # earliest in this level (FIFO)
    owner_id: str  # agent_id of the order owner (for cancel-by-agent)
    order_id: str  # unique id of the original Order (for cancel-by-order)


class OrderBook:
    """A price-time-priority L2 limit order book.

    Bids are kept sorted descending by price; asks ascending. Within a
    single price level, FIFO is enforced by ``submission_index``.
    """

    def __init__(self, tick_size: float = 0.01) -> None:
        if tick_size <= 0:
            raise ValueError("tick_size must be positive")
        self._tick_size = float(tick_size)
        # bids: max-heap-like, sorted by (-price, submission_index)
        self._bids: list[_BookEntry] = []
        self._asks: list[_BookEntry] = []
        self._version: int = 0  # for debugging/snapshot stability

    # ------------------------------------------------------------- factory

    @classmethod
    def bootstrap(
        cls,
        mid: float,
        rng: np.random.Generator,
        levels: int = 10,
        base_size: int = 100,
        decay: float = 0.7,
        tick_size: float = 0.01,
    ) -> "OrderBook":
        """Build a book with parametric depth around ``mid``.

        Levels are seeded using a geometric sequence for size with
        multiplicative jitter for natural-looking depth:

            size_k = max(1, round(base_size * decay**k * U(0.8, 1.2)))

        ``levels`` is per side, so a 10-level book has 20 entries total.
        """
        if levels < 1:
            raise ValueError("levels must be >= 1")
        if not (0.0 < decay <= 1.0):
            raise ValueError("decay must be in (0, 1]")
        if base_size < 1:
            raise ValueError("base_size must be >= 1")
        if mid <= 0:
            raise ValueError("mid must be positive")

        book = cls(tick_size=tick_size)
        # Bids: descending from mid - tick_size, with multiplicative jitter.
        for k in range(levels):
            jitter = float(rng.uniform(0.8, 1.2))
            size = max(1, int(round(base_size * (decay ** k) * jitter)))
            price = mid - (k + 1) * tick_size
            book._bids.append(_BookEntry(
                price=price, size=size, submission_index=k,
                owner_id="bootstrap", order_id=f"bootstrap_b_{k}",
            ))
        # Asks: ascending from mid + tick_size.
        for k in range(levels):
            jitter = float(rng.uniform(0.8, 1.2))
            size = max(1, int(round(base_size * (decay ** k) * jitter)))
            price = mid + (k + 1) * tick_size
            book._asks.append(_BookEntry(
                price=price, size=size, submission_index=k,
                owner_id="bootstrap", order_id=f"bootstrap_a_{k}",
            ))
        book._version += 1
        return book

    # ------------------------------------------------------------- accessors

    def best_bid(self) -> float | None:
        return self._bids[0].price if self._bids else None

    def best_ask(self) -> float | None:
        return self._asks[0].price if self._asks else None

    def mid(self) -> float | None:
        bb, ba = self.best_bid(), self.best_ask()
        if bb is None or ba is None:
            return None
        return 0.5 * (bb + ba)

    def spread(self) -> float | None:
        bb, ba = self.best_bid(), self.best_ask()
        if bb is None or ba is None:
            return None
        return ba - bb

    def depth(self, n: int = 5) -> tuple[list[BookLevel], list[BookLevel]]:
        """Top-``n`` levels on each side as ``BookLevel`` lists."""
        bids = [BookLevel(price=e.price, size=e.size) for e in self._bids[:n]]
        asks = [BookLevel(price=e.price, size=e.size) for e in self._asks[:n]]
        return bids, asks

    def snapshot(self, tick: int) -> BookSnapshot:
        bids, asks = self.depth(n=len(self._bids))
        return BookSnapshot(
            tick=tick,
            best_bid=self.best_bid(),
            best_ask=self.best_ask(),
            bids=bids,
            asks=asks,
        )

    # ------------------------------------------------------------- mutation

    def submit_resting(
        self, side: str, price: float, size: int, submission_index: int,
        owner_id: str = "_anon", order_id: str = "_anon",
    ) -> None:
        """Place a resting limit order at ``price`` on ``side``.

        Caller must ensure the order would not cross (use ``sim.matching``
        for crossing orders).
        """
        if size <= 0:
            raise ValueError("size must be positive")
        if side == "buy":
            # Insert into bids, sorted by (-price, submission_index).
            entry = _BookEntry(
                price=price, size=size, submission_index=submission_index,
                owner_id=owner_id, order_id=order_id,
            )
            inserted = False
            for i, e in enumerate(self._bids):
                if price > e.price or (
                    price == e.price and submission_index < e.submission_index
                ):
                    self._bids.insert(i, entry)
                    inserted = True
                    break
            if not inserted:
                self._bids.append(entry)
        elif side == "sell":
            entry = _BookEntry(
                price=price, size=size, submission_index=submission_index,
                owner_id=owner_id, order_id=order_id,
            )
            inserted = False
            for i, e in enumerate(self._asks):
                if price < e.price or (
                    price == e.price and submission_index < e.submission_index
                ):
                    self._asks.insert(i, entry)
                    inserted = True
                    break
            if not inserted:
                self._asks.append(entry)
        else:
            raise ValueError(f"side must be 'buy' or 'sell', got {side!r}")
        self._version += 1

    def walk_against(
        self, side: str, qty: int
    ) -> list[tuple[float, int]]:
        """Consume ``qty`` units from the opposite side of the book.

        Returns a list of ``(price, size_consumed)`` events in the order
        liquidity was taken. Each event sums to at most the requested
        ``qty`` (partial fills possible). The book is mutated; the
        caller records fills.

        ``side`` is the **taker**'s side: ``side='buy'`` walks the asks,
        ``side='sell'`` walks the bids.
        """
        if qty <= 0:
            return []
        if side == "buy":
            levels = self._asks
        elif side == "sell":
            levels = self._bids
        else:
            raise ValueError(f"side must be 'buy' or 'sell', got {side!r}")

        consumed: list[tuple[float, int]] = []
        remaining = qty
        while remaining > 0 and levels:
            head = levels[0]
            take = min(head.size, remaining)
            consumed.append((head.price, take))
            head.size -= take
            remaining -= take
            if head.size == 0:
                levels.pop(0)
        self._version += 1
        return consumed

    # ------------------------------------------------------------- cancel

    def cancel(self, order_ids: Iterable[str]) -> int:
        """Remove resting entries whose ``order_id`` is in ``order_ids``.

        Returns the number of entries removed. Used by the orchestrator to
        execute the MM's cancel-replace lifecycle (decision 2).
        """
        id_set = set(order_ids)
        if not id_set:
            return 0
        removed = 0
        for side_list in (self._bids, self._asks):
            i = 0
            while i < len(side_list):
                if side_list[i].order_id in id_set:
                    side_list.pop(i)
                    removed += 1
                else:
                    i += 1
        if removed:
            self._version += 1
        return removed

    def cancel_for_agent(self, agent_id: str) -> int:
        """Remove every resting entry owned by ``agent_id``.

        Convenience wrapper used at the start of each tick by the MM path
        to wipe all prior quotes in one call.
        """
        removed = 0
        for side_list in (self._bids, self._asks):
            new_list = [e for e in side_list if e.owner_id != agent_id]
            removed += len(side_list) - len(new_list)
            side_list[:] = new_list
        if removed:
            self._version += 1
        return removed

    # ------------------------------------------------------------- diagnostics

    @property
    def version(self) -> int:
        return self._version

    def __repr__(self) -> str:
        return (
            f"OrderBook(tick_size={self._tick_size}, "
            f"bid_levels={len(self._bids)}, ask_levels={len(self._asks)})"
        )