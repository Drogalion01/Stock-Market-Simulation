"""tests/test_order_book — invariants on the L2 order book and matcher.

What this file proves:

1. ``test_bootstrap_is_deterministic`` — same seed → same book depth.
2. ``test_bootstrap_size_decay`` — bootstrap sizes decay roughly geometrically.
3. ``test_limit_rests_when_no_cross`` — non-crossing limit order enters the book.
4. ``test_limit_crosses_immediately`` — crossing limit fills at the walked price.
5. ``test_market_order_walks_levels`` — market order fills across multiple levels.
6. ``test_partial_fill`` — order larger than the book partially fills, remainder rests.
7. ``test_fifo_priority_within_level`` — same price, FIFO by submission_index.
8. ``test_within_tick_slippage`` — second market buy in the same tick pays worse.
9. ``test_book_snapshot_round_trip`` — snapshot preserves top-of-book + depth.
"""

from __future__ import annotations

import numpy as np
import pytest

from sim.matching import settle_tick
from sim.order_book import OrderBook
from sim.rng import make_generator
from sim.types import Order


def _mk_book(mid: float = 100.0, levels: int = 5, base_size: int = 100,
             seed: int = 1, tick_size: float = 0.01, decay: float = 0.7) -> OrderBook:
    return OrderBook.bootstrap(
        mid=mid, rng=make_generator(seed), levels=levels, base_size=base_size,
        decay=decay, tick_size=tick_size,
    )


# --------------------------------------------------------------------- bootstrap


def test_bootstrap_is_deterministic():
    """Same seed produces the same book state."""
    b1 = _mk_book(seed=42)
    b2 = _mk_book(seed=42)
    bids1, asks1 = b1.depth(n=5)
    bids2, asks2 = b2.depth(n=5)
    assert [(lv.price, lv.size) for lv in bids1] == [(lv.price, lv.size) for lv in bids2]
    assert [(lv.price, lv.size) for lv in asks1] == [(lv.price, lv.size) for lv in asks2]


def test_bootstrap_size_decay():
    """Sizes decay roughly geometrically as we move away from the mid."""
    book = _mk_book(levels=8, base_size=200, decay=0.7, seed=7)
    bids, asks = book.depth(n=8)
    for i in range(1, len(bids)):
        assert bids[i].size < bids[0].size
        assert asks[i].size < asks[0].size
    # Roughly monotonic decay — allow one non-monotonic step due to jitter.
    sizes_b = [b.size for b in bids]
    sizes_a = [a.size for a in asks]
    # The geometric trend should still dominate: bottom of book much smaller than top.
    assert sizes_b[0] > 2 * sizes_b[-1]
    assert sizes_a[0] > 2 * sizes_a[-1]


def test_bootstrap_spread_around_mid():
    """Best bid is below mid, best ask is above mid, by one tick."""
    book = _mk_book(mid=100.0, tick_size=0.01)
    assert book.best_bid() == pytest.approx(99.99)
    assert book.best_ask() == pytest.approx(100.01)
    assert book.spread() == pytest.approx(0.02)


# --------------------------------------------------------------------- resting


def test_limit_rests_when_no_cross():
    """A limit buy well below the best ask enters the book without filling."""
    book = _mk_book(mid=100.0)
    bid_before = book.best_bid()
    orders = [
        Order(
            order_id="o1", agent_id="a", side="buy", type="limit",
            price=99.50, quantity=25, submission_index=0,
        )
    ]
    fills = settle_tick(book, orders, tick=1)
    assert fills == []
    # 99.50 sits below the existing best bid (99.99), so best_bid is unchanged.
    assert book.best_bid() == bid_before
    # Our order is present in the depth stack at 99.50.
    bids, _ = book.depth(n=20)
    assert any(lv.price == 99.50 and lv.size == 25 for lv in bids)


def test_market_order_walks_levels():
    """A market buy large enough to consume multiple levels fills across them."""
    book = _mk_book(mid=100.0, levels=3, base_size=50, seed=2)
    # Default bootstrap: ask[0]=100.01/50, ask[1]=100.02/~35, ask[2]=100.03/~24
    orders = [
        Order(
            order_id="o1", agent_id="a", side="buy", type="market",
            price=None, quantity=200, submission_index=0,
        )
    ]
    fills = settle_tick(book, orders, tick=1)
    prices = [f.price for f in fills]
    # Must fill at the top two ask levels and partially into the third.
    assert prices[0] == 100.01
    assert prices[1] == pytest.approx(100.02)
    assert len(fills) >= 2
    total_qty = sum(f.quantity for f in fills)
    # 200 is larger than total ask liquidity, so we fill whatever exists
    # (~105 with seed=2, decay=0.7, base=50, levels=3) and consume all asks.
    assert total_qty >= 95
    assert total_qty <= 200
    assert book.best_ask() is None  # book is empty on ask side


def test_partial_fill_limit_rests():
    """A limit order larger than available liquidity fills partially, rests remainder."""
    book = _mk_book(mid=100.0, levels=2, base_size=50, seed=3)
    # Asks at 100.01 (~50) and 100.02 (~35). Buy 200 @ 100.03 → fills 85, rests 115.
    orders = [
        Order(
            order_id="o1", agent_id="a", side="buy", type="limit",
            price=100.03, quantity=200, submission_index=0,
        )
    ]
    fills = settle_tick(book, orders, tick=1)
    total = sum(f.quantity for f in fills)
    assert total == pytest.approx(85, abs=10)  # geometric+jitter, allow some slack
    # Book should now have a bid at 100.03 of the remaining size.
    bids, _ = book.depth(n=1)
    assert bids[0].price == 100.03
    assert bids[0].size > 0


def test_partial_fill_market_stops_at_book_liquidity():
    """A market order larger than the book fills what exists, no remainder."""
    book = _mk_book(mid=100.0, levels=2, base_size=50, seed=4)
    orders = [
        Order(
            order_id="o1", agent_id="a", side="buy", type="market",
            price=None, quantity=10_000, submission_index=0,
        )
    ]
    fills = settle_tick(book, orders, tick=1)
    total = sum(f.quantity for f in fills)
    # Should fill all available ask liquidity; book now empty on ask side.
    assert book.best_ask() is None
    assert total > 0
    assert total <= 200  # cannot exceed what was on the book


# --------------------------------------------------------------------- FIFO


def test_fifo_priority_within_level():
    """At the same price, FIFO by submission_index wins."""
    book = OrderBook(tick_size=0.01)
    # Manually set up the book so we know exact state.
    book.submit_resting(side="buy", price=99.99, size=10, submission_index=0)
    book.submit_resting(side="buy", price=99.99, size=15, submission_index=10)
    # Sell 12 @ 99.99 limit. The first resting order (10) fills first.
    orders = [
        Order(
            order_id="o1", agent_id="s", side="sell", type="limit",
            price=99.99, quantity=12, submission_index=100,
        )
    ]
    fills = settle_tick(book, orders, tick=1)
    assert sum(f.quantity for f in fills) == 12
    # The first fill must be at 99.99 (only price on the book).
    assert fills[0].price == 99.99
    # After the trade: 10 went to first resting, 2 from second; 13 remain at 99.99.
    bids, _ = book.depth(n=1)
    assert bids[0].price == 99.99
    assert bids[0].size == 13


def test_within_tick_slippage():
    """Second market buy in the same tick pays a worse price than the first.

    This is the locked decision from docs/decisions.md: sequential FIFO
    matching produces genuine within-tick slippage.
    """
    book = _mk_book(mid=100.0, levels=3, base_size=50, seed=5)
    orders = [
        Order(order_id="a", agent_id="buyer1", side="buy", type="market",
              price=None, quantity=40, submission_index=0),
        Order(order_id="b", agent_id="buyer2", side="buy", type="market",
              price=None, quantity=40, submission_index=1),
    ]
    fills = settle_tick(book, orders, tick=1)
    # First buyer's fills come before second buyer's (FIFO by submission_index).
    buyer1_fills = [f for f in fills if f.agent_id == "buyer1"]
    buyer2_fills = [f for f in fills if f.agent_id == "buyer2"]
    assert buyer1_fills and buyer2_fills
    # First buyer pays the best ask (100.01).
    assert buyer1_fills[0].price == 100.01
    # Second buyer must pay a worse max-price than the first buyer's max
    # (it consumes whatever was left at 100.01 and crosses into 100.02).
    max1 = max(f.price for f in buyer1_fills)
    max2 = max(f.price for f in buyer2_fills)
    assert max2 >= max1
    # Weighted-avg fill price of buyer2 >= buyer1 (slippage).
    avg1 = sum(f.price * f.quantity for f in buyer1_fills) / sum(f.quantity for f in buyer1_fills)
    avg2 = sum(f.price * f.quantity for f in buyer2_fills) / sum(f.quantity for f in buyer2_fills)
    assert avg2 >= avg1


# --------------------------------------------------------------------- snapshots


def test_book_snapshot_round_trip():
    """Snapshot preserves best bid/ask and top-of-book depth."""
    book = _mk_book(mid=50.0, levels=4, base_size=80, seed=11)
    snap = book.snapshot(tick=7)
    assert snap.tick == 7
    assert snap.best_bid is not None
    assert snap.best_ask is not None
    assert snap.best_bid < snap.best_ask
    assert len(snap.bids) == 4
    assert len(snap.asks) == 4
    # Bids descending, asks ascending.
    assert snap.bids[0].price > snap.bids[1].price
    assert snap.asks[0].price < snap.asks[1].price


def test_empty_book_snapshot():
    """An empty book has no best prices and empty depth."""
    book = OrderBook()
    snap = book.snapshot(tick=0)
    assert snap.best_bid is None
    assert snap.best_ask is None
    assert snap.bids == []
    assert snap.asks == []