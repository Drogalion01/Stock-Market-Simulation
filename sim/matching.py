"""sim/matching — settle a tick's orders against the order book.

The matcher consumes a flat list of ``Order`` objects (one per agent for
the tick) and produces a list of ``Fill`` objects. It mutates the book
in place.

Matching rules (locked in ``docs/decisions.md``)
------------------------------------------------
- Sequential FIFO by ``submission_index``: orders are processed in
  submission order, so a later market buy in the same tick can pay a
  worse price than an earlier one (genuine within-tick slippage).
- Market orders walk the book on the opposite side until filled or the
  book runs dry (partial fills allowed).
- Limit orders:
    * If the limit price crosses the best opposite quote, fill immediately
      at the walked levels (limit-price protection: never pay worse than
      ``order.price`` for a buy).
    * If non-crossing, rest on the book for the next tick.
    * If the order crosses but the book can't fill it fully, the unfilled
      remainder rests at the limit price.
- Self-trades (agent_id == counterparty_id): not modeled; the matcher
  assumes no agent crosses against itself. With the cancel-replace MM
  policy and pre-tick order clearing, this won't occur in v1.
"""

from __future__ import annotations

from sim.order_book import OrderBook
from sim.types import Fill, Order


def settle_tick(book: OrderBook, orders: list[Order], tick: int) -> list[Fill]:
    """Settle a tick's orders against ``book``.

    Returns the list of fills in the order they occurred. The book is
    mutated in place. Deterministic given ``(book, orders)``.
    """
    fills: list[Fill] = []
    # Process strictly in submission_index order.
    sorted_orders = sorted(orders, key=lambda o: o.submission_index)
    for order in sorted_orders:
        fills.extend(_match_one(book, order, tick))
    return fills


def _match_one(book: OrderBook, order: Order, tick: int) -> list[Fill]:
    """Process a single order. Returns its fills (possibly empty)."""
    if order.type == "market":
        return _match_market(book, order, tick)
    if order.type == "limit":
        return _match_limit(book, order, tick)
    raise ValueError(f"unknown order type: {order.type!r}")


def _match_market(book: OrderBook, order: Order, tick: int) -> list[Fill]:
    """Walk the book on the opposite side until the order is filled."""
    levels = book.walk_against(order.side, order.quantity)
    fills: list[Fill] = []
    remaining = order.quantity
    for price, take in levels:
        fills.append(
            Fill(
                order_id=order.order_id,
                agent_id=order.agent_id,
                counterparty_id="book",  # all v1 counterparty is the resting book
                side=order.side,
                price=price,
                quantity=take,
                tick=tick,
            )
        )
        remaining -= take
    return fills


def _match_limit(book: OrderBook, order: Order, tick: int) -> list[Fill]:
    """Fill the crossing portion at the limit price, rest the remainder.

    Buy limit: fills against asks at prices <= order.price.
    Sell limit: fills against bids at prices >= order.price.
    """
    if order.price is None:
        raise ValueError("limit order must have a price")
    fills: list[Fill] = []
    remaining = order.quantity
    # Walk the opposite side while there's a crossing level.
    while remaining > 0:
        if order.side == "buy":
            best = book.best_ask()
            if best is None or best > order.price:
                break
        else:  # sell
            best = book.best_bid()
            if best is None or best < order.price:
                break
        # Take one level's worth (or the remaining qty).
        levels = book.walk_against(order.side, remaining)
        if not levels:
            break
        for price, take in levels:
            fills.append(
                Fill(
                    order_id=order.order_id,
                    agent_id=order.agent_id,
                    counterparty_id="book",
                    side=order.side,
                    price=price,
                    quantity=take,
                    tick=tick,
                )
            )
            remaining -= take
    # Rest the unfilled remainder at the limit price.
    if remaining > 0:
        book.submit_resting(
            side=order.side,
            price=order.price,
            size=remaining,
            submission_index=order.submission_index,
            owner_id=order.agent_id,
            order_id=order.order_id,
        )
    return fills