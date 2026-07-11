"""sim/types — single source of truth for cross-module data shapes.

All other modules import these pydantic models. If a field needs to move
across package boundaries (sim, agents, portfolio, io), its type lives here.

Conventions
-----------
- Prices are in the same units as the fundamental mid (no rounding at this
  layer; rounding to ``tick_size`` happens at the order-book boundary).
- Quantities are integers (number of shares).
- ``submission_index`` is the authoritative ordering key for within-tick
  sequential FIFO matching (see ``docs/decisions.md``).
"""

from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field, field_validator


class RegimeState(str, Enum):
    """Regime labels for the volatility Markov chain.

    String-valued so it survives ``pd.DataFrame`` round-trips and shows up
    cleanly in plots / reports.
    """

    BULL = "bull"
    BEAR = "bear"
    SIDEWAYS = "sideways"


class Order(BaseModel):
    """An order submitted by an agent at tick ``t``.

    ``submission_index`` is set by ``sim.market`` when the agent returns its
    orders; agents never assign it themselves. Matching is FIFO on
    ``submission_index`` within a tick (see ``docs/decisions.md``).
    """

    order_id: str
    agent_id: str
    side: Literal["buy", "sell"]
    type: Literal["market", "limit"]
    price: float | None = None
    quantity: int = Field(gt=0)
    submission_index: int = Field(ge=0)

    @field_validator("price")
    @classmethod
    def _limit_orders_need_price(cls, v: float | None, info) -> float | None:
        # Pydantic v2: validator receives `info.data` for sibling-field access.
        order_type = info.data.get("type")
        if order_type == "limit" and v is None:
            raise ValueError("limit orders must have a price")
        if order_type == "market" and v is not None:
            raise ValueError("market orders must not carry a price")
        return v


class Fill(BaseModel):
    """A single fill event. One Order can produce multiple Fills."""

    order_id: str
    agent_id: str
    counterparty_id: str
    side: Literal["buy", "sell"]
    price: float = Field(gt=0)
    quantity: int = Field(gt=0)
    tick: int = Field(ge=0)


class BookLevel(BaseModel):
    """One price level on one side of the book."""

    price: float
    size: int


class BookSnapshot(BaseModel):
    """A snapshot of the order book as of the close of a tick."""

    tick: int
    best_bid: float | None
    best_ask: float | None
    bids: list[BookLevel]
    asks: list[BookLevel]


class TickSnapshot(BaseModel):
    """What agents see via ``observe`` to make decisions for the next tick.

    Combines the fundamental mid (price engine), the traded mid (book mid
    after settlement), and a lightweight book view.
    """

    tick: int
    fundamental_mid: float
    traded_mid: float | None
    best_bid: float | None
    best_ask: float | None
    spread: float | None
    regime: RegimeState
    last_fills: list[Fill] = Field(default_factory=list)