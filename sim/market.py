"""sim/market — orchestrator that wires everything together per tick.

The single ``Market.run()`` method advances the simulation ``n_ticks`` times
and returns a fully-materialized ``RunResult`` containing snapshots, fills,
portfolio histories, and per-tick agent order traces. Streamlit in Step 7
loads ``RunResult`` directly — no re-derivation of state.

Per-tick sequence (locked decisions 2 + 8 in ``docs/decisions.md``):

  1. ``PriceEngine.step()`` advances the fundamental mid and the GARCH/regime
     state. The new fundamental mid is recorded.
  2. The market maker agent is given the most recent ``TickSnapshot`` and
     returns an ``MMQuote(cancellations, new_orders)``. The orchestrator
     applies cancellations to the book via ``book.cancel(...)`` first.
  3. Each taker (non-MM) agent is invoked in **seeded-shuffled order**, each
     returning a list of ``Order`` with ``submission_index=0``.
  4. Orders are stitched together into one list with ``submission_index``
     assigned by insertion: MM's two quotes get ``0`` and ``1`` (or whichever
     is the convention); taker orders get ``2, 3, …`` in the shuffled order.
  5. ``matching.settle_tick(book, orders, tick)`` produces a list of ``Fill``
     objects, which the orchestrator routes to the corresponding
     ``Portfolio`` via ``portfolio.apply_fill``.
  6. Portfolios record their mark-to-market equity at the current traded mid.
  7. A new ``TickSnapshot`` is built combining fundamental mid, traded mid,
     top-of-book, regime, and the fills that just happened. It is appended
     to ``run.snapshots`` and the loop continues.
  8. ``MarketMakerAgent.on_fill`` (if any MM fills happened) and per-agent
     ``on_fill`` hooks are called on each fill.

User-strategy agents whose ``act`` raises ``NotImplementedError`` are
silently skipped (per design — they are a designed slot, not a bug).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import numpy as np

from agents.base import Agent
from agents.market_maker import MMQuote, MarketMakerAgent
from portfolio.ledger import Portfolio
from sim.matching import settle_tick
from sim.order_book import OrderBook
from sim.price_engine import PriceEngine
from sim.types import Fill, Order, TickSnapshot


# --------------------------------------------------------------------- result


@dataclass
class RunResult:
    """Fully-materialized output of one simulation run.

    Fields
    ------
    snapshots : list[TickSnapshot]
        One per tick. ``snapshots[t].fundamental_mid`` and
        ``snapshots[t].traded_mid`` are the wow-plot primary series.
    fills : list[Fill]
        Every fill that happened, in tick order (and FIFO within a tick).
        Sufficient to reconstruct within-tick slippage from data alone.
    portfolios : dict[agent_id, Portfolio]
        Each agent's ledger at end-of-run, with ``pnl_history`` recorded
        at every tick (``record_pnl`` runs in the orchestrator).
    tick_orders : list[list[Order]]
        Per-tick list of orders the orchestrator submitted to the matcher
        (post-shuffle, with assigned ``submission_index``). Useful for
        replays and forensic plots.
    """

    snapshots: list[TickSnapshot] = field(default_factory=list)
    fills: list[Fill] = field(default_factory=list)
    portfolios: dict[str, Portfolio] = field(default_factory=dict)
    tick_orders: list[list[Order]] = field(default_factory=list)


# --------------------------------------------------------------------- market


@dataclass
class MarketConfig:
    """Static configuration for a market run."""

    s0: float = 100.0
    mu: float = 0.05
    sigma_base: float = 0.20
    tick_size: float = 0.01
    initial_book_levels: int = 10
    initial_book_base_size: int = 100
    initial_book_decay: float = 0.7


class Market:
    """One market instance. Construct with an RNG seed and a list of agents."""

    def __init__(
        self,
        *,
        seed: int,
        agents: list[Agent],
        portfolios: dict[str, Portfolio] | None = None,
        config: MarketConfig | None = None,
    ) -> None:
        from sim.jumps import JumpConfig
        from sim.price_engine import PriceEngine, PriceEngineConfig
        from sim.regime import RegimeConfig, RegimeState

        self._seed = int(seed)
        self._rng = np.random.default_rng(seed=self._seed)
        self._config = config or MarketConfig()

        # Distinguish the MM (special path) from the taker sub-list.
        self._mm: MarketMakerAgent | None = None
        self._takers: list[Agent] = []
        for a in agents:
            if isinstance(a, MarketMakerAgent):
                self._mm = a
            else:
                self._takers.append(a)

        # First snapshot is built before tick 1 starts (state at t=0).
        self._result = RunResult()
        self._result.portfolios = {}

        # Set up portfolios (default: 10k cash each).
        if portfolios is None:
            portfolios = {a.agent_id: Portfolio(agent_id=a.agent_id, cash=10_000.0)
                          for a in agents}
        self._portfolios = portfolios
        # Mirror the same dict into the result so downstream consumers can
        # read RunResult.portfolios without reaching into Market internals.
        self._result.portfolios = dict(self._portfolios)

        # Price engine (re-seeded per-agent via the run's master generator).
        regime_cfg = RegimeConfig(
            initial=RegimeState.SIDEWAYS,
            vols={
                RegimeState.BULL: 0.8,
                RegimeState.BEAR: 1.4,
                RegimeState.SIDEWAYS: 1.0,
            },
            transition_matrix={
                RegimeState.BULL: {RegimeState.BULL: 0.97, RegimeState.SIDEWAYS: 0.025, RegimeState.BEAR: 0.005},
                RegimeState.BEAR: {RegimeState.BEAR: 0.95, RegimeState.SIDEWAYS: 0.04, RegimeState.BULL: 0.01},
                RegimeState.SIDEWAYS: {RegimeState.SIDEWAYS: 0.96, RegimeState.BULL: 0.02, RegimeState.BEAR: 0.02},
            },
        )
        jump_cfg = JumpConfig(lambda_j=0.0, mu_j=-0.001, sigma_j=0.02)  # off by default
        pe_cfg = PriceEngineConfig(
            s0=self._config.s0,
            mu=self._config.mu,
            sigma_base=self._config.sigma_base,
            jump=jump_cfg,
            regime=regime_cfg,
        )
        self._engine = PriceEngine(pe_cfg, self._rng)

        # Order book: bootstrap around the engine's *initial* mid.
        self._book = OrderBook.bootstrap(
            mid=self._config.s0,
            rng=self._rng,
            levels=self._config.initial_book_levels,
            base_size=self._config.initial_book_base_size,
            decay=self._config.initial_book_decay,
            tick_size=self._config.tick_size,
        )

        # First snapshot is built before tick 1 starts (state at t=0).
        self._last_snapshot: TickSnapshot = self._make_snapshot(tick=0)

        self._result.snapshots.append(self._last_snapshot)

        # Baseline equity at tick=0 so the equity curve has a flat-line
        # anchor before any fills happen.
        prices = self._mark_prices(self._last_snapshot)
        for p in self._portfolios.values():
            p.record_pnl(tick=0, prices=prices)

    # ------------------------------------------------------------------ public

    def run(self, n_ticks: int) -> RunResult:
        """Advance the simulation ``n_ticks`` ticks and return results."""
        if n_ticks < 0:
            raise ValueError("n_ticks must be >= 0")
        for _ in range(n_ticks):
            self._step_once()
        # Per-tick equity is already recorded inside _step_once so the
        # Streamlit dashboard can plot the equity curve directly from
        # ``equity.parquet`` without re-deriving it.
        return self._result

    @property
    def book(self) -> OrderBook:
        return self._book

    @property
    def engine(self) -> PriceEngine:
        return self._engine

    @property
    def portfolios(self) -> dict[str, Portfolio]:
        return self._portfolios

    # ------------------------------------------------------------------ step

    def _step_once(self) -> None:
        # 1. Advance the fundamental mid. GARCH/regime updated inside the engine.
        self._engine.step()
        tick = self._result.snapshots[-1].tick + 1

        # 2. Run the MM (if any) against the *prior* snapshot.
        if self._mm is not None:
            quote = self._mm.act(self._last_snapshot, self._portfolios.get(self._mm.agent_id))
            if isinstance(quote, MMQuote):
                # Cancel old MM orders (or by id-list, which is robust).
                if quote.cancellations:
                    self._book.cancel(quote.cancellations)
                # Capture new MM orders with sequential submission indices.
                mm_orders: list[Order] = []
                for j, o in enumerate(quote.new_orders):
                    mm_orders.append(o.model_copy(update={"submission_index": j}))
            else:
                # Defensive: an MM that returns a plain list is treated as orders only.
                mm_orders = []
                for j, o in enumerate(quote):  # type: ignore[arg-type]
                    mm_orders.append(o.model_copy(update={"submission_index": j}))
        else:
            mm_orders = []

        # 3. Run takers in SEEDED-SHUFFLED order (decision 8).
        shuffled_takers = list(self._takers)
        self._rng.shuffle(shuffled_takers)
        taker_orders: list[Order] = []
        offset = len(mm_orders)
        for k, agent in enumerate(shuffled_takers):
            try:
                orders = agent.act(self._last_snapshot,
                                   self._portfolios.get(agent.agent_id))
            except NotImplementedError:
                # User-strategy stub: silently skip (designed slot).
                continue
            for o in orders:
                taker_orders.append(o.model_copy(
                    update={"submission_index": offset + k}
                ))

        # 4. Concatenate (MM first, takers in shuffled order).
        all_orders = mm_orders + taker_orders

        # 5. Settle: matching is FIFO by submission_index, MM is index 0..len(mm).
        fills = settle_tick(self._book, all_orders, tick=tick)

        # 6. Apply fills to portfolios.
        for fill in fills:
            portfolio = self._portfolios.get(fill.agent_id)
            if portfolio is not None:
                portfolio.apply_fill(fill)

        # 7. Build the new snapshot.
        snap = self._make_snapshot(tick=tick, last_fills=fills)
        self._last_snapshot = snap
        self._result.snapshots.append(snap)
        self._result.fills.extend(fills)
        self._result.tick_orders.append(all_orders)

        # Mark every portfolio to market at the traded mid so the equity curve
        # has one observation per tick (Streamlit's equity tab needs the time-
        # series, not a single end-of-run point).
        prices = self._mark_prices(snap)
        for p in self._portfolios.values():
            p.record_pnl(tick=tick, prices=prices)

        # 8. on_fill hooks.
        for fill in fills:
            for a in (self._mm, *shuffled_takers):
                if a is None:
                    continue
                if a.agent_id == fill.agent_id:
                    try:
                        a.on_fill(fill)
                    except Exception:
                        # Defensive: agent.on_fill bugs must not corrupt the run.
                        pass

    # ------------------------------------------------------------------ helpers

    def _make_snapshot(
        self, *, tick: int, last_fills: list[Fill] | None = None
    ) -> TickSnapshot:
        bb = self._book.best_bid()
        ba = self._book.best_ask()
        traded_mid = self._book.mid()  # post-settlement mid for this tick
        fundamental = self._engine.fundamental_mid
        return TickSnapshot(
            tick=tick,
            fundamental_mid=fundamental,
            traded_mid=traded_mid,
            best_bid=bb,
            best_ask=ba,
            spread=(ba - bb) if (bb is not None and ba is not None) else None,
            regime=self._engine.regime,
            last_fills=last_fills or [],
        )

    def _mark_prices(self, snap: TickSnapshot) -> dict[str, float]:
        # Single-symbol v1: trades are against "SYM".
        if snap.traded_mid is not None:
            price = snap.traded_mid
        else:
            price = snap.fundamental_mid
        return {"SYM": float(price)}
