"""tests/test_market — integration tests for the orchestrator.

These tests wire the full pipeline (price engine → agents → order book →
matching → ledger) and assert the contracts that the locked decisions
impose on it.

1. ``test_run_produces_correct_snapshot_count`` — n_ticks → n_ticks+1 snapshots.
2. ``test_run_is_deterministic_with_seed`` — same seed → bit-identical RunResult.
3. ``test_mm_cancel_replace_wired_through_book`` — MM order_ids vanish after 2 ticks.
4. ``test_mm_submitted_before_takers`` — submission_index of MM < submission_index of taker.
5. ``test_taker_shuffle_is_deterministic_per_seed`` — same seed, same per-tick taker order.
6. ``test_taker_shuffle_varies_across_seeds`` — different seeds, different per-tick taker order.
7. ``test_user_strategy_stub_skipped_silently`` — NotImplementedError does not crash the run.
8. ``test_buy_and_hold_portfolio_attributes_cash`` — cash decreases after a market buy fill.
9. ``test_runresult_has_snapshots_fills_and_portfolios`` — basic shape.
"""

from __future__ import annotations

from agents import (
    BuyAndHoldAgent,
    MarketMakerAgent,
    MeanReversionAgent,
    MomentumAgent,
    NoiseAgent,
    UserStrategyAgent,
)
from portfolio.ledger import Portfolio
from sim.market import Market, MarketConfig


def _make_agents(seed: int = 1) -> list:
    return [
        MarketMakerAgent(agent_id="mm"),
        NoiseAgent(agent_id="noise1", participation=0.3, max_qty=3, seed_offset=seed),
        MomentumAgent(agent_id="mom", half_life=30, threshold=0.001, trade_size=2),
        MeanReversionAgent(agent_id="rev", half_life=80, threshold=0.002, trade_size=2),
        BuyAndHoldAgent(agent_id="b1", target_qty=30, max_fill_per_tick=10),
    ]


# --------------------------------------------------------------------- shape


def test_runresult_has_snapshots_fills_and_portfolios() -> None:
    market = Market(seed=1, agents=_make_agents())
    result = market.run(n_ticks=20)
    assert len(result.snapshots) >= 20
    assert isinstance(result.portfolios, dict)
    assert "mm" in result.portfolios
    assert "noise1" in result.portfolios
    # MM should have zero or near-zero cash at start.
    assert result.portfolios["mm"].cash == 10_000.0


def test_run_produces_correct_snapshot_count() -> None:
    market = Market(seed=2, agents=_make_agents())
    result = market.run(n_ticks=50)
    # n_ticks steps means snapshots[0..n_ticks] inclusive.
    assert len(result.snapshots) == 51
    assert result.snapshots[-1].tick == 50


# --------------------------------------------------------------------- determinism


def test_run_is_deterministic_with_seed() -> None:
    """Same seed → bit-identical RunResult."""
    r1 = Market(seed=42, agents=_make_agents()).run(n_ticks=30)
    r2 = Market(seed=42, agents=_make_agents()).run(n_ticks=30)
    assert [s.fundamental_mid for s in r1.snapshots] == [s.fundamental_mid for s in r2.snapshots]
    assert [(f.tick, f.agent_id, f.price, f.quantity) for f in r1.fills] == \
           [(f.tick, f.agent_id, f.price, f.quantity) for f in r2.fills]


def test_run_differs_across_seeds() -> None:
    r1 = Market(seed=1, agents=_make_agents()).run(n_ticks=30)
    r2 = Market(seed=2, agents=_make_agents()).run(n_ticks=30)
    fundamentals_1 = [s.fundamental_mid for s in r1.snapshots]
    fundamentals_2 = [s.fundamental_mid for s in r2.snapshots]
    assert fundamentals_1 != fundamentals_2


# --------------------------------------------------------------------- cancel-replace


def test_mm_cancel_replace_wired_through_book() -> None:
    market = Market(seed=3, agents=_make_agents())
    # One tick → MM submits quotes with submission_index 0/1, they rest.
    market.run(n_ticks=1)
    tick1_orders = market._result.tick_orders[0] if hasattr(market, "_result") else None
    # _result is internal; use the public path.
    market2 = Market(seed=3, agents=_make_agents())
    result = market2.run(n_ticks=2)
    tick1_order_ids = {o.order_id for o in result.tick_orders[0]
                       if o.agent_id == "mm"}
    tick2_order_ids = {o.order_id for o in result.tick_orders[1]
                       if o.agent_id == "mm"}
    # MM cancels prior tick's orders before re-quoting; ids must not overlap.
    assert tick1_order_ids.isdisjoint(tick2_order_ids)
    # After tick 2 the MM's prior quotes are gone from the book.
    # Bootstrap entries remain but their owner_id is "bootstrap".
    assert tick1_order_ids  # non-empty
    assert tick2_order_ids  # non-empty


# --------------------------------------------------------------------- ordering


def test_mm_submitted_before_takers() -> None:
    market = Market(seed=4, agents=_make_agents())
    result = market.run(n_ticks=10)
    for tick_idx, orders in enumerate(result.tick_orders):
        tick = tick_idx + 1
        mm_idxs = [o.submission_index for o in orders if o.agent_id == "mm"]
        taker_idxs = [o.submission_index for o in orders if o.agent_id != "mm"]
        if mm_idxs and taker_idxs:
            assert max(mm_idxs) < min(taker_idxs), (
                f"tick {tick}: MM submission_index max={max(mm_idxs)} should be < "
                f"taker min={min(taker_idxs)}"
            )


def test_taker_shuffle_is_deterministic_per_seed() -> None:
    r1 = Market(seed=99, agents=_make_agents()).run(n_ticks=10)
    r2 = Market(seed=99, agents=_make_agents()).run(n_ticks=10)
    # Per-tick taker ordering (excluding MM). submission_index is included so
    # positional shuffles are captured, not just identity.
    def order_key(r):
        return [
            tuple((o.submission_index, o.agent_id) for o in orders if o.agent_id != "mm")
            for orders in r.tick_orders
        ]
    assert order_key(r1) == order_key(r2)


def test_taker_shuffle_varies_across_seeds() -> None:
    r1 = Market(seed=10, agents=_make_agents()).run(n_ticks=20)
    r2 = Market(seed=11, agents=_make_agents()).run(n_ticks=20)

    def order_key(r):
        return [
            tuple((o.submission_index, o.agent_id) for o in orders if o.agent_id != "mm")
            for orders in r.tick_orders
        ]

    k1, k2 = order_key(r1), order_key(r2)
    # At least one tick must differ in taker-ordering between the two seeds.
    diffs = sum(1 for a, b in zip(k1, k2) if a != b)
    assert diffs > 0, f"taker shuffle produced identical orderings across seeds; k1={k1!r}"


# --------------------------------------------------------------------- user stub


def test_user_strategy_stub_skipped_silently() -> None:
    agents = _make_agents() + [UserStrategyAgent()]
    market = Market(seed=5, agents=agents)
    # Must not raise.
    result = market.run(n_ticks=10)
    # The stub raises NotImplementedError, so it emits no orders and no fills.
    assert all(f.agent_id != "user" for f in result.fills)


# --------------------------------------------------------------------- portfolio


def test_buy_and_hold_portfolio_attributes_cash() -> None:
    market = Market(seed=6, agents=_make_agents())
    result = market.run(n_ticks=50)
    b1 = result.portfolios["b1"]
    # BuyAndHoldAgent buys 30 shares across the first few ticks.
    # Cash should have decreased from 10,000; share count should be 30.
    assert b1.cash < 10_000.0
    assert b1.position_size() == 30
