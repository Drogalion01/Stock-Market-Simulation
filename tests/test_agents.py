"""tests/test_agents — invariants on the heterogeneous agent set.

We mock ``TickSnapshot`` directly (no orchestrator needed yet) and check
each strategy's behavioral contract:

1. ``test_noise_participation_rate`` — over many ticks, NoiseAgent emits
   orders at approximately the configured participation rate.
2. ``test_noise_emits_market_orders`` — emitted orders are type="market"
   with no price.
3. ``test_momentum_no_trade_on_first_tick`` — first tick seeds EMA, no
   orders emitted.
4. ``test_momentum_signs_match_trend`` — sustained uptrend → buy orders;
   sustained downtrend → sell orders.
5. ``test_mean_reversion_opposite_of_momentum`` — same input → opposite
   side orders.
6. ``test_buy_and_hold_chunks_then_stops`` — emits buys until target then
   halts.
7. ``test_market_maker_two_sided_quotes`` — emits MMQuote with one buy
   and one sell around the mid.
8. ``test_market_maker_cancel_replace`` — second tick cancels the first
   tick's order_ids.
9. ``test_user_strategy_raises`` — UserStrategyAgent raises NotImplementedError.
"""

from __future__ import annotations

import numpy as np
import pytest

from agents import (
    BuyAndHoldAgent,
    MarketMakerAgent,
    MeanReversionAgent,
    MomentumAgent,
    NoiseAgent,
    UserStrategyAgent,
)
from sim.regime import RegimeState
from sim.types import Order, TickSnapshot


def _snap(tick: int, mid: float = 100.0, regime: RegimeState = RegimeState.SIDEWAYS,
          traded_mid: float | None = None, best_ask: float | None = 100.01,
          last_fills: list | None = None) -> TickSnapshot:
    """Build a synthetic TickSnapshot for unit-testing agents."""
    return TickSnapshot(
        tick=tick,
        fundamental_mid=mid,
        traded_mid=traded_mid,
        best_bid=mid - 0.01,
        best_ask=best_ask,
        spread=0.02 if best_ask is not None else None,
        regime=regime,
        last_fills=last_fills or [],
    )


# --------------------------------------------------------------------- noise


def test_noise_participation_rate() -> None:
    agent = NoiseAgent(agent_id="n1", participation=0.5, max_qty=3, seed_offset=1)
    n = 5000
    fired = sum(1 for t in range(n) if agent.act(_snap(tick=t), portfolio=None))
    # Binomial(0.5, 5000): mean 2500, std ≈ 35. Allow generous slack.
    assert 2200 <= fired <= 2800


def test_noise_emits_market_orders() -> None:
    agent = NoiseAgent(agent_id="n1", participation=1.0, max_qty=2, seed_offset=2)
    fired_any = False
    for t in range(200):
        orders = agent.act(_snap(tick=t), portfolio=None)
        if orders:
            fired_any = True
            for o in orders:
                assert o.type == "market"
                assert o.price is None
                assert 1 <= o.quantity <= 2
                assert o.agent_id == "n1"
                assert o.submission_index == 0  # orchestrator assigns the real one
    assert fired_any


# --------------------------------------------------------------------- momentum


def test_momentum_no_trade_on_first_tick() -> None:
    agent = MomentumAgent(agent_id="m1")
    assert agent.act(_snap(tick=0, mid=100.0, traded_mid=100.0), portfolio=None) == []


def test_momentum_signs_match_trend() -> None:
    # Build a synthetic uptrend: traded mid rises 0.05% each tick for 200 ticks.
    agent = MomentumAgent(
        agent_id="m1", half_life=20, threshold=0.001, trade_size=4,
    )
    buy_count = 0
    sell_count = 0
    mid = 100.0
    for t in range(400):
        orders = agent.act(_snap(tick=t, mid=mid, traded_mid=mid), portfolio=None)
        for o in orders:
            if o.side == "buy":
                buy_count += 1
            else:
                sell_count += 1
        mid *= 1.0005  # ≈ 0.05% per tick, well above threshold
    assert buy_count > sell_count
    assert buy_count > 10


# --------------------------------------------------------------------- mean-reversion


def test_mean_reversion_opposite_of_momentum() -> None:
    mom = MomentumAgent(agent_id="m", half_life=10, threshold=0.0005, trade_size=4)
    rev = MeanReversionAgent(agent_id="r", half_life=10, threshold=0.0005, trade_size=4)
    # First call seeds both EMAs.
    mom.act(_snap(tick=0, mid=100.0, traded_mid=100.0), portfolio=None)
    rev.act(_snap(tick=0, mid=100.0, traded_mid=100.0), portfolio=None)
    # Step the mid upward by a large jump (>2%) to trigger both signals.
    mom_orders = mom.act(_snap(tick=1, mid=102.0, traded_mid=102.0), portfolio=None)
    rev_orders = rev.act(_snap(tick=1, mid=102.0, traded_mid=102.0), portfolio=None)
    assert mom_orders and rev_orders
    assert mom_orders[0].side != rev_orders[0].side
    # Momentum buys on a jump-up; mean-reversion sells.
    assert mom_orders[0].side == "buy"
    assert rev_orders[0].side == "sell"


# --------------------------------------------------------------------- buy-and-hold


def test_buy_and_hold_chunks_then_stops() -> None:
    agent = BuyAndHoldAgent(agent_id="b1", target_qty=120, max_fill_per_tick=50)
    seen = 0
    for t in range(20):
        orders = agent.act(_snap(tick=t, best_ask=100.01), portfolio=None)
        for o in orders:
            assert o.side == "buy"
            assert o.type == "market"
            assert o.quantity <= 50
            seen += o.quantity
    # After 20 ticks the agent should have hit its target and halted.
    assert seen == 120
    # And it now emits nothing.
    assert agent.act(_snap(tick=20, best_ask=100.01), portfolio=None) == []


# --------------------------------------------------------------------- market-maker


def test_market_maker_two_sided_quotes() -> None:
    mm = MarketMakerAgent(agent_id="mm1", half_spread=0.05, quote_size=20,
                          tick_size=0.01)
    quote = mm.act(_snap(tick=1, mid=100.0, traded_mid=100.0), portfolio=None)
    sides = sorted(o.side for o in quote.new_orders)
    assert sides == ["buy", "sell"]
    buy = next(o for o in quote.new_orders if o.side == "buy")
    sell = next(o for o in quote.new_orders if o.side == "sell")
    assert buy.price == pytest.approx(99.95)
    assert sell.price == pytest.approx(100.05)
    assert buy.quantity == 20
    assert sell.quantity == 20


def test_market_maker_cancel_replace() -> None:
    mm = MarketMakerAgent(agent_id="mm1", half_spread=0.05, quote_size=10)
    q1 = mm.act(_snap(tick=1, mid=100.0, traded_mid=100.0), portfolio=None)
    first_ids = sorted(o.order_id for o in q1.new_orders)
    assert q1.cancellations == []  # first tick: nothing to cancel
    q2 = mm.act(_snap(tick=2, mid=100.0, traded_mid=100.0), portfolio=None)
    assert sorted(q2.cancellations) == first_ids
    second_ids = sorted(o.order_id for o in q2.new_orders)
    assert set(second_ids).isdisjoint(set(first_ids))


# --------------------------------------------------------------------- user stub


def test_user_strategy_raises() -> None:
    agent = UserStrategyAgent()
    with pytest.raises(NotImplementedError):
        agent.act(_snap(tick=0), portfolio=None)


# --------------------------------------------------------------- reproducibility


def test_noise_agent_seed_is_stable_across_construction() -> None:
    """Two NoiseAgents with identical params must produce identical trade seqs.

    This guards against using ``hash()`` (which is randomized per process via
    PYTHONHASHSEED) in the agent's RNG seed. If this test ever fails, the YAML
    runner and the hardcoded runner will produce different fills for the same
    configuration.
    """
    a = NoiseAgent(agent_id="noise1", participation=1.0, max_qty=3,
                   seed_offset=42)
    b = NoiseAgent(agent_id="noise1", participation=1.0, max_qty=3,
                   seed_offset=42)
    # Compare raw RNG bit-generator state — no need to drive the full act loop.
    assert a._rng.bit_generator.state == b._rng.bit_generator.state


def test_noise_agent_seed_depends_on_agent_id() -> None:
    """Different agent_ids must give different RNG streams."""
    a = NoiseAgent(agent_id="noise1", seed_offset=0)
    b = NoiseAgent(agent_id="noise2", seed_offset=0)
    assert a._rng.bit_generator.state != b._rng.bit_generator.state


def test_noise_agent_seed_offset_changes_stream() -> None:
    """``seed_offset`` shifts the stream forward so a re-seeded run differs."""
    a = NoiseAgent(agent_id="n", seed_offset=1)
    b = NoiseAgent(agent_id="n", seed_offset=2)
    assert a._rng.bit_generator.state != b._rng.bit_generator.state