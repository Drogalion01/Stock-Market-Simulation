"""agents/noise — uninformed market-order trader.

The noise agent is the textbook flow that produces the realistic microstructure
features (round-trip trades, fill clustering) without moving the price on its
own in expectation. Each tick it:

- With probability ``participation``, decides to trade (else sits out).
- Picks a side (buy/sell) uniformly.
- Sends a small market order of a random integer size in
  ``[1, max_qty]``.

This is the canonical "uninformed" agent: it provides liquidity *taker* flow
on top of the market maker's resting quotes. Long-only cash — never holds
inventory across a forced close; sells when it holds nothing are blocked by
the ledger in step 4.
"""

from __future__ import annotations

from dataclasses import dataclass

from agents.base import Agent
from sim.types import Order, TickSnapshot


def _stable_seed(agent_id: str) -> int:
    """Deterministic 64-bit hash of ``agent_id`` for seeding per-instance RNGs.

    Python's built-in ``hash()`` is randomized across processes (PYTHONHASHSEED)
    which would make the same ``NoiseAgent`` instance produce different trade
    sequences depending on how the agent was constructed. We use a SHA-256
    digest here so that two processes constructing ``NoiseAgent(agent_id="x",
    seed_offset=s)`` always get the same RNG state — required for the YAML
    runner and the hardcoded runner to produce identical results.
    """
    import hashlib
    digest = hashlib.sha256(agent_id.encode("utf-8")).digest()[:8]
    return int.from_bytes(digest, byteorder="big", signed=False)


@dataclass
class NoiseAgent(Agent):
    """Random market-order trader with bounded per-tick size."""

    agent_id: str
    participation: float = 0.30  # probability of placing an order this tick
    max_qty: int = 5             # inclusive upper bound on order size
    seed_offset: int = 0         # deterministic per-instance seed offset

    def __post_init__(self) -> None:
        # Re-seed the agent-local RNG so two NoiseAgent instances are
        # independent even if instantiated in the same process. We use a
        # SHA-based stable hash of ``agent_id`` (see ``_stable_seed``) so the
        # seed does not vary across Python processes — required so the
        # hardcoded and YAML runners agree on identical fills.
        import numpy as np
        self._rng = np.random.default_rng(seed=_stable_seed(self.agent_id)
                                          + self.seed_offset)

    def act(self, snapshot: TickSnapshot, portfolio) -> list[Order]:
        # Sits out most ticks; participates with probability ``participation``.
        if self._rng.random() >= self.participation:
            return []
        side: str = "buy" if self._rng.random() < 0.5 else "sell"
        qty: int = int(self._rng.integers(1, self.max_qty + 1))
        order_id = f"{self.agent_id}_t{snapshot.tick}"
        # submission_index is set by the orchestrator; must be 0 here.
        return [Order(
            order_id=order_id,
            agent_id=self.agent_id,
            side=side,
            type="market",
            price=None,
            quantity=qty,
            submission_index=0,
        )]
