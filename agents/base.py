"""agents/base — Agent abstract base class.

Every concrete strategy in this package inherits from ``Agent`` and implements
``act``. Agents are **stateless across ticks** except for what is explicitly
stored on the instance (positions, internal indicators, RNG state). Position
tracking itself lives in ``portfolio/ledger.py``; agents read their state via
the ``portfolio`` argument passed into ``act``.

The orchestrator (``sim/market.py``) is responsible for:

- Calling ``act`` on each agent at the end of tick ``t-1`` to collect orders.
- Assigning ``submission_index`` to each order (agents MUST leave it as 0).
- Submitting the orders to the matcher and recording the resulting fills.

Agents MUST NOT mutate ``snapshot`` or ``portfolio`` directly; they only read.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from sim.types import Order, TickSnapshot


class Agent(ABC):
    """Abstract base class for all trading strategies.

    Subclasses must:

    - set ``self.agent_id`` (used as the counterparty / fill attribution key)
    - implement ``act(snapshot, portfolio) -> list[Order]``
    - optionally override ``on_fill(fill)`` for bookkeeping

    Agents are constructed once at simulation start and called once per tick.
    """

    agent_id: str  # set by subclass __init__

    @abstractmethod
    def act(self, snapshot: TickSnapshot, portfolio) -> list[Order]:
        """Return orders to submit at tick ``snapshot.tick``.

        Parameters
        ----------
        snapshot : TickSnapshot
            End-of-tick view: fundamental mid, traded mid, regime, last fills,
            top-of-book. Reading only.
        portfolio
            The agent's own ledger view (see ``portfolio/ledger.py``).
            Reading only from the agent's perspective.

        Returns
        -------
        list[Order]
            Zero or more orders. ``submission_index`` will be overwritten by
            the orchestrator before submission to the matcher.
        """

    def on_fill(self, fill) -> None:
        """Optional hook called after each fill involving this agent.

        Default implementation is a no-op. Subclasses can use this for
        bookkeeping (e.g. updating internal moving averages). The fill is
        also reflected in ``portfolio`` automatically by the ledger.
        """