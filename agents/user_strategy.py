"""agents/user_strategy — designed slot for the exam candidate's strategy.

Per ``docs/decisions.md`` (Out-of-scope for v1 stubs), this file is a
deliberately-non-functional placeholder. The orchestrator knows to skip
agents whose ``act`` raises NotImplementedError rather than crashing the
whole run, so the simulator can run with this stub in place. Swap in a real
strategy here as the v2 extension.
"""

from __future__ import annotations

from agents.base import Agent
from sim.types import Order, TickSnapshot


class UserStrategyAgent(Agent):
    """Designed-slot stub — replace with the exam candidate's strategy.

    Raises ``NotImplementedError`` on every ``act`` call. Orchestrators MUST
    catch this and continue the run.
    """

    agent_id: str = "user"

    def act(self, snapshot: TickSnapshot, portfolio) -> list[Order]:
        raise NotImplementedError(
            "UserStrategyAgent is a designed slot — implement act() to plug in "
            "your own strategy. The simulator will skip it until then."
        )
