"""agents — heterogeneous trading strategies sharing a common interface.

The base class ``Agent`` defines ``act`` (and an optional ``on_fill`` hook).
All v1 strategies plus the user-slot stub live in this package.
"""

from __future__ import annotations

from agents.base import Agent
from agents.buy_and_hold import BuyAndHoldAgent
from agents.market_maker import MMQuote, MarketMakerAgent
from agents.mean_reversion import MeanReversionAgent
from agents.momentum import MomentumAgent
from agents.noise import NoiseAgent
from agents.user_strategy import UserStrategyAgent

__all__: list[str] = [
    "Agent",
    "BuyAndHoldAgent",
    "MarketMakerAgent",
    "MeanReversionAgent",
    "MomentumAgent",
    "MMQuote",
    "NoiseAgent",
    "UserStrategyAgent",
]