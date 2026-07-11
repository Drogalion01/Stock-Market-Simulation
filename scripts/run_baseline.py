"""scripts/run_baseline — one-shot CLI to produce a saved run.

This is the **canonical entrypoint** for the Step 7 dashboard: the
``runs/baseline/`` directory this script writes is what the Streamlit app
reads on first load. Running it manually (``python scripts/run_baseline.py``)
guarantees a concrete artifact even when no previous run exists.

Why a script and not inline in ``app.py``
-----------------------------------------
Streamlit re-runs the whole file on every interaction; embedding a full
``Market.run`` call there would make the dashboard's first load slow and
non-deterministic in UI tests. Separating the producer (this script) from
the consumer (``app.py``) keeps the dashboard cheap to load and lets the
examiner re-run the simulation cleanly from the CLI.

Usage
-----
::

    python scripts/run_baseline.py
    python scripts/run_baseline.py --ticks 5000 --seed 7 --out runs/exp1

Default run is 390 ticks (one simulated trading day), seed 42, output
``runs/baseline/``. The dashboard picks up ``runs/baseline`` by default.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow ``python scripts/run_baseline.py`` from the repo root without
# installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents import (  # noqa: E402
    BuyAndHoldAgent,
    MarketMakerAgent,
    MeanReversionAgent,
    MomentumAgent,
    NoiseAgent,
)
from sim.market import Market, MarketConfig  # noqa: E402
from storage.results import save_run  # noqa: E402


def build_default_agents(seed: int) -> list:
    """The canonical five-agent roster used by the README and the dashboard.

    Each agent's ``seed_offset`` is the *run seed* so a single change to the
    CLI's ``--seed`` re-randomizes every agent consistently.
    """
    return [
        MarketMakerAgent(agent_id="mm"),
        NoiseAgent(agent_id="noise1", participation=0.3, max_qty=3, seed_offset=seed),
        MomentumAgent(agent_id="mom", half_life=30, threshold=0.001, trade_size=2),
        MeanReversionAgent(agent_id="rev", half_life=80, threshold=0.002, trade_size=2),
        BuyAndHoldAgent(agent_id="b1", target_qty=30, max_fill_per_tick=10),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a baseline simulation.")
    parser.add_argument("--ticks", type=int, default=390, help="Number of ticks (default: 390 = 1 trading day).")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed (default: 42).")
    parser.add_argument("--out", type=str, default="runs/baseline", help="Output directory (default: runs/baseline).")
    parser.add_argument("--fmt", choices=["parquet", "csv"], default="parquet")
    args = parser.parse_args()

    config = MarketConfig()
    market = Market(seed=args.seed, agents=build_default_agents(args.seed), config=config)
    run = market.run(n_ticks=args.ticks)

    paths = save_run(run, args.out, fmt=args.fmt, seed=args.seed, config=config)
    print(f"Saved run: seed={args.seed} ticks={args.ticks}")
    for name, p in paths.items():
        print(f"  {name}: {p}")


if __name__ == "__main__":
    main()