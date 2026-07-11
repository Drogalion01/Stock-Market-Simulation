"""scripts/run_from_config — YAML-driven runner.

Hydrates a ``MarketConfig`` + agent roster from a YAML file and saves the
resulting run via ``storage.results.save_run``.

This is the canonical "config-driven" entrypoint; ``scripts/run_baseline.py``
is a thin CLI that hard-codes the same defaults for quick smoke testing.
Both scripts produce identical results for ``config/baseline.yaml`` at the
same seed — verified by ``tests/test_run_from_config.py``.

Usage
-----
::

    python scripts/run_from_config.py --config config/baseline.yaml
    python scripts/run_from_config.py --config config/exp1.yaml --out runs/exp1

YAML schema
-----------
::

    name: <string>          # run label, used for run_meta.json
    seed: <int>             # RNG seed
    ticks: <int>            # number of simulated minutes
    out: <path>             # output directory
    fmt: parquet | csv
    market:
      s0, mu, sigma_base, tick_size,
      initial_book_levels, initial_book_base_size, initial_book_decay
    agents:
      - type: <ClassName>   # imported from `agents.<class_module>`
        params:
          ...               # forwarded to the agent's constructor
"""

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path
from typing import Any

import yaml

# Allow ``python scripts/run_from_config.py`` from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sim.market import Market, MarketConfig  # noqa: E402
from storage.results import save_run  # noqa: E402


# Class name -> (module, kwargs that hold a seed that should be overridden by the run seed).
_AGENT_REGISTRY: dict[str, tuple[str, tuple[str, ...]]] = {
    "MarketMakerAgent": ("market_maker", ()),
    "NoiseAgent": ("noise", ("seed_offset",)),
    "MomentumAgent": ("momentum", ()),
    "MeanReversionAgent": ("mean_reversion", ()),
    "BuyAndHoldAgent": ("buy_and_hold", ()),
    "UserStrategyAgent": ("user_strategy", ()),
}


def _build_agent(spec: dict[str, Any], run_seed: int, agent_index: int):
    """Construct one agent from a YAML spec.

    The ``type`` field names a class in the ``agents`` package; ``params``
    is forwarded to its constructor. ``agent_id`` is auto-derived from
    the class name and the agent's index in the YAML list (e.g. the second
    ``NoiseAgent`` gets ``noise1``) so the YAML stays focused on tunable
    parameters. If the class accepts a seed-bearing kwarg
    (``seed_offset`` for ``NoiseAgent``) it is rewritten to the run seed
    so the same YAML re-seeds consistently when the ``--seed`` flag changes.
    """
    cls_name = spec["type"]
    if cls_name not in _AGENT_REGISTRY:
        raise ValueError(f"Unknown agent type {cls_name!r}; known: {list(_AGENT_REGISTRY)}")
    module_name, seed_kwargs = _AGENT_REGISTRY[cls_name]
    module = importlib.import_module(f"agents.{module_name}")
    cls = getattr(module, cls_name)

    params: dict[str, Any] = dict(spec.get("params") or {})
    for kw in seed_kwargs:
        params[kw] = run_seed

    # If the YAML already specifies agent_id, keep it; otherwise derive.
    if "agent_id" not in params:
        # mm is the singleton market-maker; everything else gets "<class><n>".
        base = "mm" if cls_name == "MarketMakerAgent" else cls_name.replace("Agent", "").lower()
        params["agent_id"] = f"{base}{agent_index}"
    return cls(**params)


def _build_market_config(market_section: dict[str, Any] | None) -> MarketConfig:
    """Hydrate a ``MarketConfig`` from YAML; fall back to defaults."""
    if not market_section:
        return MarketConfig()
    return MarketConfig(**market_section)


def load_config(path: Path) -> dict[str, Any]:
    """Read a YAML run file; raise with a clean message on schema errors."""
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"{path} is not a YAML mapping at top level")
    required = {"seed", "ticks", "agents"}
    missing = required - set(data)
    if missing:
        raise ValueError(f"{path} missing required keys: {sorted(missing)}")
    if not isinstance(data["agents"], list) or not data["agents"]:
        raise ValueError(f"{path} `agents` must be a non-empty list")
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a stoxsim config file.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config.")
    parser.add_argument("--out", type=str, default=None, help="Override output dir.")
    parser.add_argument("--seed", type=int, default=None, help="Override seed.")
    parser.add_argument("--ticks", type=int, default=None, help="Override n_ticks.")
    args = parser.parse_args()

    config_path = Path(args.config)
    cfg = load_config(config_path)

    seed = int(args.seed if args.seed is not None else cfg["seed"])
    n_ticks = int(args.ticks if args.ticks is not None else cfg["ticks"])
    out_dir = Path(args.out if args.out is not None else cfg.get("out", f"runs/{cfg.get('name', 'run')}"))
    fmt = cfg.get("fmt", "parquet")

    agents = [_build_agent(spec, run_seed=seed, agent_index=i) for i, spec in enumerate(cfg["agents"])]
    market_cfg = _build_market_config(cfg.get("market"))
    market = Market(seed=seed, agents=agents, config=market_cfg)
    run = market.run(n_ticks=n_ticks)
    paths = save_run(run, out_dir, fmt=fmt, seed=seed, config=market_cfg)

    print(f"Saved run: name={cfg.get('name', 'run')!r} seed={seed} ticks={n_ticks}")
    for name, p in paths.items():
        print(f"  {name}: {p}")


if __name__ == "__main__":
    main()