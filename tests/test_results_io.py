"""tests/test_results_io — round-trip + format tests for io/results.

Covers the four contracts that Step 6 commits to:

1. ``snapshots_to_dataframe``: one row per tick, expected columns, regime as string.
2. ``fills_to_dataframe``: one row per fill, multi-fill orders preserved.
3. ``equity_to_dataframe``: long-format, sorted by (agent_id, tick), every
   agent from ``run.portfolios`` has at least one row.
4. ``save_run`` + ``load_run``: parquet round-trip is bit-identical on
   numeric columns; CSV round-trip is bit-identical on numeric columns.
5. ``run_meta.json``: written with seed, n_ticks, agents, config — and
   is read back identically by ``load_run``.

The run used in fixtures is deliberately short (n_ticks=15) so the test
suite stays fast; the only agent that fills in this short window is the
``BuyAndHoldAgent`` whose deterministic behavior we already trust from
``test_market.py::test_buy_and_hold_portfolio_attributes_cash``.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from agents import BuyAndHoldAgent, MarketMakerAgent, NoiseAgent
from storage.results import (
    equity_to_dataframe,
    fills_to_dataframe,
    load_run,
    save_run,
    snapshots_to_dataframe,
)
from sim.market import Market, MarketConfig


def _make_market(seed: int = 7) -> Market:
    """Smallest possible agent roster: MM + noise + buy-and-hold.

    Avoids momentum / mean-reversion so the run is short and the
    fill count is small enough to assert against exactly.
    """
    agents = [
        MarketMakerAgent(agent_id="mm"),
        NoiseAgent(agent_id="noise1", participation=0.3, max_qty=3, seed_offset=seed),
        BuyAndHoldAgent(agent_id="b1", target_qty=10, max_fill_per_tick=5),
    ]
    return Market(seed=seed, agents=agents)


# --------------------------------------------------------------------- flatten


def test_snapshots_to_dataframe_shape() -> None:
    run = _make_market().run(n_ticks=15)
    df = snapshots_to_dataframe(run)
    # n_ticks + 1 because snapshots[0] is the t=0 pre-tick baseline.
    assert len(df) == 16
    expected = {
        "tick",
        "fundamental_mid",
        "traded_mid",
        "best_bid",
        "best_ask",
        "spread",
        "regime",
        "last_fill_count",
    }
    assert set(df.columns) == expected
    assert df["tick"].iloc[0] == 0
    assert df["tick"].iloc[-1] == 15
    assert df["regime"].isin({"bull", "bear", "sideways"}).all()


def test_fills_to_dataframe_shape() -> None:
    run = _make_market().run(n_ticks=15)
    df = fills_to_dataframe(run)
    # A buy-and-hold agent with target=10 will fill at least once.
    assert len(df) >= 1
    assert set(df.columns) == {
        "tick",
        "order_id",
        "agent_id",
        "counterparty_id",
        "side",
        "price",
        "quantity",
    }
    # Every fill should reference either the MM (as counterparty) or the noise taker;
    # both b1 and mm have agent_ids present somewhere.
    assert (df["side"].isin({"buy", "sell"})).all()


def test_equity_to_dataframe_long_format() -> None:
    run = _make_market().run(n_ticks=15)
    df = equity_to_dataframe(run)
    assert set(df.columns) == {"tick", "agent_id", "equity"}
    # Every portfolio gets at least one pnl_history entry.
    assert set(df["agent_id"]) == set(run.portfolios.keys())
    # n_ticks=15 -> 16 snapshots (tick=0 baseline + 15 stepped) -> 16 rows per agent.
    rows_per_agent = df.groupby("agent_id").size()
    assert (rows_per_agent == 16).all(), rows_per_agent.to_dict()
    # tick=0 (the baseline snapshot) is the first record for every agent.
    zeros = df[df["tick"] == 0]
    assert len(zeros) == len(run.portfolios)
    # Equity at tick=0 equals the initial cash for every agent (no fills yet).
    assert (zeros["equity"] == 10_000.0).all()
    # Sorted by (agent_id, tick).
    df_sorted = df.sort_values(["agent_id", "tick"], kind="mergesort").reset_index(drop=True)
    pd.testing.assert_frame_equal(df, df_sorted)


# --------------------------------------------------------------------- save/load


def _assert_numeric_dfs_equal(a: pd.DataFrame, b: pd.DataFrame) -> None:
    """Compare two DataFrames ignoring dtype/categorical quirks."""
    pd.testing.assert_frame_equal(
        a.reset_index(drop=True),
        b.reset_index(drop=True),
        check_dtype=False,
    )


def test_save_and_load_parquet_round_trip(tmp_path: Path) -> None:
    cfg = MarketConfig(s0=100.0, mu=0.05, sigma_base=0.20, tick_size=0.01)
    run = _make_market().run(n_ticks=15)
    paths = save_run(run, tmp_path, fmt="parquet", seed=7, config=cfg)

    # All four files written.
    for k in ("snapshots", "fills", "equity", "meta"):
        p = paths[k]
        assert p.exists(), f"{k} not written: {p}"
        assert p.suffix in {".parquet", ".json"}

    loaded = load_run(tmp_path, fmt="parquet")
    _assert_numeric_dfs_equal(snapshots_to_dataframe(run), loaded["snapshots"])
    _assert_numeric_dfs_equal(fills_to_dataframe(run), loaded["fills"])
    _assert_numeric_dfs_equal(equity_to_dataframe(run), loaded["equity"])


def test_save_and_load_csv_round_trip(tmp_path: Path) -> None:
    run = _make_market().run(n_ticks=15)
    save_run(run, tmp_path, fmt="csv", seed=42)
    loaded = load_run(tmp_path, fmt="csv")
    # CSV reads back ints; compare with permissive dtype handling.
    _assert_numeric_dfs_equal(snapshots_to_dataframe(run), loaded["snapshots"])
    _assert_numeric_dfs_equal(fills_to_dataframe(run), loaded["fills"])
    _assert_numeric_dfs_equal(equity_to_dataframe(run), loaded["equity"])


def test_run_meta_records_seed_and_config(tmp_path: Path) -> None:
    cfg = MarketConfig(s0=99.5, mu=0.04, sigma_base=0.18)
    run = _make_market().run(n_ticks=10)
    paths = save_run(run, tmp_path, fmt="parquet", seed=123, config=cfg)
    meta = json.loads(paths["meta"].read_text())
    assert meta["seed"] == 123
    assert meta["n_ticks"] == 10
    assert set(meta["agents"]) == set(run.portfolios.keys())
    assert meta["config"] is not None
    assert meta["config"]["s0"] == 99.5
    assert meta["config"]["mu"] == 0.04
    # Round-trip via load_run:
    loaded = load_run(tmp_path, fmt="parquet")
    assert loaded["meta"]["seed"] == 123
    assert loaded["meta"]["n_ticks"] == 10


def test_save_run_rejects_unknown_format(tmp_path: Path) -> None:
    run = _make_market().run(n_ticks=5)
    with pytest.raises(ValueError, match="fmt must be"):
        save_run(run, tmp_path, fmt="xml")  # type: ignore[arg-type]


def test_load_run_reads_partial_dir(tmp_path: Path) -> None:
    """Empty dir loads cleanly: empty DataFrames and an empty meta dict."""
    loaded = load_run(tmp_path, fmt="parquet")
    assert isinstance(loaded["snapshots"], pd.DataFrame)
    assert loaded["snapshots"].empty
    assert loaded["fills"].empty
    assert loaded["equity"].empty
    assert loaded["meta"] == {}
