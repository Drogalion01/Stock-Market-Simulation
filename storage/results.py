"""io/results — serialize a RunResult to disk for offline analysis.

A single ``save_run(run, out_dir, fmt=...)`` call writes three tabular files
matching the three Streamlit tabs (Step 7) plus a small ``run_meta.json``
capturing the run's seed, length, agent roster, and ``MarketConfig`` so the
dashboard can label the run.

Format
------
``fmt`` controls the file extension and writer:

- ``"parquet"`` (default): fast, typed, smaller. ``pyarrow`` is a hard
  dependency in ``pyproject.toml``, so this is always available.
- ``"csv"``: human-readable; parquet fallback when pyarrow is missing
  raises ``ImportError`` before any CSV path is taken.

Files written (under ``out_dir``)
--------------------------------
- ``snapshots.<ext>``  : one row per TickSnapshot. Columns: ``tick``,
  ``fundamental_mid``, ``traded_mid``, ``best_bid``, ``best_ask``,
  ``spread``, ``regime``, ``last_fill_count``.
- ``fills.<ext>``      : one row per Fill. Columns: ``tick``, ``order_id``,
  ``agent_id``, ``counterparty_id``, ``side``, ``price``, ``quantity``.
- ``equity.<ext>``     : long-format, one row per ``pnl_history`` entry
  across all agents. Columns: ``tick``, ``agent_id``, ``equity``.
- ``run_meta.json``    : ``{seed, n_ticks, n_snapshots, n_fills, agents,
  config: {s0, mu, sigma_base, tick_size, initial_book_levels,
  initial_book_base_size, initial_book_decay}}``.

Round-trip
----------
``load_run(out_dir)`` reconstructs the three DataFrames so the Step 7
dashboard can ``st.cache_data`` them on first read.

Notes
-----
- We deliberately write *derived* tabular projections, not pickled
  ``RunResult`` objects. This keeps the on-disk format reviewable in a
  text editor (CSV) or pandas (``parquet``) and decouples Streamlit from
  the in-memory pydantic models.
- The dashboard never needs to re-run the simulator; ``save_run`` is the
  bridge between Step 5 and Step 7.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Literal

import pandas as pd

from sim.market import MarketConfig, RunResult


Format = Literal["parquet", "csv"]


# --------------------------------------------------------------------- flatten


def snapshots_to_dataframe(run: RunResult) -> pd.DataFrame:
    """Flatten ``run.snapshots`` into one row per tick.

    ``last_fills`` is reduced to a count; the full per-fill detail lives in
    ``fills.parquet``. ``regime`` is rendered as its string value so it
    round-trips cleanly through CSV.
    """
    rows: list[dict] = []
    for s in run.snapshots:
        rows.append(
            {
                "tick": int(s.tick),
                "fundamental_mid": float(s.fundamental_mid),
                "traded_mid": (None if s.traded_mid is None else float(s.traded_mid)),
                "best_bid": (None if s.best_bid is None else float(s.best_bid)),
                "best_ask": (None if s.best_ask is None else float(s.best_ask)),
                "spread": (None if s.spread is None else float(s.spread)),
                "regime": s.regime.value,
                "last_fill_count": len(s.last_fills),
            }
        )
    return pd.DataFrame(rows)


def fills_to_dataframe(run: RunResult) -> pd.DataFrame:
    """Flatten ``run.fills`` into one row per fill."""
    rows: list[dict] = []
    for f in run.fills:
        rows.append(
            {
                "tick": int(f.tick),
                "order_id": f.order_id,
                "agent_id": f.agent_id,
                "counterparty_id": f.counterparty_id,
                "side": f.side,
                "price": float(f.price),
                "quantity": int(f.quantity),
            }
        )
    return pd.DataFrame(rows)


def equity_to_dataframe(run: RunResult) -> pd.DataFrame:
    """Long-format equity curve: one row per ``(agent_id, tick)``.

    Iterates every portfolio in ``run.portfolios`` and emits each entry of
    its ``pnl_history``. Empty portfolios (e.g. ``user`` stub) contribute
    zero rows — the dashboard skips them implicitly.
    """
    rows: list[dict] = []
    for agent_id, portfolio in run.portfolios.items():
        for tick, equity in portfolio.pnl_history:
            rows.append(
                {
                    "tick": int(tick),
                    "agent_id": agent_id,
                    "equity": float(equity),
                }
            )
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(["agent_id", "tick"], kind="mergesort").reset_index(drop=True)
    return df


# --------------------------------------------------------------------- save/load


def save_run(
    run: RunResult,
    out_dir: str | Path,
    *,
    fmt: Format = "parquet",
    seed: int | None = None,
    config: MarketConfig | None = None,
) -> dict[str, Path]:
    """Write ``run`` to ``out_dir``. Returns the paths written.

    Parameters
    ----------
    run : RunResult
        The output of ``Market.run(n_ticks=...)``.
    out_dir : str | Path
        Destination directory; created if it does not exist.
    fmt : {"parquet", "csv"}
        Output format for the three tabular files.
    seed : int | None
        Optional seed to record in ``run_meta.json``. The orchestrator does
        not currently embed it in ``RunResult``, so the caller passes it.
    config : MarketConfig | None
        Optional ``MarketConfig`` to record in ``run_meta.json``.

    Returns
    -------
    dict[str, Path]
        Mapping ``{"snapshots": ..., "fills": ..., "equity": ..., "meta": ...}``.
    """
    if fmt not in ("parquet", "csv"):
        raise ValueError(f"fmt must be 'parquet' or 'csv', got {fmt!r}")

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    snap_df = snapshots_to_dataframe(run)
    fills_df = fills_to_dataframe(run)
    eq_df = equity_to_dataframe(run)

    ext = "parquet" if fmt == "parquet" else "csv"
    snap_path = out / f"snapshots.{ext}"
    fills_path = out / f"fills.{ext}"
    eq_path = out / f"equity.{ext}"

    if fmt == "parquet":
        snap_df.to_parquet(snap_path, index=False)
        fills_df.to_parquet(fills_path, index=False)
        eq_df.to_parquet(eq_path, index=False)
    else:
        snap_df.to_csv(snap_path, index=False)
        fills_df.to_csv(fills_path, index=False)
        eq_df.to_csv(eq_path, index=False)

    meta = {
        "seed": (int(seed) if seed is not None else None),
        "n_ticks": int(run.snapshots[-1].tick) if run.snapshots else 0,
        "n_snapshots": len(run.snapshots),
        "n_fills": len(run.fills),
        "agents": sorted(run.portfolios.keys()),
        "config": asdict(config) if config is not None else None,
    }
    meta_path = out / "run_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True))

    return {
        "snapshots": snap_path,
        "fills": fills_path,
        "equity": eq_path,
        "meta": meta_path,
    }


def load_run(out_dir: str | Path, *, fmt: Format = "parquet") -> dict[str, pd.DataFrame | dict]:
    """Read a directory written by ``save_run`` back into DataFrames.

    Missing files are tolerated: a missing parquet/CSV file yields an
    empty DataFrame with the columns ``save_run`` would have written.
    This keeps the Streamlit dashboard from crashing on a freshly
    emptied ``runs/`` folder.

    Returns
    -------
    dict
        ``{"snapshots": DataFrame, "fills": DataFrame, "equity": DataFrame,
        "meta": dict}``. The meta dict is parsed JSON; missing optional
        fields (``seed``, ``config``) are ``None``.
    """
    if fmt not in ("parquet", "csv"):
        raise ValueError(f"fmt must be 'parquet' or 'csv', got {fmt!r}")

    out = Path(out_dir)
    ext = "parquet" if fmt == "parquet" else "csv"
    reader = pd.read_parquet if fmt == "parquet" else pd.read_csv

    expected_snap_cols = [
        "tick", "fundamental_mid", "traded_mid", "best_bid", "best_ask",
        "spread", "regime", "last_fill_count",
    ]
    expected_fill_cols = [
        "tick", "order_id", "agent_id", "counterparty_id", "side", "price", "quantity",
    ]
    expected_eq_cols = ["tick", "agent_id", "equity"]

    def _read_or_empty(name: str, columns: list[str]) -> pd.DataFrame:
        p = out / f"{name}.{ext}"
        if p.exists():
            return reader(p)
        return pd.DataFrame(columns=columns)

    snap = _read_or_empty("snapshots", expected_snap_cols)
    fills = _read_or_empty("fills", expected_fill_cols)
    eq = _read_or_empty("equity", expected_eq_cols)
    meta_path = out / "run_meta.json"
    meta: dict = {}
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())

    return {"snapshots": snap, "fills": fills, "equity": eq, "meta": meta}
