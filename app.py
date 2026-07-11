"""app.py — Streamlit dashboard for stoxsim.

Reads parquet/CSV outputs written by ``storage.results.save_run``. The
default run directory is ``runs/baseline``; produce it once with::

    python scripts/run_baseline.py

Tabs
----
1. **Price** — fundamental mid vs traded mid with a shaded impact band;
   the regime is overlaid as a faint background color.
2. **Equity** — one curve per agent from ``equity.parquet``.
3. **Metrics** — Sharpe, annualized vol, max drawdown per agent.
4. **Fills** — fill price scatter colored by agent + a small summary table.

Sidebar
-------
- Pick a run directory (defaults to ``runs/baseline``).
- Show run metadata (seed, n_ticks, agents, config).
- A button to run a fresh simulation if none is on disk yet.

Implementation notes
--------------------
- All file reads are wrapped in ``st.cache_data`` keyed on the run path so
  re-renders are cheap.
- The dashboard never re-derives state from raw objects — every value
  shown comes from the on-disk parquet/CSV. This is the locked contract
  between Step 6 and Step 7.
- Plotly is the rendering backend throughout for consistency; Streamlit
  dataframes back the metric tables.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from portfolio.metrics import (
    annualized_vol,
    daily_returns_from_equity,
    max_drawdown,
    sharpe_ratio,
)
from storage.results import load_run, save_run


# --------------------------------------------------------------------- config

REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_RUN_DIR = REPO_ROOT / "runs" / "baseline"

REGIME_COLORS = {
    "bull": "rgba(46, 204, 113, 0.07)",     # green wash
    "sideways": "rgba(149, 165, 166, 0.07)", # grey wash
    "bear": "rgba(231, 76, 60, 0.07)",      # red wash
}

PLOTLY_TEMPLATE = "plotly_white"


# --------------------------------------------------------------------- caching


@st.cache_data(show_spinner=False)
def _load_run_cached(run_dir: str, fmt: str) -> dict:
    """Cached parquet/CSV load. Keyed on (run_dir, fmt) so re-renders are cheap."""
    return load_run(run_dir, fmt=fmt)


def _detect_fmt(run_dir: Path) -> str:
    """Pick parquet if any parquet file exists, else csv."""
    if any(run_dir.glob("*.parquet")):
        return "parquet"
    if any(run_dir.glob("*.csv")):
        return "csv"
    return "parquet"  # default; load_run tolerates empty dirs.


# --------------------------------------------------------------------- sidebar


def render_sidebar() -> tuple[Path, str]:
    st.sidebar.title("stoxsim")
    st.sidebar.caption("Single-asset market simulator — runs stored on disk")

    run_input = st.sidebar.text_input(
        "Run directory",
        value=str(DEFAULT_RUN_DIR.relative_to(REPO_ROOT)),
        help="Path relative to the repo root or absolute.",
    )
    run_dir = Path(run_input)
    if not run_dir.is_absolute():
        run_dir = (REPO_ROOT / run_dir).resolve()

    fmt = _detect_fmt(run_dir)

    if not run_dir.exists():
        st.sidebar.warning(f"`{run_dir}` does not exist. Run the producer first.")
    else:
        # Eager-load just the meta so the sidebar can show seed/agents without
        # pulling the full DataFrames into the sidebar widget tree.
        cached = _load_run_cached(str(run_dir), fmt)
        meta = cached.get("meta", {})
        if meta:
            st.sidebar.markdown("##### Run metadata")
            st.sidebar.json(meta, expanded=False)

    if st.sidebar.button("Run fresh baseline (390 ticks)"):
        with st.spinner("Running baseline simulation..."):
            cmd = [
                sys.executable,
                str(REPO_ROOT / "scripts" / "run_baseline.py"),
                "--ticks", "390",
                "--seed", "42",
                "--out", str(run_dir),
            ]
            result = subprocess.run(cmd, capture_output=True, text=True, cwd=str(REPO_ROOT))
            if result.returncode != 0:
                st.sidebar.error("Simulation failed:")
                st.sidebar.code(result.stderr, language="bash")
            else:
                st.sidebar.success("Simulation complete.")
                st.cache_data.clear()
                st.rerun()

    return run_dir, fmt


# --------------------------------------------------------------------- tabs


def render_price_tab(snapshots: pd.DataFrame) -> None:
    st.subheader("Price: fundamental mid vs traded mid")
    if snapshots.empty:
        st.info("No snapshots to plot.")
        return

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=snapshots["tick"], y=snapshots["fundamental_mid"],
        name="Fundamental mid", line=dict(color="#2c3e50", width=2),
        mode="lines",
    ))
    fig.add_trace(go.Scatter(
        x=snapshots["tick"], y=snapshots["traded_mid"],
        name="Traded mid", line=dict(color="#e67e22", width=1.5),
        mode="lines",
    ))
    # Shaded impact band between fundamental and traded.
    fig.add_trace(go.Scatter(
        x=pd.concat([snapshots["tick"], snapshots["tick"][::-1]]),
        y=pd.concat([snapshots["fundamental_mid"], snapshots["traded_mid"][::-1]]),
        fill="toself", fillcolor="rgba(230, 126, 34, 0.15)",
        line=dict(color="rgba(255,255,255,0)"),
        name="Impact band", hoverinfo="skip", showlegend=True,
    ))

    # Regime shading per run-length segment.
    if "regime" in snapshots.columns:
        prev_regime = None
        seg_start = 0
        for i, regime in enumerate(snapshots["regime"].tolist()):
            if regime != prev_regime:
                if prev_regime is not None and prev_regime in REGIME_COLORS:
                    fig.add_vrect(
                        x0=snapshots["tick"].iloc[seg_start],
                        x1=snapshots["tick"].iloc[i - 1],
                        fillcolor=REGIME_COLORS[prev_regime],
                        line_width=0,
                        layer="below",
                    )
                prev_regime = regime
                seg_start = i
        # Final segment.
        if prev_regime in REGIME_COLORS:
            fig.add_vrect(
                x0=snapshots["tick"].iloc[seg_start],
                x1=snapshots["tick"].iloc[-1],
                fillcolor=REGIME_COLORS[prev_regime],
                line_width=0,
                layer="below",
            )

    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        xaxis_title="Tick (simulated minute)",
        yaxis_title="Price",
        hovermode="x unified",
        height=520,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    st.plotly_chart(fig, use_container_width=True)

    # Quick regime distribution table.
    if "regime" in snapshots.columns:
        regime_counts = snapshots["regime"].value_counts().rename("ticks").to_frame()
        regime_counts["pct"] = (regime_counts["ticks"] / len(snapshots) * 100).round(1)
        st.markdown("**Regime distribution**")
        st.dataframe(regime_counts, use_container_width=True)


def render_equity_tab(equity: pd.DataFrame) -> None:
    st.subheader("Equity curves")
    if equity.empty:
        st.info("No equity data to plot.")
        return

    fig = px.line(
        equity, x="tick", y="equity", color="agent_id",
        template=PLOTLY_TEMPLATE, height=520,
        labels={"equity": "Equity ($)", "tick": "Tick", "agent_id": "Agent"},
    )
    fig.update_layout(hovermode="x unified", legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0))
    st.plotly_chart(fig, use_container_width=True)

    # Final equity per agent.
    last = equity.sort_values("tick").groupby("agent_id").tail(1).reset_index(drop=True)
    last = last.rename(columns={"equity": "final_equity"})
    last["pnl"] = (last["final_equity"] - 10_000.0).round(2)
    last["return_pct"] = (last["pnl"] / 10_000.0 * 100).round(2)
    st.markdown("**Final equity vs. starting cash ($10,000)**")
    st.dataframe(
        last[["agent_id", "final_equity", "pnl", "return_pct"]]
        .sort_values("final_equity", ascending=False),
        use_container_width=True,
    )


def _metrics_for_agent(equity_for_agent: pd.DataFrame, ticks_per_day: int = 390) -> dict:
    """Compute Sharpe / vol / max drawdown for a single agent's equity series."""
    pnl_history = list(zip(equity_for_agent["tick"].tolist(), equity_for_agent["equity"].tolist()))
    rets = daily_returns_from_equity(pnl_history, ticks_per_day=ticks_per_day)
    eq_arr = equity_for_agent["equity"].to_numpy()
    return {
        "sharpe": sharpe_ratio(rets),
        "annualized_vol": annualized_vol(rets),
        "max_drawdown": max_drawdown(eq_arr),
        "n_daily_returns": int(rets.size),
        "final_equity": float(eq_arr[-1]) if eq_arr.size else float("nan"),
    }


def render_metrics_tab(equity: pd.DataFrame, meta: dict) -> None:
    st.subheader("Performance metrics")
    if equity.empty:
        st.info("No equity data.")
        return

    rows = []
    for agent_id, grp in equity.groupby("agent_id"):
        m = _metrics_for_agent(grp.sort_values("tick"))
        rows.append({"agent_id": agent_id, **m})
    df = pd.DataFrame(rows).sort_values("sharpe", ascending=False)
    df["sharpe"] = df["sharpe"].round(3)
    df["annualized_vol"] = df["annualized_vol"].round(4)
    df["max_drawdown"] = df["max_drawdown"].round(4)
    df["final_equity"] = df["final_equity"].round(2)

    st.markdown("**Per-agent risk/return (annualized daily Sharpe)**")
    st.dataframe(df, use_container_width=True)

    # Show the convention used so the examiner can trust the numbers.
    n_ticks = int(meta.get("n_ticks", 0))
    if n_ticks:
        st.caption(
            f"Sharpe uses daily-resampled returns (last-tick-of-390 convention) × √252. "
            f"n_ticks={n_ticks} ⇒ trading days covered = {n_ticks // 390}."
        )


def render_fills_tab(fills: pd.DataFrame) -> None:
    st.subheader("Fills")
    if fills.empty:
        st.info("No fills.")
        return

    # Price scatter colored by agent.
    fig = px.scatter(
        fills, x="tick", y="price", color="agent_id",
        symbol="side", size="quantity",
        template=PLOTLY_TEMPLATE, height=520,
        labels={"price": "Fill price", "tick": "Tick", "agent_id": "Agent", "side": "Side"},
        hover_data=["quantity", "counterparty_id"],
    )
    fig.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0))
    st.plotly_chart(fig, use_container_width=True)

    # Per-agent fill summary table.
    summary = (
        fills.groupby("agent_id")
        .agg(n_fills=("order_id", "count"),
             qty=("quantity", "sum"),
             notional=("price", lambda s: float((s * fills.loc[s.index, "quantity"]).sum())),
             avg_price=("price", "mean"))
        .reset_index()
        .sort_values("notional", ascending=False)
    )
    summary["avg_price"] = summary["avg_price"].round(2)
    summary["notional"] = summary["notional"].round(2)
    st.markdown("**Per-agent fill summary**")
    st.dataframe(summary, use_container_width=True)


# --------------------------------------------------------------------- main


def main() -> None:
    st.set_page_config(page_title="stoxsim dashboard", layout="wide")
    run_dir, fmt = render_sidebar()

    if not run_dir.exists():
        st.warning(
            f"`{run_dir}` is empty. Run `python scripts/run_baseline.py` "
            "or click **Run fresh baseline** in the sidebar."
        )
        return

    data = _load_run_cached(str(run_dir), fmt)
    snapshots = data["snapshots"]
    fills = data["fills"]
    equity = data["equity"]
    meta = data.get("meta", {})

    tab_price, tab_equity, tab_metrics, tab_fills = st.tabs(
        ["Price", "Equity", "Metrics", "Fills"]
    )
    with tab_price:
        render_price_tab(snapshots)
    with tab_equity:
        render_equity_tab(equity)
    with tab_metrics:
        render_metrics_tab(equity, meta)
    with tab_fills:
        render_fills_tab(fills)


if __name__ == "__main__":
    main()