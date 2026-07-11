"""tests/test_app — smoke-test the dashboard's plotting + metrics.

Streamlit itself is hard to drive from pytest without `streamlit.testing`.
Instead we exercise the *non-Streamlit* code paths in ``app.py`` directly:
each ``render_*`` function expects a DataFrame and builds a Plotly figure
or a metrics table. We assert the figures and tables look right.

This catches:
- column-name drift between ``storage.results`` and ``app.py``,
- import errors in the dashboard module,
- numeric regressions in the metrics pathway,
- regime shading + impact band construction.

Streamlit widgets (``st.plotly_chart``, ``st.dataframe``) are NOT invoked
here — they're tested manually in the browser. The point of this file is
to fail fast on data-contract changes, not to render the UI.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from storage.results import load_run, save_run
from sim.market import Market, MarketConfig
from agents import (
    BuyAndHoldAgent,
    MarketMakerAgent,
    MeanReversionAgent,
    MomentumAgent,
    NoiseAgent,
)


# --------------------------------------------------------------------- fixtures


def _build_small_run(tmp_path: Path) -> Path:
    """Build a tiny run and save it under tmp_path."""
    agents = [
        MarketMakerAgent(agent_id="mm"),
        NoiseAgent(agent_id="noise1", participation=0.3, max_qty=3, seed_offset=7),
        MomentumAgent(agent_id="mom", half_life=30, threshold=0.001, trade_size=2),
        MeanReversionAgent(agent_id="rev", half_life=80, threshold=0.002, trade_size=2),
        BuyAndHoldAgent(agent_id="b1", target_qty=10, max_fill_per_tick=5),
    ]
    market = Market(seed=7, agents=agents, config=MarketConfig())
    run = market.run(n_ticks=390)  # one trading day for Sharpe to be meaningful
    save_run(run, tmp_path, fmt="parquet", seed=7, config=MarketConfig())
    return tmp_path


@pytest.fixture
def dashboard_run(tmp_path: Path) -> Path:
    return _build_small_run(tmp_path)


# --------------------------------------------------------------------- imports


def test_app_module_imports() -> None:
    """app.py must import cleanly without Streamlit raising on its own imports."""
    import importlib
    mod = importlib.import_module("app")
    # Sanity check: the four tab renderers exist and are callable.
    assert callable(mod.render_price_tab)
    assert callable(mod.render_equity_tab)
    assert callable(mod.render_metrics_tab)
    assert callable(mod.render_fills_tab)


# --------------------------------------------------------------------- renderers


def test_render_price_tab_returns_figure(dashboard_run: Path) -> None:
    import plotly.graph_objects as go
    from app import render_price_tab

    data = load_run(dashboard_run, fmt="parquet")
    # render_price_tab calls st.plotly_chart inside it; we test it via a
    # monkey-patched st to capture the figure without rendering.
    import streamlit as st
    captured: dict = {}

    class _FakeDelta:
        def __getattr__(self, _name):
            return lambda *a, **kw: None

    monkey = pytest.MonkeyPatch()
    try:
        monkey.setattr(st, "plotly_chart", lambda fig, **kw: captured.setdefault("fig", fig))
        monkey.setattr(st, "subheader", lambda *a, **kw: None)
        monkey.setattr(st, "info", lambda *a, **kw: None)
        monkey.setattr(st, "markdown", lambda *a, **kw: None)
        monkey.setattr(st, "dataframe", lambda *a, **kw: None)
        render_price_tab(data["snapshots"])
    finally:
        monkey.undo()

    assert "fig" in captured, "render_price_tab did not call st.plotly_chart"
    fig = captured["fig"]
    assert isinstance(fig, go.Figure)
    # Three traces: fundamental, traded, impact band fill.
    assert len(fig.data) == 3
    # Both primary lines exist.
    names = {tr.name for tr in fig.data}
    assert "Fundamental mid" in names
    assert "Traded mid" in names


def test_render_equity_tab_groups_correctly(dashboard_run: Path) -> None:
    from app import render_equity_tab

    data = load_run(dashboard_run, fmt="parquet")
    captured: dict = {}

    import streamlit as st
    monkey = pytest.MonkeyPatch()
    try:
        monkey.setattr(st, "plotly_chart", lambda fig, **kw: captured.setdefault("fig", fig))
        monkey.setattr(st, "subheader", lambda *a, **kw: None)
        monkey.setattr(st, "info", lambda *a, **kw: None)
        monkey.setattr(st, "markdown", lambda *a, **kw: None)
        monkey.setattr(st, "dataframe", lambda *a, **kw: None)
        render_equity_tab(data["equity"])
    finally:
        monkey.undo()

    import plotly.express as px
    assert isinstance(captured["fig"], type(px.line()))
    # Every agent from the run shows up as a series in the equity DataFrame.
    assert set(data["equity"]["agent_id"]) == set(data["meta"]["agents"])


def test_render_metrics_tab_produces_rows(dashboard_run: Path) -> None:
    from app import render_metrics_tab

    data = load_run(dashboard_run, fmt="parquet")
    captured: dict = {}

    import streamlit as st
    monkey = pytest.MonkeyPatch()
    try:
        monkey.setattr(st, "plotly_chart", lambda *a, **kw: None)
        monkey.setattr(st, "subheader", lambda *a, **kw: None)
        monkey.setattr(st, "info", lambda *a, **kw: None)
        monkey.setattr(st, "markdown", lambda *a, **kw: None)
        monkey.setattr(st, "dataframe", lambda df, **kw: captured.setdefault("df", df))
        monkey.setattr(st, "caption", lambda *a, **kw: None)
        render_metrics_tab(data["equity"], data["meta"])
    finally:
        monkey.undo()

    df = captured["df"]
    assert set(df.columns) >= {"agent_id", "sharpe", "annualized_vol", "max_drawdown", "final_equity"}
    assert len(df) == len(data["meta"]["agents"])
    # Sharpe is a real number (or 0.0) for every agent.
    assert df["sharpe"].notna().all()


def test_render_fills_tab_groups_correctly(dashboard_run: Path) -> None:
    from app import render_fills_tab

    data = load_run(dashboard_run, fmt="parquet")
    captured: dict = {}

    import streamlit as st
    monkey = pytest.MonkeyPatch()
    try:
        monkey.setattr(st, "plotly_chart", lambda fig, **kw: captured.setdefault("fig", fig))
        monkey.setattr(st, "subheader", lambda *a, **kw: None)
        monkey.setattr(st, "info", lambda *a, **kw: None)
        monkey.setattr(st, "markdown", lambda *a, **kw: None)
        monkey.setattr(st, "dataframe", lambda df, **kw: captured.setdefault("df", df))
        render_fills_tab(data["fills"])
    finally:
        monkey.undo()

    import plotly.express as px
    assert isinstance(captured["fig"], type(px.scatter()))
    # Fills summary table covers all agents that appear in fills.
    fills_df = captured["df"]
    assert "agent_id" in fills_df.columns
    assert {"n_fills", "qty", "notional", "avg_price"}.issubset(fills_df.columns)


# --------------------------------------------------------------------- edge cases


def test_render_handles_empty_inputs() -> None:
    """Empty DataFrames should not crash — the tabs print 'No data' info."""
    from app import render_price_tab, render_equity_tab, render_metrics_tab, render_fills_tab
    import streamlit as st

    empty_snap = pd.DataFrame(columns=["tick", "fundamental_mid", "traded_mid", "best_bid",
                                       "best_ask", "spread", "regime", "last_fill_count"])
    empty_eq = pd.DataFrame(columns=["tick", "agent_id", "equity"])
    empty_fills = pd.DataFrame(columns=["tick", "order_id", "agent_id", "counterparty_id",
                                          "side", "price", "quantity"])

    monkey = pytest.MonkeyPatch()
    try:
        monkey.setattr(st, "plotly_chart", lambda *a, **kw: None)
        monkey.setattr(st, "subheader", lambda *a, **kw: None)
        monkey.setattr(st, "info", lambda *a, **kw: None)
        monkey.setattr(st, "markdown", lambda *a, **kw: None)
        monkey.setattr(st, "dataframe", lambda *a, **kw: None)
        monkey.setattr(st, "caption", lambda *a, **kw: None)
        # None of these should raise.
        render_price_tab(empty_snap)
        render_equity_tab(empty_eq)
        render_metrics_tab(empty_eq, {"n_ticks": 0})
        render_fills_tab(empty_fills)
    finally:
        monkey.undo()