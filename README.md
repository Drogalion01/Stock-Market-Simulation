# stoxsim

A single-asset stock-market simulator in Python. A **lightweight L2 order
book**, a **heterogeneous agent roster** (market maker, noise, momentum,
mean-reversion, buy-and-hold, user-stub), and a **Streamlit dashboard** for
inspecting price, equity, fills, and portfolio metrics. 100% deterministic
given a seed.

Built as an exam artifact: every design choice that an examiner might
challenge is locked in [`docs/decisions.md`](docs/decisions.md).

---

## Quick start

```bash
# 1. Create a virtual env (Python ≥ 3.11)
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux

# 2. Install
pip install -e .[dev]

# 3. Run the canonical baseline (390 ticks, seed 42 → runs/baseline/)
python scripts/run_baseline.py

# 4. Open the dashboard
streamlit run app.py

# 5. Run the full test suite
pytest            # 64 tests

# 6. (One-time per clone) Wire up the pre-commit guard
git config core.hooksPath .githooks
```

The pre-commit hook blocks commits that stage large files or editor-cache
directories (`.puku/puku-embeddings.db` is 175 MB and will silently sneak
into commits otherwise — see [`.githooks/README.md`](.githooks/README.md)).

That's it. Pointing the dashboard at any `runs/<name>/` directory is enough
to inspect past runs.

---

## What it does

`stoxsim` simulates **one** tradeable asset over a series of discrete
"ticks" (one tick ≈ one minute). On every tick the price engine first
moves the **fundamental** mid via a GARCH(1,1) volatility process with
regime-switching drift and Merton-style jumps; then agents submit orders;
then the order book settles them and reports a **traded** mid. The
difference between fundamental and traded is the *impact band* — visible
in the Streamlit "Price" tab.

The agent roster:

| Agent | Role | Style |
|---|---|---|
| `MarketMakerAgent` | `mm` | Cancel-replace two-sided quoter around the traded mid (5-cent half-spread, 20 shares per side) |
| `NoiseAgent` | `noise1` | Random market-order taker (configurable participation, bounded qty) |
| `MomentumAgent` | `mom` | EMA of traded mid; trades in the direction of fast trend deviations |
| `MeanReversionAgent` | `rev` | Same EMA machinery, opposite side: fades deviations from a slower EMA |
| `BuyAndHoldAgent` | `b1` | Chunks buys to a target qty on the first few ticks, then halts |
| `UserStrategyAgent` | (stub) | Raises `NotImplementedError` — designed slot for your own logic |

All agents live under `agents/`. They are constructed once per run and
called once per tick; per-agent state (positions, EMAs, RNGs) is the
agent's responsibility, while cash + inventory live in
`portfolio/ledger.py`.

---

## Architecture

```
                 ┌────────────────────┐
                 │  sim/price_engine  │  GARCH + regime + jumps
                 └─────────┬──────────┘
                           │ fundamental_mid(t)
                           ▼
   ┌──────────────────────────────────────────────────────┐
   │                sim/market.py orchestrator            │
   │  per-tick:                                          │
   │    1. agents.act(snapshot, portfolio) → orders       │
   │    2. MM cancel-replace pinned at submission_index=0 │
   │    3. taker sub-list is per-tick shuffled & ordered  │
   │    4. order_book.settle_tick → fills                 │
   │    5. portfolio.apply_fill + record_pnl              │
   │    6. snapshot = TickSnapshot(...)                   │
   └──────────────┬───────────────────┬───────────────────┘
                  │                   │
        snapshots.parquet        fills.parquet
        + equity.parquet         + run_meta.json
                  │                   │
                  └──────────┬────────┘
                             ▼
                   ┌────────────────────┐
                   │       app.py       │  Streamlit, 4 tabs
                   └────────────────────┘
```

Package layout:

```
stoxsim/
├── sim/         # types, regime, jumps, price_engine, order_book, matching, market
├── agents/      # base, noise, momentum, mean_reversion, market_maker, buy_and_hold
├── portfolio/   # ledger, metrics
├── storage/     # results   (renamed from io/ to avoid stdlib collision)
├── scripts/     # run_baseline.py, run_from_config.py
├── config/      # baseline.yaml (and other run configs)
├── tests/       # 64 tests, one module per concern
└── docs/        # decisions.md  (locked design record)
```

### Locked conventions (see [`docs/decisions.md`](docs/decisions.md))

These are the choices a finance/quant examiner will probe. All are encoded
in the code and worth knowing before you re-derive anything:

- **Annualization.** Sharpe is computed on **daily** returns
  (last-tick-of-day-of-390-ticks convention), then scaled by √252.
  No hand-rolled minute/390 factors. (`portfolio/metrics.py`)
- **Within-tick matching.** Sequential FIFO by `submission_index` —
  produces genuine within-tick slippage. (`sim/market.py`)
- **MM cancel-replace.** Every tick the MM cancels its resting quotes and
  re-quotes. (`agents/market_maker.py`)
- **MM-first ordering.** MM always gets `submission_index = 0`; the
  taker sub-list is shuffled before submission indices are assigned.
  (`sim/market.py::_step_once`)
- **Time model.** One tick = one minute, one day = 390 ticks,
  one year = 252 × 390 = 98,340 ticks. (`docs/decisions.md`)
- **Lookahead-free.** Agents act on the close-of-`t-1` snapshot;
  trades from tick `t` are not visible to agents acting at tick `t`.
- **Determinism.** `NoiseAgent` seeds its RNG from a SHA-based stable
  hash of `agent_id` (not Python's built-in `hash()`, which is process-
  randomized via `PYTHONHASHSEED`). Same seed → same fill stream,
  byte-for-byte.

---

## Usage

### Run the canonical baseline

```bash
python scripts/run_baseline.py
# Writes runs/baseline/{snapshots,fills,equity}.parquet + run_meta.json
```

Override anything you want:

```bash
python scripts/run_baseline.py --ticks 5000 --seed 7 --out runs/exp1 --fmt csv
```

### Run from a YAML config

```bash
python scripts/run_from_config.py --config config/baseline.yaml
```

A YAML file has four sections:

```yaml
name: my_run              # label; becomes part of run_meta.json
seed: 42
ticks: 390
out: runs/baseline
fmt: parquet              # parquet | csv
market:
  s0: 100.0
  mu: 0.05
  sigma_base: 0.20
  tick_size: 0.01
  initial_book_levels: 10
  initial_book_base_size: 100
  initial_book_decay: 0.7
agents:
  - type: MarketMakerAgent        # class name from agents/
    params: { agent_id: mm }
  - type: NoiseAgent
    params: { agent_id: noise1, participation: 0.3, max_qty: 3, seed_offset: 42 }
  - type: MomentumAgent
    params: { agent_id: mom, half_life: 30, threshold: 0.001, trade_size: 2 }
  # ... see config/baseline.yaml for the full canonical roster
```

The runner auto-derives `agent_id` if you omit it (e.g., second
`NoiseAgent` → `noise1`). For `NoiseAgent`, the `seed_offset` kwarg is
**rewritten to the run seed** by the runner so that re-seeding via
`--seed` re-randomizes every noise agent consistently. The two runners
(`run_baseline.py` and `run_from_config.py`) produce identical outputs for
`config/baseline.yaml` at the same seed — verified by equivalence test
on `fills.parquet`.

### Open the dashboard

```bash
streamlit run app.py
```

Four tabs:

| Tab | What it shows |
|---|---|
| **Price** | Fundamental mid (GARCH+regime+jump path) and traded mid overlaid; regime shading (sideways/trending up/down); impact band = `fundamental − traded`. |
| **Equity** | Per-agent mark-to-market equity over time (per-tick, including the t=0 cash baseline). |
| **Metrics** | Sharpe (annualized), max drawdown, annualized volatility — each computed per-agent over the saved run. |
| **Fills** | Every fill in the run as a sortable table (tick, order_id, agent, counterparty, side, price, qty). |

The sidebar lets you pick any `runs/<name>/` directory and offers a
"Run fresh baseline" button that shells out to `scripts/run_baseline.py`.

### Run the tests

```bash
pytest                    # all 64 tests, ~20s
pytest tests/test_agents.py   # one module at a time
```

The test layout mirrors the package layout:
`test_price_engine.py`, `test_order_book.py`, `test_agents.py`,
`test_portfolio.py`, `test_market.py`, `test_results_io.py`,
`test_app.py`.

---

## Output schema

Every saved run writes four files:

```
runs/<name>/
├── snapshots.parquet    # one row per tick
├── fills.parquet        # one row per fill
├── equity.parquet       # long-format, one row per (tick, agent)
└── run_meta.json        # seed, n_ticks, agent list, MarketConfig fields
```

Schema details:

| File | Columns |
|---|---|
| `snapshots` | `tick, fundamental_mid, traded_mid, best_bid, best_ask, spread, regime, last_fill_count` |
| `fills` | `tick, order_id, agent_id, counterparty_id, side, price, quantity` |
| `equity` | `tick, agent_id, equity` (cash + position × last traded mid) |

`run_meta.json` is the run's "label" — the dashboard reads it to know
which seed, which agent roster, and which `MarketConfig` parameters
produced the saved files.

---

## Limitations and explicit non-goals

- **Single asset.** No multi-asset path; `sim/multi_asset.py` is a stub.
  See `docs/decisions.md` for the v2 plan.
- **Long-only cash.** No leverage, no shorting, no borrowing.
  `portfolio/shorting.py` is a stub. Sells when flat are clamped to no-op.
- **Minute-resolution ticks only.** No continuous-time event-driven loop.
- **No OHLCV loader.** The simulator generates prices internally rather
  than replaying historical bars.
- **Streamlit UI is for inspection, not backtesting.** Re-runs go through
  the CLI scripts; the dashboard only reads saved runs.
- **`UserStrategyAgent` is a stub.** Subclass and replace; see the
  docstring.

---

## Project status

64 tests passing in ~20 seconds. Hand-tested by running the canonical
baseline and inspecting the four tabs in the dashboard. See
`docs/decisions.md` for the complete list of locked choices that an
examiner might challenge.

```
$ pytest
..................................................................  [100%]
64 passed in 19.55s
```
