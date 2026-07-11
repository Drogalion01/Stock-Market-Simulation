# Locked design decisions

This file is the immutable record of decisions that were settled before any
code was scaffolded. If a future change contradicts an entry here, it must be
noted in `changelog.md` with a justification — silent overrides are not allowed.

## Matching mechanism inside a tick

**Decision:** Sequential FIFO matching by `submission_index` after the agents
have submitted their orders for the tick.

**Why:** Produces genuine within-tick slippage (a second market buy in the same
tick pays a worse price than the first), keeps a single uniform clearing price
out of the picture, and is consistent with the price-time priority test in
`tests/test_order_book.py`. The `submission_index` field on `Order` is the
authoritative ordering key — see `sim/types.py`.

## Market maker quote lifecycle

**Decision:** Cancel-replace every tick. The market maker cancels all of its
resting limit orders at the start of `act()` and submits fresh quotes against
the current snapshot.

**Why:** Keeps the book effectively stateless per tick except for resting
non-MM limit orders, simplifies reasoning, and makes the MM's inventory and
spread behavior easy to read in tests. Restated in `agents/market_maker.py`'s
docstring.

## Sharpe ratio annualization convention

**Decision:** Per-tick equity returns are resampled to **daily** returns
(last-tick-of-day convention: each day is mapped to its final simulated tick,
index 390 × day), then annualized by multiplying by √252.

**Why:** Matches the convention a finance examiner expects (annualized daily
Sharpe), avoids hand-rolled minute/390-factors, and is robust to the simulator
holding n_ticks that does not divide evenly into 252 trading days. The
convention is restated at the top of `portfolio/metrics.py`.

## Time model (tick semantics)

**Decision:** Each tick represents one simulated minute. A trading day is 390
ticks; a standard year is 252 × 390 = 98,340 ticks. Events within a tick are
processed atomically and the tick advances discretely — no wall-clock pacing,
no continuous event-driven loop.

## End-of-tick clearing

**Decision:** Agents observe the snapshot as of the close of tick `t-1`,
submit orders for tick `t`, then the order book settles them together and tick
`t` closes. This means a given tick's trades are never visible to the same
tick's agents — clean, deterministic, lookahead-free.

## Fundamental vs. traded price

**Decision:** The GBM+regime+jump path is the **fundamental mid**. The book
mid after settlement is the **traded mid**. Both are recorded each tick and
both are plotted together in the Streamlit "Price" tab so the impact band is
visible.

## Out-of-scope for v1 (stubs only)

- `agents/user_strategy.py` raises `NotImplementedError` — designed slot only.
- `sim/multi_asset.py` is a stub raising `NotImplementedError` — see phase 2.
- `portfolio/shorting.py` is a stub — v1 is **long-only cash**, no leverage,
  no borrowing. This is restated in `portfolio/ledger.py`'s docstring.
- `io/csv_loader.py` is not in the package; the OHLCV loader is documented as
  future work in `README.md`.

## Per-tick submission ordering inside a tick

**Decision:** Within a tick, the orchestrator collects orders from all agents
and submits them in this order:

1. The **market maker's** new quotes (after it cancels its prior resting
   orders) are pinned at `submission_index = 0`. Rationale: liquidity
   provision precedes liquidity consumption within a tick — takers must
   have something to take. If takers could submit before the MM's fresh
   quotes landed, we'd see spurious no-liquidity behavior every tick
   (takers hitting a temporarily empty book right after the MM's cancel),
   which would corrupt the slippage/impact story.
2. The **taker sub-list** (every non-MM agent: noise, momentum,
   mean-reversion, buy-and-hold, user-stub, …) is **shuffled each tick
   using the run's seeded `Generator`** before submission indices are
   assigned. Rationale: avoids one agent structurally front-running another
   over the whole run purely because of list order in the config file —
   a subtle, hard-to-explain artifact. Still fully deterministic given
   the seed.

The MM's cancel-replace cycle (decision 2) and this ordering rule together
mean: at the start of every tick the book is wiped of MM resting orders,
the MM re-quotes at `submission_index = 0`, then the (shuffled) taker
sub-list is assigned `submission_index = 1, 2, …` and submitted via
`settle_tick`.

## Per-tick equity recording

**Decision:** Every portfolio records its mark-to-market equity at the
traded mid **on every tick**, including the t=0 baseline built in
`Market.__init__`. The end-of-run `record_pnl` sweep that previously
existed at the bottom of `Market.run()` is gone.

**Why:** The Step 7 Streamlit equity tab needs a time-series, not a
single point. Per-tick recording is cheap (one float per portfolio per
tick), matches the convention a finance examiner expects, and lets the
dashboard render an immediate flat-line at `cash` before any trading
happens — the canonical "PnL before any alpha" look.

## Package rename: `io/` → `storage/`

**Decision:** The output-persistence package originally named `io/` was
renamed to `storage/`.

**Why:** CPython's standard library ships an `io` module; even with the
project root on `sys.path`, the import system finds `C:\Python313\Lib\io.py`
first and `from io.results import ...` resolves to the stdlib, not the
local package. This makes the package *unimportable* from tests without
manual `sys.path` hacks. Renaming is the only fix that keeps the public
package name short and conventionally Python; `storage/` describes what
the package actually does (persistence of `RunResult`), has no stdlib
collision, and forces a single rename (the package was not yet imported
by any other module).

## Deterministic per-agent seeding (`NoiseAgent`)

**Decision:** `NoiseAgent.__post_init__` derives its RNG seed from a
SHA-256-derived 64-bit digest of `agent_id` rather than Python's built-in
`hash()`. The helper `_stable_seed` lives at module top in
`agents/noise.py`.

**Why:** Python's `hash()` on strings is randomized per process via
`PYTHONHASHSEED` (security feature added in 3.3, controlled by the env var
and per-process secret). The original code, `hash(self.agent_id) & 0xFFFF
+ self.seed_offset`, therefore produced *different* RNG states in two
different processes even when `agent_id` and `seed_offset` were
identical — a silent reproducibility bug that only surfaced when a YAML
runner (`scripts/run_from_config.py`) and the hardcoded CLI
(`scripts/run_baseline.py`) were compared side-by-side at the same seed
(125 vs 117 fills). Replacing the seed with a SHA-based digest makes the
RNG state a pure function of `agent_id` + `seed_offset`, so the two
runners now agree byte-for-byte (verified: 135 == 135 fills, identical
`fills.parquet`). Three regression tests in `tests/test_agents.py`
assert stability, dependence on `agent_id`, and dependence on
`seed_offset`.
