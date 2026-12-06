# Global Markets Terminal — Architecture and reading guide

A personal cross-asset market dashboard in Python (Streamlit, pandas, Plotly, DuckDB). It uses only free and official data sources.
This guide describes the code **as it is now** and suggests an order for reading it.

How to read a file: each one starts with a description (what it does, who uses it), is split into numbered
`# ===` sections (and lettered PARTs in the larger files), and explains its logic line by line with `#` comments.

---

## 1. Project structure

```
Global Market Terminal/
├── app.py                         Entry point: page config, navigation, sidebar (start reading here)
├── views/                         One file per dashboard page (Streamlit scripts)
│   ├── market_overview.py         Market Overview
│   ├── equity_markets.py          Equity Markets
│   ├── single_stock.py            Single Stock Analysis
│   ├── fixed_income.py            Fixed Income & Rates
│   ├── fx_markets.py              FX Markets (Overview + Drivers tabs)
│   ├── commodities.py             Commodities
│   ├── macro.py                   Macroeconomics
│   └── economic_calendar.py       Economic Calendar
├── terminal/                      The engine used by the pages (10 files)
│   ├── config.py                  Settings (.env), data freshness rules, logging, date format
│   ├── catalog.py                 Every instrument, stock universe, economic series and yield curve
│   ├── data_sources.py            Download and parse raw data (never stores anything):
│   │                                A shared HTTP client · B Yahoo · C official statistics · D RSS + calendars
│   ├── data_updates.py            What to download and when: incremental updates, validation, background jobs
│   ├── storage.py                 Local DuckDB database (data/terminal.duckdb): schema, reads, writes
│   ├── market_data.py             What the pages call: ensure_*() + cached reads + the snapshot table
│   ├── analytics.py               Pure financial maths (no downloads, no display):
│   │                                A returns & risk · B yield curves · C currencies · D macro readings
│   ├── briefings.py               Rule-based "Market Briefing" paragraphs
│   ├── charts.py                  A colours, CSS & Plotly templates · B chart builders
│   └── ui.py                      Streamlit components: cards, tables, selectors, analytics workspace, briefing box
├── tests/                         Automated tests: test_analytics.py, test_data_pipeline.py, test_pages.py
├── data/                          Database and logs (created at first run, not in git)
├── .streamlit/config.toml         Streamlit dark and light themes
└── pyproject.toml, uv.lock        Dependencies (managed with uv)
```

**Where to find…**

| Topic | File |
|---|---|
| The Streamlit application | `app.py` (navigation), `views/*.py` (pages) |
| Market data extraction | `terminal/data_sources.py` |
| Data storage and caching | `terminal/storage.py` (disk), `terminal/market_data.py` (in-memory cache) |
| Incremental updates | `terminal/data_updates.py` |
| Financial calculations | `terminal/analytics.py` (+ the snapshot table in `market_data.py`) |
| Chart creation | `terminal/charts.py` |
| Equity analysis | `views/equity_markets.py`, `views/single_stock.py`, `market_data.stock_metrics` |
| Fixed income and rates | `views/fixed_income.py`, `terminal/analytics.py` (part B) |
| FX analysis | `views/fx_markets.py`, `terminal/analytics.py` (part C) |
| Commodity analysis | `views/commodities.py` |
| Market briefings | `terminal/briefings.py` (rules), `ui.market_briefing` (display) |
| Configuration | `terminal/config.py`, `.env`, `.streamlit/config.toml` |

---

## 2. How the modules depend on each other

```
            app.py ──► views/*.py  (pages)
                           │
          ┌────────────────┼──────────────────────────────┐
          ▼                ▼                              ▼
       ui.py ──► charts.py                     briefings.py
          │                                               │
          ▼                                               ▼
     market_data.py  ◄────────────────────────────────────┘
      │        │
      │        └──► analytics.py  (pure maths)
      ▼
 data_updates.py ──► data_sources.py  (internet)
      │
      ▼
  storage.py  (DuckDB file)        catalog.py, config.py: used everywhere
```

The rules that keep the code readable:
* Pages never download anything themselves. They call `market_data.ensure_*()`, then read from it.
* `data_sources.py` only downloads and parses. It never writes to the database.
* `analytics.py` only computes. It does no I/O and has no Streamlit code, so it is easy to test.
* Every instrument and series is declared once, in `catalog.py`. Pages use internal ids (`"SPX"`, `"US_CPI"`), never provider tickers.

---

## 3. Data flow: from the internet to the screen

```
Yahoo / FRED / ECB / SNB / ONS / ...           (internet)
      │  data_sources.py: download + parse into pandas
      ▼
data_updates.py: validate -> upsert -> record in series_meta
      │
      ▼
storage.py: data/terminal.duckdb               (permanent, on disk)
      │
      ▼
market_data.py: @st.cache_data reads           (in memory, keyed by data_version)
      │  + analytics.py calculations (snapshot table, returns, volatility ...)
      ▼
views/*.py + ui.py + charts.py                 (the page in the browser)
```

**Step by step, when you open a page**
1. The page calls `market_data.ensure_prices(ids)` (or `ensure_econ`, `ensure_curves` …).
   * If an id has never been downloaded, `data_updates.sync_prices` downloads it now and a progress bar is shown.
   * If it is stored but stale (older than its freshness rule in `config.FreshnessPolicy`), a background thread refreshes it. The page does not wait.
   * If it was checked less than 2 minutes ago in this browser tab, nothing is checked at all.
2. The page reads data with `market_data.series()`, `snapshot()`, `econ_display()`, `curve_wide()` …. These functions are cached in memory with `@st.cache_data`.
3. `ui.py` and `charts.py` display the result.
4. When a background download finishes and has stored new data, the sidebar fragment in `app.py` reruns the page, which then shows the new numbers.

**Incremental updates** (`data_updates.py`)
* A new series is downloaded in full once. After that, only the period from (last stored date − 7 days) onwards is downloaded.
* The 7-day overlap does three things. It replaces the last, possibly incomplete, bar. It absorbs corrections from the provider. It detects corporate actions: if stored closes changed, that series is downloaded again in full.
* Economic series use a longer overlap (up to 5 years) because agencies revise past figures. Revisions are logged in `econ_revisions`.
* Writes use `INSERT OR REPLACE` on primary keys, so re-downloading the same dates never creates duplicates.

**Caching in three layers**

| Layer | Where | Lifetime | Invalidated by |
|---|---|---|---|
| DuckDB file | `data/terminal.duckdb` | permanent | new downloads (upserts) |
| `@st.cache_data` | `market_data.py` | until data change (+ TTL 1 h) | `data_version()` changes |
| `st.session_state` | per browser tab | the session | throttles the freshness checks |

`data_version()` is a fingerprint of the database: latest successful update + number of datasets. Every cached read receives it as an argument. When new data are stored the fingerprint changes, so Streamlit recomputes. The cache never has to be cleared by hand.

**Performance measures** (December 2026)
* Heavy libraries (scipy, yfinance) are imported only when used.
* The snapshot table is computed once for all instruments and shared by all pages and sessions.
* A warm-up thread fills the caches right after the server starts.

---

## 4. Where the financial calculations live

| Concept | Function (file) |
|---|---|
| Change over 1D/1W/1M/3M/6M/YTD/1Y (% or bp) | `market_data._snapshot_row`, `analytics.horizon_change` |
| Base-100 normalisation | `analytics.normalise` |
| Annualised (realised) volatility, rolling, EWMA | `analytics.annualised_volatility`, `rolling_volatility`, `ewma_volatility` |
| Drawdown, max drawdown | `analytics.drawdown_series`, `drawdown_details` |
| CAGR, Sharpe, Sortino, Calmar | `analytics.annualised_return`, `sharpe_ratio`, `sortino_ratio`, `calmar_ratio` |
| VaR (historical, parametric), Expected Shortfall | `analytics.historical_var`, `parametric_var`, `expected_shortfall` |
| Correlation of returns, beta | `analytics.to_changes`, `correlation_matrix`, `beta` |
| z-score / unusual move | `market_data._snapshot_row` (move_z), `analytics.zscore_last` |
| RSI, momentum 12-1 | `analytics.rsi`, `momentum_score` |
| Yield-curve spreads, inversions, bull/bear steepening | `analytics.curve_spread_bp`, `inversion_periods`, `classify_curve_move` |
| FX conventions, currency strength, cross changes | `analytics.usd_value_frame`, `currency_changes`, `inverse_return` |
| FX vs yield differential, divergences | `analytics.divergence_flags` (+ `views/fx_markets.py`) |
| Futures curve, contango/backwardation, roll yield | `views/commodities.py` (Futures curve section) |
| Inflation y/y from CPI index, payroll changes | `market_data.econ_display` |
| Real policy rate, macro readings | `analytics.py` (part D), `views/macro.py` |

---

## 5. Charts and user interface

* `charts.py` builds every Plotly figure: lines, heatmaps, treemaps, ranked bars, histograms and yield curves. It applies the theme, unified hover, the dd mmm yyyy date format and min/max downsampling of long histories.
* `ui.py` holds the Streamlit building blocks: page header, section titles, selectors, quote cards, performance tables, stat tiles and the analytics workspace (`multi_asset_analytics`). It also holds the Market Briefing box.
* `charts.py` (part A) holds the dark and light palettes. Green/red is used only for price returns; yields and volatility use neutral colours.
* Sections inside a page are chosen with `ui.view_selector` (segmented control), not `st.tabs`. Only the selected section's code runs.

---

## 6. Market Briefings

The briefing is the short paragraph at the top of Overview, Equities, Rates, FX, Commodities and Macro. It is produced in `terminal/briefings.py` by explicit rules. There is no AI involved.
* Each sentence is emitted only if its inputs exist, are recent and the signal is material.
* "Significance" = move ÷ (1-month annualised volatility × √(days/252)).
* Interpretation is written in italics. Headlines are never used as explanations.
* The text is cached in the database with a fingerprint of its inputs. It is regenerated only when an input changes, after 3 hours, or when the user clicks the refresh icon.

---

## 7. Suggested reading order

1. **`app.py`**: how Streamlit runs the app, navigation, the sidebar.
2. **`views/market_overview.py`**: a typical page: `ensure_prices` → `snapshot` → `ui.cards`.
3. **`terminal/market_data.py`**: `ensure_*`, caching with `data_version`, and `_snapshot_row` (the core calculations).
4. **`terminal/analytics.py`** part A: returns, volatility, drawdowns, Sharpe, VaR, correlation.
5. **`terminal/catalog.py`**: how instruments and series are described.
6. **`terminal/data_updates.py`**: incremental updates, overlap window, validation, background jobs.
7. **`terminal/storage.py`**: the database, primary keys, `INSERT OR REPLACE`, `data_version`.
8. **`terminal/data_sources.py`**: how raw data are downloaded and parsed (part A first, then B and C).
9. **`views/fx_markets.py`** with **`analytics.py`** part C: FX conventions and rate differentials.
10. **`views/fixed_income.py`** with **`analytics.py`** part B: curves, spreads, bull/bear moves.
11. **`views/commodities.py`**: futures curve and market drivers.
12. **`views/macro.py`** with **`analytics.py`** part D, then **`terminal/briefings.py`**.
13. **`terminal/ui.py`** and **`charts.py`**: how things are displayed.

---

## 8. What to master

**Technical concepts**
* **Streamlit rerun model.** The page script reruns on every click. This is why caching, `st.session_state` and segmented controls are needed.
* **Three caching layers** and `data_version` as the cache key, which explains why cached data are never stale.
* **Incremental updates.** Overlap window, corporate-action detection, revision logging, freshness policies.
* **Upserts on primary keys.** No duplicates; provider corrections are absorbed.
* **Background threads.** The page never waits for a refresh; a single job runs per key.
* **Failure isolation.** `ProviderError`, degraded mode on stored data, N/A instead of invented numbers.
* **Registry pattern.** Internal ids are mapped to provider symbols; proxies are labelled.

**Financial concepts (with the functions to show)**
* **Simple vs log returns; yields in basis points, not returns.** `horizon_change`, `_snapshot_row`.
* **Annualised volatility and the square-root-of-time rule.** `annualised_volatility`, `ewma_volatility`.
* **Drawdowns, Sharpe/Sortino, VaR vs Expected Shortfall.** `analytics.py` part A.
* **Correlations computed on returns, never on levels; inner joins with no forward-filled returns.** `to_changes`.
* **Yield curve slope, inversion, bull/bear steepening/flattening.** `classify_curve_move`.
* **FX quoting, exact inversion and crosses.** `analytics.py` part C.
* **Futures curves, contango vs backwardation, roll yield.** `views/commodities.py`.
* **Real policy rate and inflation vs target.** `analytics.py` part D.

---

## 9. Known limitations and technical debt

* **Data coverage.**
  * Yahoo data are delayed and unofficial (the yfinance library can break when Yahoo changes its site).
  * There are no free consensus forecasts, Japanese CPI or China PMI (exports are used as a proxy).
  * Euro-area, Swiss, Japanese and Chinese data-release dates are not covered by the calendar.
* **Market clock.** Holidays are not modelled, so an exchange can show "Open" on a public holiday.
* **Commodity prices** are continuous front-month futures, which jump on roll dates.
* **Small methodological inconsistencies**, documented in the code and left unchanged to preserve the dashboard's figures:
  * The screener (`market_data._metrics`) counts horizons in trading days (5/21/252 rows), whereas the snapshot table uses calendar dates.
  * `econ_display` computes monthly y/y changes 12 observations back, which assumes no missing month.
  * Period selectors open on 1Y whenever 1Y is offered (`ui.period_selector`), even if the page asks for another default.

