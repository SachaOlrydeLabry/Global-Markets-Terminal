"""Market Overview page - the morning monitoring screen.

Contents: Market Briefing, ticker tape, quote cards by asset class (equity indices, index futures, US yields in bp,
FX, commodities, volatility, crypto), heatmaps/treemaps by universe, major moves (largest moves, 52-week highs/lows,
yields), headlines, the next 14 days of events and the world market clock.

Data flow: market_data.ensure_prices() makes sure prices are stored, market_data.snapshot() gives levels and
changes over each horizon, and ui.cards() / charts.heatmap() / charts.treemap() display them.
"""

from datetime import date, datetime, timedelta, timezone

import pandas as pd
import streamlit as st

from terminal import charts, market_data, storage, ui
from terminal.catalog import INSTRUMENTS, filter_instruments, ids
from terminal.market_data import session_table

# ============================================================================
# 1. INSTRUMENTS SHOWN ON THIS PAGE
# ============================================================================

# Instruments of OVERVIEW_IDS deliberately left off this page's cards.
HIDDEN_ON_OVERVIEW = {"ACWI", "NG1"}
# Card groups shown on this page (instrument ids come from market_data.OVERVIEW_IDS).
# (section title shown on the page, group name in market_data.OVERVIEW_IDS), in display order.
CARD_GROUPS = [
    ("Equity indices (cash)", "Equities"),
    ("Index futures (continuous front month)", "Futures"),
    ("Rates (US Treasury yields, change in bp)", "Rates"),
    ("FX", "FX"),
    ("Commodities (front-month futures)", "Commodities"),
    ("Volatility", "Volatility"),
    ("Crypto (supplementary)", "Crypto"),
]


# ============================================================================
# 2. HEADER, BRIEFING, TICKER TAPE AND QUOTE CARDS
# ============================================================================

# Header with the current date and time in UTC.
now = datetime.now(timezone.utc)
# Title, subtitle and the current date/time (UTC) on the right.
ui.page_header("Market Overview", "Global cross-asset snapshot", f"{now:%a %d %b %Y · %H:%M UTC}")
# Short rule-based briefing at the top of the page.
ui.market_briefing("overview")

# Every instrument of the card groups, minus hidden and unavailable ones.
available = set(market_data.all_overview_ids())
# Instruments of every card group, in order, excluding hidden ones.
core = [i for _, g in CARD_GROUPS for i in market_data.OVERVIEW_IDS[g] if i in available and i not in HIDDEN_ON_OVERVIEW]
# Download what is missing (progress bar) and refresh stale prices in the background.
market_data.ensure_prices(core, "the market overview")
# One row per instrument: last level, changes over 1D...1Y, status, sparkline.
snap = market_data.snapshot(core)
# Scrolling price ticker.
ui.ticker_tape(snap)

# Two columns (3:1): horizon buttons on the left, data source on the right.
c1, c2 = st.columns([3, 1])
with c1:
    # Which change the cards show (1D, 1W, 1M...).
    horizon = ui.horizon_selector("ov_h", "1D")
with c2:
    # Source and time of the last download.
    st.caption(f"Prices: Yahoo Finance (delayed) · {market_data.freshness_label(core)}")

# Index by id to pick each group's rows in the catalogue order.
s = snap.set_index("id")
# set = fast "is it in the list?" checks.
core_set = set(core)
# One section of quote cards per asset class.
for title, group in CARD_GROUPS:
    # Section title, then the cards of that group.
    ui.section(title)
    # Rows of this group's instruments, in catalogue order.
    ui.cards(s.loc[[m for m in market_data.OVERVIEW_IDS[group] if m in s.index and m in core_set]].reset_index(), horizon)


# ============================================================================
# 3. HEATMAPS AND TREEMAPS
# ============================================================================

ui.section("Global heatmaps", "Colour = performance over the selected period. Tile size explained below each map.")
# Left: which universe to map; right: over which horizon.
hc1, hc2 = st.columns([2, 1])
# Left column: which universe to map.
with hc1:
    universe = ui.view_selector("ov_heat", ["Equity indices", "US sectors", "Europe sectors", "Currencies vs USD", "Commodities", "Cross-asset"],
                               label="Universe")
# Right column: over which horizon.
with hc2:
    hz = ui.horizon_selector("ov_heat_h", "1D")

# Each universe defines: the instruments, the tile hierarchy (path) and an explanatory note.
if universe == "Equity indices":
    # Instruments, tile hierarchy and note for each universe.
    members = ids(filter_instruments(asset_class="Equity Index"))
    path, note = ["region", "name"], "Equal-weighted tiles (index market caps are not available free); grouped by region; local-currency price returns."
elif universe == "US sectors":
    members = ids(filter_instruments(asset_class="Sector", region="North America"))
    path, note = ["sub_class"], "Equal-weighted tiles; SPDR Select Sector ETFs (USD price return)."
elif universe == "Europe sectors":
    members = ids(filter_instruments(asset_class="Sector", region="Europe"))
    path, note = ["sub_class"], "Equal-weighted tiles; iShares STOXX Europe 600 sector UCITS ETFs (EUR price return, Xetra)."
elif universe == "Currencies vs USD":
    members = [i for i in ids(filter_instruments(asset_class="FX")) if "USD" in INSTRUMENTS[i].tags and i != "DXY"]
    path, note = ["sub_class", "ccy"], "Equal-weighted tiles. Shows the % change of each currency vs USD (USD/XXX pairs inverted exactly: 1/(1+r)-1)."
elif universe == "Commodities":
    members = ids(filter_instruments(asset_class="Commodity"))
    path, note = ["sub_class", "name"], "Equal-weighted tiles; front-month futures (USD)."
else:
    members = core
    path, note = ["asset_class", "name"], "Equal-weighted tiles across asset classes; yields excluded (their changes are in bp, not returns)."

# Make sure their prices are stored, then read their snapshot rows.
market_data.ensure_prices(members, universe)
hs = market_data.snapshot(members)
# Draw only if there is data.
if not hs.empty:
    # Treemaps compare % returns: yields (bp changes) are left out.
    hs = hs[hs["change_unit"] == "pct"].copy()
    # Currencies: convert pair returns into each currency's own return vs USD.
    if universe == "Currencies vs USD":
        # Show each currency's own move vs USD: EUR/USD +1% -> EUR +1%; USD/JPY +1% -> JPY -0.99%.
        def ccy_ret(r):
            # (base, quote) of the pair, from the catalogue.
            base, _ = INSTRUMENTS[r["id"]].tags
            # Return of the pair over the selected horizon.
            v = r[hz]
            return v if base != "USD" else (1 / (1 + v / 100) - 1) * 100
        # Apply ccy_ret to every row (axis=1 = row by row).
        hs[hz] = hs.apply(ccy_ret, axis=1)
        # Label each tile with the non-USD currency of the pair.
        hs["ccy"] = [INSTRUMENTS[i].tags[1] if INSTRUMENTS[i].tags[0] == "USD" else INSTRUMENTS[i].tags[0] for i in hs["id"]]
    # Treemap: tiles grouped by `path`, coloured by the selected horizon's return.
    ui.plot(charts.treemap(hs, path, None, hz, height=430), key=f"tree-{universe}-{hz}")
    # Explanation and source under the map.
    ui.source_note(f"{note} Source: Yahoo Finance. Period: {hz}.")


# ============================================================================
# 4. MAJOR MARKET MOVES
# ============================================================================

ui.section("Major market moves")
# Which list of moves to show.
mv = ui.view_selector("ov_moves", ["Largest moves", "Near 52w highs / lows", "Yields (bp)"], label="Moves")
# Wider universe for the movers lists (indices, commodities, FX, sectors, country ETFs).
broad = list(dict.fromkeys(core + ids(filter_instruments(asset_class=["Equity Index", "Commodity", "FX", "Sector", "Country ETF"]))))
# block_if_missing=False: never make the page wait for this optional section.
market_data.ensure_prices(broad, "the movers universe", block_if_missing=False)
# Snapshot rows of the broad universe; drop instruments without a price.
ms = market_data.snapshot(broad)
ms = ms.dropna(subset=["last"]) if not ms.empty else ms
if not ms.empty:
    # Price-like instruments only (% changes).
    px_like = ms[ms["change_unit"] == "pct"]
    if mv == "Largest moves":
        # Horizon of the "largest moves" list.
        hzm = ui.horizon_selector("ov_moves_h", "1D")
        # The 20 largest moves in absolute value, up or down.
        top = px_like.reindex(px_like[hzm].abs().sort_values(ascending=False).index).head(20)
        # Table with the selected horizon first, then 1W, 1M, YTD and two risk columns.
        ui.perf_table(top, [hzm, "1W", "1M", "YTD"], ["vol_1m", "dist_52w_high"], key="ov_tbl_moves", show_status=False)
    elif mv == "Near 52w highs / lows":
        # Within 2% of the 52-week high (or low).
        hi = px_like[px_like["dist_52w_high"] > -2].sort_values("dist_52w_high", ascending=False)
        # Within 2% of the 52-week low, closest first.
        lo = px_like[px_like["dist_52w_low"] < 2].sort_values("dist_52w_low")
        # Two tables side by side.
        a, b = st.columns(2)
        with a:
            st.caption("Within 2% of 52-week high")
            ui.perf_table(hi, ["1D", "1M", "YTD"], ["dist_52w_high"], key="ov_tbl_hi", show_status=False)
        with b:
            st.caption("Within 2% of 52-week low")
            ui.perf_table(lo, ["1D", "1M", "YTD"], ["dist_52w_low"], key="ov_tbl_lo", show_status=False)
    else:
        # Yields only, changes in basis points.
        y = ms[ms["change_unit"] == "bp"]
        # Yields table, changes in bp.
        ui.perf_table(y, ["1D", "1W", "1M", "3M", "YTD", "1Y"], ["vol_1m"], key="ov_tbl_yields", show_status=False)


# ============================================================================
# 5. HEADLINES, UPCOMING EVENTS AND MARKET HOURS
# ============================================================================

ui.section("Headlines, upcoming events & market hours")
# Make sure headlines and the calendar are stored (background refresh when stale).
market_data.ensure_news()
market_data.ensure_calendar()
# Two columns (3:2): headlines on the left, events and market hours on the right.
left, right = st.columns([3, 2])
with left:
    st.markdown("**Latest headlines**")
    # The 15 most recent headlines, without summaries.
    ui.news_list(storage.load_news(limit=15), limit=15, show_summary=False)
with right:
    st.markdown("**Upcoming events (14 days)**")
    # Scheduled central-bank meetings and data releases of the next 14 days.
    cal = storage.load_calendar(date.today(), date.today() + timedelta(days=14))
    # No event in the next 14 days.
    if cal.empty:
        st.caption("No scheduled events stored.")
    else:
        # Keep four columns and the first 15 events.
        ev = cal[["event_date", "country", "event", "source"]].head(15).copy()
        # Dates in the house format.
        ev["event_date"] = ev["event_date"].map(ui.fmt_date)
        # Table with readable column titles.
        st.dataframe(ev, hide_index=True, width="stretch",
                     column_config={"event_date": "Date", "country": "Country", "event": "Event", "source": "Source"})
    st.markdown("**Market hours**")
    # Open/closed status of the main exchanges, computed from their regular hours.
    sess = pd.DataFrame(session_table())
    # Market-hours table (height fixed at 300 px, scrollable).
    st.dataframe(sess[["market", "local_time", "status", "hours"]], hide_index=True, width="stretch", height=300)
    st.caption("Regular hours; exchange holidays are not modelled (check 'As of' dates).")

# Expandable box explaining data sources and conventions.
ui.methodology("""
* **Data**: Yahoo Finance daily bars (delayed; indices and FX close to real time on many markets). Yields from CBOE indices (^TNX etc.) and official curves.
* **Changes**: price instruments show simple price returns (no dividends); yields show changes in **basis points**. 1D compares the last two available sessions.
* **YTD** = change from the last observation of the previous calendar year.
* **Headlines** are listed as *reported* by their sources; the terminal never claims a headline caused a market move.
""")
