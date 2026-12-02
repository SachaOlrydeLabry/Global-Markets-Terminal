"""Equity Markets page - regional indices, sectors and styles, movers and screener, Switzerland focus.

Sections (segmented control "Section"; only the selected one runs):
    Indices            index cards by region + the shared analytics workspace (ui.multi_asset_analytics)
    Sectors & styles   sector/style ETF ranking and correlation of returns
    Movers & screener  curated large-cap universes: top/bottom movers and a filterable screener
                       (market_data.stock_metrics: performance, RSI, volatility, valuation)
    Switzerland focus  SMI/SPI, Swiss stocks, sector treemap, CHF and Confederation curve, Swiss macro and news
"""

import numpy as np
import streamlit as st

from terminal import charts, data_updates, market_data, storage, ui
from terminal.catalog import (
    INSTRUMENTS,
    UNIVERSES,
    filter_instruments,
    ids,
    stock_instrument_id,
    universe_for_region,
)
from terminal.charts import palette
from terminal.config import fmt_date
from terminal.data_updates import get_background

# ============================================================================
# 1. PAGE SETUP
# ============================================================================

ui.page_header("Equity Markets", "Global indices, sectors and stock screening")
# Section buttons: only the chosen branch of the if/elif chain below is executed.
section = ui.view_selector("eq_section", ["Indices", "Sectors & styles", "Movers & screener", "Switzerland focus"], label="Section")


# ============================================================================
# 2. INDICES
# ============================================================================

if section == "Indices":
    # Short rule-based briefing on equities.
    ui.market_briefing("equities")
    # Region buttons (Global, North America, Europe...).
    region = ui.region_selector("eq_region")
    # Indices, index futures and country ETFs of the selected region.
    idx = ids(filter_instruments(asset_class=["Equity Index", "Equity Future", "Country ETF"], region=region))
    # Make sure their prices are stored, then read their snapshot rows.
    market_data.ensure_prices(idx, f"{region} equity indices")
    snap = market_data.snapshot(idx)
    # Performance table over seven horizons, plus volatility and distance to the 52-week high.
    ui.perf_table(snap, ["1D", "1W", "1M", "3M", "6M", "YTD", "1Y"], ["vol_1m", "dist_52w_high"], key="eq_idx_tbl", show_status=False)
    # Source and conventions under the table.
    ui.source_note("Local-currency price returns (dividends excluded, except DAX and SPI which are total-return indices). "
                  "ⓟ = ETF proxy (USD). Futures are continuous front-month series. Source: Yahoo Finance.")
    # Pre-select the first four cash indices for the analytics workspace.
    cash = [i for i in idx if INSTRUMENTS[i].asset_class == "Equity Index"]
    # [:4] = the first four elements of the list.
    default = cash[:4] if cash else idx[:4]
    # Instrument picker; its key includes the region so each region keeps its own selection.
    chosen = st.multiselect("Instruments to analyse", idx, default=default, format_func=ui.label, key=f"eq_sel_{region}")
    # Performance / volatility / drawdown / correlation / risk views, with beta vs the S&P 500.
    ui.multi_asset_analytics(chosen, f"eq_{region}", benchmark="SPX")


# ============================================================================
# 3. SECTORS AND STYLES
# ============================================================================

elif section == "Sectors & styles":
    # Which universe: US sectors, European sectors, or styles/factors.
    reg = ui.view_selector("eq_sec_reg", ["US (SPDR sectors)", "Europe (STOXX 600 sectors)", "Styles & factors"], label="Universe")
    # Sector or style ETFs to compare, and the benchmark of each universe.
    if reg.startswith("US"):
        # US: SPDR sector ETFs, compared with the S&P 500 ETF (SPY).
        sec, bench = ids(filter_instruments(asset_class="Sector", region="North America")), "SPY"
    elif reg.startswith("Europe"):
        # Europe: STOXX 600 sector ETFs, compared with the STOXX 600.
        sec, bench = ids(filter_instruments(asset_class="Sector", region="Europe")), "SXXP"
    else:
        # Styles: growth, value, momentum, quality, low volatility, equal weight, small caps.
        sec, bench = ["IWF", "IWD", "MTUM", "QUAL", "USMV", "RSP", "IWM"], "SPY"
    # Make sure the prices are stored, then read the snapshot rows.
    market_data.ensure_prices(sec + [bench], reg)
    snap = market_data.snapshot(sec)
    # Nothing stored yet: stop here.
    if snap.empty:
        # Nothing stored yet: stop the script here (the rest of the page would be empty).
        st.stop()
    # Ranking chart or correlation analysis.
    v = ui.view_selector("eq_sec_view", ["Ranking", "Correlation"], label="View")
    # Display the sector name (sub_class) instead of the ETF name when available.
    names = dict(zip(snap["id"], snap["sub_class"].where(snap["sub_class"] != "", snap["name"])))
    if v == "Ranking":
        # Horizon of the ranking (1M by default).
        h = ui.horizon_selector("sec_rank_h", "1M")
        # Bars from best to worst over that horizon.
        ui.plot(charts.ranked_bars(snap.set_index("id")[h].rename(index=names), title=f"{h} price return (%)"), key="sec_rank")
    else:
        # Analytics workspace opened directly on the correlation view.
        ui.multi_asset_analytics(sec, f"seccorr_{reg[:2]}", default_view="Correlation")


# ============================================================================
# 4. MOVERS AND SCREENER
# ============================================================================

elif section == "Movers & screener":
    # Region of the stock universe.
    region = ui.region_selector("scr_region", ["Global", "North America", "Europe", "Switzerland", "United Kingdom", "Asia-Pacific", "Emerging Markets"])
    # Curated large caps of the region (catalog.UNIVERSES).
    tickers = universe_for_region(region)
    # Internal ids ("EQ:AAPL") of the region's stocks.
    eq_ids = [stock_instrument_id(t) for t in tickers]
    # Two years of prices are enough for every screener statistic.
    market_data.ensure_prices(eq_ids, f"{region} stocks", period="2y")
    # Profiles already stored (sector, market cap, valuation).
    have_info = storage.load_company_infos(tickers)
    # Company profiles (sector, market cap, P/E) are fetched in the background when missing.
    missing_info = [t for t in tickers if t not in have_info]
    # Some profiles are missing: download them in the background and say so.
    if missing_info:
        get_background().submit(f"infos-{region}", data_updates.sync_company_infos, tickers)
        st.caption(f":material/sync: Loading company profiles (sector, market cap, valuation) for {len(missing_info)} stocks in the background…")
    # One row per stock: returns, RSI, volatility, 52-week range, volume ratio, valuation.
    m = market_data.stock_metrics(tickers)
    # No statistics yet: stop here.
    if m.empty or "last" not in m:
        st.stop()
    # Which list to show.
    lst = ui.view_selector("scr_list", ["Top gainers", "Top losers", "Most active (traded value)", "Unusual volume", "Near 52w high",
                                       "Near 52w low", "Momentum leaders (12-1)", "Largest caps", "Custom screen"], label="List")
    # Stocks with a price.
    df = m.dropna(subset=["last"]).copy()
    # Custom screen: filters chosen by the user, applied one after the other below.
    if lst == "Custom screen":
        # Filters of the custom screen, in two rows of columns.
        f1, f2, f3, f4 = st.columns(4)
        # Choice lists built from the sectors and countries present in the data.
        sectors = f1.multiselect("Sector", sorted(df["sector"].dropna().unique()), key="scr_sec")
        countries = f2.multiselect("Country", sorted(df["country"].dropna().unique()), key="scr_cty")
        # Numeric inputs: minimum market cap and maximum P/E (0 = no limit).
        mcap_min = f3.number_input("Min market cap (bn, local ccy)", 0.0, 5000.0, 0.0, key="scr_mcap")
        pe_max = f4.number_input("Max trailing P/E (0 = no limit)", 0.0, 500.0, 0.0, key="scr_pe")
        g1, g2, g3 = st.columns(3)
        # Range sliders: YTD return and volatility between a minimum and a maximum.
        perf = g1.slider("YTD return range %", -100.0, 300.0, (-100.0, 300.0), key="scr_perf")
        volr = g2.slider("1M realised vol range %", 0.0, 150.0, (0.0, 150.0), key="scr_vol")
        # Minimum dividend yield.
        dy = g3.number_input("Min dividend yield %", 0.0, 20.0, 0.0, key="scr_dy")
        # Start from every stock, then apply each active filter in turn.
        q = df
        # Keep only the selected sectors / countries (if any were chosen).
        if sectors:
            q = q[q["sector"].isin(sectors)]
        if countries:
            q = q[q["country"].isin(countries)]
        # Minimum market cap, if set.
        if mcap_min > 0:
            # Market cap entered in billions; missing caps count as 0 (excluded when a minimum is set).
            q = q[q["market_cap"].fillna(0) >= mcap_min * 1e9]
        # Maximum P/E, if set.
        if pe_max > 0:
            # Missing P/E counts as infinite, so it is excluded when a maximum is set.
            q = q[q["pe_trailing"].fillna(np.inf) <= pe_max]
        # between(*perf) = between the two slider values (the * unpacks (min, max)).
        q = q[q["chg_ytd"].between(*perf) & q["vol_1m"].between(*volr)]
        # Minimum dividend yield, if set.
        if dy > 0:
            q = q[q["div_yield"].fillna(0) >= dy]
        # Result of the custom screen.
        df = q
    else:
        # Predefined lists: (column to sort by, ascending?) and keep the top 25.
        sort = {"Top gainers": ("chg_1d", False), "Top losers": ("chg_1d", True), "Most active (traded value)": ("traded_value", False),
                "Unusual volume": ("vol_ratio", False), "Near 52w high": ("dist_high", False), "Near 52w low": ("dist_low", True),
                "Momentum leaders (12-1)": ("mom_12_1", False),
                "Largest caps": ("market_cap", False)}[lst]
        # Sort by the chosen column and keep the first 25.
        df = df.sort_values(sort[0], ascending=sort[1]).head(25)
    # Columns shown in the screener table.
    show = df[["ticker", "name", "sector", "country", "currency", "last", "chg_1d", "chg_1w", "chg_1m", "chg_ytd", "chg_1y", "rsi14", "vol_1m",
               "dist_high", "vol_ratio", "market_cap", "pe_trailing", "pe_forward", "div_yield", "beta", "last_date"]]
    # Theme colours (for green/red returns).
    pal = palette()
    # Number formats per column, then green/red colouring of the return columns.
    styled = show.style.format({"last": "{:,.2f}", "chg_1d": "{:+.2f}", "chg_1w": "{:+.2f}", "chg_1m": "{:+.2f}", "chg_ytd": "{:+.2f}", "chg_1y": "{:+.2f}",
                                "rsi14": "{:.0f}", "vol_1m": "{:.1f}", "dist_high": "{:+.1f}", "vol_ratio": "{:.2f}", "market_cap": ui.fmt_num,
                                "pe_trailing": "{:.1f}", "pe_forward": "{:.1f}", "div_yield": "{:.2f}", "beta": "{:.2f}"}, na_rep="N/A").map(
        lambda v: f"color:{pal.pos}" if ui.is_num(v) and v > 0 else (f"color:{pal.neg}" if ui.is_num(v) and v < 0 else ""),
        subset=["chg_1d", "chg_1w", "chg_1m", "chg_ytd", "chg_1y"])
    # Display the table with readable column titles and tooltips.
    st.dataframe(styled, hide_index=True, width="stretch", height=560,
                 column_config={"chg_1d": "1D %", "chg_1w": "1W %", "chg_1m": "1M %", "chg_ytd": "YTD %", "chg_1y": "1Y %", "rsi14": "RSI 14",
                                "vol_1m": "1M vol %", "dist_high": "vs 52w high %", "vol_ratio": st.column_config.NumberColumn("Vol ratio", help="Last volume / 20-day average"),
                                "market_cap": "Mkt cap", "pe_trailing": "P/E ttm", "pe_forward": "P/E fwd", "div_yield": st.column_config.NumberColumn("Div yld %", help="As reported by Yahoo (percent)")})
    # Button to download the list as CSV.
    ui.csv_download(show.set_index("ticker"), f"screen_{region}_{lst[:10]}.csv", key="scr_dl")
    # Source and caveats under the table.
    ui.source_note("Curated large-cap universe (current constituents). Prices: Yahoo Finance, local currency. Valuation: Yahoo profile snapshot (N/A if not provided).")


# ============================================================================
# 5. SWITZERLAND FOCUS
# ============================================================================

else:
    # Switzerland focus: Swiss indices, CHF rates, SNB data and the Confederation yield curve.
    market_data.ensure_prices(["SMI", "SPI", "USDCHF", "EURCHF"], "Swiss markets")
    # Swiss economic series and the Confederation yield curve.
    market_data.ensure_econ(["CH_POLICY", "CH_SARON", "CH_CPI", "CH_UNEMP", "CH_GDP", "CH_10Y_M"], "Swiss macro")
    market_data.ensure_curves(["CH"])
    # Cards for the SMI and SPI indices.
    ui.cards(market_data.snapshot(["SMI", "SPI"]), "1D")
    # Sub-sections of the Switzerland focus.
    v = ui.view_selector("ch_view", ["Swiss stocks", "Sector breakdown", "Rates, SNB & CHF", "Macro", "News"], label="View")
    # Stock-based views need the Swiss stock universe.
    if v in ("Swiss stocks", "Sector breakdown"):
        # Curated Swiss large and mid caps.
        tick = UNIVERSES["Switzerland"]["tickers"]
        # Two years of prices for each of them.
        market_data.ensure_prices([stock_instrument_id(t) for t in tick], "Swiss stocks", period="2y")
        # No Swiss profile stored yet: fetch all of them in the background.
        if not storage.load_company_infos(tick[:1]):
            # Download their profiles in the background.
            get_background().submit("infos-ch", data_updates.sync_company_infos, tick)
        # Screener statistics of the Swiss stocks.
        m = market_data.stock_metrics(tick)
        # Ranking of the stocks over a horizon.
        if v == "Swiss stocks":
            # Horizon buttons; format_func turns "chg_1m" into "1M" for display.
            h = st.radio("Horizon", ["chg_1d", "chg_1w", "chg_1m", "chg_ytd", "chg_1y"], horizontal=True, key="ch_h",
                         format_func=lambda x: x.replace("chg_", "").upper())
            # Return of each Swiss stock over the chosen horizon, labelled by company name.
            mm = m.dropna(subset=[h]).set_index("name")[h]
            # Bars from best to worst.
            ui.plot(charts.ranked_bars(mm, title=f"Swiss large & mid caps — {h.replace('chg_', '').upper()} return (CHF)"), key="ch_bars")
        else:
            # Treemap by sector: stocks with a 1D change.
            mm = m.dropna(subset=["chg_1d"])
            # Toggle: size tiles by market cap or make them equal.
            sized = st.toggle("Size tiles by market capitalisation", value=True, key="ch_cap")
            # Which return colours the tiles.
            hh = st.radio("Colour", ["chg_1d", "chg_1m", "chg_ytd"], horizontal=True, key="ch_tree_h", format_func=lambda x: x.replace("chg_", "").upper())
            # Sector -> company treemap, optionally sized by market capitalisation.
            ui.plot(charts.treemap(mm, ["sector", "name"], "market_cap" if sized else None, hh, height=480), key="ch_tree")
            # Explanation of the tile size.
            st.caption("Tile size = Yahoo market capitalisation (current snapshot)" if sized else "Equal-weighted tiles")
    elif v == "Rates, SNB & CHF":
        # Two columns: Swiss yields on the left, CHF exchange rates on the right.
        a, b = st.columns(2)
        with a:
            # Swiss Confederation curve (monthly).
            cw = market_data.curve_wide("CH")
            if not cw.empty:
                # 2Y, 10Y and 30Y yields over the last 10 years.
                ui.plot(charts.line_chart(ui.slice_period(cw[[c for c in ["2Y", "10Y", "30Y"] if c in cw]], "10Y"), yaxis_title="Confederation spot yield (%)",
                                    height=340, uirev="chcurve"), key="ch_curve")
                # Source and latest date.
                ui.source_note(f"SNB Confederation bond spot rates (monthly). Latest: {fmt_date(cw.index[-1])}.")
        with b:
            # USD/CHF and EUR/CHF over the last 3 years.
            px = market_data.close_wide(["USDCHF", "EURCHF"])
            ui.plot(charts.line_chart(ui.slice_period(px, "3Y"), yaxis_title="CHF per unit", labels={"USDCHF": "USD/CHF", "EURCHF": "EUR/CHF"}, height=340, uirev="chfx"), key="ch_fx")
            st.caption("Falling USD/CHF or EUR/CHF = CHF appreciation. The CHF typically strengthens in risk-off episodes (safe-haven status).")
        # SNB press releases are filtered from the stored headlines.
        news = storage.load_news(limit=400)
        # SNB press releases from the stored headlines.
        st.markdown("**SNB announcements**")
        ui.news_list(news[news["source"] == "Swiss National Bank"].head(8), 8, show_summary=False)
    elif v == "Macro":
        # Swiss macro release table.
        tbl = market_data.econ_release_table(["CH_CPI", "CH_UNEMP", "CH_GDP", "CH_POLICY", "CH_SARON", "CH_10Y_M"])
        # Keep the essential columns of the release table for this compact view.
        tbl = tbl.drop(columns=["id", "spark", "Consensus", "Surprise", "Z-score (10y)", "SA", "Retrieved"])
        # Values with 2 decimals, change with a sign.
        st.dataframe(tbl.style.format({"Actual": "{:.2f}", "Previous": "{:.2f}", "Change": "{:+.2f}"}, na_rep="N/A"), hide_index=True, width="stretch")
        # Swiss inflation and unemployment over 10 years.
        w = market_data.econ_wide(["CH_CPI", "CH_UNEMP"])
        if not w.empty:
            ui.plot(charts.line_chart(ui.slice_period(w, "10Y"), labels={"CH_CPI": "CPI % y/y", "CH_UNEMP": "Unemployment %"}, uirev="chmac"), key="ch_mac")
        st.caption("Swiss CPI from the SNB data portal; unemployment (OECD harmonised, quarterly) via FRED, which may lag national releases (SECO). 'Status' flags delayed or stale series.")
    else:
        # Headlines tagged Switzerland.
        news = storage.load_news(limit=500)
        ui.news_list(news[news["region"] == "Switzerland"], 30)
