"""Commodities page - dashboard, analytics, futures curve and market drivers.

Sections:
    Dashboard       cards by sub-sector (energy, metals, agriculture, livestock) and a performance table
    Analytics       performance, volatility and return distribution (ui.multi_asset_analytics)
    Futures curve   prices of the individually listed contracts (e.g. WTI Jan 27, Feb 27 ...) today vs 1 and 3 months
                    ago. A curve sloping down = backwardation (spot tightness); up = contango (ample supply, storage
                    costs). Indicative roll yield = front / next - 1: what a long position earns when it rolls.
    Market drivers  gold vs US 10Y real yield, gold vs the dollar, WTI vs US crude inventories, copper vs Chinese
                    activity (exports, a proxy for the PMI). Correlations are computed on changes, not levels.
Prices are continuous front-month futures (not spot prices): they jump when the provider rolls to the next contract.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from terminal import charts, data_sources, market_data, ui
from terminal.catalog import FUTURES_CURVE_ROOTS, filter_instruments, ids
from terminal.charts import palette, plotly_template
from terminal.config import fmt_date

# ============================================================================
# 1. PAGE SETUP
# ============================================================================

ui.page_header("Commodities", "Front-month futures, analytics, term structure & market drivers")
# Theme colours.
pal = palette()
# Every commodity future of the catalogue (continuous front-month series).
cmd = ids(filter_instruments(asset_class="Commodity"))
# Make sure every commodity price (and the dollar index) is stored.
market_data.ensure_prices(cmd + ["DXY"], "commodities")
# Section buttons: only the selected branch below runs.
section = ui.view_selector("cm_sec", ["Dashboard", "Analytics", "Futures curve", "Market drivers"], label="Section")


# ============================================================================
# 2. DASHBOARD
# ============================================================================

if section == "Dashboard":
    # Short rule-based briefing on commodities.
    ui.market_briefing("commodities")
    # Snapshot rows of every commodity.
    snap = market_data.snapshot(cmd)
    # Horizon shown on the cards.
    h = ui.horizon_selector("cm_h", "1D")
    # One block of cards per commodity family.
    for sub in ["Energy", "Precious Metals", "Industrial Metals", "Agriculture", "Livestock"]:
        # Section title, then the cards of this family.
        ui.section(sub)
        ui.cards(snap[snap["sub_class"] == sub], h)
    # Full table with volatility, distance to the 52-week high and today's move z-score.
    ui.perf_table(snap, ["1D", "1W", "1M", "YTD", "1Y"], ["vol_1m", "dist_52w_high", "move_z"], key="cm_tbl")
    # Reminder: these are front-month futures, not spot prices.
    ui.source_note("Continuous front-month futures (Yahoo, provider-rolled). These are NOT spot prices: on roll dates the series jumps to the next "
                  "contract, which can create artificial 1D moves (check 'move_z' around expiries). Units per card tooltip.")


# ============================================================================
# 3. ANALYTICS
# ============================================================================

elif section == "Analytics":
    # Commodities to analyse (four pre-selected).
    chosen = st.multiselect("Commodities", cmd, default=["CL1", "GC1", "HG1", "W1"], format_func=ui.label, key="cm_an")
    # Analytics workspace restricted to three views.
    ui.multi_asset_analytics(chosen, "cm_an", views=["Performance", "Volatility", "Distribution"])


# ============================================================================
# 4. FUTURES CURVE
# ============================================================================

elif section == "Futures curve":
    # Which futures curve to show.
    root = st.selectbox("Contract", list(FUTURES_CURVE_ROOTS), format_func=lambda r: f"{FUTURES_CURVE_ROOTS[r][0]} ({r})", key="cm_root")
    # Name, exchange suffix and units of that future.
    name, exch, units = FUTURES_CURVE_ROOTS[root]
    # Tickers of the next 18 monthly contracts (e.g. CLF27.NYM); expired or unlisted ones get no data.
    cands = data_sources.futures_contract_symbols(root, exch, 18)
    # "FUT:" prefix: individual contracts are stored like any other price series.
    fids = [f"FUT:{s}" for s, _ in cands]
    # One year of prices for each candidate contract.
    market_data.ensure_prices(fids, f"{name} contracts", period="1y")
    # One column per contract.
    px = market_data.close_wide(fids)
    # No contract data at all: stop here.
    if px.empty:
        st.warning("No individual contract data available.")
        st.stop()
    # Latest date on which at least one contract traded.
    asof = px.dropna(how="all").index[-1]
    # Points of today's curve: (contract, delivery month, price).
    curve = []
    # Pair each candidate (symbol, delivery month) with its internal id.
    for (sym, mdate), fid in zip(cands, fids):
        # Keep contracts priced on that date (and still trading in the last 3 days).
        if fid in px and pd.notna(px[fid].get(asof)) and px[fid].dropna().index[-1] >= asof - pd.Timedelta(days=3):
            # Add this contract's price on the latest date.
            curve.append({"contract": sym, "delivery": mdate, "price": px[fid].loc[asof]})
    # Curve as a table.
    cdf = pd.DataFrame(curve)
    # No contract priced on the latest date: stop here.
    if cdf.empty:
        st.warning("No live contracts with a price on the latest date.")
        st.stop()
    # Chart: delivery month on x, price on y.
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=cdf["delivery"], y=cdf["price"], mode="lines+markers", name=f"{fmt_date(asof)}", text=cdf["contract"]))
    # Curves 1 and 3 months ago, from the same contracts' past prices.
    for lab, days in [("1M ago", 30), ("3M ago", 91)]:
        # Date 1 or 3 months before the latest one.
        d0 = asof - pd.Timedelta(days=days)
        # Prices of every contract on that date (None if before the data start).
        sub = px.loc[:d0].iloc[-1] if len(px.loc[:d0]) else None
        if sub is not None:
            # (delivery month, price) of the contracts priced on that date.
            pts = [(m, sub.get(f)) for (_, m), f in zip(cands, fids) if pd.notna(sub.get(f))]
            if pts:
                # Add the older curve to the chart.
                fig.add_trace(go.Scatter(x=[p[0] for p in pts], y=[p[1] for p in pts], mode="lines+markers", name=f"{lab} ({fmt_date(sub.name)})", line=dict(dash="dot")))
    # Theme, height, axis titles.
    fig.update_layout(template=plotly_template(), height=420, hovermode="x unified", yaxis_title=units, xaxis_title="Delivery month",
                      margin=dict(l=8, r=8, t=24, b=8))
    ui.plot(fig, key="cm_curve")
    # First, second and last contracts of today's curve.
    front, nxt, last = cdf.iloc[0], cdf.iloc[1] if len(cdf) > 1 else None, cdf.iloc[-1]
    # Backwardation = later deliveries cheaper (tight market now); contango = more expensive
    # (storage and financing costs, ample supply).
    shape = "Backwardation (front above deferred)" if last["price"] < front["price"] else "Contango (deferred above front)"
    # Number of months between the first and last contract (at least 1).
    months = max((last["delivery"].year - front["delivery"].year) * 12 + last["delivery"].month - front["delivery"].month, 1)
    # Roll yield: gain (backwardation) or loss (contango) from selling the front contract and
    # buying the next one at today's prices.
    roll = ((front["price"] / nxt["price"]) - 1) * 100 if nxt is not None else np.nan
    # Summary grid: shape, first and last contract, slope, roll yield.
    ui.kv_grid({"Shape": shape, "Front": f"{front['contract']} {front['price']:.2f}", "Last listed": f"{last['contract']} {last['price']:.2f}",
               "Front − last": f"{front['price'] - last['price']:+.2f} {units}", "Slope per month": f"{(last['price'] / front['price'] - 1) / months * 100:+.2f}%",
               "Indicative 1-roll yield": f"{roll:+.2f}%"})
    # Contracts to compare with the front one (two pre-selected).
    sp = st.multiselect("Calendar spreads (front − later contract)", cdf["contract"].tolist()[1:], default=cdf["contract"].tolist()[1:3], key="cm_cs")
    if sp:
        # Id of the front contract.
        f0 = f"FUT:{cdf.iloc[0]['contract']}"
        # Calendar spread history: front contract price minus a later contract price.
        spreads = pd.DataFrame({f"{cdf.iloc[0]['contract']} − {c}": px[f0] - px[f"FUT:{c}"] for c in sp}).dropna(how="all")
        # Chart of the spreads, with a zero line.
        ui.plot(charts.line_chart(spreads, yaxis_title=units, hline=0, height=300, uirev="cs"), key="cm_cs_chart")
    # How the curve is built and what roll yield means.
    st.caption("Built only from individually listed contracts (Yahoo symbols like CLF27.NYM) priced on the same date; contracts without data are omitted, never interpolated. "
               "Indicative roll yield = front/next − 1 (what a long position would earn rolling at constant prices, before carry costs).")


# ============================================================================
# 5. MARKET DRIVERS
# ============================================================================

else:  # Market drivers
    # Prices and economic series used by the four relationships.
    market_data.ensure_prices(["GC1", "DXY", "CL1", "HG1"], "commodity drivers")
    market_data.ensure_econ(["US_REAL10", "US_CRUDE_STOCKS", "CN_EXPORTS"], "driver data")
    # Introduction to the section.
    st.caption("Four classic relationships. Each chart puts the commodity on the left axis and its driver on the right axis. "
               "Relationships are tendencies, not rules: they can break for long periods.")
    # Time window applied to the four charts.
    per = ui.period_selector("cm_dr_p", "5Y", options=["1Y", "3Y", "5Y", "10Y", "MAX"])

    def _corr_text(a: pd.Series, b: pd.Series, a_kind: str, b_kind: str, freq: str, label: str) -> str:
        """Correlation of period changes (returns for prices, differences for yields/stocks) - never levels."""
        # Align both series on the same weekly/monthly dates.
        df = pd.concat([a.rename("a"), b.rename("b")], axis=1, sort=True).resample(freq).last().dropna()
        # Changes, not levels: % returns for prices, differences for yields and stocks.
        ch = pd.DataFrame({"a": df["a"].pct_change(fill_method=None) if a_kind == "pct" else df["a"].diff(),
                           "b": df["b"].pct_change(fill_method=None) if b_kind == "pct" else df["b"].diff()}).dropna()
        # Fewer than 12 common observations: no correlation.
        if len(ch) < 12:
            return "Not enough overlapping observations for a correlation."
        return f"Correlation of {label} changes over the window: **{ch['a'].corr(ch['b']):+.2f}** ({len(ch)} observations)."

    def _driver(title: str, why: str, left: pd.Series, right: pd.Series, lname: str, rname: str, ltitle: str, rtitle: str,
                key: str, kinds: tuple[str, str], freq: str, freq_label: str, source: str) -> None:
        # Section title, then the explanation of the relationship.
        ui.section(title)
        st.markdown(why)
        # One of the two series is missing: say so and stop this relationship.
        if left.dropna().empty or right.dropna().empty:
            st.info(f"Data not available yet ({lname if left.dropna().empty else rname}); it is downloaded in the background — refresh in a moment.")
            return
        # Cut the left series to the window, then the right series to the same start date.
        lw, rw = ui.slice_period(left.dropna(), per), right.dropna()
        # Right series cut to the same start date as the left one.
        rw = rw.loc[rw.index >= lw.index.min()] if len(lw) else rw
        # Chart with two y axes (secondary_y).
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        # Left axis: the commodity.
        fig.add_trace(go.Scatter(x=lw.index, y=lw.values, name=f"{lname} (left)", line=dict(color=pal.accent, width=1.8)), secondary_y=False)
        # Right axis: the driver.
        fig.add_trace(go.Scatter(x=rw.index, y=rw.values, name=f"{rname} (right)", line=dict(color=pal.warn, width=1.6)), secondary_y=True)
        # Theme, height, single tooltip per date, legend on top.
        fig.update_layout(template=plotly_template(), height=360, hovermode="x unified", margin=dict(l=8, r=8, t=30, b=8),
                          legend=dict(orientation="h", y=1.1, x=0))
        # Axis titles; no second grid for the right axis.
        fig.update_yaxes(title_text=ltitle, secondary_y=False)
        fig.update_yaxes(title_text=rtitle, secondary_y=True, showgrid=False)
        # Draw the chart.
        ui.plot(fig, key=key)
        # Both series over the window, for the correlation.
        both_l, both_r = left.loc[left.index >= lw.index.min()], right.loc[right.index >= lw.index.min()]
        # Correlation sentence and last data dates under the chart.
        st.caption(_corr_text(both_l, both_r, kinds[0], kinds[1], freq, freq_label) + f" Last data: {fmt_date(rw.index[-1])}. Source: {source}.")

    # The four drivers: each call draws one dual-axis chart with its explanation and correlation.
    gold = market_data.series("GC1")
    # Relationship 1: gold vs real yields (weekly changes).
    _driver("Gold vs US 10-year real yield",
            "Gold pays no interest. When **real yields** (TIPS yields: what a safe bond earns after inflation) rise, holding gold costs more "
            "in forgone income, so gold tends to fall — and vice versa. This is the main financial driver of gold, although central-bank "
            "buying has weakened the link since 2022.",
            gold, market_data.econ_raw("US_REAL10"), "Gold", "US 10Y real yield", "Gold (USD/oz)", "Real yield (%)",
            "cm_dr_gold_ry", ("pct", "diff"), "W-FRI", "weekly", "Yahoo (COMEX front month), FRED DFII10")
    # Relationship 2: gold vs the dollar.
    _driver("Gold vs US dollar (DXY)",
            "Gold is priced in dollars. A **stronger dollar** makes gold more expensive for non-US buyers and competes with it as a "
            "safe-haven asset, so the two usually move in opposite directions.",
            gold, market_data.series("DXY"), "Gold", "Dollar index (DXY)", "Gold (USD/oz)", "DXY (index)",
            "cm_dr_gold_dxy", ("pct", "pct"), "W-FRI", "weekly", "Yahoo (COMEX front month, ICE DXY)")
    # EIA publishes thousands of barrels; / 1000 = millions of barrels.
    stocks = market_data.econ_raw("US_CRUDE_STOCKS") / 1000
    # Relationship 3: oil vs US crude inventories.
    _driver("Oil vs US crude inventories",
            "Inventories are the buffer between supply and demand. **Rising stocks** signal oversupply and tend to weigh on prices; "
            "falling stocks signal a tight market. Stocks are seasonal (they usually build in spring and draw in summer), so compare "
            "them with the same week of previous years.",
            market_data.series("CL1"), stocks, "WTI crude", "US commercial crude stocks", "WTI (USD/bbl)", "Stocks (million barrels)",
            "cm_dr_oil", ("pct", "diff"), "W-FRI", "weekly", "Yahoo (NYMEX front month), EIA Weekly Petroleum Status Report")
    # Enough history: compare the latest stocks with the same week in the previous 5 years.
    if len(stocks) > 300:
        # Seasonal norm: average of the same ISO week over the previous 5 years.
        wk = stocks.index.isocalendar().week
        # Week number and year of the latest observation.
        last_wk, last_y = int(wk.iloc[-1]), stocks.index[-1].year
        # Values of the same week in each of the previous 5 years.
        prior = stocks[(wk.values == last_wk) & (stocks.index.year >= last_y - 5) & (stocks.index.year < last_y)]
        if len(prior) >= 3:
            # Difference from their average, in million barrels.
            dev = stocks.iloc[-1] - prior.mean()
            st.caption(f"Latest stocks {stocks.iloc[-1]:.1f} mn bbl, {dev:+.1f} mn bbl vs the {len(prior)}-year average for the same week "
                       f"({'above' if dev > 0 else 'below'} seasonal norm).")
    # Relationship 4: copper vs Chinese exports (proxy for manufacturing activity).
    _driver("Copper vs Chinese manufacturing activity",
            "China consumes about half of the world's copper (wiring, construction, machinery). When Chinese factories are busy, "
            "copper demand rises, which is why copper is called a barometer of global industrial activity. "
            "**Proxy:** China's goods exports (y/y %) stand in for the manufacturing PMI, which is not available from a free, reachable source.",
            market_data.series("HG1"), market_data.econ_display("CN_EXPORTS"), "Copper", "China exports y/y (PMI proxy)", "Copper (USD/lb)",
            "China exports (% y/y)", "cm_dr_cu", ("pct", "diff"), "ME", "monthly", "Yahoo (COMEX front month), OECD trade statistics via FRED")
    # Expandable box with the method and limitations.
    ui.methodology("""
* Prices are continuous front-month futures (they jump at contract rolls). Weekly correlations use Friday closes; the copper chart uses monthly data.
* Correlations are computed on **changes** (price returns; yield, stock or growth-rate differences), never on levels, which would show
  spurious correlation between trending series.
* **China PMI not available:** the official NBS PMI and the Caixin/S&P Global PMI have no free API reachable from this tool
  (NBS blocks automated access; S&P Global is proprietary). China's export growth is shown instead, clearly labelled as a proxy.
* The charts show co-movement, not causation.
""")
