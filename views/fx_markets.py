"""FX Markets page - two tabs.

FX Market Overview
    pairs table (majors / all) with 1D-1Y changes, dollar strength (DXY and USD vs the G10 basket), currency heatmap
    (row currency vs column currency) and strength ranking against any reference currency.
    Every currency change is computed from price levels (analytics.currencies), so direct, inverse and cross quotes
    are exact; green = the analysed currency appreciated.

FX Market Drivers
    a pair against the yield differential base - quote (2Y by default, 5Y/10Y), with divergence shading and an
    optional rolling correlation of changes; flight-to-safety cards (VIX, S&P 500, gold, CHF, JPY, US 10Y, high-yield
    spread) and their comparison with the pair. EUR yields use German Bunds as a proxy.

Quote convention: BASE/QUOTE = units of QUOTE per 1 BASE (EUR/USD 1.08 = 1.08 USD per EUR).
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from terminal import analytics, charts, market_data, ui
from terminal.catalog import INSTRUMENTS, filter_instruments, ids
from terminal.charts import palette, plotly_template

# ============================================================================
# 1. PAGE SETUP
# ============================================================================

ui.page_header("FX Markets", "Quote convention: BASE/QUOTE = units of QUOTE per 1 BASE (EUR/USD 1.09 = 1.09 USD per EUR)")
# Theme colours.
pal = palette()
# Every currency pair of the catalogue (the dollar index is handled separately).
fx_ids = [i for i in ids(filter_instruments(asset_class="FX")) if i != "DXY"]
# Pairs quoted against the dollar: from them every currency's USD value can be derived.
usd_pairs = [i for i in fx_ids if "USD" in INSTRUMENTS[i].tags]
# The ten most traded currencies ("G10").
G10 = ["USD", "EUR", "JPY", "GBP", "CHF", "CAD", "AUD", "NZD", "SEK", "NOK"]
# Two tabs: Overview and Drivers (only the selected one runs).
tab = ui.view_selector("fx_tab", ["FX Market Overview", "FX Market Drivers"], label="Tab")
# Make sure every FX rate and the dollar index are stored.
market_data.ensure_prices(fx_ids + ["DXY"], "FX")


# ============================================================================
# 2. HELPERS
# ============================================================================

def start_for(index: pd.DatetimeIndex, horizon: str) -> pd.Timestamp:
    """Start date of a horizon measured back from the last date of ``index``."""
    # 1D = previous observation; other horizons = calendar offset back from the last date.
    return index[-2] if horizon == "1D" else analytics.horizon_start(index[-1], horizon)


def usd_values() -> pd.DataFrame:
    """USD value of one unit of each currency over time (see analytics.currencies.usd_value_frame)."""
    # (base, quote) of each USD pair, e.g. EURUSD -> ("EUR", "USD").
    legs = {i: INSTRUMENTS[i].tags for i in usd_pairs}
    # Price history of the USD pairs, one column each.
    px = market_data.close_wide(list(legs))
    return analytics.usd_value_frame({i: px[i] for i in px.columns}, legs)


# ============================================================================
# 3. TAB 1: FX MARKET OVERVIEW
# ============================================================================

if tab == "FX Market Overview":
    # Short rule-based briefing on FX.
    ui.market_briefing("fx")

    # ---- pairs table
    ui.section("FX pairs", "Spot rate and % change of the quoted rate. Positive = BASE currency appreciated against QUOTE.")
    # Show the major pairs only, or every pair.
    grp = ui.view_selector("fx_grp", ["Major pairs", "All pairs"], label="Pairs")
    # The seven most traded pairs against the dollar.
    majors = ["EURUSD", "USDJPY", "GBPUSD", "USDCHF", "AUDUSD", "USDCAD", "NZDUSD"]  # the seven most traded USD pairs
    # Major pairs only, or every pair of the catalogue.
    sel = [i for i in majors if i in fx_ids] if grp == "Major pairs" else fx_ids
    # Performance table of the selected pairs.
    ui.perf_table(market_data.snapshot(sel), ["1D", "1W", "1M", "3M", "YTD", "1Y"], key="fx_tbl", show_status=False)

    # USD value of one unit of each currency, one column per currency.
    v = usd_values().dropna(how="all")
    # ---- dollar strength
    ui.section("Dollar strength", "DXY = ICE index of USD vs EUR (57.6%), JPY, GBP, CAD, SEK and CHF. The basket line averages the USD's "
                                 "change against the G10 currencies (equal weights).")
    # Two columns (1:3): DXY card and USD-vs-basket table on the left, DXY chart on the right.
    left, right = st.columns([1, 3])
    with left:
        # Horizon of the DXY card (1M by default: index=2 in the list).
        h = st.selectbox("Period", ui.HORIZON_OPTIONS, index=2, key="fx_dxy_h")
        # Card of the dollar index.
        ui.cards(market_data.snapshot(["DXY"]), h)
        # If currency data exist, compute the USD change against the G10 basket for each horizon.
        if not v.empty:
            # USD change vs the equal-weighted G10 basket over each horizon.
            rows = {hh: analytics.currency_changes(v[[c for c in G10 if c in v]], "Basket", start_for(v.index, hh)).get("USD", np.nan)
                    for hh in ["1D", "1W", "1M", "3M", "YTD", "1Y"]}
            # Small table: an arrow and the % change for each horizon.
            tbl = pd.DataFrame({"USD vs G10 basket": {k: f"{'▲' if x > 0 else '▼'} {x:+.2f}%" if np.isfinite(x) else "N/A" for k, x in rows.items()}})
            st.dataframe(tbl, width="stretch")
    with right:
        # Time window of the DXY chart.
        per = ui.period_selector("fx_dxy_per", "1Y", ["1M", "3M", "6M", "YTD", "1Y", "3Y", "5Y", "10Y", "MAX"])
        # Dollar index history cut to that window.
        dxy = ui.slice_period(market_data.series("DXY"), per)
        # Line chart of the DXY.
        ui.plot(charts.line_chart(dxy.to_frame("Dollar Index (DXY)"), yaxis_title="Index", range_selector=False, height=330, uirev=f"dxy{per}"), key="fx_dxy")

    # ---- heatmap & ranking
    hcol, rcol = st.columns([3, 2])
    # Left column: heatmap of currency moves.
    with hcol:
        ui.section("FX heatmap", "Each cell = % change of the ROW currency against the COLUMN currency. Green = row currency appreciated, "
                                "red = depreciated. Computed from exchange-rate levels, so inverse and cross quotes are exact.")
        # Horizon of the heatmap.
        hh = ui.horizon_selector("fx_hm_h", "1M")
        # Currencies in the heatmap (G10 by default).
        ccys = st.multiselect("Currencies", list(v.columns), default=[c for c in G10 if c in v.columns], key="fx_hm_ccy")
        # A matrix needs at least two currencies.
        if len(ccys) >= 2:
            # Matrix of % changes of each row currency against each column currency.
            m = analytics.cross_change_matrix(v, ccys, start_for(v.index, hh))
            # Heatmap with signed values and arrows.
            ui.plot(charts.heatmap(m, f"Row vs column currency · {hh} · % change", fmt="+.2f", suffix="%", arrows=True), key="fx_hm")
    # Right column: strength ranking.
    with rcol:
        ui.section("Currency strength ranking", "Change of each currency against the chosen reference. 'Basket' = average change against "
                                                "all other selected currencies. Green = appreciation of the listed currency.")
        # Two small columns: reference currency and horizon.
        a, b = st.columns(2)
        # Reference: the basket or one currency (USD by default: index=1).
        ref = a.selectbox("Reference currency", ["Basket"] + [c for c in G10 if c in v.columns], index=1, key="fx_rank_ref")
        rh = b.selectbox("Period", ui.HORIZON_OPTIONS, index=2, key="fx_rank_h")
        # Currencies ranked (G10 with data).
        universe = [c for c in G10 if c in v.columns]
        # Ranking of the G10 currencies against the chosen reference.
        rk = analytics.currency_changes(v[universe], ref, start_for(v.index, rh))
        # Bars from strongest to weakest.
        if not rk.empty:
            ui.plot(charts.ranked_bars(rk, f"vs {ref} · {rh}", arrows=True, height=380), key="fx_rank")
    # Source and conventions.
    ui.source_note("Yahoo Finance FX rates (delayed composite quotes; daily bar = UTC day).")


# ============================================================================
# 4. TAB 2: FX MARKET DRIVERS
# ============================================================================

else:
    # Government yield used for each currency: (curve or econ series, id, label, frequency).
    # German Bunds stand in for the euro area (the most liquid euro government bond).
    YIELDS = {
        "USD": ("curve", "UST", "US Treasury (CMT)", "D"),
        "EUR": ("curve", "DE", "German Bund — proxy for EUR (Bundesbank zero-coupon)", "D"),
        "JPY": ("curve", "JP", "Japanese Government Bond (MOF)", "D"),
        "GBP": ("curve", "GB", "UK gilt par yield (BoE; no 2Y published)", "D"),
        "CHF": ("curve", "CH", "Swiss Confederation (SNB, monthly)", "M"),
        "CAD": ("econ", "CA_10Y_M", "Canada 10Y (OECD, monthly)", "M"),
        "AUD": ("econ", "AU_10Y_M", "Australia 10Y (OECD, monthly)", "M"),
    }

    # Yield series of one currency at the chosen tenor, or None when not available.
    def leg_yield(ccy: str, tenor: str) -> tuple[pd.Series, str, str] | None:
        # Which yield to use for this currency (None if not covered).
        spec = YIELDS.get(ccy)
        if spec is None:
            return None
        # Unpack: (curve or econ series, id, label, frequency).
        kind, sid, label, freq = spec
        # Government curve: take the requested tenor.
        if kind == "curve":
            # Curve history (one column per tenor).
            w = market_data.curve_wide(sid)
            # Curve missing or tenor not published (e.g. no UK 2Y).
            if w.empty or tenor not in w:
                return None
            return w[tenor].dropna(), f"{label} {tenor}", freq
        # Monthly OECD series exist only for the 10-year maturity.
        if tenor != "10Y":
            return None
        # Monthly 10-year series (OECD).
        s = market_data.econ_raw(sid)
        return (s, label, freq) if len(s) else None

    # Make sure the curves and series used for the yields are stored.
    market_data.ensure_curves(["UST", "DE", "JP", "GB", "CH"])
    market_data.ensure_econ(["CA_10Y_M", "AU_10Y_M", "US_HY_OAS"], "yields & credit")

    # Section title and explanation of the economic intuition.
    ui.section("FX vs interest-rate differential",
              "Economic intuition: a currency whose yields rise relative to another's offers more carry and tends to attract flows, "
              "so BASE/QUOTE often rises when the BASE−QUOTE yield differential widens. Read: if both lines move together, the FX "
              "move is consistent with rates; if they diverge, other drivers (risk sentiment, positioning, data, politics) may dominate. "
              "Co-movement is not proof of causality.")
    # Three columns (2:1:2): pair, tenor, time window.
    a, b, c = st.columns([2, 1, 2])
    # Which maturity to compare: 2, 5 or 10 years.
    tenor = b.radio("Yield tenor", ["2Y", "5Y", "10Y"], horizontal=True, key="fx_dr_tenor")
    # Offer only the pairs for which both currencies have a yield at this tenor.
    supported = [p for p in fx_ids if all(leg_yield(x, tenor) is not None for x in INSTRUMENTS[p].tags)]
    # No pair available at this tenor: warning and stop.
    if not supported:
        st.warning("No pair has yields for both currencies at this tenor.")
        st.stop()
    # Pre-select EUR/USD when available.
    default = supported.index("EURUSD") if "EURUSD" in supported else 0
    # Pair picker; the key includes the tenor so each tenor keeps its own choice.
    pair = a.selectbox("Currency pair", supported, index=default, format_func=lambda p: INSTRUMENTS[p].name, key=f"fx_dr_pair_{tenor}")
    with c:
        # Time window.
        per = ui.period_selector("fx_dr_per", "1Y", ["3M", "6M", "YTD", "1Y", "3Y", "5Y", "10Y", "MAX"])
    # Base and quote currencies of the pair, e.g. ("EUR", "USD").
    base, quote = INSTRUMENTS[pair].tags
    # (series, label, frequency) of the base and quote yields.
    (yb, lb, fb), (yq, lq, fq) = leg_yield(base, tenor), leg_yield(quote, tenor)
    # If either yield is monthly, compare everything on month-end values.
    monthly = "M" in (fb, fq)
    # FX rate history of the pair.
    pair_px = market_data.series(pair)
    # Monthly data: month-end values of the rate and both yields, on common months.
    if monthly:
        df = pd.concat([pair_px.resample("ME").last().rename("fx"), yb.resample("ME").last().rename("yb"), yq.resample("ME").last().rename("yq")], axis=1).dropna()
    else:
        # Daily data: rate and yields side by side.
        df = pd.concat([pair_px.rename("fx"), yb.rename("yb"), yq.rename("yq")], axis=1).sort_index()
        # Daily data: carry yields over at most 3 missing days (holidays differ between countries).
        df[["yb", "yq"]] = df[["yb", "yq"]].ffill(limit=3)
        # Keep only the dates where all three exist.
        df = df.dropna()
    # Nothing in common: warning and stop.
    if df.empty:
        st.warning("No overlapping data for this pair and tenor yet.")
        st.stop()
    # Yield differential = base yield - quote yield, in basis points.
    df["diff"] = (df["yb"] - df["yq"]) * 100  # bp, base minus quote
    # Data cut to the chosen window (for the chart).
    win = ui.slice_period(df, per)

    # recent moves
    hz = ["1M", "3M", "6M"] if monthly else ["1W", "1M", "3M"]
    # Summary tiles.
    tiles = []
    # For each recent horizon: FX return, change of the differential, and whether they agree.
    for h in hz:
        # Start date of the horizon.
        start = analytics.horizon_start(df.index[-1], h)
        # Data up to that date; the last row is the reference.
        ref = df.loc[:start]
        # History too short for this horizon: skip it.
        if ref.empty:
            continue
        # FX return over the horizon, in %.
        r_fx = (df["fx"].iloc[-1] / ref["fx"].iloc[-1] - 1) * 100
        # Change of the differential over the horizon, in bp.
        d_bp = df["diff"].iloc[-1] - ref["diff"].iloc[-1]
        # Same sign = consistent with rates (base rates up relative to quote -> pair up).
        same = np.sign(r_fx) == np.sign(d_bp)
        # Tile: FX move with arrow, differential change, and whether they agree (green) or not (amber).
        tiles.append((f"{h}: {INSTRUMENTS[pair].name}", f"{'▲' if r_fx > 0 else '▼'} {r_fx:+.2f}%",
                      f"differential {d_bp:+.0f} bp · {'consistent' if same else 'diverging'}", pal.pos if same else pal.warn))
    # Last tile: current differential and both yields.
    tiles.append(("Differential now", f"{df['diff'].iloc[-1]:+.0f} bp", f"{base} {tenor} {df['yb'].iloc[-1]:.2f}% − {quote} {tenor} {df['yq'].iloc[-1]:.2f}%", ""))
    # Draw the tiles.
    ui.stat_tiles(tiles)

    # dual-axis chart with divergence shading
    # Divergence rule: window length and the minimum FX move (%) and differential move (bp).
    wnd, fthr, dthr = (3, 2.0, 20.0) if monthly else (20, 1.0, 10.0)
    # True on the dates where FX and rates diverge.
    flags = analytics.divergence_flags(df["fx"], df["diff"], wnd, fthr, dthr)
    # Chart with two y axes: FX rate on the left, yield differential on the right.
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    # Left axis: the FX rate.
    fig.add_trace(go.Scatter(x=win.index, y=win["fx"], name=f"{INSTRUMENTS[pair].name} spot (left)", line=dict(color=pal.accent, width=1.8)), secondary_y=False)
    # Right axis: the yield differential in bp.
    fig.add_trace(go.Scatter(x=win.index, y=win["diff"], name=f"{base}−{quote} {tenor} differential, bp (right)", line=dict(color=pal.warn, width=1.6)), secondary_y=True)
    # Grey bands over the divergence periods.
    for s0, s1 in analytics.flag_periods(flags.loc[win.index.min():]):
        # Grey band over the period.
        fig.add_vrect(x0=s0, x1=s1, fillcolor=pal.muted, opacity=0.18, line_width=0)
    # Theme, height, single tooltip per date, legend on top.
    fig.update_layout(template=plotly_template(), height=420, hovermode="x unified", margin=dict(l=8, r=8, t=30, b=8),
                      legend=dict(orientation="h", y=1.08, x=0))
    # Titles of both y axes.
    fig.update_yaxes(title_text=f"{INSTRUMENTS[pair].name} ({quote} per {base})", secondary_y=False)
    fig.update_yaxes(title_text="Yield differential (bp)", secondary_y=True, showgrid=False)
    # Draw the chart.
    ui.plot(fig, key="fx_dr_chart")
    # Sources of the yields, frequency and how the divergence bands are defined.
    st.caption(f"Yields: {base} = {lb}; {quote} = {lq}. {'Monthly data (at least one leg is monthly).' if monthly else 'Daily data.'} "
               f"Grey bands = divergence: over {wnd} {'months' if monthly else 'sessions'}, the pair moved ≥{fthr:.0f}% and the differential ≥{dthr:.0f} bp "
               "in opposite directions. Divergences flag periods where rates alone do not describe FX; they do not identify the cause.")
    # Optional chart, shown only when the toggle is on.
    if st.toggle("Show rolling correlation of FX returns vs differential changes", key="fx_dr_corr"):
        # Monthly: 12-month window; daily data: weekly returns over 26 weeks.
        freq, w = ("M", 12) if monthly else ("W", 26)
        # FX returns and differential changes at that frequency.
        ch = analytics.to_changes(df[["fx", "diff"]], {"fx": "pct", "diff": "diff"}, freq)
        # Rolling correlation of FX returns with differential changes (26 weeks or 12 months).
        rc = ch["fx"].rolling(w, min_periods=w // 2).corr(ch["diff"])
        # Chart of the rolling correlation with a zero line.
        ui.plot(charts.line_chart(ui.slice_period(rc, per).to_frame(f"Rolling {w}-{'month' if monthly else 'week'} correlation"), hline=0, height=260,
                            range_selector=False, uirev=f"fxdrc{pair}{per}"), key="fx_dr_rc")
        # How to read it.
        st.caption("Computed on returns and changes (not levels, which would show spurious correlation between trending series). "
                   "Positive = the pair tends to rise when the differential widens; near zero = rates are not the dominant driver.")

    # ---- flight to safety / risk sentiment
    ui.section("Flight to safety / risk sentiment",
              "Risk-off episodes typically see VIX up, equities down, gold and the safe-haven currencies (CHF, JPY) up, Treasury yields "
              "down and credit spreads wider. Use these to judge whether an FX move fits a broad risk-on / risk-off pattern. Not every "
              "divergence is safe-haven demand: positioning, data releases, politics and changing expectations matter too.")
    # Horizon of the risk-sentiment cards.
    rh = ui.horizon_selector("fx_rs_h", "1W")
    # Risk-sentiment indicators; CHF and JPY are shown as currencies (inverse of USD/CHF, USD/JPY).
    snap = market_data.snapshot(["VIX", "SPX", "GC1", "UST10Y", "USDCHF", "USDJPY"]).set_index("id")
    # Rows for VIX, S&P 500, gold and US 10Y (| merges two dictionaries).
    rows = [snap.loc[i].to_dict() | {"id": i} for i in ["VIX", "SPX", "GC1", "UST10Y"] if i in snap.index]
    # Full histories, for the comparison chart below.
    risk_series = {"VIX": market_data.series("VIX"), "SPX": market_data.series("SPX"), "GC1": market_data.series("GC1"), "UST10Y": market_data.series("UST10Y")}
    # Add CHF and JPY as currencies (inverse of USD/CHF and USD/JPY).
    for usd_pair, ccy in [("USDCHF", "CHF"), ("USDJPY", "JPY")]:
        # Only if the pair has data.
        if usd_pair in snap.index:
            # Snapshot row of the pair.
            r0 = snap.loc[usd_pair]
            # USD per 1 CHF (or JPY) = 1 / USD/CHF.
            s_inv = 1.0 / market_data.series(usd_pair)
            # History of the currency itself.
            risk_series[ccy] = s_inv
            # Card data built by hand: last value inverted (1 / rate), date, status, inverted sparkline.
            row = {"id": ccy, "name": f"{ccy} (vs USD)", "last": 1 / r0["last"], "quote_type": "fx", "change_unit": "pct", "is_proxy": False,
                   "last_date": r0["last_date"], "market_status": r0.get("market_status", ""), "status": r0.get("status", "fresh"),
                   "spark": [1 / x for x in r0["spark"]] if isinstance(r0["spark"], list) else [], "units": f"USD per 1 {ccy}", "currency": "USD"}
            # Exact inverse returns: USD/CHF +1% -> CHF -0.99%.
            row.update({h: analytics.inverse_return(r0[h] / 100) * 100 if pd.notna(r0[h]) else np.nan for h in ui.HORIZON_OPTIONS})
            # Add the card.
            rows.append(row)
    # US high-yield credit spread: widens when investors fear defaults (risk-off).
    hy = market_data.econ_raw("US_HY_OAS")
    # Enough data: add a card for the US high-yield spread.
    if len(hy) > 30:
        # History for the comparison chart.
        risk_series["HY"] = hy
        # Card data: spread level in %, changes in bp.
        row = {"id": "HY", "name": "US high-yield spread (OAS)", "last": float(hy.iloc[-1]), "quote_type": "yield", "change_unit": "bp",
               "is_proxy": False, "last_date": hy.index[-1].date(), "market_status": "", "status": "fresh", "spark": hy.iloc[-90:].tolist(),
               "units": "% (option-adjusted spread)", "currency": ""}
        # Changes over every horizon, in bp.
        row.update({h: analytics.horizon_change(hy, h, "bp") for h in ui.HORIZON_OPTIONS})
        rows.append(row)
    # Draw the risk-sentiment cards.
    ui.cards(pd.DataFrame(rows), rh)
    # How to read the CHF and JPY cards.
    st.caption("CHF and JPY show the currency's own performance against USD (green = the safe haven appreciated). Credit spread: ICE BofA via FRED "
               "(available history limited).")

    # Display names of the indicators.
    names = {"VIX": "VIX", "SPX": "S&P 500", "GC1": "Gold", "UST10Y": "US 10Y yield", "CHF": "CHF vs USD", "JPY": "JPY vs USD", "HY": "US HY spread"}
    # Indicators that have data.
    avail = [k for k in names if k in risk_series and len(risk_series[k].dropna())]
    # Two columns (1:3): picker and correlations on the left, chart on the right.
    k1, k2 = st.columns([1, 3])
    # Indicator to compare with the selected pair.
    ind = k1.selectbox("Compare the pair with", avail, format_func=names.get, key="fx_rs_ind")
    # How to measure each indicator's change: % for prices, bp for yields, points for the VIX.
    kinds = {"VIX": "diff", "SPX": "pct", "GC1": "pct", "UST10Y": "bp", "CHF": "pct", "JPY": "pct", "HY": "bp"}
    # The pair and the chosen indicator on common dates.
    both = pd.concat([market_data.series(pair).rename("pair"), risk_series[ind].rename("ind")], axis=1).dropna()
    # Common dates, cut to the window.
    bw = ui.slice_period(both, per)
    # Chart with two y axes.
    fig2 = make_subplots(specs=[[{"secondary_y": True}]])
    # Left axis: the pair; right axis: the indicator.
    fig2.add_trace(go.Scatter(x=bw.index, y=bw["pair"], name=f"{INSTRUMENTS[pair].name} (left)", line=dict(color=pal.accent)), secondary_y=False)
    fig2.add_trace(go.Scatter(x=bw.index, y=bw["ind"], name=f"{names[ind]} (right)", line=dict(color=pal.series[2])), secondary_y=True)
    # Theme, height, single tooltip, legend.
    fig2.update_layout(template=plotly_template(), height=340, hovermode="x unified", margin=dict(l=8, r=8, t=30, b=8), legend=dict(orientation="h", y=1.1, x=0))
    # No second grid for the right axis.
    fig2.update_yaxes(showgrid=False, secondary_y=True)
    # Draw it in the right column.
    with k2:
        ui.plot(fig2, key="fx_rs_chart")
    # Correlation of the pair with each indicator.
    corr_rows = []
    # For each indicator...
    for k in avail:
        # ...the pair and the indicator on common dates...
        d = pd.concat([market_data.series(pair).rename("pair"), risk_series[k].rename("x")], axis=1).dropna()
        # ...cut to the window.
        d = ui.slice_period(d, per)
        # Weekly changes (returns for prices, bp/points for yields and VIX) before correlating.
        ch = analytics.to_changes(d, {"pair": "pct", "x": kinds[k]}, "W")
        # At least 8 weeks are needed for a correlation.
        if len(ch) >= 8:
            # Correlation of weekly changes and number of weeks used.
            corr_rows.append({"Indicator": names[k], "Correlation of weekly changes": ch["pair"].corr(ch["x"]), "Weeks": len(ch)})
    # Show the correlation table in the left column.
    if corr_rows:
        k1.dataframe(pd.DataFrame(corr_rows).style.format({"Correlation of weekly changes": "{:+.2f}"}), hide_index=True, width="stretch")
        # How to read the correlations.
        k1.caption(f"Over the selected period ({per}). Example: a positive correlation with VIX means {INSTRUMENTS[pair].name} has tended to rise "
                   "when risk aversion rose. Correlations are unstable and do not imply causation.")
