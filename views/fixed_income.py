"""Fixed Income & Rates page - government yield curves, curve spreads, sovereign spreads and monetary policy.

Sections:
    Yield curves       key-tenor cards (2Y/10Y/30Y, changes in bp), curve chart (compare dates or countries) and
                       tenor table. Curves: US Treasuries, German Bunds, euro AAA, Swiss Confederation, UK gilts, JGBs.
    Curve analytics    2s10s-type spreads over time with inversion periods and recession shading; bull/bear
                       steepening/flattening labels (analytics.fixed_income)
    Sovereign spreads  10Y yield of one country minus a chosen benchmark, in bp
    Monetary policy    policy rates, central-bank balance sheets and upcoming meetings
Units: yields in %, changes and spreads in basis points.
"""

from datetime import date, timedelta

import numpy as np
import pandas as pd
import streamlit as st

from terminal import analytics, charts, market_data, storage, ui
from terminal.catalog import CURVES, ECON_SERIES
from terminal.charts import palette
from terminal.config import dates_to_str, fmt_date
from terminal.data_sources import OFFICIAL_LINKS
from terminal.data_updates import staleness

# ============================================================================
# 1. PAGE SETUP
# ============================================================================

ui.page_header("Fixed Income & Rates", "Government curves, spreads and central banks")
# Section buttons: only the selected branch below runs.
section = ui.view_selector("fi_sec", ["Yield curves", "Curve analytics", "Sovereign spreads", "Monetary policy"], label="Section")
# Theme colours.
pal = palette()


# ============================================================================
# 2. HELPERS
# ============================================================================

def curve_points(cid: str, row: pd.Series) -> pd.Series:
    """One date of a curve as a Series indexed by maturity in years (for plotting yield vs maturity)."""
    # Tenor label -> maturity in years, e.g. "10Y" -> 10.0 (x axis of the curve chart).
    ty = market_data.tenor_years(cid)
    # {maturity in years: yield} for the tenors of this curve that have a value.
    s = pd.Series({ty[t]: v for t, v in row.items() if t in ty and pd.notna(v)})
    return s.sort_index()


def asof_row(w: pd.DataFrame, when: pd.Timestamp) -> pd.Series | None:
    """Curve observed on the last date on or before ``when`` (as-of lookup), or None."""
    # Rows up to `when`, ignoring dates where every tenor is missing.
    sub = w.loc[:when].dropna(how="all")
    return sub.iloc[-1] if not sub.empty else None


def card_tenors(cid: str, wanted: tuple[str, ...] = ("2Y", "10Y", "30Y")) -> list[str]:
    """Tenors to show as cards for a curve (2Y/10Y/30Y when available, else the closest ones)."""
    # Maturity in years of each tenor of the curve.
    ty = market_data.tenor_years(cid)
    # Tenors chosen, without duplicates.
    out = []
    for t in wanted:
        # "10Y"[:-1] = "10" -> 10.0 years (the maturity we are looking for).
        target = float(t[:-1])
        # If the tenor does not exist on this curve, take the closest maturity instead.
        best = t if t in ty else min(ty, key=lambda k: abs(ty[k] - target))
        # Avoid showing the same tenor twice.
        if best not in out:
            out.append(best)
    return out


# ============================================================================
# 3. YIELD CURVES
# ============================================================================

if section == "Yield curves":
    # Short rule-based briefing on rates.
    ui.market_briefing("rates")
    # Two columns (2:3): curve picker and countries to compare.
    a, b = st.columns([2, 3])
    # Which government curve to display; other countries can be overlaid.
    cid = a.selectbox("Curve", list(CURVES), format_func=lambda c: CURVES[c].name, key="fi_curve")
    # Other curves to overlay on the chart.
    compare = b.multiselect("Compare other countries (latest)", [c for c in CURVES if c != cid], key="fi_cmp")
    # Make sure every chosen curve is stored.
    market_data.ensure_curves([cid] + compare)
    # History of the main curve: one row per date, one column per tenor.
    w = market_data.curve_wide(cid)
    # No data: warning, then stop the page here.
    if w.empty:
        st.warning("Curve data unavailable (provider error).")
        st.stop()

    # ---- key-tenor cards (same format as the Market Overview)
    h = ui.horizon_selector("fi_card_h", "1D")
    # One card per key tenor.
    rows = []
    # Build snapshot-like rows by hand for 2Y/10Y/30Y, so they can use the same cards as other pages.
    for t in card_tenors(cid):
        # History of this tenor without gaps (empty if the curve has no such tenor).
        s = w[t].dropna() if t in w else pd.Series(dtype=float)
        if s.empty:
            continue
        # Card data: name, last yield, type "yield" (changes in bp), date, sparkline, status.
        row = {"id": f"{cid}_{t}", "name": f"{CURVES[cid].country} {t}", "last": float(s.iloc[-1]), "quote_type": "yield", "change_unit": "bp",
               "last_date": s.index[-1].date(), "market_status": "", "spark": s.iloc[-90:].tolist(), "is_proxy": False,
               "status": staleness(s.index[-1].date(), CURVES[cid].frequency), "units": "% yield", "currency": ""}
        # Changes over 1D ... 1Y in basis points.
        row.update({hh: analytics.horizon_change(s, hh, "bp") for hh in ui.HORIZON_OPTIONS})
        rows.append(row)
    # Draw the cards with the selected horizon.
    ui.cards(pd.DataFrame(rows), h)
    # Monthly curve (Switzerland): warn that short horizons compare monthly points.
    if CURVES[cid].frequency == "M":
        st.caption("Monthly curve: 1D/1W compare the last two monthly observations.")

    # ---- curve chart
    # Latest date with at least one yield.
    last_d = w.dropna(how="all").index[-1]
    # Comparison curves: number of calendar days back (None = last close of the previous year).
    opts = {"1 week ago": 7, "1 month ago": 30, "3 months ago": 91, "1 year ago": 365, "Start of year": None}
    # Which past curves to compare with today's.
    sel = st.multiselect("Compare with", list(opts) + ["Custom date"], default=["1 month ago", "1 year ago"], key="fi_dates")
    # Today's curve, labelled with its name and date.
    curves = {f"{CURVES[cid].name.split('(')[0].strip()} {fmt_date(last_d)}": curve_points(cid, w.loc[last_d])}
    # Add each comparison curve chosen by the user.
    for o in sel:
        # Custom date: a date picker (default two years ago).
        if o == "Custom date":
            d = st.date_input("Custom date", last_d - timedelta(days=730), min_value=w.index[0].date(), max_value=last_d.date(),
                              format="DD/MM/YYYY", key="fi_cd")
            when = pd.Timestamp(d)
        elif o == "Start of year":
            # Start of year = last close of the previous year.
            when = pd.Timestamp(year=last_d.year - 1, month=12, day=31)
        else:
            # Otherwise: N days before the latest date.
            when = last_d - pd.Timedelta(days=opts[o])
        # Curve on the last available date on or before the requested one.
        r = asof_row(w, when)
        # If a curve exists on (or before) that date, add it with its real date.
        if r is not None:
            curves[f"{o} ({fmt_date(r.name)})"] = curve_points(cid, r)
    # Latest curve of each country chosen for comparison.
    for c2 in compare:
        # Latest curve of another country.
        w2 = market_data.curve_wide(c2)
        if not w2.empty:
            d2 = w2.dropna(how="all").index[-1]
            curves[f"{CURVES[c2].name.split('(')[0].strip()} {fmt_date(d2)}"] = curve_points(c2, w2.loc[d2])
    # Chart of all selected curves (yield vs maturity).
    ui.plot(charts.curve_chart(curves, f"{CURVES[cid].name}"), key="fi_curvechart")
    # Description and source of the curve.
    ui.source_note(f"{CURVES[cid].notes} Source: {CURVES[cid].source_url}")

    # ---- tenor table
    rows = []
    # One table row per tenor.
    for t in w.columns:
        # History of this tenor without gaps.
        s = w[t].dropna()
        if s.empty:
            continue

        # Change in bp vs the last yield at least `days` days earlier.
        def d(days):
            # Yields at least `days` days before the latest one; the last of them is the reference.
            r = s.loc[: s.index[-1] - pd.Timedelta(days=days)]
            return (s.iloc[-1] - r.iloc[-1]) * 100 if len(r) else np.nan

        # Yields up to 31 December of last year: the last one is the YTD reference.
        ytd = s.loc[: pd.Timestamp(year=s.index[-1].year - 1, month=12, day=31)]
        # Row: tenor, yield, date and changes in bp over 1D ... 1Y.
        rows.append({"Tenor": t, "Yield %": s.iloc[-1], "As of": fmt_date(s.index[-1]), "1D bp": (s.iloc[-1] - s.iloc[-2]) * 100 if len(s) > 1 else np.nan,
                     "1W bp": d(7), "1M bp": d(30), "3M bp": d(91), "YTD bp": (s.iloc[-1] - ytd.iloc[-1]) * 100 if len(ytd) else np.nan, "1Y bp": d(365)})
    # Table of every tenor.
    t = pd.DataFrame(rows)
    # Change columns (colour and sign).
    chg_cols = ["1D bp", "1W bp", "1M bp", "3M bp", "YTD bp", "1Y bp"]
    # Formats: yields with 3 decimals, changes with a sign; blue = higher yield, amber = lower.
    st.dataframe(t.style.format({"Yield %": "{:.3f}", **{c: "{:+.1f}" for c in chg_cols}}, na_rep="N/A").map(
        lambda v: f"color:{pal.up_neutral}" if ui.is_num(v) and v > 0 else (f"color:{pal.down_neutral}" if ui.is_num(v) and v < 0 else ""), subset=chg_cols),
        hide_index=True, width="stretch")
    st.caption("Changes in basis points. Colours show direction only (blue = higher yield, amber = lower): rising yields are not inherently good or bad.")
    # Button to download the whole curve history as CSV.
    ui.csv_download(w, f"curve_{cid}.csv", key="fi_dl")


# ============================================================================
# 4. CURVE ANALYTICS
# ============================================================================

elif section == "Curve analytics":
    # Which curve to analyse.
    cid = st.selectbox("Curve", list(CURVES), format_func=lambda c: CURVES[c].name, key="fi_ca_curve")
    market_data.ensure_curves([cid])
    # Stop if the curve has no data.
    w = market_data.curve_wide(cid)
    if w.empty:
        st.stop()
    # Tenors available on this curve.
    cols = list(w.columns)
    # Classic curve spreads (2s10s, 5s30s, 3m10y ...) that exist on this curve.
    presets = [(a_, b_) for a_, b_ in [("2Y", "10Y"), ("5Y", "30Y"), ("3M", "10Y"), ("2Y", "30Y"), ("1Y", "10Y")] if a_ in cols and b_ in cols]
    # Three columns: spread choice, then the custom short and long tenors.
    a, b, c = st.columns(3)
    # Labels such as "2Y10Y", plus "Custom".
    spread_opts = [f"{x}{y}" for x, y in presets] + ["Custom"]
    choice = a.selectbox("Spread", spread_opts, key="fi_ca_sp")
    # Custom spread: the user picks both tenors.
    if choice == "Custom" or not presets:
        short = b.selectbox("Short tenor", cols, index=0, key="fi_ca_s")
        long = c.selectbox("Long tenor", cols, index=len(cols) - 1, key="fi_ca_l")
    else:
        # Preset: take the pair matching the chosen label.
        short, long = presets[spread_opts.index(choice)]
    # Time window of the chart.
    per = ui.period_selector("fi_ca_per", "10Y", ["1Y", "3Y", "5Y", "10Y", "MAX"])
    # Long minus short yield, in basis points, over the full history.
    sp = analytics.curve_spread_bp(w[long], w[short])
    # Spread over the chosen window.
    spw = ui.slice_period(sp, per)
    # Spread chart with a zero line.
    fig = charts.line_chart(spw.to_frame(f"{short}{long} spread (bp)"), yaxis_title="bp", hline=0, range_selector=False, uirev=f"sp{cid}{short}{long}{per}")
    # Shade every period where the spread was negative (inverted curve).
    for r in analytics.inversion_periods(spw).itertuples():
        # Red band over the inversion period.
        fig.add_vrect(x0=r.start, x1=r.end, fillcolor=pal.neg, opacity=0.12, line_width=0)
    # US curve: add the recession shading.
    if cid == "UST":
        market_data.ensure_econ(["US_REC"])
        # For the US curve, also shade NBER recessions (inversions often preceded them).
        charts.add_recessions(fig, market_data.econ_raw("US_REC"), spw.index.min() if len(spw) else None)
    # Draw the chart.
    ui.plot(fig, key="fi_ca_spread")
    # Legend of the shading, latest value and its percentile within the window.
    st.caption(f"Red shading = inversion ({long} below {short}); grey = NBER recessions (US). Latest: {sp.iloc[-1]:+.1f} bp on {fmt_date(sp.index[-1])}, "
               f"percentile over window {analytics.percentile_rank_last(spw):.0f}.")
    # Every inversion episode over the full history.
    inv = analytics.inversion_periods(sp)
    if not inv.empty:
        # Expandable table of those episodes.
        with st.expander(f"Historical inversion periods ({len(inv)})"):
            st.dataframe(dates_to_str(inv, ["start", "end"]).style.format({"min_bp": "{:.0f}"}), hide_index=True, width="stretch")


# ============================================================================
# 5. SOVEREIGN SPREADS
# ============================================================================

elif section == "Sovereign spreads":
    # Monthly 10-year government yields of each country (OECD data via FRED).
    ids_ = ["DE_10Y_M", "FR_10Y_M", "IT_10Y_M", "ES_10Y_M", "NL_10Y_M", "US_10Y_M", "GB_10Y_M", "CH_10Y_M", "JP_10Y_M", "CA_10Y_M", "AU_10Y_M", "KR_10Y_M"]
    # Make sure the monthly yields are stored, then put them side by side.
    market_data.ensure_econ(ids_, "sovereign yields")
    ywide = market_data.econ_wide(ids_)
    # No data: warning and stop.
    if ywide.empty:
        st.warning("Sovereign yields unavailable.")
        st.stop()
    # Country name of each series.
    country = {c: ECON_SERIES[c].country for c in ywide.columns}
    # Three columns (1:3:2): benchmark, countries, time window.
    a, b, c = st.columns([1, 3, 2])
    # Benchmark country (Germany by default).
    bench = a.selectbox("Benchmark", list(ywide.columns), index=list(ywide.columns).index("DE_10Y_M") if "DE_10Y_M" in ywide else 0,
                        format_func=country.get, key="fi_ss_bench")
    # Every other country can be compared with it.
    others = [x for x in ywide.columns if x != bench]
    # Countries pre-selected.
    default = [x for x in ["FR_10Y_M", "IT_10Y_M", "ES_10Y_M", "US_10Y_M", "CH_10Y_M"] if x in others]
    # Country picker; its key includes the benchmark so the choice is kept per benchmark.
    pick = b.multiselect("Countries", others, default=default, format_func=country.get, key=f"fi_ss_pick_{bench}")
    with c:
        per = ui.period_selector("fi_ss_per", "3Y", ["1Y", "3Y", "5Y", "10Y", "MAX"])
    # At least one country chosen: draw the spreads.
    if pick:
        # Spread of each country over the benchmark, in bp (e.g. Italy - Germany).
        spreads = pd.DataFrame({f"{country[x]} − {country[bench]}": (ywide[x] - ywide[bench]) * 100 for x in pick}).dropna(how="all")
        win = ui.slice_period(spreads, per)  # sliced before plotting so the y-axis fits the chosen period
        # Spread chart with a zero line.
        ui.plot(charts.line_chart(win, yaxis_title="10Y spread (bp, monthly averages)", hline=0, range_selector=False, uirev=f"sovsp{bench}{per}"), key="fi_sovsp")
    ui.source_note("OECD long-term interest rates (monthly averages of 10Y benchmark yields) via FRED.")


# ============================================================================
# 6. MONETARY POLICY
# ============================================================================

else:
    # Policy rates of seven central banks.
    pol = ["US_FF_UPPER", "EA_DFR", "GB_BANKRATE", "CH_POLICY", "CA_POLICY", "JP_POLICY", "AU_POLICY"]
    # Plus the balance sheets of the Fed, ECB and BoJ.
    market_data.ensure_econ(pol + ["US_WALCL", "EA_ECB_ASSETS", "JP_BOJ_ASSETS"], "policy rates")
    # Make sure the calendar is stored (for upcoming meetings).
    market_data.ensure_calendar()
    # One table row per central bank.
    rows = []
    # For each policy rate...
    for sid in pol:
        # ...its history as published.
        s = market_data.econ_raw(sid)
        # No data: row with N/A.
        if s.empty:
            rows.append({"Central bank / rate": ECON_SERIES[sid].name, "Rate %": np.nan, "Source": "unavailable"})
            continue
        # Dates on which the policy rate changed; the last one is the latest decision.
        chg = s[s.diff().abs() > 1e-9]
        # Current rate, date, last change date and size in bp, and source.
        rows.append({"Central bank / rate": ECON_SERIES[sid].name, "Rate %": s.iloc[-1], "As of": fmt_date(s.index[-1]),
                     "Last change": fmt_date(chg.index[-1]) if len(chg) else "N/A",
                     "Change (bp)": (s.diff()[chg.index[-1]] * 100) if len(chg) else np.nan, "Source": ECON_SERIES[sid].provider_label})
    # Table of policy rates.
    st.dataframe(pd.DataFrame(rows).style.format({"Rate %": "{:.2f}", "Change (bp)": "{:+.0f}"}, na_rep="N/A"), hide_index=True, width="stretch")
    # All policy rates side by side (one column each).
    w = market_data.econ_wide(pol)
    # Time window of the chart.
    per = ui.period_selector("fi_pol_p", "10Y", ["1Y", "3Y", "5Y", "10Y", "MAX"])
    # ffill: policy rates stay at their level between decisions, so gaps are filled with the last value.
    ui.plot(charts.line_chart(ui.slice_period(w.ffill(), per), yaxis_title="%", labels={k: ECON_SERIES[k].name for k in w.columns},
                        range_selector=False, uirev=f"pol{per}"), key="fi_pol")
    # Balance sheets section.
    st.markdown("**Central bank balance sheets**")
    # Raw values (display=False: no y/y transformation).
    bs = market_data.econ_wide(["US_WALCL", "EA_ECB_ASSETS", "JP_BOJ_ASSETS"], display=False)
    if not bs.empty:
        # Display names with their units.
        names = {"US_WALCL": "Fed (USD tn)", "EA_ECB_ASSETS": "Eurosystem (EUR tn)", "JP_BOJ_ASSETS": "BoJ (JPY 100tn)"}
        # Balance sheets in trillions of local currency (source data are in millions).
        bsn = pd.DataFrame({names[c]: bs[c] / 1e6 for c in names if c in bs})
        # Chart; ffill(limit=8) bridges short gaps between weekly/monthly publications.
        ui.plot(charts.line_chart(ui.slice_period(bsn.ffill(limit=8), per), yaxis_title="Local currency, trillions", range_selector=False, uirev=f"bs{per}"), key="fi_bs")
    st.markdown("**Upcoming meetings**")
    # Calendar of the next 200 days.
    cal = storage.load_calendar(date.today(), date.today() + timedelta(days=200))
    # Upcoming central-bank meetings from the stored calendar.
    cb = cal[cal["category"] == "Central bank"] if not cal.empty else cal
    # Table of the next 12 central-bank meetings.
    if not cb.empty:
        ev = cb[["event_date", "country", "event", "source"]].head(12).copy()
        # Dates in the house format.
        ev["event_date"] = ev["event_date"].map(ui.fmt_date)
        st.dataframe(ev, hide_index=True, width="stretch",
                     column_config={"event_date": "Date", "country": "Country", "event": "Event", "source": "Source"})
    # Source note with links to the official calendar pages.
    st.caption("Parsed from official calendars (Fed, ECB, BoE, SNB, BoJ). Official pages: " + " · ".join(f"[{k}]({v})" for k, v in OFFICIAL_LINKS.items() if "Fed" not in k and "European" not in k))
    # Recent central-bank press releases from the stored headlines.
    news = storage.load_news(limit=400)
    st.markdown("**Latest official announcements**")
    ui.news_list(news[news["category"] == "Central banks"].head(12), 12, show_summary=False)
