"""Macroeconomics page - where each economy stands and why it matters for markets.

Economies: United States, euro area, Switzerland, United Kingdom, Japan, China.
Sections:
    Overview                    six cards per economy with plain-language readings (analytics.macro) and a table
                                comparing all economies
    Inflation & central banks   inflation, core inflation and the policy rate vs the 2% target; inflation across economies
    Growth & jobs               real GDP growth, unemployment, a monthly activity indicator, cross-country comparison
    Liquidity                   Fed and ECB balance sheets, US financial conditions (Chicago Fed NFCI)
    Release monitor             every indicator: latest and previous value, observation period, status, source
Stale sources (latest observation too old) are shown as N/A rather than as current data.
"""

import numpy as np
import pandas as pd
import streamlit as st

from terminal import analytics, charts, market_data, ui
from terminal.catalog import ECON_SERIES
from terminal.charts import palette
from terminal.config import fmt_date

# ============================================================================
# 1. PAGE SETUP AND THE INDICATORS OF EACH ECONOMY
# ============================================================================

ui.page_header("Macroeconomics", "Where each economy stands, and why it matters for markets · official statistics")
# Theme colours.
pal = palette()

# Key indicators per economy (None = no free, current source). Targets are the central banks' published inflation goals.
ECONOMIES = {
    "United States": dict(short="US", cb="Fed", infl="US_CPI", core="US_CORE_CPI", unemp="US_UNRATE", gdp="US_GDP", policy="US_FF_UPPER",
                          target=2.0, activity="US_INDPRO", policy_label="Fed funds rate (upper bound)", real_ref="US_CORE_PCE",
                          note="The Fed targets 2% on the PCE price index; CPI is shown because it is the market-moving release."),
    "Euro Area": dict(short="EA", cb="ECB", infl="EA_HICP", core="EA_HICP_CORE", unemp="EA_UNEMP", gdp="EA_GDP", policy="EA_DFR",
                      target=2.0, activity="EA_IP", policy_label="ECB deposit rate", note=""),
    "Switzerland": dict(short="CH", cb="SNB", infl="CH_CPI", core=None, unemp="CH_UNEMP", gdp="CH_GDP", policy="CH_POLICY",
                        target=2.0, activity=None, policy_label="SNB policy rate",
                        note="The SNB defines price stability as inflation between 0% and 2%."),
    "United Kingdom": dict(short="UK", cb="BoE", infl="GB_CPI", core="GB_CORE_CPI", unemp="GB_UNEMP", gdp="GB_GDP", policy="GB_BANKRATE",
                           target=2.0, activity=None, policy_label="Bank Rate", note=""),
    "Japan": dict(short="JP", cb="BoJ", infl="JP_CPI", core=None, unemp="JP_UNEMP", gdp="JP_GDP", policy="JP_POLICY",
                  target=2.0, activity=None, policy_label="Call money rate (policy proxy)",
                  note="Japanese CPI: no free source is currently updated (the OECD mirror stopped in 2021)."),
    "China": dict(short="CN", cb="PBoC", infl="CN_CPI", core=None, unemp=None, gdp=None, policy=None, target=None, activity="CN_EXPORTS",
                  policy_label="", note="Free Chinese data are limited: CPI (NBS via OECD) and exports only."),
}
# Names of the six economies, in display order.
COUNTRIES = list(ECONOMIES)
# Placeholder for "no current data": cards and charts show N/A instead.
EMPTY = pd.Series(dtype=float, index=pd.DatetimeIndex([]))
# Every series id used by the Overview cards (downloaded together).
ALL_IDS = sorted({v for e in ECONOMIES.values() for k, v in e.items() if k in ("infl", "core", "unemp", "gdp", "policy", "activity") and v})

# Section buttons: only the selected branch below runs.
section = ui.view_selector("mc_sec", ["Overview", "Inflation & central banks", "Growth & jobs", "Liquidity", "Release monitor"], label="Section")


# ============================================================================
# 2. HELPERS
# ============================================================================

def _country(key: str) -> str:
    """Economy buttons; the choice is remembered in st.session_state across the page's sections."""
    # Each section has its own buttons, but they all share the last economy chosen.
    saved = st.session_state.get("mc_country", "United States")
    # Economy buttons; `or saved` keeps the previous choice if the user un-clicks the button.
    val = st.segmented_control("Economy", COUNTRIES, default=saved, key=key, label_visibility="collapsed") or saved
    # Remember the choice for the other sections.
    st.session_state["mc_country"] = val
    return val


def _get(sid: str | None) -> pd.Series:
    """Display series of ``sid`` if its latest observation is recent enough, else an empty series (shown as N/A)."""
    # No series id (indicator not available for this economy): empty series.
    if not sid:
        return EMPTY
    # The series as displayed (e.g. CPI as % y/y).
    s = market_data.econ_display(sid)
    # Series whose source stopped updating are hidden rather than shown as if current.
    return s if analytics.is_current(s, ECON_SERIES[sid].frequency) else EMPTY


def _period(s: pd.Series) -> str:
    """Label of the latest observation period: 'Oct 2026' for monthly data, 'Q3 2026' for quarterly data."""
    # Date of the latest observation.
    d = s.index[-1]
    # More than 60 days between the last two observations = quarterly data.
    return f"Q{(d.month - 1) // 3 + 1} {d.year}" if len(s) > 1 and (s.index[-1] - s.index[-2]).days > 60 else f"{d:%b %Y}"


def _real_ref(e: dict) -> tuple[pd.Series, str]:
    """Inflation measure used for the real policy rate: the central bank's own target measure where known
    (US core PCE), else core inflation, else headline inflation.
    """
    # Try core PCE first, then core inflation, then headline inflation.
    for key, lab in [("real_ref", "core PCE"), ("core", "core inflation"), ("infl", "inflation")]:
        # The first one with current data is used.
        s = _get(e.get(key))
        if len(s):
            return s, lab
    return EMPTY, ""


def _cards(e: dict) -> list[tuple[str, str, str, str]]:
    """The six Overview cards of one economy: inflation, core inflation, unemployment, GDP growth, policy rate
    and real policy rate, each with a plain-language reading.
    """
    # The six tiles: (title, value, reading, colour).
    tiles = []
    # Latest data of the five headline indicators of this economy.
    infl, core, un, gdp, pol = (_get(e[k]) for k in ("infl", "core", "unemp", "gdp", "policy"))
    # Headline and core inflation tiles.
    for lab, s in [("Inflation", infl), ("Core inflation", core)]:
        # Data available: value, period and plain-language reading vs the target.
        if len(s):
            tiles.append((f"{lab} · {_period(s)}", f"{s.iloc[-1]:.1f}% y/y",
                          analytics.inflation_reading(s.iloc[-1], analytics.change_over(s, 3), e["target"]), ""))
        else:
            # No data: N/A, and why (no free source, or not defined for this economy).
            tiles.append((lab, "N/A", "no current free source" if e[{"Inflation": "infl", "Core inflation": "core"}[lab]] else "not available", ""))
    # Unemployment tile: level and 6-month trend.
    if len(un):
        tiles.append((f"Unemployment · {_period(un)}", f"{un.iloc[-1]:.1f}%", analytics.unemployment_reading(analytics.change_over(un, 6)), ""))
    else:
        tiles.append(("Unemployment", "N/A", "not available", ""))
    # GDP growth tile: level and reading (contraction, weak, moderate, strong).
    if len(gdp):
        tiles.append((f"GDP growth · {_period(gdp)}", f"{gdp.iloc[-1]:+.1f}% y/y", analytics.growth_reading(gdp.iloc[-1]), ""))
    else:
        tiles.append(("GDP growth", "N/A", "not available", ""))
    # Policy-rate tile: level and 6-month change.
    if len(pol):
        tiles.append((f"{e['cb']} policy rate", f"{pol.iloc[-1]:.2f}%", analytics.policy_reading(analytics.change_over(pol, 6)), ""))
        # Inflation measure used for the real rate.
        ref, ref_lab = _real_ref(e)
        # Real policy rate tile (policy rate - inflation).
        if len(ref):
            # Real policy rate = policy rate - inflation.
            real = pol.iloc[-1] - ref.iloc[-1]
            tiles.append((f"Real policy rate (vs {ref_lab})", f"{real:+.1f}%", analytics.real_rate_reading(real), ""))
    else:
        # No policy rate available.
        tiles.append(("Policy rate", "N/A", "not available", ""))
    return tiles


# ============================================================================
# 3. OVERVIEW
# ============================================================================

if section == "Overview":
    # Short rule-based briefing on macro.
    ui.market_briefing("macro")
    # Make sure every headline series is stored.
    market_data.ensure_econ(ALL_IDS, "macro indicators")
    # Economy buttons.
    ctry = _country("mc_ov_c")
    # Description of the selected economy (its series ids, target...).
    e = ECONOMIES[ctry]
    # Section title with the definitions in a tooltip.
    ui.section(f"{ctry} at a glance",
              "Inflation: how fast prices rise (y/y). Core excludes food & energy and shows the underlying trend. "
              "Unemployment: share of the labour force without a job. GDP growth: change in real output vs a year earlier. "
              "Real policy rate = policy rate − inflation (core PCE for the US, core where available elsewhere): positive = monetary policy is braking the economy.")
    # The six tiles.
    ui.stat_tiles(_cards(e))
    # Economy-specific note (e.g. the SNB's 0-2% target), if any.
    if e["note"]:
        st.caption(e["note"])

    # Comparison table of the six economies.
    ui.section("All economies side by side", "Latest value of each headline indicator. N/A = no free source with current data.")
    # One row per economy.
    rows = []
    for c, ee in ECONOMIES.items():
        # Current series of the five headline indicators.
        vals = {k: _get(ee[k]) for k in ("infl", "core", "unemp", "gdp", "policy")}
        # Latest value of each (NaN if missing).
        last = {k: (float(v.iloc[-1]) if len(v) else np.nan) for k, v in vals.items()}
        # Inflation measure for the real rate.
        r_s, _ = _real_ref(ee)
        ref = float(r_s.iloc[-1]) if len(r_s) else np.nan
        # One row per economy for the side-by-side table (NaN -> shown as empty).
        rows.append({"Economy": c, "Inflation % y/y": last["infl"], "Core inflation %": last["core"], "Unemployment %": last["unemp"],
                     "GDP growth % y/y": last["gdp"], "Policy rate %": last["policy"], "Real policy rate %": last["policy"] - ref,
                     "Latest inflation data": _period(vals["infl"]) if len(vals["infl"]) else "N/A"})
    # Number formats of the table (1 or 2 decimals, sign for the real rate).
    fmt = {k: "{:.1f}" for k in ["Inflation % y/y", "Core inflation %", "Unemployment %", "GDP growth % y/y"]}
    fmt |= {"Policy rate %": "{:.2f}", "Real policy rate %": "{:+.1f}"}
    # Draw the table. A pandas Styler formats the numbers and shows a missing value as "N/A" (column_config
    # number formats would display it as "None").
    st.dataframe(pd.DataFrame(rows).style.format(fmt, na_rep="N/A"), hide_index=True, width="stretch")
    # Caveat about national definitions.
    st.caption("Definitions differ across countries (US CPI vs euro-area HICP; national vs harmonised unemployment): compare trends, not decimals. "
               "Real policy rate uses realised inflation, a simplification of the expected-inflation concept.")
    # Sources.
    ui.source_note("FRED (BLS, BEA, Fed), Eurostat, ECB, SNB, ONS, Bank of England, OECD Data Explorer. Where to go next: "
                  "Inflation & central banks · Growth & jobs · Liquidity · Release monitor (every indicator in detail).")


# ============================================================================
# 4. INFLATION AND CENTRAL BANKS
# ============================================================================

elif section == "Inflation & central banks":
    # Economy buttons and its description.
    ctry = _country("mc_in_c")
    e = ECONOMIES[ctry]
    # Inflation, core inflation and policy-rate series of this economy (those that exist).
    ids_ = [i for i in (e["infl"], e["core"], e["policy"]) if i]
    # Make sure they are stored, plus the headline inflation of every economy.
    market_data.ensure_econ(ids_ + [ECONOMIES[c]["infl"] for c in COUNTRIES], "inflation data")
    # Time window.
    per = ui.period_selector("mc_in_p", "10Y", ["3Y", "5Y", "10Y", "MAX"])
    # Section title and explanation.
    ui.section(f"{ctry}: inflation vs the {e['cb']} policy rate",
              "Central banks raise rates when inflation runs above target, to slow demand, and cut when it falls back. "
              "When the policy line sits well above inflation, policy is restrictive; well below, it is supportive. "
              "This drives bond yields and the currency.")
    # Lines of the chart: inflation, core inflation and policy rate.
    series = {"Inflation % y/y": _get(e["infl"]), "Core inflation % y/y": _get(e["core"]),
              f"{e['policy_label'] or 'Policy rate'} %": market_data.econ_display(e["policy"]) if e["policy"] else EMPTY}
    # Keep the lines that have data.
    df = pd.DataFrame({k: v for k, v in series.items() if len(v)})
    # No data: information box.
    if df.empty:
        st.info("No current inflation data for this economy from free sources.")
    else:
        # Policy rates change rarely: carry the last value forward so the lines are continuous.
        df = df.ffill().loc[df.index >= df.dropna(how="all").index.min()]
        # Month-end values over the chosen window.
        fig = charts.line_chart(ui.slice_period(df.resample("ME").last(), per), yaxis_title="%", height=400, range_selector=False, uirev=f"inf{ctry}{per}")
        # Add the target line if the economy has one.
        if e["target"]:
            # Dashed line at the central bank's inflation target.
            fig.add_hline(y=e["target"], line=dict(color=pal.muted, dash="dash", width=1), annotation_text=f"{e['target']:g}% target", annotation_font_size=10)
        # Draw the chart.
        ui.plot(fig, key="mc_in_chart")
        st.caption("Monthly; the policy rate is the end-of-month level. " + (e["note"] or ""))

    # Second chart: headline inflation of every economy.
    ui.section("Inflation across economies", "Headline inflation, y/y. Shows whether inflation pressures are global or local.")
    # `:=` assigns and tests at the same time: keep only economies that have current data.
    w = pd.DataFrame({c: s_ for c in COUNTRIES if len(s_ := _get(ECONOMIES[c]["infl"]))})
    # Draw it if at least one economy has data.
    if not w.empty:
        fig = charts.line_chart(ui.slice_period(w.resample("ME").last(), per), yaxis_title="% y/y", height=380, range_selector=False, hline=2.0, uirev=f"infx{per}")
        ui.plot(fig, key="mc_in_x")
        st.caption("Dashed line = 2%, the inflation goal of most major central banks. Different national definitions: compare trends.")


# ============================================================================
# 5. GROWTH AND JOBS
# ============================================================================

elif section == "Growth & jobs":
    # Economy buttons and its description.
    ctry = _country("mc_gr_c")
    e = ECONOMIES[ctry]
    # Make sure GDP, unemployment and activity series are stored (this economy and all others).
    market_data.ensure_econ([i for i in (e["gdp"], e["unemp"], e["activity"]) if i] + [ECONOMIES[c]["gdp"] for c in COUNTRIES if ECONOMIES[c]["gdp"]]
                       + [ECONOMIES[c]["unemp"] for c in COUNTRIES if ECONOMIES[c]["unemp"]], "growth data")
    # Time window.
    per = ui.period_selector("mc_gr_p", "10Y", ["3Y", "5Y", "10Y", "MAX"])
    # US recession dates (NBER) are shaded on the US charts only.
    rec = market_data.econ_raw("US_REC") if ctry == "United States" else None
    # Two charts side by side: GDP growth and unemployment.
    a, b = st.columns(2)
    # (column, series id, title, explanation) of each chart.
    for col, sid, title, help_ in [
        (a, e["gdp"], "Real GDP growth (% y/y)", "Total output of the economy after inflation, vs a year earlier. Below 0 = the economy is shrinking."),
        (b, e["unemp"], "Unemployment rate (%)", "Rising unemployment is the clearest sign of an economic slowdown; it usually leads central banks to cut rates."),
    ]:
        with col:
            # Title with explanation.
            ui.section(title, help_)
            # Current data of this series.
            s = _get(sid)
            # Not available: say so and skip this chart.
            if s.empty:
                st.caption("Not available from free sources for this economy.")
                continue
            # Line chart over the window (zero line for GDP).
            fig = charts.line_chart(ui.slice_period(s, per).to_frame(ECON_SERIES[sid].name), height=300, range_selector=False,
                               hline=0 if "GDP" in title else None, uirev=f"gr{sid}{per}")
            # US: shade the recessions.
            if rec is not None:
                charts.add_recessions(fig, rec, ui.slice_period(s, per).index.min())
            # Draw the chart, then its latest value and source.
            ui.plot(fig, key=f"mc_gr_{sid}")
            st.caption(f"Latest {s.iloc[-1]:.1f} ({_period(s)}) · {ECON_SERIES[sid].provider_label}")
    # Monthly activity indicator (industrial production, exports), if this economy has one.
    if e["activity"]:
        s = _get(e["activity"])
        # Draw it only if current data exist.
        if len(s):
            ui.section(f"Monthly activity: {ECON_SERIES[e['activity']].name}",
                      "Published monthly, faster than GDP: an early read of the industrial cycle." +
                      (" Chinese exports are used as a proxy for factory activity (official PMIs are not freely available)." if ctry == "China" else ""))
            ui.plot(charts.line_chart(ui.slice_period(s, per).to_frame(f"{ECON_SERIES[e['activity']].name} (% y/y)"), height=280, range_selector=False,
                                hline=0, uirev=f"act{ctry}{per}"), key="mc_gr_act")
    # Explain the grey bands on US charts.
    if rec is not None:
        st.caption("Grey bands = NBER-dated US recessions.")

    # Comparison of all economies.
    ui.section("Across economies", "Compare where each economy is in its cycle.")
    # Two charts side by side.
    x1, x2 = st.columns(2)
    # (column, indicator, title): GDP growth and unemployment.
    for col, k, lab in [(x1, "gdp", "Real GDP growth (% y/y)"), (x2, "unemp", "Unemployment rate (%)")]:
        w = pd.DataFrame({c: s_ for c in COUNTRIES if len(s_ := _get(ECONOMIES[c][k]))})
        # No economy has data: skip this chart.
        if w.empty:
            continue
        # Align the economies on quarter-ends (GDP) or month-ends (unemployment).
        w = w.resample("QE" if k == "gdp" else "ME").last()
        # Draw it in its column.
        with col:
            ui.plot(charts.line_chart(ui.slice_period(w, per), title=lab, height=320, range_selector=False, hline=0 if k == "gdp" else None,
                                uirev=f"grx{k}{per}"), key=f"mc_grx_{k}")
    # Caveat about national definitions.
    st.caption("National definitions differ (e.g. Swiss unemployment is the OECD harmonised quarterly rate): compare trends, not levels to the decimal.")


# ============================================================================
# 6. LIQUIDITY
# ============================================================================

elif section == "Liquidity":
    # Fed and ECB balance sheets, and US financial conditions.
    ids_ = ["US_WALCL", "EA_ECB_ASSETS", "US_NFCI"]
    # Make sure they are stored.
    market_data.ensure_econ(ids_, "liquidity indicators")
    # Time window.
    per = ui.period_selector("mc_liq_p", "10Y", ["3Y", "5Y", "10Y", "MAX"])
    # (series, title, divisor to convert the units, explanation) of each chart.
    items = [
        ("US_WALCL", "Fed balance sheet (USD trillion)", 1e6,
         "When the Fed buys bonds (QE) its balance sheet grows and injects cash into the financial system, which tends to support "
         "asset prices. Shrinking it (QT) withdraws that cash."),
        ("EA_ECB_ASSETS", "ECB balance sheet (EUR trillion)", 1e6, "Same idea for the euro area: a growing balance sheet = more liquidity."),
        ("US_NFCI", "US financial conditions (Chicago Fed NFCI)", 1.0,
         "Summarises borrowing costs, credit spreads, volatility and lending standards. Above 0 = tighter than average (harder to borrow), "
         "below 0 = looser. Tightening conditions often precede weaker growth."),
    ]
    # One chart per indicator.
    for sid, title, scale, help_ in items:
        # Title with explanation.
        ui.section(title, help_)
        # Series as displayed.
        s = market_data.econ_display(sid)
        # Not downloaded yet.
        if s.empty:
            st.caption("Not available yet (downloaded in the background).")
            continue
        # Balance sheets: millions -> trillions.
        s = s / scale
        # Line chart over the window (zero line for the NFCI).
        ui.plot(charts.line_chart(ui.slice_period(s, per).to_frame(title), height=280, range_selector=False, hline=0 if sid == "US_NFCI" else None,
                            uirev=f"liq{sid}{per}"), key=f"mc_liq_{sid}")
        # Change over the last 12 months, shown under the chart.
        ch = analytics.change_over(s, 12)
        # Latest value, date and 12-month change.
        st.caption(f"Latest {s.iloc[-1]:,.2f} ({fmt_date(s.index[-1])}), {ch:+,.2f} over 12 months · {ECON_SERIES[sid].provider_label}")


# ============================================================================
# 7. RELEASE MONITOR
# ============================================================================

else:
    # Introduction of the release monitor.
    st.caption("Every indicator in detail: latest and previous value, observation period and source. Use the filters to narrow down.")
    # Categories offered in the filter.
    CATS = ["Inflation", "Growth", "Labour", "Consumption", "Housing", "Policy", "Trade"]
    # Two filters side by side: economies and categories.
    a, b = st.columns(2)
    ctry = a.multiselect("Economies", COUNTRIES, default=["United States", "Euro Area", "Switzerland"], key="mc_rm_c")
    cats = b.multiselect("Categories", CATS, default=["Inflation", "Growth", "Labour"], key="mc_rm_k")
    # Every catalogued series matching the selected economies and categories.
    sel = [s.id for s in ECON_SERIES.values() if s.country in ctry and s.category in cats]
    # Make sure the selected series are stored.
    market_data.ensure_econ(sel, "macro indicators")
    # Table of every selected series.
    tbl = market_data.econ_release_table(sel)
    # Nothing selected: information box and stop.
    if tbl.empty:
        st.info("Select at least one economy and one category.")
        st.stop()
    # Columns without free data (consensus) or of little use here are hidden.
    tbl = tbl.drop(columns=["Consensus", "Surprise", "Z-score (10y)", "SA", "Retrieved"], errors="ignore")
    # Draw the table with a mini-chart column and readable formats.
    st.dataframe(tbl.drop(columns=["id"]), hide_index=True, width="stretch", height=560,
                 column_config={"spark": st.column_config.LineChartColumn("History (last 36 obs)", width="medium"),
                                "Actual": st.column_config.NumberColumn(format="%.2f"), "Previous": st.column_config.NumberColumn(format="%.2f"),
                                "Change": st.column_config.NumberColumn(format="%+.2f"),
                                "Period": st.column_config.TextColumn("Observation period", help="Period the data refers to (not the publication date)")})
    # Button to download the table as CSV.
    ui.csv_download(tbl.drop(columns=["spark"]).set_index("id"), "macro_monitor.csv", key="mc_dl")
    # Expandable box with the method and limitations.
    ui.methodology("""
* **Actual / Previous** use the transform shown in *Units* (e.g. CPI index → % y/y; payrolls → monthly change).
* **Observation period** is the period the statistic refers to; free APIs do not expose exact publication times.
* **Status**: fresh / delayed / stale relative to the series frequency plus typical publication lags.
* Upcoming releases: Economic Calendar page.
""")
