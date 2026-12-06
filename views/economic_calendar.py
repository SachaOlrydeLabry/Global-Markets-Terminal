"""Economic Calendar page - upcoming central-bank decisions and key economic releases.

Sources (stored by data_updates.sync_calendar): Fed, ECB, Bank of England, SNB and Bank of Japan meeting dates from
their official calendars; US release dates from the FRED release calendar (with the agencies' standard release
times, Eastern Time); UK releases from the ONS calendar API.
Each event shows the latest value of the related indicator (policy rate for central banks, last published figure
for data releases) and a one-line "why it matters". Consensus forecasts are not shown: no free source exists.
"""

from datetime import date, timedelta

import pandas as pd
import streamlit as st

from terminal import market_data, storage, ui
from terminal.catalog import ECON_SERIES
from terminal.config import fmt_date
from terminal.data_sources import FRED_KEY_RELEASES, OFFICIAL_LINKS, ONS_KEY_RELEASES

# ============================================================================
# 1. PAGE SETUP AND REFERENCE TABLES
# ============================================================================

ui.page_header("Economic Calendar", "Upcoming central-bank decisions and key economic releases · official schedules")
# Make sure the calendar is stored (refreshed in the background when older than 12 hours).
market_data.ensure_calendar()

# Event id prefix -> series of the current policy rate (shown next to each meeting).
POLICY_RATE = {"fomc": "US_FF_UPPER", "ecb": "EA_DFR", "boe": "GB_BANKRATE", "snb": "CH_POLICY", "boj": "JP_POLICY"}
# FRED release id -> related economic series (to show its last value).
FRED_SID = {str(rid): sid for rid, _, _, sid, _ in FRED_KEY_RELEASES}
# Series ids of the UK releases (the last element of each tuple; *_ ignores the others).
ONS_SID = {sid for *_, sid in ONS_KEY_RELEASES}
# One plain-language sentence per event type: why markets care.
WHY = {
    "Central bank": "Interest-rate decision. Moves bond yields, the currency and equities, especially if the decision or the guidance surprises.",
    "US CPI inflation": "The most market-moving US figure: drives Fed rate expectations, Treasury yields and the dollar.",
    "US Employment report (payrolls, unemployment)": "Monthly jobs created and the unemployment rate: the main gauge of US economic health.",
    "US GDP": "Total output of the US economy (quarterly, annualised).",
    "US Personal income & outlays (PCE inflation)": "Includes core PCE, the inflation measure the Fed actually targets.",
    "US Retail sales": "Consumer spending, about two thirds of US GDP.",
    "US Producer prices (PPI)": "Prices charged by producers; an early signal for consumer inflation.",
    "US Job openings (JOLTS)": "Labour demand: many openings = tight labour market and wage pressure.",
    "US Industrial production": "Output of factories, mines and utilities.",
    "US Weekly jobless claims": "New unemployment claims every week: the fastest signal of layoffs.",
    "US Consumer sentiment (University of Michigan)": "Household confidence and inflation expectations.",
    "US Housing starts": "New home construction, sensitive to mortgage rates.",
    "UK CPI inflation": "Drives Bank of England rate expectations, gilt yields and the pound.",
    "UK monthly GDP": "Monthly estimate of UK output.",
    "UK labour market (unemployment, wages)": "Unemployment and wage growth, watched closely by the Bank of England.",
}
# Short display name of each economy.
FLAGS = {"United States": "US", "Euro Area": "Euro area", "United Kingdom": "UK", "Switzerland": "Switzerland", "Japan": "Japan"}


# ============================================================================
# 2. HELPERS
# ============================================================================

def _name(kind: str, event: str) -> str:
    """Short, uniform event names (central-bank calendars use long official titles)."""
    # Fed meetings: add "+ projections" when the meeting includes the dot plot (marked *).
    if kind == "fomc":
        return "Fed (FOMC) rate decision" + (" + projections" if "*" in event else "")
    return {"ecb": "ECB rate decision", "boe": "Bank of England rate decision", "boj": "Bank of Japan rate decision",
            "snb": "SNB rate decision"}.get(kind, event)


def _related(event_id: str) -> tuple[str, str]:
    """(label, latest value) of the indicator an event refers to - e.g. ('Current rate', '4.00%') for a Fed meeting."""
    # Event ids look like "fomc:2026-12-09", "fredrel:10:2026-12-10" or "ons:GB_CPI:2026-12-17".
    prefix, rest = event_id.split(":", 1)
    # Central-bank meeting: show the current policy rate.
    if prefix in POLICY_RATE:
        s = market_data.econ_raw(POLICY_RATE[prefix])
        return ("Current rate", f"{s.iloc[-1]:.2f}%") if len(s) else ("Current rate", "N/A")
    # Data release: find the related economic series from the event id.
    sid = FRED_SID.get(rest.split(":")[0]) if prefix == "fredrel" else rest.split(":")[0] if prefix == "ons" else None
    # No related series: nothing to show.
    if not sid or sid not in ECON_SERIES:
        return "", ""
    # Latest value of that series, as displayed (e.g. % y/y).
    s = market_data.econ_display(sid)
    # No data yet: N/A.
    if s.empty:
        return "Last value", "N/A"
    # Unit, to add "%" or the unit after the number.
    units = market_data.econ_units(sid)
    # Latest value with its unit and observation period, e.g. "2.9% (Oct 2026)".
    val = f"{s.iloc[-1]:,.1f}" + ("%" if units.startswith("%") else f" {units}")
    # Period of the value: "Oct 2026" for monthly/quarterly data, a full date otherwise.
    period = f"{s.index[-1]:%b %Y}" if ECON_SERIES[sid].frequency in ("M", "Q") else fmt_date(s.index[-1])
    return "Last value", f"{val} ({period})"


# ============================================================================
# 3. LOAD THE STORED CALENDAR
# ============================================================================

# Stored events from yesterday to four months ahead.
cal = storage.load_calendar(date.today() - timedelta(days=1), date.today() + timedelta(days=120))
# Nothing stored yet: tell the user and stop the page.
if cal.empty:
    st.info("Calendars are being downloaded — refresh in a moment.")
    st.stop()
# Keep central-bank meetings and economic releases.
cal = cal[cal["category"].isin(["Central bank", "Economic release"])].copy()
# Dates as plain dates (for comparisons with today).
cal["event_date"] = pd.to_datetime(cal["event_date"]).dt.date
# Event type = id prefix (fomc, ecb, boe, snb, boj, fredrel, ons).
cal["kind"] = cal["id"].str.split(":").str[0]
# Make sure the related series are stored (for the "latest value" column).
market_data.ensure_econ(list(POLICY_RATE.values()) + list(FRED_SID.values()) + list(ONS_SID), "calendar indicators")

# Today's date, used by every filter below.
today = date.today()


# ============================================================================
# 4. NEXT KEY EVENTS
# ============================================================================

# The next six high-importance events, shown as tiles.
upcoming = cal[(cal["event_date"] >= today) & (cal["importance"] == "High")].sort_values(["event_date", "event_time"]).head(6)
# Section title with an explanation tooltip.
ui.section("Next key events", "High-importance events only: central-bank decisions and the most market-moving data releases.")
# One tile per upcoming key event.
tiles = []
for r in upcoming.itertuples():
    # Days until the event.
    days = (r.event_date - today).days
    # Countdown text: today / tomorrow / in N days.
    when = "today" if days == 0 else "tomorrow" if days == 1 else f"in {days} days"
    # Related indicator (current rate or last value).
    lab, val = _related(r.id)
    # Tile: economy, date and time, event name, countdown and latest value.
    tiles.append((f"{FLAGS.get(r.country, r.country)} · {fmt_date(r.event_date)}{' · ' + r.event_time + ' ' + r.tz if r.event_time else ''}",
                  _name(r.kind, r.event), f"{when}" + (f" · {lab.lower()} {val}" if val else ""), ""))
# Draw the tiles.
ui.stat_tiles(tiles)


# ============================================================================
# 5. FILTERABLE CALENDAR
# ============================================================================

ui.section("Calendar")
# Three columns of filters (widths 1 : 1.6 : 1).
f1, f3, f4 = st.columns([1, 1.6, 1])
# Period of the list.
horizon = f1.selectbox("Period", ["Next 7 days", "Next 30 days", "Next 90 days"], index=1, key="ec_h")
# Economies to include (all by default).
econs = st.multiselect("Economies", list(FLAGS), default=list(FLAGS), format_func=lambda c: FLAGS[c], key="ec_c")
# Event type buttons.
types = f3.segmented_control("Type", ["All", "Central banks", "Data releases"], default="All", key="ec_t") or "All"
# Toggle for high-importance events only.
high_only = f4.toggle("High importance only", key="ec_hi")
# Filters: period, economies, event type and importance, applied in turn.
end = today + timedelta(days={"Next 7 days": 7, "Next 30 days": 30, "Next 90 days": 90}[horizon])
# Events between today and the end of the period, for the chosen economies.
v = cal[(cal["event_date"] >= today) & (cal["event_date"] <= end) & cal["country"].isin(econs)]
# Optional type filter.
if types != "All":
    v = v[v["category"] == ("Central bank" if types == "Central banks" else "Economic release")]
# Optional importance filter.
if high_only:
    v = v[v["importance"] == "High"]
# Chronological order.
v = v.sort_values(["event_date", "event_time"])
# Nothing matches: information box.
if v.empty:
    st.info("No scheduled events for this selection.")
else:
    # One table row per event.
    rows = []
    for r in v.itertuples():
        # Related indicator and short event name.
        lab, val = _related(r.id)
        name = _name(r.kind, r.event)
        # One table row per event; the source column links to the official page.
        rows.append({"Date": f"{r.event_date:%a} {fmt_date(r.event_date)}", "Time": f"{r.event_time} {r.tz}" if r.event_time else "—",
                     "Economy": FLAGS.get(r.country, r.country), "Event": name, "Importance": r.importance,
                     "Latest value": val or "—", "Why it matters": WHY.get(r.event, WHY["Central bank"] if r.category == "Central bank" else ""),
                     "Source": r.url})
    # Table; its height grows with the number of rows (at most 640 px).
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", height=min(42 + 35 * len(rows), 640),
                 column_config={"Source": st.column_config.LinkColumn("Source", display_text="official"),
                                "Why it matters": st.column_config.TextColumn(width="large"),
                                "Latest value": st.column_config.TextColumn(help="Policy rate for central-bank meetings; last published value for data releases")})
    # Legend of the time zones and data sources.
    st.caption(f"{len(rows)} events. Times: ET = US Eastern, UK = London. Central-bank decisions are usually announced around midday local time "
               "(exact times on the official pages). Consensus forecasts are not shown: no free source exists.")

# Expandable box with the method and limitations.
ui.methodology(f"""
* **Central banks**: Fed (FOMC), ECB, Bank of England, SNB and Bank of Japan meeting dates parsed from their official calendars.
* **US releases**: dates from the FRED release calendar; times are the statistical agencies' standard release times (Eastern Time).
* **UK releases**: ONS release calendar (dates and times).
* **Not covered**: euro-area, Swiss, Japanese and Chinese data release dates (no free machine-readable calendar was found);
  consensus forecasts (proprietary).
* Official schedules: {" · ".join(f"[{k}]({u})" for k, u in OFFICIAL_LINKS.items())}
""")
