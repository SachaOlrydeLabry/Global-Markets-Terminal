"""Market data access for the pages: "make sure the data exist", cached reads, and the snapshot table.

Every page follows the same two steps:
    1. ensure_*(...)  - check that the data it needs are stored and fresh. Missing data are downloaded
                        immediately (with a progress bar); stale data are refreshed in the background.
    2. read           - series(), close_wide(), snapshot(), econ_display(), curve_wide() ... return pandas
                        objects from the local database, through Streamlit's cache.

Caching, explained
    Streamlit re-executes the whole page script on every click. Re-reading the database and recomputing tables
    each time would be slow, so read functions are decorated with @st.cache_data: Streamlit stores the result
    in memory, keyed by the function's arguments, and returns it instantly when the same arguments come back.
    * Every cached read receives an extra argument ``ver`` = data_version(), a fingerprint of the database.
      When a download stores new data, the fingerprint changes, the arguments change, and the next call
      recomputes. Cached data are therefore never stale, and the cache never needs to be cleared by hand.
    * ``ttl`` (time to live, seconds) and ``max_entries`` bound memory use.
    Three layers in total: DuckDB on disk (permanent) -> st.cache_data in memory (fast) -> the page.

The snapshot table
    snapshot(ids) returns one row per instrument with its last level and its changes over 1D, 1W, 1M, 3M, 6M,
    YTD and 1Y, 52-week range, distance to moving averages, 1-month volatility and how unusual today's move is.
    It feeds the cards, tables, heatmaps and briefings of almost every page. For speed, it is computed once for
    all instruments per data version and shared by every page and browser session.

Also here: trading-hours of the main exchanges (open/closed badges), the list of instruments on the Market
Overview, macro display transforms (index -> % y/y), and the stock screener metrics.
"""


from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from datetime import date, datetime, timezone
from datetime import time as dtime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import streamlit as st

from terminal import analytics, data_updates, storage
from terminal.catalog import (
    CURVES,
    ECON_SERIES,
    INSTRUMENTS,
    is_available,
    stock_instrument_id,
)
from terminal.config import SETTINGS, fmt_date, fmt_datetime
from terminal.data_updates import get_background, staleness

# ============================================================================
# 1. TRADING HOURS OF THE MAIN EXCHANGES
# ============================================================================

@dataclass(frozen=True)
class Session:
    """Regular trading hours of one exchange (local time) and its optional lunch break."""
    # Short code of the exchange ("US", "JP"...), its display name and its time zone.
    key: str
    name: str
    tz: str
    # Regular opening and closing times, in local time.
    open: dtime
    close: dtime
    # Optional lunch break (start, end); None when the exchange trades continuously.
    lunch: tuple[dtime, dtime] | None = None
    region: str = ""


# The exchanges shown in the market-hours table: Session(code, name, time zone, open, close, lunch, region).
SESSIONS: dict[str, Session] = {
    "JP": Session("JP", "Tokyo (TSE)", "Asia/Tokyo", dtime(9, 0), dtime(15, 30), (dtime(11, 30), dtime(12, 30)), "Asia"),
    "HK": Session("HK", "Hong Kong (HKEX)", "Asia/Hong_Kong", dtime(9, 30), dtime(16, 0), (dtime(12, 0), dtime(13, 0)), "Asia"),
    "CN": Session("CN", "Shanghai (SSE)", "Asia/Shanghai", dtime(9, 30), dtime(15, 0), (dtime(11, 30), dtime(13, 0)), "Asia"),
    "KR": Session("KR", "Seoul (KRX)", "Asia/Seoul", dtime(9, 0), dtime(15, 30), None, "Asia"),
    "AU": Session("AU", "Sydney (ASX)", "Australia/Sydney", dtime(10, 0), dtime(16, 0), None, "Asia"),
    "IN": Session("IN", "Mumbai (NSE)", "Asia/Kolkata", dtime(9, 15), dtime(15, 30), None, "Asia"),
    "TW": Session("TW", "Taipei (TWSE)", "Asia/Taipei", dtime(9, 0), dtime(13, 30), None, "Asia"),
    "SG": Session("SG", "Singapore (SGX)", "Asia/Singapore", dtime(9, 0), dtime(17, 0), (dtime(12, 0), dtime(13, 0)), "Asia"),
    "EU": Session("EU", "Frankfurt / Paris (Xetra, Euronext)", "Europe/Paris", dtime(9, 0), dtime(17, 30), None, "Europe"),
    "CH": Session("CH", "Zurich (SIX)", "Europe/Zurich", dtime(9, 0), dtime(17, 30), None, "Europe"),
    "UK": Session("UK", "London (LSE)", "Europe/London", dtime(8, 0), dtime(16, 30), None, "Europe"),
    "US": Session("US", "New York (NYSE / Nasdaq)", "America/New_York", dtime(9, 30), dtime(16, 0), None, "Americas"),
    "BR": Session("BR", "São Paulo (B3)", "America/Sao_Paulo", dtime(10, 0), dtime(17, 0), None, "Americas"),
    "MX": Session("MX", "Mexico City (BMV)", "America/Mexico_City", dtime(8, 30), dtime(15, 0), None, "Americas"),
}


def session_status(session_key: str, now_utc: datetime | None = None) -> tuple[str, str]:
    """Open/closed status of an exchange now: (status, local time).

    Status is one of Open, Closed, Lunch break, Pre-market / Post-market (US only), 24/7 (crypto), 24/5 (FX:
    trades from Sunday 17:00 to Friday 17:00 New York time). Limitation: public holidays are not modelled, so on
    a holiday an exchange may show "Open"; the date of the latest bar is displayed next to it.
    """
    # Current time in UTC (tests can pass a fixed time instead).
    now_utc = now_utc or datetime.now(ZoneInfo("UTC"))
    # Crypto trades around the clock.
    if session_key == "24x7":
        return "24/7", now_utc.strftime("%H:%M UTC")
    # Currencies trade 24 hours a day, five days a week, around the world.
    if session_key == "FX":
        # The FX week is defined in New York time.
        ny = now_utc.astimezone(ZoneInfo("America/New_York"))
        # weekday(): Monday = 0 ... Sunday = 6; time(): the clock time.
        wd, t = ny.weekday(), ny.time()
        # FX is closed from Friday 17:00 to Sunday 17:00 New York time (weekday 4 = Friday, 5 = Saturday,
        # 6 = Sunday).
        closed = (wd == 5) or (wd == 4 and t >= dtime(17, 0)) or (wd == 6 and t < dtime(17, 0))
        return ("Closed" if closed else "24/5"), ny.strftime("%a %H:%M ET")
    # Look up the exchange; .get returns None if the code is unknown.
    s = SESSIONS.get(session_key)
    if s is None:
        return "N/A", ""
    # Convert "now" to the exchange's own time zone (handles summer time automatically).
    local = now_utc.astimezone(ZoneInfo(s.tz))
    # Local clock time at the exchange.
    t = local.time()
    # Text shown in the table, e.g. "Wed 14:05".
    label = local.strftime("%a %H:%M")
    # Saturday or Sunday.
    if local.weekday() >= 5:
        return "Closed", label
    # Tokyo, Hong Kong, Shanghai and Singapore stop trading at lunch time.
    if s.lunch and s.lunch[0] <= t < s.lunch[1]:
        return "Lunch break", label
    # Between the opening and closing time on a weekday: open.
    if s.open <= t < s.close:
        return "Open", label
    # US extended hours: pre-market from 04:00, post-market until 20:00 New York time.
    if session_key == "US":
        # Before 09:30 New York time but after 04:00: pre-market trading.
        if dtime(4, 0) <= t < s.open:
            return "Pre-market", label
        # After 16:00 but before 20:00: post-market trading.
        if s.close <= t < dtime(20, 0):
            return "Post-market", label
    return "Closed", label


def session_table(now_utc: datetime | None = None) -> list[dict]:
    """One row per exchange with local time, status and hours (Market Overview clock)."""
    # One dictionary per exchange; the page turns the list into a table.
    rows = []
    # `.items()` gives each (code, Session) pair of the dictionary.
    for k, s in SESSIONS.items():
        # `st_` (not `st`) so that the streamlit module name is not hidden.
        st_, local = session_status(k, now_utc)
        # Hours text, e.g. "09:00-15:30 (lunch 11:30-12:30)".
        rows.append({"key": k, "market": s.name, "region": s.region, "local_time": local, "status": st_,
                     "hours": f"{s.open:%H:%M}-{s.close:%H:%M}" + (f" (lunch {s.lunch[0]:%H:%M}-{s.lunch[1]:%H:%M})" if s.lunch else ""),
                     "tz": s.tz})
    return rows


# ============================================================================
# 2. INSTRUMENTS SHOWN ON THE MARKET OVERVIEW
# ============================================================================

OVERVIEW_IDS = {
    "Equities": ["SPX", "NDX", "INDU", "RTY", "SXXP", "SX5E", "DAX", "CAC", "UKX", "SMI", "NKY", "HSI", "SHCOMP", "AS51", "NIFTY", "KOSPI", "IBOV", "ACWI", "EEM"],
    "Futures": ["ES1", "NQ1", "YM1", "RTY1"],
    "Rates": ["UST13W", "UST5Y", "UST10Y", "UST30Y"],
    "FX": ["DXY", "EURUSD", "USDJPY", "GBPUSD", "USDCHF", "EURCHF", "AUDUSD", "USDCAD", "USDCNH"],
    "Commodities": ["CO1", "CL1", "NG1", "GC1", "SI1", "HG1"],
    "Volatility": ["VIX", "VIX3M", "MOVE"],
    "Crypto": ["BTC", "ETH"],
    "Credit": ["LQD", "HYG", "TLT"],
}


def all_overview_ids() -> list[str]:
    """Every instrument shown on the Market Overview (hidden instruments excluded)."""
    return [i for group in OVERVIEW_IDS.values() for i in group if i in INSTRUMENTS and is_available(INSTRUMENTS[i])]


# ============================================================================
# 3. DATA VERSION AND PER-SESSION THROTTLING
# ============================================================================

# Last fingerprint read from the database ("v") and when it was read ("t").
_VERSION: dict[str, float | str] = {"t": 0.0, "v": ""}


def data_version() -> str:
    """Fingerprint of the stored data, used as part of every cache key below.

    A single page render calls this dozens of times, so the database query is repeated at most every 3 seconds
    (time.monotonic() is a clock that never jumps backwards). New data become visible within those 3 seconds.
    """
    # time.monotonic() = seconds on a clock that only moves forward.
    now = time.monotonic()
    # Older than 3 s: ask the database again.
    if now - float(_VERSION["t"]) > 3.0:
        # Ask the database for a new fingerprint and remember when we did it.
        _VERSION.update(t=now, v=storage.data_version())
    return str(_VERSION["v"])


def _checked_recently(kind: str, ids: list[str], seconds: float = 120.0) -> bool:
    """Per-session throttle: True if the same datasets were already checked in the last ``seconds``.

    Every widget click reruns the page and would repeat the freshness checks; data cannot become stale a few
    seconds after the previous check. ``st.session_state`` is a dict that survives reruns for one browser tab,
    which makes it the right place to remember when each check was last done.
    """
    # After a click on "Refresh", never skip the check.
    if st.session_state.get("force_refresh"):
        return False
    # Per-tab memory: dataset group -> time of its last freshness check.
    log_ = st.session_state.setdefault("_ensure_checked", {})
    # e.g. "px:3f9a1c0b2e" = the price check of one particular list of ids.
    k = f"{kind}:{_key(ids)}"
    # Current time, compared with the time of the last check.
    now = time.monotonic()
    # Checked less than `seconds` ago: skip the check this time.
    if now - log_.get(k, -1e9) < seconds:
        return True
    # Remember that this check is being done now.
    log_[k] = now
    return False


def _key(ids: list[str]) -> str:
    """Short stable hash of a list of ids (identifies a dataset group in keys and job names)."""
    return hashlib.md5(",".join(sorted(ids)).encode()).hexdigest()[:10]


# ============================================================================
# 4. ENSURE DATA ARE AVAILABLE (DOWNLOAD IF MISSING, REFRESH IF STALE)
# ============================================================================

def ensure_prices(ids: list[str], label: str = "market data", block_if_missing: bool = True, period: str | None = None) -> None:
    """Make sure daily prices of ``ids`` are stored; refresh stale ones in the background.

    * "Refresh" button (force_refresh in session state): download everything again now, with a spinner.
    * Never-downloaded series: blocking first download with a progress bar (nothing to show otherwise);
      series that failed recently (e.g. a delisted ticker) do not block again.
    * Stored but stale series: background job; the page shows stored values immediately.
    """
    # Keep known instruments, single stocks (EQ:) and futures contracts (FUT:), without duplicates.
    ids = [i for i in dict.fromkeys(ids) if i in INSTRUMENTS or i.startswith(("EQ:", "FUT:"))]
    # Nothing to do if there are no ids or if they were checked less than 2 minutes ago.
    if not ids or _checked_recently("px", ids):
        return
    # The user clicked "Refresh current page data": download now and wait.
    if st.session_state.get("force_refresh"):
        # st.spinner shows a turning wheel with a message while the code inside runs.
        with st.spinner(f"Refreshing {label}…"):
            data_updates.sync_prices(ids, force=True)
        return
    # Series with no stored data at all.
    missing = data_updates.missing_price_ids(ids)
    # Bookkeeping of the missing series (did their last download fail?).
    meta = storage.get_meta([f"px:{i}" for i in missing])
    # do not block again on series that already failed recently (e.g. delisted symbol)
    failed_recently = set(meta[meta["status"] == "error"]["series_key"].str[3:]) if not meta.empty else set()
    # Series that are missing and have not failed recently: the page waits for these.
    blocking = [i for i in missing if i not in failed_recently]
    # Nothing to display yet: download now with a progress bar, then clear the cache so the
    # new data are read.
    if blocking and block_if_missing:
        # st.progress draws a progress bar; the download updates it through the `progress` callback.
        bar = st.progress(0.0, text=f"First download of {label} ({len(blocking)} series)…")
        # lambda p, m: ... = a small unnamed function receiving (fraction done, message) from the download.
        data_updates.sync_prices(blocking, progress=lambda p, m: bar.progress(min(p, 1.0), text=m), period=period)
        # Remove the progress bar once finished.
        bar.empty()
        # Forget cached reads so that the new data are read from the database.
        st.cache_data.clear()
    # Everything else: stored data are shown now; stale series are refreshed in the background.
    stale = [i for i in ids if i not in blocking]
    if stale:
        # Keep only the series older than their freshness rule.
        stale = data_updates.stale_price_ids(stale)
        if stale:
            # Start the refresh in a background thread; the page does not wait for it.
            get_background().submit(f"prices:{_key(stale)}", data_updates.sync_prices, stale)


def ensure_econ(ids: list[str], label: str = "economic data") -> None:
    """Same logic as ensure_prices for economic series."""
    # Keep known economic series only, without duplicates.
    ids = [i for i in dict.fromkeys(ids) if i in ECON_SERIES]
    # Skip if nothing to do or checked less than 2 minutes ago.
    if not ids or _checked_recently("econ", ids):
        return
    # "Refresh" button: download everything now and wait.
    if st.session_state.get("force_refresh"):
        with st.spinner(f"Refreshing {label}…"):
            data_updates.sync_econ(ids, force=True)
        return
    # Series never downloaded (no stored date).
    have = storage.econ_last_dates(ids)
    # Series never downloaded.
    never = [i for i in ids if i not in have]
    meta = storage.get_meta([f"econ:{i}" for i in never])
    # Series whose last attempt failed: do not block the page on them again.
    failed = set(meta[meta["status"] == "error"]["series_key"].str[5:]) if not meta.empty else set()
    # Never downloaded and not failed recently: the page waits for these.
    blocking = [i for i in never if i not in failed]
    # Blocking download with a progress bar, then clear the cache.
    if blocking:
        bar = st.progress(0.0, text=f"First download of {label} ({len(blocking)} series)…")
        data_updates.sync_econ(blocking, progress=lambda p, m: bar.progress(min(p, 1.0), text=m))
        bar.empty()
        st.cache_data.clear()
    # The others are refreshed in the background if they are stale.
    stale = data_updates.stale_econ_ids([i for i in ids if i not in blocking])
    if stale:
        get_background().submit(f"econ:{_key(stale)}", data_updates.sync_econ, stale)


def ensure_curves(ids: list[str]) -> None:
    """Same logic for government yield curves."""
    # Skip if nothing to do or checked recently.
    if not ids or _checked_recently("curve", ids):
        return
    # "Refresh" button: download now.
    if st.session_state.get("force_refresh"):
        with st.spinner("Refreshing yield curves…"):
            data_updates.sync_curves(ids, force=True)
        return
    # Curves never downloaded: download them now (with a spinner).
    have = storage.curve_last_dates(ids)
    never = [c for c in ids if c not in have]
    if never:
        with st.spinner(f"First download of yield curves: {', '.join(never)}…"):
            data_updates.sync_curves(never)
        st.cache_data.clear()
    # Curves already stored but stale: refresh them in the background.
    rest = data_updates.stale_curve_ids([c for c in ids if c not in never])
    if rest:
        get_background().submit(f"curves:{_key(rest)}", data_updates.sync_curves, rest)


def ensure_news() -> None:
    """Make sure headlines exist; refresh them in the background when older than 15 minutes."""
    # Checked less than 2 minutes ago: nothing to do.
    if _checked_recently("news", ["all"]):
        return
    # No headline stored at all: download now. Otherwise refresh in the background when stale.
    if storage.load_news(limit=1).empty:
        # First time: download all feeds now and wait.
        with st.spinner("Fetching news feeds…"):
            data_updates.sync_news(force=True)
        st.cache_data.clear()
    elif not data_updates.is_dataset_fresh("news:all", SETTINGS.freshness.news):
        # Headlines older than 15 minutes: refresh in the background.
        get_background().submit("news", data_updates.sync_news)


def ensure_calendar() -> None:
    """Make sure the event calendar exists; refresh it in the background when older than 12 hours."""
    # Checked recently: nothing to do.
    if _checked_recently("calendar", ["all"]):
        return
    # Empty calendar: download it now. Otherwise refresh it in the background when older than 12 hours.
    if storage.load_calendar().empty:
        with st.spinner("Fetching official calendars…"):
            data_updates.sync_calendar(force=True)
        st.cache_data.clear()
    elif not data_updates.is_dataset_fresh("calendar:all", SETTINGS.freshness.calendar):
        get_background().submit("calendar", data_updates.sync_calendar)


# ============================================================================
# 5. CACHED READS: PRICES
# ============================================================================

@st.cache_data(ttl=3600, max_entries=256, show_spinner=False)
def _prices_long(ids: tuple[str, ...], field: str | None, start: date | None, ver: str) -> pd.DataFrame:
    """Cached database read of daily prices in long format (one row per instrument and date)."""
    # `ver` is not used inside: it is only part of the cache key (new data -> new key -> new read).
    return storage.read_prices(list(ids), start=start, field=field)


def close_wide(ids: list[str], field: str = "close", start: date | None = None) -> pd.DataFrame:
    """Prices as a "wide" table: one column per instrument, one row per date (dates aligned, gaps = NaN).

    ``pivot`` reshapes the long table. Instruments traded on different holidays keep NaN on missing days; analytics
    then align dates explicitly (e.g. inner join for correlations) instead of filling prices artificially.
    """
    # Sorted tuple: the same set of ids always gives the same cache key (lists cannot be cache keys).
    df = _prices_long(tuple(sorted(set(ids))), field, start, data_version())
    # No stored prices: empty table.
    if df.empty:
        return pd.DataFrame()
    # Long -> wide: one row per date, one column per instrument.
    wide = df.pivot(index="date", columns="instrument_id", values=field)
    # Make the dates real pandas dates (needed for date slicing and charts).
    wide.index = pd.DatetimeIndex(wide.index)
    # Columns in the order requested by the caller.
    return wide[[c for c in ids if c in wide.columns]]


def bars(instrument_id: str, start: date | None = None) -> pd.DataFrame:
    """All stored fields (open, high, low, close, adj_close, volume) of one instrument, indexed by date."""
    # Every field of one instrument (field=None), from the cached read.
    df = _prices_long((instrument_id,), None, start, data_version())
    if df.empty:
        return df
    # Drop the id column (always the same here) and use the date as the index.
    out = df.drop(columns="instrument_id").set_index("date")
    out.index = pd.DatetimeIndex(out.index)
    return out


def series(instrument_id: str, field: str = "close") -> pd.Series:
    """Closing prices (or another field) of one instrument as a Series, without missing values."""
    # Read one column through close_wide, then return it as a single series.
    w = close_wide([instrument_id], field)
    return w[instrument_id].dropna() if instrument_id in w else pd.Series(dtype=float)


# ============================================================================
# 6. THE SNAPSHOT TABLE (MULTI-HORIZON PERFORMANCE)
# ============================================================================

@st.cache_data(ttl=3600, max_entries=64, show_spinner=False)
def _snapshot(ids: tuple[str, ...], ver: str) -> pd.DataFrame:
    """Compute the snapshot rows of ``ids`` from 2 years of stored closes (one database read for all ids)."""
    # Two years of closes are enough for every statistic of the table (1Y change, 52-week range ...).
    long = storage.read_prices(list(ids), start=date.today().replace(year=date.today().year - 2), field="close")
    # Split the long table into one small DataFrame per instrument.
    groups = {k: g for k, g in long.groupby("instrument_id", sort=False)} if not long.empty else {}
    # When each series was last downloaded.
    meta = storage.get_meta([f"px:{i}" for i in ids])
    # When each series was last downloaded (shown as "retrieved").
    last_success = dict(zip(meta["series_key"].str[3:], meta["last_success"])) if not meta.empty else {}
    # One row per id; groups.get(iid) is None when an instrument has no stored price.
    rows = [_snapshot_row(iid, groups.get(iid), last_success.get(iid)) for iid in ids]
    return pd.DataFrame(rows)


def _pctile_last(a: np.ndarray) -> float:
    """Percentile rank of the last value within the array (share of values <= last), in %."""
    return float((a <= a[-1]).mean() * 100) if len(a) > 30 else np.nan


def _snapshot_row(iid: str, g: pd.DataFrame | None, last_success) -> dict:
    """Statistics of one instrument for the snapshot table.

    Changes over a horizon use an "as-of" lookup: the reference is the last observation ON OR BEFORE the start
    date of the horizon (e.g. 1M = same calendar day one month earlier), found with np.searchsorted on the sorted
    dates. This is consistent across instruments with different holidays.
      - prices:  change = (last / reference - 1) x 100, in %
      - yields:  change = (last - reference) x 100, in basis points (1 bp = 0.01 percentage point)
    vol_1m:  annualised volatility of the last 21 daily changes: std x sqrt(252) (sqrt(365) for crypto, which
             trades every day); for yields, the standard deviation of daily changes in bp ("normal" volatility).
    move_z:  today's move divided by the standard deviation of the previous 252 daily moves (today excluded, so
             no look-ahead). |z| >= 2 marks an unusual move.
    status:  fresh / delayed / stale from the date of the last bar.
    """
    # Catalogue description of the instrument (None for single stocks).
    inst = INSTRUMENTS.get(iid)
    # Yields are measured in basis points, everything else in percent.
    kind = "bp" if inst is not None and inst.is_rate else "pct"
    # Default description (used for single stocks, which are not in the catalogue).
    row: dict = {"id": iid, "name": iid.split(":", 1)[-1], "quote_type": "equity", "is_proxy": False, "sub_class": "", "change_unit": "pct"}
    # Copy the descriptive fields from the catalogue.
    if inst is not None:
        row.update(name=inst.label, asset_class=inst.asset_class, sub_class=inst.sub_class, region=inst.region,
                   country=inst.country, currency=inst.currency, units=inst.units, is_proxy=inst.is_proxy, quote_type=inst.quote_type)
        # Is its exchange open right now?
        mkt, local = session_status(inst.session)
        row.update(market_status=mkt, local_time=local)
    # Fewer than two prices: no change can be computed, the row shows N/A.
    if g is None or g["close"].notna().sum() < 2:
        # No data: the row is shown with N/A and status "missing".
        row.update(last=np.nan, status="missing")
        return row
    # Keep only the rows with a closing price.
    g = g.dropna(subset=["close"])
    # Plain NumPy arrays: much faster than pandas for the lookups below.
    dates = pd.DatetimeIndex(g["date"]).values
    # Closing prices as a NumPy array of decimal numbers.
    v = g["close"].to_numpy(dtype=float)
    # Last price and its date.
    last, last_d = v[-1], pd.Timestamp(dates[-1])

    # Change from a reference value to the last value, in % or bp.
    def change(ref: float) -> float:
        # No reference price: N/A.
        if not np.isfinite(ref):
            return np.nan
        # Yields: difference in bp; prices: % change.
        if kind == "bp":
            return (last - ref) * 100.0
        return (last / ref - 1.0) * 100.0 if ref > 0 else np.nan

    # Last price, previous price, absolute change and 1D change; **{...} adds the "1D" key.
    row.update(last=float(last), prev=float(v[-2]), chg_abs=float(last - v[-2]), **{"1D": change(v[-2])})
    # Same calculation for each longer horizon.
    for h in ["1W", "1M", "3M", "6M", "YTD", "1Y"]:
        start = analytics.horizon_start(last_d, h)  # as-of lookup: last observation on or before the start date
        # Binary search in the sorted dates: index of the last date on or before `start`.
        pos = int(np.searchsorted(dates, np.datetime64(start), side="right")) - 1
        # No value when the history starts after the horizon's start date.
        row[h] = change(v[pos]) if start >= pd.Timestamp(dates[0]) and pos >= 0 else np.nan
    # Prices of the last 12 months, for the 52-week high and low.
    yr = v[np.searchsorted(dates, np.datetime64(last_d - pd.DateOffset(years=1))):]
    # Highest and lowest price of the last 12 months.
    hi, lo = float(yr.max()), float(yr.min())
    # Distance to the 52-week high and low (% for prices, bp for yields).
    row.update(high_52w=hi, low_52w=lo,
               dist_52w_high=(last / hi - 1) * 100 if kind == "pct" else (last - hi) * 100,
               dist_52w_low=(last / lo - 1) * 100 if kind == "pct" else (last - lo) * 100)
    # Distance to the 50-day and 200-day moving averages (trend indicators), prices only.
    row["vs_ma50"] = (last / v[-50:].mean() - 1) * 100 if kind == "pct" and len(v) >= 50 else np.nan
    # Distance to the 200-day average (needs at least 200 prices).
    row["vs_ma200"] = (last / v[-200:].mean() - 1) * 100 if kind == "pct" and len(v) >= 200 else np.nan
    # Volatility and "unusual move" statistics for prices...
    if kind == "pct":
        # Daily simple returns computed in one vectorised step.
        r = v[1:] / v[:-1] - 1.0
        # Periods per year: 365 for crypto (trades every day), 252 trading days otherwise.
        ppy = 365 if inst is not None and inst.quote_type == "crypto" else 252
        # 1-month volatility: std of the last 21 returns x sqrt(periods per year), in %.
        row["vol_1m"] = float(np.std(r[-21:], ddof=1) * np.sqrt(ppy) * 100) if len(r) >= 21 else np.nan
        # The 252 returns BEFORE today: today's move is compared with a past it is not part of.
        hist = r[-253:-1]
        # Typical size of a daily move over the past year (needs at least 30 returns).
        sd = np.std(hist, ddof=1) if len(r) >= 30 else np.nan
        # z-score of today's move: today's return / that typical size.
        row["move_z"] = float(r[-1] / sd) if sd and np.isfinite(sd) and sd > 0 else np.nan
        # Percentile of today's absolute move within the last 252 days.
        row["move_pctile"] = _pctile_last(np.abs(r[-252:]))
    else:
        # Yields: daily changes in percentage points (x 100 = bp).
        d = np.diff(v)
        # ...and the same statistics for yields, on daily changes instead of returns.
        sd = np.std(d[-253:-1], ddof=1) if len(d) > 30 else np.nan
        # Yield volatility in bp per year ("normal" volatility): std of daily changes x 100 x sqrt(252).
        row["vol_1m"] = float(np.std(d[-21:], ddof=1) * 100 * np.sqrt(252)) if len(d) >= 21 else np.nan  # bp/yr (normal vol)
        row["move_z"] = float(d[-1] / sd) if sd and np.isfinite(sd) and sd > 0 else np.nan
        row["move_pctile"] = _pctile_last(np.abs(d[-252:]))
    # Date of the last price, and whether it is fresh, delayed or stale.
    row["last_date"] = last_d.date()
    row["status"] = staleness(row["last_date"], "D")
    # When the data were last downloaded, as text.
    row["retrieved"] = fmt_datetime(last_success)
    # Last 90 closes for the small sparkline drawn on each card.
    row["spark"] = np.round(v[-90:], 6).tolist()
    # "bp" or "pct": tells the tables and cards which unit to display.
    row["change_unit"] = kind
    return row


@st.cache_data(ttl=3600, max_entries=4, show_spinner=False)
def _snapshot_all(ver: str) -> pd.DataFrame:
    """Snapshot of every registry instrument, computed once per data version (~0.5 s) and shared."""
    return _snapshot(tuple(INSTRUMENTS), ver).set_index("id", drop=False)


def snapshot(ids: list[str]) -> pd.DataFrame:
    """Snapshot rows for ``ids`` in the requested order (see _snapshot_row for the definitions).

    Registry instruments are selected from the shared table; other ids (single stocks "EQ:...") are computed
    separately.
    """
    # Current data fingerprint (part of the cache keys).
    ver = data_version()
    # Catalogue instruments come from the shared pre-computed table...
    reg = [i for i in ids if i in INSTRUMENTS]
    # ...single stocks are computed on demand.
    other = [i for i in ids if i not in INSTRUMENTS]
    # Only catalogue instruments: take their rows from the shared table.
    if not other:
        return _snapshot_all(ver).loc[reg].reset_index(drop=True)
    # Only single stocks: compute them.
    if not reg:
        return _snapshot(tuple(ids), ver)
    # Mixed list: combine both, then restore the requested order below.
    parts = pd.concat([_snapshot_all(ver).loc[reg].reset_index(drop=True), _snapshot(tuple(other), ver)], ignore_index=True)
    # Put the rows back in the order the caller asked for.
    return parts.set_index("id", drop=False).loc[list(dict.fromkeys(ids))].reset_index(drop=True)


def warm_up() -> None:
    """Pre-compute the shared caches right after server start, in a background thread (see app.py)."""
    # Compute and cache the snapshot of every instrument.
    _snapshot_all(data_version())
    # Read every yield curve once, so the cache is ready.
    for c in CURVES:
        curve_wide(c)
    # Read every economic series once.
    for sid in ECON_SERIES:
        econ_raw(sid)


# ============================================================================
# 7. CACHED READS: ECONOMIC SERIES
# ============================================================================

@st.cache_data(ttl=3600, max_entries=256, show_spinner=False)
def _econ_long(ids: tuple[str, ...], ver: str) -> pd.DataFrame:
    """Cached database read of one or several economic series."""
    return storage.read_econ(list(ids))


def econ_raw(sid: str) -> pd.Series:
    """Economic series exactly as published (e.g. the CPI index level)."""
    # Cached database read of one series.
    df = _econ_long((sid,), data_version())
    # Never downloaded: empty series.
    if df.empty:
        return pd.Series(dtype=float)
    # Build a Series: values indexed by their observation dates.
    s = pd.Series(df["value"].values, index=pd.DatetimeIndex(df["date"]), name=sid)
    return s.sort_index()


def econ_display(sid: str) -> pd.Series:
    """Economic series transformed as declared in the registry (``display``):

    yoy:  year-over-year % change = (value / value one year earlier - 1) x 100. For monthly data the value 12
          observations earlier is used (4 for quarterly); for weekly data the value nearest to the same date one
          year earlier (within 4 days). Inflation rates are computed this way from CPI index levels.
    diff: change from the previous observation (e.g. nonfarm payrolls: jobs created in the month).
    level: unchanged.
    """
    # How the catalogue says this series should be displayed.
    spec = ECON_SERIES[sid]
    s = econ_raw(sid)
    # Nothing stored: nothing to transform.
    if s.empty:
        return s
    # "yoy": year-over-year % change.
    if spec.display == "yoy":
        # Number of observations in one year, by frequency.
        lag = {"M": 12, "Q": 4, "W": 52, "D": 252}.get(spec.frequency, 12)
        if spec.frequency == "W":  # weekly: compare with value ~1y earlier by date
            # Weekly data: value closest to the same date one year earlier (at most 4 days away).
            prev = s.reindex(s.index - pd.DateOffset(years=1), method="nearest", tolerance=pd.Timedelta(days=4))
            return pd.Series((s.values / prev.values - 1) * 100, index=s.index).dropna()
        # Monthly/quarterly: value now / value 12 (or 4) observations earlier - 1, in %.
        return (s / s.shift(lag) - 1).dropna() * 100
    # "diff": change from the previous observation.
    if spec.display == "diff":
        return s.diff().dropna()
    return s


def econ_units(sid: str) -> str:
    """Units after the display transform ("% y/y", "change (thousands)" ...)."""
    # Unit label after the transformation.
    spec = ECON_SERIES[sid]
    return {"yoy": "% y/y", "diff": f"change ({spec.units})"}.get(spec.display, spec.units)


def econ_wide(ids: list[str], display: bool = True) -> pd.DataFrame:
    """Several economic series side by side (one column each)."""
    # Dictionary comprehension: {id: series} for every requested id.
    cols = {i: (econ_display(i) if display else econ_raw(i)) for i in ids}
    return pd.DataFrame({k: v for k, v in cols.items() if not v.empty})


def econ_release_table(ids: list[str]) -> pd.DataFrame:
    """Release-monitor table: latest value, previous value, change, observation period, status and source."""
    # When each series was last downloaded (for the "Retrieved" column).
    meta = storage.get_meta([f"econ:{i}" for i in ids])
    # "econ:US_CPI"[5:] removes the "econ:" prefix -> "US_CPI".
    ls = dict(zip(meta["series_key"].str[5:], meta["last_success"])) if not meta.empty else {}
    # One dictionary per series, turned into a table at the end.
    rows = []
    for sid in ids:
        spec = ECON_SERIES[sid]
        # The series as displayed (e.g. CPI as % y/y).
        s = econ_display(sid)
        # Latest and previous values (NaN if missing).
        last = s.iloc[-1] if len(s) else np.nan
        prev = s.iloc[-2] if len(s) > 1 else np.nan
        # Last 120 observations (10 years of monthly data) for the z-score of the latest value.
        hist = s.iloc[-120:] if len(s) else s
        # One table row: name, country, period, values, change, z-score, units, status and source.
        rows.append({
            "id": sid, "Indicator": spec.name, "Country": spec.country, "Category": spec.category,
            "Period": fmt_date(s.index[-1]) if len(s) else "N/A",
            "Actual": last, "Previous": prev, "Change": last - prev if pd.notna(last) and pd.notna(prev) else np.nan,
            # No free source publishes consensus forecasts: shown as N/A, never estimated.
            "Consensus": "N/A", "Surprise": "N/A",
            "Z-score (10y)": analytics.zscore_last(hist) if len(hist) > 10 else np.nan,
            "Units": econ_units(sid), "Freq": spec.frequency, "SA": spec.seasonal_adj,
            "Status": staleness(s.index[-1].date() if len(s) else None, spec.frequency),
            "Retrieved": fmt_datetime(ls.get(sid)),
            "Source": spec.provider_label, "spark": s.iloc[-36:].round(4).tolist() if len(s) else [],
        })
    return pd.DataFrame(rows)


# ============================================================================
# 8. CACHED READS: YIELD CURVES
# ============================================================================

@st.cache_data(ttl=3600, max_entries=32, show_spinner=False)
def _curve(curve_id: str, ver: str) -> pd.DataFrame:
    """Cached read of a yield curve as a wide table: one row per date, one column per tenor (sorted by maturity)."""
    # All stored points of the curve (long format).
    df = storage.read_curve(curve_id)
    # Never downloaded: empty table.
    if df.empty:
        return df
    # Long -> wide: one row per date, one column per maturity.
    wide = df.pivot_table(index="date", columns="tenor", values="value")
    # Order the columns by maturity (3M, 2Y, 10Y ...) rather than alphabetically.
    order = sorted({(t, y) for t, y in zip(df["tenor"], df["tenor_years"])}, key=lambda x: x[1])
    # Reorder the columns by maturity.
    wide = wide[[t for t, _ in order if t in wide.columns]]
    # Real pandas dates in the index.
    wide.index = pd.DatetimeIndex(wide.index)
    return wide


def curve_wide(curve_id: str) -> pd.DataFrame:
    """Yield curve history: rows = dates, columns = tenors ("2Y", "10Y" ...), values in %."""
    return _curve(curve_id, data_version())


def tenor_years(curve_id: str) -> dict[str, float]:
    """Maturity in years of each tenor label of a curve, e.g. {"2Y": 2.0, "10Y": 10.0}."""
    return {label: yrs for label, yrs, _ in CURVES[curve_id].tenors}


# ============================================================================
# 9. DATA FRESHNESS LABEL
# ============================================================================

def freshness_label(ids: list[str], prefix: str = "px") -> str:
    """Text such as "retrieved 01 Dec 2026 14:05 UTC (12 min ago)" for a group of datasets."""
    # Bookkeeping rows of the datasets of this group.
    meta = storage.get_meta([f"{prefix}:{i}" for i in ids])
    # Never downloaded successfully.
    if meta.empty or meta["last_success"].isna().all():
        return "never retrieved"
    # Most recent successful download among the datasets of the group.
    ts = pd.to_datetime(meta["last_success"].dropna(), utc=True).max()
    # Minutes since the last successful download.
    age = (datetime.now(timezone.utc) - ts.to_pydatetime()).total_seconds() / 60
    # The time as text in the house format.
    when = fmt_datetime(ts)
    return f"retrieved {when} ({age:.0f} min ago)" if age < 600 else f"retrieved {when}"


# ============================================================================
# 10. STOCK SCREENER METRICS
# ============================================================================

@st.cache_data(ttl=3600, max_entries=16, show_spinner=False)
def _metrics(tickers: tuple[str, ...], ver: str) -> pd.DataFrame:
    """Screener statistics for a list of stocks: performance, RSI, volatility, 52-week range, volume ratio,
    momentum, plus valuation data from the stored company profiles.

    Note: horizons here are counted in trading days (1W = 5, 1M = 21, 1Y = 252 rows), whereas the snapshot table
    uses calendar dates; the two can differ slightly around holidays.
    """
    # Internal ids of the stocks ("EQ:AAPL").
    ids = [stock_instrument_id(t) for t in tickers]
    # Two years of bars of every stock, in one query.
    long = storage.read_prices(ids, start=pd.Timestamp.today().date().replace(year=pd.Timestamp.today().year - 2))
    # Stored Yahoo profiles of all stocks, in one query.
    infos = storage.load_company_infos(list(tickers))
    # One dictionary per stock, turned into a table at the end.
    rows = []
    # zip pairs each ticker with its internal id.
    for t, iid in zip(tickers, ids):
        # Bars of this stock only.
        b = long[long["instrument_id"] == iid].set_index("date")
        # Profile of this stock (empty dictionary if not downloaded yet).
        info = infos.get(t, {})
        # Descriptive and valuation fields from the stored Yahoo profile (None when missing).
        row = {"ticker": t, "name": info.get("shortName") or info.get("longName") or t, "sector": info.get("sector") or "N/A",
               "industry": info.get("industry") or "N/A", "country": info.get("country") or "N/A", "currency": info.get("currency") or "",
               "market_cap": info.get("marketCap"), "pe_trailing": info.get("trailingPE"), "pe_forward": info.get("forwardPE"),
               "pb": info.get("priceToBook"), "div_yield": info.get("dividendYield"), "beta": info.get("beta")}
        # Yahoo reports dividendYield in percent for most tickers since 2025 (e.g. 0.45 = 0.45%).
        if b.empty or b["close"].dropna().size < 2:
            # No price history: keep the descriptive columns only.
            rows.append(row)
            continue
        # Closing prices and volumes as series indexed by date.
        c = pd.Series(b["close"].values, index=pd.DatetimeIndex(b.index)).dropna()
        v = pd.Series(b["volume"].values, index=pd.DatetimeIndex(b.index))
        # Last closing price.
        last = c.iloc[-1]

        # Change over the last n trading days, in %.
        def ch(n: int) -> float:
            return (last / c.iloc[-1 - n] - 1) * 100 if len(c) > n else np.nan

        # Closes before 1 January of the current year: the last one is the YTD reference.
        ytd_ref = c[c.index < pd.Timestamp(year=c.index[-1].year, month=1, day=1)]
        # Last 252 prices (one year) for the 52-week high and low.
        yr = c.iloc[-252:]
        # Daily returns.
        r = c.pct_change(fill_method=None).dropna()
        # Add every statistic to the row: changes, RSI, volatility, distances, volume ratio, momentum.
        row.update(
            last=last, chg_1d=ch(1), chg_1w=ch(5), chg_1m=ch(21), chg_3m=ch(63), chg_1y=ch(252),
            chg_ytd=(last / ytd_ref.iloc[-1] - 1) * 100 if len(ytd_ref) else np.nan,
            rsi14=float(analytics.rsi(c).iloc[-1]) if len(c) > 20 else np.nan,
            vol_1m=float(r.iloc[-21:].std(ddof=1) * np.sqrt(252) * 100) if len(r) >= 21 else np.nan,
            dist_high=(last / yr.max() - 1) * 100, dist_low=(last / yr.min() - 1) * 100,
            # Today's volume vs the average of the previous 20 days (> 1 = busier than usual).
            vol_ratio=float(v.iloc[-1] / v.iloc[-21:-1].mean()) if len(v) > 21 and v.iloc[-21:-1].mean() > 0 else np.nan,
            traded_value=float(v.iloc[-1] * last) if pd.notna(v.iloc[-1]) else np.nan,
            mom_12_1=analytics.momentum_score(c), last_date=c.index[-1].date(),
        )
        # Add the row of this stock.
        rows.append(row)
    return pd.DataFrame(rows)


def stock_metrics(tickers: list[str]) -> pd.DataFrame:
    """Cached screener statistics (see _metrics)."""
    return _metrics(tuple(tickers), data_version())
