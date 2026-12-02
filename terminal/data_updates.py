"""Data updates: decide what to download and when, validate it, and store it (incremental updates).

The pipeline for every dataset
    data source (download) -> validation -> storage (upsert) -> bookkeeping (series_meta)

1. Freshness check - avoid useless requests
   series_meta records when each dataset was last updated successfully. A dataset is only downloaded again
   when it is older than its freshness policy (config.FreshnessPolicy: 20 min for daily prices, 12 h for macro).

2. Incremental download - only what is missing
   * A new series: the full history is downloaded once ("max" on Yahoo).
   * An existing series: only from (last stored date - 7 days). This "overlap window"
       - replaces the last bar of the previous session, which may have been incomplete (intraday),
       - absorbs small corrections by the provider,
       - detects corporate actions: if the overlapping closes differ from what is stored, the provider has
         re-adjusted the history (split, dividend) -> that series alone is downloaded again in full.
   * Economic series use a longer overlap (30 days to 5 years depending on frequency) because statistical
     agencies revise past figures; revised values are logged (storage.upsert_econ).

3. Validation - remove only what is provably wrong
   Non-numeric values, non-positive prices and dates in the future are dropped. Suspicious but possible values
   (e.g. a 25% index move) are kept and only logged: real crashes such as 19 Oct 1987 (-20.5%) must stay.

4. Failure isolation
   Each series or provider is wrapped individually: a failure is recorded in series_meta, the previously stored
   data stay available, and other downloads continue.

5. Background execution
   Pages never wait for a refresh when stored data exist: BackgroundUpdater runs the download in a separate
   thread while the page shows the stored values. Only data that were NEVER downloaded block the page (with a
   progress bar), because there is nothing to show yet.

Used by market_data.py (the ensure_* functions decide what to submit) and by the pages (company data).
"""


from __future__ import annotations

import threading
import time
import traceback
from collections import defaultdict
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable, Iterable

import numpy as np
import pandas as pd

from terminal import data_sources, storage
from terminal.catalog import CURVES, ECON_SERIES, INSTRUMENTS
from terminal.config import SETTINGS, get_logger
from terminal.data_sources import ProviderError

# Logger of this module ("terminal.data_updates" in the log file).
log = get_logger("data_updates")


# ============================================================================
# 1. DATA VALIDATION
# ============================================================================

# Daily move (absolute return) above which a price is flagged for review - by instrument type.
# Yields have no threshold: they are levels in %, and a move from 0.01% to 0.02% would look like +100%.
ABNORMAL_MOVE = {"index": 0.20, "etf": 0.25, "future": 0.30, "fx": 0.15, "crypto": 0.40, "equity": 0.40, "vol_index": 1.5, "yield": None}


def validate_bars(series_key: str, bars: pd.DataFrame, quote_type: str) -> tuple[pd.DataFrame, list[tuple]]:
    """Clean daily price bars before storage; returns (clean bars, list of issues found).

    Dropped: duplicated dates, dates in the future, non-numeric closes and (except for yields, which can be
    negative) prices <= 0. Kept but flagged: high below low, and daily moves larger than ABNORMAL_MOVE for the
    instrument type (e.g. 20% for an index) - such moves are rare but can be real.
    """
    # List of problems found: (series, date, type of issue, detail).
    issues: list[tuple] = []
    # Nothing downloaded: nothing to check.
    if bars.empty:
        return bars, issues
    # Work on a copy so that the downloaded data are not modified in place.
    df = bars.copy()
    # One bar per date (keep the latest version), in chronological order.
    df = df[~df.index.duplicated(keep="last")].sort_index()
    # Bars dated after tomorrow cannot be real (one day of tolerance for time zones).
    future = df.index.date > (date.today() + timedelta(days=1))
    # Some bars are dated in the future: record how many, then drop them.
    if future.any():
        issues.append((series_key, None, "future_timestamp", f"{int(future.sum())} rows dropped"))
        # `~` means NOT: keep the rows that are not in the future.
        df = df[~future]
    # Drop closes that are NaN or infinite.
    nonfinite = ~np.isfinite(df["close"].astype(float))
    # Drop the rows whose close is not a real number.
    if nonfinite.any():
        df = df[~nonfinite]
    # A price must be positive; yields are exempt (they can be zero or negative).
    if quote_type != "yield":
        # True for every bar with a zero or negative close.
        bad = df["close"] <= 0
        if bad.any():
            # Record at most 5 examples ([:5]) so the log stays short.
            for d in df.index[bad][:5]:
                issues.append((series_key, d.date(), "non_positive_price", f"close={df.loc[d, 'close']}"))
            # Then drop those bars.
            df = df[~bad]
    # High below low is impossible but harmless for close-based calculations: flag it, keep the bar.
    hl = (df["high"] < df["low"]) & df["high"].notna() & df["low"].notna()
    # Record the latest bar where the high is below the low (bars are kept).
    if hl.any():
        issues.append((series_key, df.index[hl][-1].date(), "high_below_low", f"{int(hl.sum())} bars (kept)"))
    # Very large daily moves are flagged (last 5 only) but kept: crashes and spikes do happen.
    thr = ABNORMAL_MOVE.get(quote_type, 0.3)
    # Only for instrument types that have a threshold, and with at least two bars.
    if thr is not None and len(df) > 1:
        # Absolute daily returns (size of the move, up or down).
        r = df["close"].pct_change(fill_method=None).abs()
        # True on days whose move exceeds the threshold.
        big = r > thr
        # Record the 5 most recent big moves ([-5:]); the bars themselves are kept.
        for d in df.index[big][-5:]:
            issues.append((series_key, d.date(), "abnormal_move", f"|return|={r.loc[d]:.1%} (kept, verify)"))
    return df, issues


def validate_econ(series_key: str, s: pd.Series) -> tuple[pd.Series, list[tuple]]:
    """Clean an economic series: drop non-finite values and dates too far in the future; flag (keep) changes
    larger than 8 standard deviations of the series' usual changes.
    """
    # Same idea for economic series: list of problems found.
    issues: list[tuple] = []
    # Keep only real numbers.
    s = s[np.isfinite(s)]
    # Dates more than 400 days ahead are impossible (monthly data are dated at the start of the month).
    future = s.index.date > (date.today() + timedelta(days=400))  # some monthly series are stamped period-start
    if future.any():
        issues.append((series_key, None, "future_timestamp", f"{int(future.sum())} rows dropped"))
        s = s[~future]
    # Unusual changes can only be judged with enough history (more than 2 years of monthly data).
    if len(s) > 24:
        # z-score of each period's change vs the series' usual changes; |z| > 8 is flagged, not removed.
        z = (s.diff() - s.diff().mean()) / s.diff().std()
        # Record the 3 most recent changes larger than 8 standard deviations.
        for d in s.index[z.abs() > 8][-3:]:
            issues.append((series_key, d.date(), "abnormal_change", "change > 8 std (kept, verify)"))
    return s, issues


def staleness(last_obs: date | None, frequency: str, today: date | None = None) -> str:
    """Classify how recent the latest observation is: "fresh", "delayed", "stale" or "missing".

    Thresholds depend on the frequency and include the usual publication lag: monthly CPI for October is
    published mid-November and dated 1 October, so it is still "fresh" ~75 days after its date.
    "delayed" = up to 3x the threshold; beyond that "stale".
    """
    # Never downloaded.
    if last_obs is None:
        return "missing"
    # Use today's date unless a test passes another one.
    today = today or date.today()
    # Age of the latest observation in days.
    age = (today - last_obs).days
    # Days after which data stop being "fresh": 5 for daily data (covers long weekends), 75 for
    # monthly data (period date + publication lag), 200 for quarterly data.
    limits = {"D": 5, "daily": 5, "W": 14, "M": 75, "Q": 200, "A": 500}
    # Limit in days for this frequency (5 if the frequency is unknown).
    lim = limits.get(frequency, 5)
    # Within the limit: fresh.
    if age <= lim:
        return "fresh"
    # Up to three times the limit: delayed; beyond: stale.
    if age <= lim * 3:
        return "delayed"
    return "stale"


# ============================================================================
# 2. BACKGROUND JOBS (DOWNLOADS WITHOUT BLOCKING THE PAGE)
# ============================================================================

class BackgroundUpdater:
    """Runs download jobs in background threads; at most one job per key at a time.

    Why: a Streamlit page reruns its whole script on every click. Without this guard, each rerun could start
    the same download again. Small thread pools keep the number of simultaneous jobs low.

    Two separate pools: Yahoo jobs (prices, company profiles) and official-source jobs (FRED, ECB, calendars,
    news...). Yahoo can be slow or rate-limited on cloud servers; with a single shared queue, its jobs could hold
    every worker and leave the macro data waiting behind them indefinitely.
    """
    # Job keys starting with these words are Yahoo downloads (see market_data.py and equity_markets.py).
    YAHOO_PREFIXES = ("prices", "infos")

    def __init__(self, workers: int = 2) -> None:
        # Yahoo pool: 2 worker threads; extra Yahoo jobs wait in its queue.
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="terminal-bg-yahoo")
        # Official-sources pool: 2 other worker threads, never blocked by Yahoo jobs.
        self._official_pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="terminal-bg-official")
        # Lock protecting the dictionary of jobs (several pages may submit jobs at the same time).
        self._lock = threading.Lock()
        # Last job submitted for each key (a Future tells whether it has finished).
        self._jobs: dict[str, Future] = {}

    def submit(self, key: str, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> bool:
        """Start ``fn(*args)`` in the background under ``key``, unless a job with that key is still running.

        Returns True if a job was started. Exceptions are caught and logged: a failed download must never crash
        the page that triggered it.
        """
        # Only one thread at a time may check and register jobs.
        with self._lock:
            # Same key still running (e.g. a rerun asking for the same refresh): do not start it twice.
            fut = self._jobs.get(key)
            # fut.done() is True once the job has finished (successfully or not).
            if fut is not None and not fut.done():
                return False

            # Wrapper that catches and logs any error, so a failed job never breaks the app.
            def run() -> Any:
                try:
                    return fn(*args, **kwargs)
                except Exception as exc:  # noqa: BLE001 - background failures must never crash the app
                    # Log the error with its full traceback (where exactly it happened), then carry on.
                    log.error("Background job %s failed: %s\n%s", key, exc, traceback.format_exc())
                    return None

            # Yahoo job or official-source job: each kind goes to its own pool.
            pool = self._pool if key.startswith(self.YAHOO_PREFIXES) else self._official_pool
            # Queue the job; submit() returns at once and the work happens in a pool thread.
            self._jobs[key] = pool.submit(run)
            return True

    def running(self) -> list[str]:
        """Keys of the jobs still running (shown in the sidebar while downloads are in progress)."""
        # List the keys of the jobs that have not finished yet.
        with self._lock:
            return [k for k, f in self._jobs.items() if not f.done()]


# The single BackgroundUpdater of the process, created on first use by get_background().
_INSTANCE: BackgroundUpdater | None = None
_LOCK = threading.Lock()


def get_background() -> BackgroundUpdater:
    """Return the single BackgroundUpdater of this process (created on first use)."""
    # `global`: assign the module-level variable, not a local one.
    global _INSTANCE
    # Created once per server process and shared by every browser session.
    with _LOCK:
        # Created only once; every later call returns the same object.
        if _INSTANCE is None:
            _INSTANCE = BackgroundUpdater()
        return _INSTANCE


# ============================================================================
# 3. FRESHNESS CHECKS
# ============================================================================

# Type of the optional progress callback: (fraction done 0..1, message) -> nothing.
ProgressCb = Callable[[float, str], None] | None


def _log_quality_issues(issues: list[tuple]) -> None:
    """Data-quality flags (suspicious observations that were kept) are written to the log file."""
    # Each issue is a tuple (series, date, issue type, detail), unpacked into four variables.
    for series_key, d, issue, detail in issues:
        log.warning("quality %s %s %s: %s", series_key, d or "", issue, detail)


# Days re-downloaded before the last stored date on each price update (see the module docstring).
OVERLAP_DAYS = 7


def resolve(instrument_id: str) -> tuple[str, str]:
    """Provider symbol and quote type for an internal id.

    Registry ids ("SPX") come from catalog.py; "EQ:AAPL" is a single stock and "FUT:CLF27.NYM" an
    individual futures contract, both downloaded from Yahoo with the part after the prefix.
    """
    # "EQ:AAPL" -> Yahoo ticker AAPL, priced like a stock.
    if instrument_id.startswith("EQ:"):
        return instrument_id[3:], "equity"
    # "FUT:CLF27.NYM" -> one specific futures contract.
    if instrument_id.startswith("FUT:"):
        return instrument_id[4:], "future"
    # Otherwise a catalogue instrument: use its declared symbol and quote type.
    inst = INSTRUMENTS[instrument_id]
    return inst.symbol, inst.quote_type


def _is_fresh(meta: pd.DataFrame, key: str, ttl_seconds: int) -> bool:
    """True if dataset ``key`` was updated successfully less than ``ttl_seconds`` ago."""
    return key in fresh_keys(meta, [key], ttl_seconds)


def fresh_keys(meta: pd.DataFrame, keys: Iterable[str], ttl_seconds: int) -> set[str]:
    """Which of ``keys`` are still fresh - computed for all keys at once with pandas (no Python loop).

    ``age`` = now minus last_success, in seconds; a key is fresh if its age is below the time-to-live.
    """
    # No bookkeeping at all: nothing is fresh.
    if meta is None or meta.empty:
        return set()
    # Bookkeeping rows of the requested datasets that have succeeded at least once.
    m = meta[meta["series_key"].isin(set(keys))].dropna(subset=["last_success"])
    # None of these datasets has succeeded yet.
    if m.empty:
        return set()
    # Last success times as UTC timestamps.
    ts = pd.to_datetime(m["last_success"], utc=True)
    # Seconds since the last successful update, for every dataset at once.
    age = (pd.Timestamp.now(tz="UTC") - ts).dt.total_seconds()
    return set(m.loc[age.values < ttl_seconds, "series_key"])


def stale_price_ids(ids: Iterable[str], ttl: int | None = None) -> list[str]:
    """Instruments whose prices need a refresh (never downloaded, or older than the freshness policy)."""
    # Remove duplicates while keeping the order.
    ids = list(dict.fromkeys(ids))
    # Freshness limit: the one given, or 20 minutes for daily prices.
    ttl = ttl if ttl is not None else SETTINGS.freshness.daily_prices
    # Bookkeeping key of a price series: "px:" + instrument id.
    keys = [f"px:{i}" for i in ids]
    # Keys still fresh; every other id needs a refresh.
    fresh = fresh_keys(storage.get_meta(keys), keys, ttl)
    return [i for i in ids if f"px:{i}" not in fresh]


def missing_price_ids(ids: Iterable[str]) -> list[str]:
    """Instruments with no stored prices at all (the page has to wait for these)."""
    # Remove duplicates (dict.fromkeys keeps the first occurrence and the order).
    ids = list(dict.fromkeys(ids))
    # Latest stored date per instrument; ids missing from it were never downloaded.
    have = storage.last_price_dates(ids)
    return [i for i in ids if i not in have]


# ============================================================================
# 4. DAILY PRICES (YAHOO)
# ============================================================================

def sync_prices(ids: Iterable[str], force: bool = False, progress: ProgressCb = None, period: str | None = None) -> dict[str, str]:
    """Bring the daily prices of ``ids`` up to date. Returns {id: status message}.

    Steps: keep only stale ids (unless ``force``); split them into new series (full history) and existing series
    (incremental from last date - 7 days); download in batches of 25 tickers; re-download in full the series whose
    history changed (corporate action). ``period`` limits the history of NEW series (e.g. "2y" for stock universes).
    ``progress`` is an optional callback used to drive a progress bar on the page.
    """
    # Remove duplicates.
    ids = list(dict.fromkeys(ids))
    # Unless forced, skip everything that is still fresh.
    todo = ids if force else stale_price_ids(ids)
    # Everything is fresh: nothing to download.
    if not todo:
        return {}
    # Latest stored date of each series (absent = never downloaded).
    last = storage.last_price_dates(todo)
    # Split: never-downloaded series (full history) vs existing ones (incremental).
    new_ids = [i for i in todo if i not in last]
    # Series already stored: incremental download.
    inc_ids = [i for i in todo if i in last]
    # Status message per id, returned to the caller.
    results: dict[str, str] = {}
    # Batch size (25 tickers per Yahoo request).
    batch = SETTINGS.yahoo_batch_size
    # List of batches to download: (ids, start date or None for full history).
    chunks: list[tuple[list[str], date | None]] = []
    # Full-history batches (start=None).
    for k in range(0, len(new_ids), batch):
        # ids[k:k + batch] = the slice of 25 ids starting at position k.
        chunks.append((new_ids[k:k + batch], None))
    # Incremental batches start OVERLAP_DAYS before the oldest last-date of the batch.
    for k in range(0, len(inc_ids), batch):
        # Next slice of 25 existing series.
        part = inc_ids[k:k + batch]
        # Start 7 days before the OLDEST last date of the batch, so every series of the batch is covered.
        chunks.append((part, min(last[i] for i in part) - timedelta(days=OVERLAP_DAYS)))
    # Ids whose history was re-adjusted by the provider (filled below).
    reload: list[str] = []
    # enumerate gives the batch number n with each batch, for the progress bar.
    for n, (chunk, start) in enumerate(chunks):
        # Update the progress bar if the page passed one.
        if progress:
            progress(n / max(len(chunks), 1), f"Downloading {len(chunk)} instruments ({'incremental' if start else 'full history'})")
        # Download and store each batch; collect the series whose stored history was re-adjusted.
        reload += _download_and_store(chunk, start, results, period=period)
    # Corporate actions: reload those series in full, 25 at a time.
    for k in range(0, len(reload), batch):
        part = reload[k:k + batch]
        # Corporate action: delete the old history, then download it again in full.
        for i in part:
            # Delete the old (now inconsistent) history first.
            storage.delete_series(i)
        # Then download the full history again.
        _download_and_store(part, None, results, action="full_reload_corporate_action")
    # Fill the progress bar to 100%.
    if progress:
        progress(1.0, "Done")
    return results


def _download_and_store(chunk: list[str], start: date | None, results: dict[str, str], action: str = "update",
                        period: str | None = None) -> list[str]:
    """Download one batch of tickers, validate and store them; returns the ids needing a full reload.

    An empty answer during an incremental update is normal (weekend, holiday): it is recorded as "up to date",
    not as an error.
    """
    # Yahoo symbol -> our id, to put each downloaded frame back under the right id.
    sym_map = {resolve(i)[0]: i for i in chunk}
    # Start a stopwatch (perf_counter is a precise clock in seconds).
    t0 = time.perf_counter()
    try:
        # One request for the whole batch; full history only when start is None.
        data = data_sources.download_daily(list(sym_map), start=start, period=(period or SETTINGS.history_period) if start is None else None)
    # The whole batch failed: record the error for every series; stored data remain usable.
    except ProviderError as exc:
        # Whole batch failed: record the failure for each of its series.
        for i in chunk:
            storage.record_attempt(f"px:{i}", "price", "yahoo", success=False, message=str(exc))
            results[i] = f"error: {exc}"
        return []
    # Average download time per series, in milliseconds (kept in the audit log).
    elapsed = (time.perf_counter() - t0) * 1000 / max(len(chunk), 1)
    # Ids that need a full reload (filled below).
    needs_reload = []
    # Go through each requested symbol and its internal id.
    for sym, iid in sym_map.items():
        # The downloaded bars of this symbol (None if Yahoo returned nothing).
        bars = data.get(sym)
        # Bookkeeping key, e.g. "px:SPX".
        key = f"px:{iid}"
        # Nothing came back for this symbol.
        if bars is None or bars.empty:
            msg = "no data returned (symbol unavailable or no new bars)"
            # Incremental update with no new bars (weekend, holiday) = success, nothing new.
            if start is not None:  # incremental: no new bars is not an error on holidays
                # Record a success with no new rows; statistics are recomputed from the stored data.
                storage.record_attempt(key, "price", "yahoo", success=True, message="no new observations",
                                    stats_table="prices_daily", stats_key_col="instrument_id", stats_key=iid)
                results[iid] = "up to date"
            else:
                # Full download that returned nothing: the symbol is probably invalid -> failure.
                storage.record_attempt(key, "price", "yahoo", success=False, message=msg)
                results[iid] = msg
            continue
        # Type of instrument (index, future, fx...), needed by the validation rules.
        _, qtype = resolve(iid)
        # Clean the bars and log any suspicious values.
        bars, issues = validate_bars(key, bars, qtype)
        # Write the suspicious values to the log.
        _log_quality_issues(issues)
        # If the provider changed past prices, do not mix old and new: reload in full later.
        if start is not None and _history_changed(iid, bars):
            # Remember it for a full reload and skip storing these bars.
            needs_reload.append(iid)
            continue
        # Long format for the prices_daily table: one row per (instrument, date).
        frame = bars.reset_index()
        # Add the instrument id to every row.
        frame["instrument_id"] = iid
        # Dates without time, as the database expects.
        frame["date"] = pd.to_datetime(frame["date"]).dt.date
        # Insert or replace: overlapping days are overwritten, never duplicated.
        n = storage.upsert_prices(frame)
        # Record the success with the number of rows and the download time.
        storage.record_attempt(key, "price", "yahoo", success=True, rows=n, duration_ms=elapsed, action=action,
                            message=f"{n} rows ({'incremental' if start else 'full'})",
                            stats_table="prices_daily", stats_key_col="instrument_id", stats_key=iid)
        # Status for the caller.
        results[iid] = f"ok ({n} rows)"
    return needs_reload


def _history_changed(iid: str, bars: pd.DataFrame) -> bool:
    """Detect a corporate action: did the provider change prices that we already stored?

    Compares stored closes and adjusted closes on the overlap window with the new download (excluding the most
    recent stored bar, which may have been captured intraday). A relative difference above 0.01% means the
    history was re-adjusted (split or dividend) and the series must be reloaded.
    """
    # Stored closes from the first date of the new download onwards.
    old = storage.read_overlap(iid, bars.index.min().date())
    # Fewer than two stored bars to compare: assume no change.
    if len(old) < 2:
        return False
    # Ignore the last stored bar: it may have been saved during the session (not a final close).
    old = old.iloc[:-1]
    # Same date type as the new bars.
    old["date"] = pd.to_datetime(old["date"])
    # New bars on exactly the same dates as the stored ones.
    new = bars.reindex(old["date"])
    # Compare both the raw close and the adjusted close.
    for col in ("close", "adj_close"):
        # Stored values (a) and new values (b) on the same dates, as NumPy arrays.
        a, b = old[col].to_numpy(dtype=float), new[col].to_numpy(dtype=float)
        # Only compare dates where both values exist.
        mask = np.isfinite(a) & np.isfinite(b)
        # Any stored price differing by more than 0.01% from the new download = re-adjusted history.
        if mask.any() and np.max(np.abs(a[mask] / b[mask] - 1)) > 1e-4:
            # Log which series changed and on which column.
            log.info("History change detected for %s (%s) -> full reload", iid, col)
            return True
    return False


# ============================================================================
# 5. ECONOMIC SERIES (OFFICIAL STATISTICS)
# ============================================================================

# Revision window re-downloaded on each update, by frequency (agencies revise recent figures).
ECON_OVERLAP = {"D": timedelta(days=30), "W": timedelta(days=120), "M": timedelta(days=3 * 365), "Q": timedelta(days=5 * 365)}


def stale_econ_ids(ids: Iterable[str]) -> list[str]:
    """Economic series whose last successful update is older than the macro freshness policy."""
    # Remove duplicates.
    ids = list(dict.fromkeys(ids))
    # Bookkeeping keys "econ:...".
    keys = [f"econ:{i}" for i in ids]
    # Still fresh according to the 12-hour macro rule.
    fresh = fresh_keys(storage.get_meta(keys), keys, SETTINGS.freshness.macro_releases)
    return [i for i in ids if f"econ:{i}" not in fresh]


def stale_curve_ids(ids: Iterable[str]) -> list[str]:
    """Yield curves whose last successful update is older than the yields freshness policy."""
    # Same for yield curves, with the 3-hour rule.
    ids = list(dict.fromkeys(ids))
    keys = [f"curve:{c}" for c in ids]
    fresh = fresh_keys(storage.get_meta(keys), keys, SETTINGS.freshness.government_yields)
    return [c for c in ids if f"curve:{c}" not in fresh]


def is_dataset_fresh(key: str, ttl_seconds: int) -> bool:
    """True if a single dataset key (e.g. "news:all") is still fresh."""
    return _is_fresh(storage.get_meta([key]), key, ttl_seconds)


def sync_econ(ids: Iterable[str], force: bool = False, progress: ProgressCb = None) -> dict[str, str]:
    """Bring economic series up to date. Returns {series id: status message}.

    Requests are grouped to be efficient: FRED series of the same frequency 10 at a time, all BoE series in one
    request, one download per SNB cube; other providers in parallel threads (max 4 at a time).

    Source migration: if a series was moved to another provider in catalog.py (e.g. a discontinued
    mirror replaced by the official publisher), its stored history came from a different definition, so it is
    deleted and downloaded again in full rather than mixed with the new source.
    """
    # Ignore unknown ids and duplicates.
    ids = [i for i in dict.fromkeys(ids) if i in ECON_SERIES]
    # Unless forced, only stale series are updated.
    todo = ids if force else stale_econ_ids(ids)
    # Source migration: when the registry moved a series to another provider (e.g. a discontinued OECD/FRED mirror
    # replaced by the official publisher), the stored history came from a different definition and is replaced in full.
    meta = storage.get_meta([f"econ:{i}" for i in ids])
    # Provider recorded at the last download, per series ("econ:US_CPI"[5:] = "US_CPI").
    old_provider = dict(zip(meta["series_key"].str[5:], meta["provider"])) if not meta.empty else {}
    # Series whose provider in the catalogue differs from the one used last time.
    migrated = [i for i in ids if old_provider.get(i) and old_provider[i] != ECON_SERIES[i].provider]
    # Delete the history of every migrated series before downloading it again.
    for sid in migrated:
        log.info("econ %s: provider changed %s -> %s, reloading full history", sid, old_provider[sid], ECON_SERIES[sid].provider)
        storage.delete_econ_series(sid)
    # Add the migrated series to the list (*list unpacks its elements), without duplicates.
    todo = list(dict.fromkeys([*todo, *migrated]))
    # Status message per series.
    results: dict[str, str] = {}
    # Nothing to update.
    if not todo:
        return results
    # Group the series by provider: each provider is handled in the most efficient way below.
    by_provider: dict[str, list[str]] = defaultdict(list)
    # defaultdict(list) creates an empty list automatically for a new provider.
    for i in todo:
        by_provider[ECON_SERIES[i].provider].append(i)
    # First date to download per series (None = full history).
    starts = {i: _econ_start(i) for i in todo}
    # Number of series processed so far (for the progress bar).
    done = 0

    # Validate, store (logging revisions) and record the success of one series.
    def store(sid: str, s: pd.Series, t_ms: float) -> None:
        # Catalogue description of the series.
        spec = ECON_SERIES[sid]
        # Remove impossible values and flag suspicious ones.
        s, issues = validate_econ(f"econ:{sid}", s)
        _log_quality_issues(issues)
        # Store the values; returns (rows written, revisions found).
        n, nrev = storage.upsert_econ(sid, s)
        # Record the success with its statistics.
        storage.record_attempt(f"econ:{sid}", "econ", spec.provider, success=True, rows=n, duration_ms=t_ms,
                            message=f"{n} rows, {nrev} revisions", stats_table="econ_obs", stats_key_col="series_id", stats_key=sid)
        results[sid] = f"ok ({n} rows, {nrev} revisions)"

    # Record a failure for one series; its stored history stays available.
    def fail(sid: str, exc: Exception) -> None:
        # Record the failure (message cut to 300 characters).
        storage.record_attempt(f"econ:{sid}", "econ", ECON_SERIES[sid].provider, success=False, message=str(exc)[:300])
        results[sid] = f"error: {exc}"

    # FRED: batch same-frequency series (one HTTP request for up to 10 series)
    fred_ids = by_provider.pop("fred", [])
    # FRED series grouped by frequency (daily, monthly...).
    groups: dict[str, list[str]] = defaultdict(list)
    for sid in fred_ids:
        groups[ECON_SERIES[sid].frequency].append(sid)
    # For each frequency group...
    for freq, sids in groups.items():
        # ...take the series 10 at a time.
        for k in range(0, len(sids), 10):
            part = sids[k:k + 10]
            # First date needed by each series of the group.
            st = [starts[s] for s in part]
            # One request for the group: from the earliest start needed (full history if any series is new).
            start = None if any(x is None for x in st) else min(st)
            # Stopwatch for the download time.
            t0 = time.perf_counter()
            try:
                # One request for up to 10 series.
                data = data_sources.fred_series([ECON_SERIES[s].code for s in part], start)
                # Average download time per series, in milliseconds.
                ms = (time.perf_counter() - t0) * 1000 / len(part)
                # Store each series of the answer, or record a failure if it is missing.
                for sid in part:
                    s = data.get(ECON_SERIES[sid].code)
                    if s is None or s.empty:
                        fail(sid, ProviderError("no observations returned"))
                    else:
                        store(sid, s, ms)
            except ProviderError as exc:
                # The whole request failed: every series of the group fails.
                for sid in part:
                    fail(sid, exc)
            # Progress: count the series processed.
            done += len(part)
            if progress:
                progress(done / len(todo), f"FRED {freq} series")

    # BoE: batched
    boe_ids = by_provider.pop("boe", [])
    # All Bank of England series in a single request.
    if boe_ids:
        try:
            # Earliest start date needed (None = full history if any series is new).
            st = [starts[s] for s in boe_ids]
            data = data_sources.boe_series([ECON_SERIES[s].code for s in boe_ids], None if any(x is None for x in st) else min(st))
            # Store each returned series, or record a failure.
            for sid in boe_ids:
                s = data.get(ECON_SERIES[sid].code)
                # One-line if/else: store the series if data came back, otherwise record a failure.
                store(sid, s, 0) if s is not None and not s.empty else fail(sid, ProviderError("no data"))
        except ProviderError as exc:
            # Request failed: every BoE series fails.
            for sid in boe_ids:
                fail(sid, exc)

    # SNB: one download per cube
    snb_ids = by_provider.pop("snb", [])
    # SNB series grouped by cube (one download per cube).
    cubes: dict[str, list[str]] = defaultdict(list)
    for sid in snb_ids:
        # SNB code "cube:series": several series can come from the same cube (one download).
        cubes[ECON_SERIES[sid].code.split(":")[0]].append(sid)
    # For each cube: download it once, then extract each series.
    for cube, sids in cubes.items():
        try:
            df = data_sources.snb_cube(cube)
            for sid in sids:
                # Series code inside the cube (the part after ":").
                dim = ECON_SERIES[sid].code.split(":")[1]
                # Rows of the cube belonging to this series (column D0 holds the series code).
                sub = df[df["D0"] == dim]
                # Turn the rows into a numeric series indexed by date.
                s = pd.to_numeric(pd.Series(sub["Value"].values, index=pd.DatetimeIndex(sub["Date"])), errors="coerce").dropna()
                store(sid, s, 0) if not s.empty else fail(sid, ProviderError("no data"))
        except ProviderError as exc:
            # Download of the cube failed: all its series fail.
            for sid in sids:
                fail(sid, exc)

    # Others: one request per series, bounded concurrency
    rest = [(p, sid) for p, sids in by_provider.items() for sid in sids]
    # Download function of each remaining provider (one HTTP request per series).
    fetchers = {"ecb": data_sources.ecb_series, "eurostat": data_sources.eurostat_series, "boc": data_sources.boc_series, "eia": data_sources.eia_series,
                "ons": data_sources.ons_series, "oecd": data_sources.oecd_series}

    def fetch(p: str, sid: str) -> tuple[str, pd.Series | Exception, float]:
        # Stopwatch for this series.
        t0 = time.perf_counter()
        try:
            return sid, fetchers[p](ECON_SERIES[sid].code, starts[sid]), (time.perf_counter() - t0) * 1000
        except (ProviderError, ValueError, KeyError) as exc:
            return sid, exc, 0.0

    # Up to 4 downloads at the same time; as_completed yields each one as soon as it finishes.
    with ThreadPoolExecutor(max_workers=SETTINGS.max_workers) as ex:
        # Submit one download per remaining series to the thread pool.
        futs = [ex.submit(fetch, p, sid) for p, sid in rest]
        # Handle each download as soon as it finishes.
        for f in as_completed(futs):
            # (series id, result or error, time in ms).
            sid, res, ms = f.result()
            # The download raised an error: record a failure.
            if isinstance(res, Exception):
                fail(sid, res)
            elif res.empty:
                fail(sid, ProviderError("no observations returned"))
            else:
                store(sid, res, ms)
            # One more series processed.
            done += 1
            if progress:
                progress(done / len(todo), f"Official statistics ({done}/{len(todo)})")
    return results


def _econ_start(sid: str) -> date | None:
    """First date to download for an existing series: last stored date minus a revision window
    (ECON_OVERLAP: 30 days for daily, 4 months for weekly, 3 years for monthly, 5 years for quarterly data).
    """
    # Never downloaded -> None -> full history.
    last = storage.econ_last_dates([sid]).get(sid)
    # Never downloaded: full history.
    if last is None:
        return None
    return last - ECON_OVERLAP.get(ECON_SERIES[sid].frequency, timedelta(days=365))


# ============================================================================
# 6. GOVERNMENT YIELD CURVES
# ============================================================================

def sync_curve(curve_id: str, force: bool = False) -> str:
    """Bring one government yield curve up to date (incremental: last stored date - 10 days).

    Each provider has its own format; all are converted to the long format (date, tenor, tenor_years, value).
    For the US curve, the latest days are taken from treasury.gov, which publishes before FRED.
    """
    # Description of the curve (provider, tenors...) from the catalogue.
    spec = CURVES[curve_id]
    # Bookkeeping key, e.g. "curve:UST".
    key = f"curve:{curve_id}"
    # Still fresh (less than 3 hours old) and not forced: nothing to do.
    if not force and _is_fresh(storage.get_meta([key]), key, SETTINGS.freshness.government_yields):
        return "fresh"
    # Incremental: re-download the last 10 days before the latest stored date.
    last = storage.curve_last_dates([curve_id]).get(curve_id)
    # Start 10 days before the last stored date (None = full history).
    start = (last - timedelta(days=10)) if last else None
    # Stopwatch for the download time.
    t0 = time.perf_counter()
    try:
        # US curve: one FRED series per maturity (DGS2, DGS10 ...), converted to long format.
        if spec.provider == "fred":
            # One FRED request for all maturities (DGS1MO, DGS3MO ... DGS30).
            data = data_sources.fred_series([c for _, _, c in spec.tenors], start)
            # One small long-format table per maturity, combined below.
            rows = []
            # Each tenor = (label, maturity in years, FRED code).
            for label, yrs, code in spec.tenors:
                s = data.get(code)
                if s is not None:
                    rows.append(pd.DataFrame({"date": s.index.date, "tenor": label, "tenor_years": yrs, "value": s.values}))
            # Combine all maturities into one table.
            df = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
            # For the US curve only: add the days that treasury.gov already has and FRED not yet.
            if curve_id == "UST":  # append same-day values from treasury.gov when newer than FRED
                try:
                    # Current year's curve from treasury.gov.
                    tsy = data_sources.treasury_par_curve(date.today().year)
                    # Keep only dates after the last FRED date.
                    if not df.empty:
                        # Keep only the treasury.gov days that FRED does not have yet.
                        tsy = tsy[tsy["date"] > df["date"].max()]
                    df = pd.concat([df, tsy], ignore_index=True)
                except ProviderError as exc:
                    # treasury.gov unavailable: keep the FRED data only (not an error).
                    log.info("treasury.gov unavailable: %s", exc)
        elif spec.provider == "ecb":
            # Euro area AAA curve: one ECB request returns every maturity.
            df = data_sources.ecb_curve(start, spec.tenors)
        elif spec.provider == "bundesbank":
            # German Bund curve from the Bundesbank.
            df = data_sources.bundesbank_curve(spec.tenors, start)
        elif spec.provider == "snb":
            # Swiss curve: one SNB cube holds every maturity; map its codes to our tenor labels.
            cube = data_sources.snb_cube("rendoblim")
            # Mapping SNB code -> (tenor label, maturity in years).
            m = {code: (label, yrs) for label, yrs, code in spec.tenors}
            # Keep the rows of the maturities we track.
            cube = cube[cube["D0"].isin(m)]
            # Build the long-format table (date, tenor, maturity, yield).
            df = pd.DataFrame({"date": pd.DatetimeIndex(cube["Date"]).date, "tenor": cube["D0"].map(lambda c: m[c][0]),
                               "tenor_years": cube["D0"].map(lambda c: m[c][1]), "value": pd.to_numeric(cube["Value"], errors="coerce")})
        elif spec.provider == "boe":
            # UK gilt curve: one Bank of England request for all maturities.
            data = data_sources.boe_series([c for _, _, c in spec.tenors], start)
            rows = [pd.DataFrame({"date": data[c].index.date, "tenor": label, "tenor_years": yrs, "value": data[c].values})
                    for label, yrs, c in spec.tenors if c in data]
            # Combine the maturities (empty table if none came back).
            df = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
        elif spec.provider == "mof":
            # Japan: the big history file only the first time, then the small current-month file.
            df = data_sources.mof_jgb_curve(full_history=last is None)
        else:
            # Unknown provider in the catalogue: treat it as a download error.
            raise ProviderError(f"unknown curve provider {spec.provider}")
    except ProviderError as exc:
        # Record the failure; the stored curve stays available.
        storage.record_attempt(key, "curve", spec.provider, success=False, message=str(exc))
        return f"error: {exc}"
    # Nothing new: record a success without new rows.
    if df is None or df.empty:
        storage.record_attempt(key, "curve", spec.provider, success=True, message="no new observations",
                            stats_table="curve_points", stats_key_col="curve_id", stats_key=curve_id)
        return "no new data"
    # Store the points under the curve id (insert or replace on curve, date, tenor).
    df = df.dropna(subset=["value"]).copy()
    # Add the curve id to every row.
    df["curve_id"] = curve_id
    # Store the points (insert or replace).
    n = storage.upsert_curve(df)
    # Record the success with the number of points and the download time.
    storage.record_attempt(key, "curve", spec.provider, success=True, rows=n, duration_ms=(time.perf_counter() - t0) * 1000,
                        message=f"{n} points", stats_table="curve_points", stats_key_col="curve_id", stats_key=curve_id)
    return f"ok ({n} points)"


def sync_curves(ids: Iterable[str] | None = None, force: bool = False) -> dict[str, str]:
    """Update several curves in parallel (3 threads)."""
    # All curves when no list is given.
    ids = list(ids or CURVES)
    # Three curves are downloaded at the same time.
    with ThreadPoolExecutor(max_workers=3) as ex:
        # ex.map runs sync_curve for every id in parallel and returns the results in the same order.
        return dict(zip(ids, ex.map(lambda c: sync_curve(c, force), ids)))


# ============================================================================
# 7. COMPANY DATA (SINGLE STOCK PAGE, SCREENER)
# ============================================================================

def sync_company(ticker: str, force: bool = False, statements: bool = True) -> dict[str, str]:
    """Download one company's profile and (optionally) financial statements when older than 24 hours."""
    # Status per item (profile, statements).
    out = {}
    # Bookkeeping key of the profile, e.g. "info:AAPL".
    key = f"info:{ticker}"
    # Bookkeeping of the profile and of the financial statements.
    meta = storage.get_meta([key, f"fund:{ticker}"])
    # Freshness rule: 24 hours.
    ttl = SETTINGS.freshness.fundamentals
    # Single Stock page only: a stored profile without "maxAge" is incomplete (see data_sources.company_info),
    # so it is downloaded again even if it is less than 24 h old.
    incomplete = statements and "maxAge" not in storage.load_company_info(ticker)[0]
    # Profile older than 24 h, incomplete, or forced: download and store it.
    if force or incomplete or not _is_fresh(meta, key, ttl):
        try:
            # Download the profile (the retry is skipped for bulk screener downloads, to keep them fast).
            new = data_sources.company_info(ticker, retry=statements)
            # Incomplete profile (Yahoo refused the detailed request): "pop" removes the flag and returns it.
            partial = new.pop("_partial", False)
            # Start from the stored profile and overwrite it with the new values: fields missing from an
            # incomplete download (sector, enterprise value...) keep their last known value instead of vanishing.
            merged = {**storage.load_company_info(ticker)[0], **new} if partial else new
            storage.save_company_info(ticker, merged)
            # Incomplete: recorded as a failure, so it is not "fresh" and the next visit tries again.
            storage.record_attempt(key, "company_info", "yahoo", success=not partial,
                                   message="detailed profile refused by Yahoo" if partial else "")
            out["info"] = "partial" if partial else "ok"
        except ProviderError as exc:
            # Download failed: record it; the stored profile (if any) stays.
            storage.record_attempt(key, "company_info", "yahoo", success=False, message=str(exc))
            out["info"] = f"error: {exc}"
    # Financial statements: same rule, stamped with the download time.
    if statements and (force or not _is_fresh(meta, f"fund:{ticker}", ttl)):
        try:
            # Download the financial statements (long format).
            df = data_sources.financial_statements(ticker)
            # Stamp them with the download time and store them (if any).
            if not df.empty:
                df["fetched_at"] = datetime.now(timezone.utc)
                storage.save_fundamentals(df)
            # Record the success even when the company publishes no statements.
            storage.record_attempt(f"fund:{ticker}", "fundamentals", "yahoo", success=True, rows=len(df))
            out["fundamentals"] = f"ok ({len(df)} items)"
        except ProviderError as exc:
            # Record the failure.
            storage.record_attempt(f"fund:{ticker}", "fundamentals", "yahoo", success=False, message=str(exc))
    return out


def sync_company_infos(tickers: Iterable[str], progress: ProgressCb = None) -> None:
    """Download the profiles of many companies (screener universes) in parallel, skipping fresh ones."""
    # Remove duplicates.
    tickers = list(dict.fromkeys(tickers))
    # Bookkeeping of every profile.
    meta = storage.get_meta([f"info:{t}" for t in tickers])
    # Only the profiles that are missing or older than 24 h.
    todo = [t for t in tickers if not _is_fresh(meta, f"info:{t}", SETTINGS.freshness.fundamentals)]
    # Up to 4 profiles downloaded at the same time.
    with ThreadPoolExecutor(max_workers=SETTINGS.max_workers) as ex:
        # sync_company(ticker, force=False, statements=False): profiles only, in parallel.
        futs = {ex.submit(sync_company, t, False, False): t for t in todo}
        # enumerate(..., 1) counts from 1 as each download finishes.
        for n, f in enumerate(as_completed(futs), 1):
            # f.result() re-raises any error from the thread (none expected: sync_company catches them).
            f.result()
            # Update the progress bar if there is one.
            if progress:
                progress(n / len(todo), f"Company profiles {n}/{len(todo)}")


# ============================================================================
# 8. NEWS HEADLINES
# ============================================================================

def sync_news(force: bool = False) -> dict[str, str]:
    """Download every RSS feed in parallel and store the new headlines (duplicates removed by id)."""
    # One bookkeeping key for the whole news refresh.
    key = "news:all"
    # Refreshed less than 15 minutes ago and not forced: nothing to do.
    if not force and _is_fresh(storage.get_meta([key]), key, SETTINGS.freshness.news):
        return {}
    # Status per feed, and the downloaded tables.
    results = {}
    frames = []
    # Up to 4 feeds downloaded at the same time.
    with ThreadPoolExecutor(max_workers=SETTINGS.max_workers) as ex:
        # Download every feed in parallel; each feed's success or failure is recorded separately.
        futs = {ex.submit(data_sources.fetch_feed, f): f for f in data_sources.FEEDS}
        # Handle each feed as soon as it finishes.
        for fut in as_completed(futs):
            # Which feed this result belongs to.
            feed = futs[fut]
            try:
                # The headlines of this feed (raises if the download failed).
                df = fut.result()
                frames.append(df)
                results[feed.key] = f"ok ({len(df)})"
                # Record the success of this feed.
                storage.record_attempt(f"feed:{feed.key}", "news", "rss", success=True, rows=len(df))
            except (ProviderError, ValueError) as exc:
                # Record the failure of this feed; the others are not affected.
                results[feed.key] = f"error: {exc}"
                storage.record_attempt(f"feed:{feed.key}", "news", "rss", success=False, message=str(exc))
    # Store the headlines of every successful feed in one write.
    if frames:
        # The same story can appear in several feeds: keep it once.
        allnews = pd.concat(frames, ignore_index=True).drop_duplicates(subset="id")
        storage.save_news(allnews)
    # Record the refresh as a whole.
    storage.record_attempt(key, "news", "rss", success=True, rows=sum(len(f) for f in frames))
    return results


# ============================================================================
# 9. CENTRAL-BANK AND DATA-RELEASE CALENDAR
# ============================================================================

def sync_calendar(force: bool = False) -> dict[str, str]:
    """Rebuild the event calendar: central-bank meetings (5 banks) and key US/UK data releases.

    Each event gets a stable id (e.g. "fomc:2026-12-09"), so running this again replaces events instead of
    duplicating them. Release times: agencies' standard times (US, Eastern Time) or ONS times (UK).
    """
    # One bookkeeping key for the whole calendar.
    key = "calendar:all"
    # Refreshed less than 12 hours ago and not forced: nothing to do.
    if not force and _is_fresh(storage.get_meta([key]), key, SETTINGS.freshness.calendar):
        return {}
    # Download time stamped on every event.
    now = datetime.now(timezone.utc)
    # Tables to combine, and status per source.
    frames, results = [], {}
    # (id prefix, parser function, country, display name) for each central bank.
    banks = [("fomc", data_sources.fomc_meetings, "United States", "Federal Reserve"), ("ecb", data_sources.ecb_meetings, "Euro Area", "ECB"),
             ("boe", data_sources.boe_mpc_dates, "United Kingdom", "Bank of England"),
             ("snb", data_sources.snb_assessments, "Switzerland", "Swiss National Bank"),
             ("boj", data_sources.boj_meetings, "Japan", "Bank of Japan")]
    # Each central bank: (id prefix, parser function, country, display name).
    for name, fn, country, source in banks:
        try:
            # Call the parser of this bank (e.g. fomc_meetings()).
            df = fn()
            if not df.empty:
                # One row per meeting in the calendar_events table format.
                frames.append(pd.DataFrame({
                    # Stable id "fomc:2026-12-09": re-running replaces the event instead of adding a copy.
                    # Actual/previous/consensus are not available for meetings: N/A, never invented.
                    "id": [f"{name}:{d}" for d in df["date"]], "event_date": df["date"], "event_time": "",
                    "tz": "local", "country": country, "event": df["detail"], "category": "Central bank", "importance": "High",
                    "actual": "N/A", "previous": "N/A", "consensus": "N/A", "source": source, "url": df["url"], "fetched_at": now,
                }))
            # Status of this bank.
            results[name] = f"ok ({len(df)})"
        except (ProviderError, ValueError, KeyError) as exc:
            # The page of this bank could not be read: record it and continue with the others.
            results[name] = f"error: {exc}"
    # Key data releases: US (FRED public release calendar, with times) and UK (ONS release calendar API)
    rows = []
    # Release dates from one week ago to four months ahead.
    start, end = date.today() - timedelta(days=7), date.today() + timedelta(days=120)
    # Each key US release: (FRED id, name, importance, related series, release time ET).
    for rid, label, imp, sid, et_time in data_sources.FRED_KEY_RELEASES:
        try:
            # Every scheduled date of this release in the window.
            for d, _ in data_sources.fred_release_schedule(rid, start, end):
                # One row per release date; the stable id avoids duplicates.
                rows.append({"id": f"fredrel:{rid}:{d}", "event_date": d, "event_time": et_time, "tz": "ET",
                             "country": "United States", "event": label, "category": "Economic release", "importance": imp,
                             "actual": "N/A", "previous": "N/A", "consensus": "N/A", "source": "FRED release calendar",
                             "url": f"https://fred.stlouisfed.org/releases/calendar?rid={rid}", "fetched_at": now})
        except ProviderError as exc:
            # This release's calendar could not be read: continue with the others.
            results[f"fred:{rid}"] = f"error: {exc}"
    # UK releases from the ONS calendar API, with their London release time.
    for query, pattern, label, imp, sid in data_sources.ONS_KEY_RELEASES:
        try:
            # Upcoming UK releases matching this title, with their London time and link.
            for d, clock, url in data_sources.ons_upcoming(query, pattern):
                rows.append({"id": f"ons:{sid}:{d}", "event_date": d, "event_time": clock, "tz": "UK", "country": "United Kingdom",
                             "event": label, "category": "Economic release", "importance": imp, "actual": "N/A", "previous": "N/A",
                             "consensus": "N/A", "source": "ONS release calendar", "url": url, "fetched_at": now})
        except (ProviderError, ValueError, KeyError) as exc:
            results[f"ons:{sid}"] = f"error: {exc}"
    # Add all release rows as one table.
    if rows:
        frames.append(pd.DataFrame(rows))
        results["releases"] = f"ok ({len(rows)})"
    # Store every event (insert or replace by id).
    if frames:
        # Store everything in one write.
        storage.save_calendar(pd.concat(frames, ignore_index=True))
    # Record the refresh as a whole.
    storage.record_attempt(key, "calendar", "official", success=True)
    return results
