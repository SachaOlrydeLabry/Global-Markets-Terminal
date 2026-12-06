"""Every download from the outside world happens in this file (and only here).

What this file does
    It talks to the free data providers over the internet, then turns their answers (CSV, JSON, HTML pages,
    RSS feeds) into clean pandas objects that the rest of the app understands.

Rules shared by every function
    * Download and parse only. Nothing is written to the database here: deciding what to store is the job of
      data_updates.py. This keeps each source easy to test or replace.
    * On failure a function raises ProviderError (or returns an empty result), so one broken source can never
      crash another one or the page: the app keeps showing the data already stored.
    * Every external text (headlines, web pages) is treated as untrusted data: it is cleaned, never executed.

Contents
    PART A  Shared HTTP client: one connection pool, polite rate limits, retries        (sections 1-2)
    PART B  Yahoo Finance: daily prices, company data, news, futures contracts         (sections 3-6)
    PART C  Official statistics: FRED, ECB, Eurostat, SNB, ONS, OECD, BoE, BoC,
            Bundesbank, Japan MOF, US Treasury, EIA                                    (sections 7-19)
    PART D  News headlines (RSS) and official calendars (central banks, data releases) (sections 20-24)

Used by
    data_updates.py (all downloads that are stored), the Single Stock page (search, analyst data, news) and the
    Commodities and Economic Calendar pages (futures tickers, official links).
"""

from __future__ import annotations

import hashlib
import html
import io
import math
import re
import threading
import time
import warnings
import zipfile
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone

import feedparser
import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter

from terminal.config import SETTINGS, _secret, get_logger

# Logger of this module ("terminal.data_sources" in the log file).
log = get_logger("data_sources")


# ############################################################################
# PART A - SHARED HTTP CLIENT AND ERRORS
# ############################################################################
# The HTTP client used by all official sources:
#     * Connection reuse: one requests.Session keeps TCP/TLS connections open (saves ~100-300 ms per request).
#     * Rate limiting: a minimum delay between two requests to the same provider avoids "HTTP 429 Too Many Requests".
#     * Retries with exponential backoff: temporary errors (timeouts, 429, 5xx) are retried after 0.5 s, 1 s, 2 s;
#       permanent errors (404 not found, 400 bad request) fail immediately.
#     * Circuit breaker: a provider that does not answer twice in a row is skipped for 10 minutes, so one dead
#       server cannot freeze a page while every request to it waits for its timeout.
#     * Honest identification: requests carry the app's own name as User-Agent, never a fake browser.


# ============================================================================
# 1. ERROR TYPE SHARED BY ALL DATA SOURCES
# ============================================================================

class ProviderError(RuntimeError):
    """Raised when a provider request fails after retries or returns unusable data."""


# ============================================================================
# 2. SHARED HTTP CLIENT: SESSION, RATE LIMITING, RETRIES
# ============================================================================

# Honest client identification: the application's own name, never a browser imitation.
# Sources that refuse automated clients are not used.
USER_AGENT = "GlobalMarketsTerminal/1.0 (personal market research tool)"

# Minimum seconds between two requests to the same provider (official sources publish slowly; a
# few requests per second is plenty and keeps us well within their fair-use limits).
# FRED: 0.55 s because its API allows at most 120 requests per minute (one every 0.5 s).
# "fred_web" = FRED's public website (keyless CSV export, release calendar page). It is a separate provider name
# on purpose: the website ignores requests from cloud servers, and its circuit breaker must not switch off the
# official API (api.stlouisfed.org), which does answer them.
MIN_INTERVAL = {  # seconds between two requests to the same provider
    "fred": 0.55, "fred_web": 0.55, "ecb": 0.3, "eurostat": 0.3, "snb": 0.3, "boe": 0.5, "boc": 0.3,
    "bundesbank": 0.3, "mof": 1.0, "treasury": 0.5, "rss": 0.2,
    "ons": 0.5, "oecd": 2.0, "eia": 1.0, "fed": 0.5, "default": 0.3,
}

# The shared HTTP session (None until the first request) and the lock protecting its creation.
_session: requests.Session | None = None
_session_lock = threading.Lock()
# Time of the last request per provider, and the lock protecting this dictionary.
_last_call: dict[str, float] = {}
_rate_lock = threading.Lock()
# Circuit breaker: provider -> time until which it is skipped because it stopped answering (see get()).
_down_until: dict[str, float] = {}
# How long an unresponsive provider is skipped: 10 minutes.
BREAKER_SECONDS = 600


def session() -> requests.Session:
    """Return the process-wide requests.Session (created on first use).

    A Session keeps connections to each host open between requests (HTTP keep-alive), which is much faster
    than opening a new TLS connection every time. The lock makes creation safe when several threads call it.
    """
    # `global`: replace the module-level _session, not a local variable.
    global _session
    # Only one thread at a time may create the session (otherwise two could be created).
    with _session_lock:
        # Created only on the first call; later calls reuse it.
        if _session is None:
            # A Session keeps connections open between requests.
            s = requests.Session()
            # Keep up to 16 open connections per host, enough for the parallel background downloads.
            adapter = HTTPAdapter(pool_connections=16, pool_maxsize=16)
            # Use the connection pool for both secure (https) and plain (http) addresses.
            s.mount("https://", adapter)
            s.mount("http://", adapter)
            # Every request will carry the app's honest User-Agent.
            s.headers.update({"User-Agent": USER_AGENT})
            # Keep it for every later request.
            _session = s
        return _session


def _throttle(provider: str) -> None:
    """Sleep if needed so that two requests to the same provider are at least MIN_INTERVAL seconds apart.

    The next allowed time is reserved inside the lock, then the thread sleeps outside it, so parallel
    downloads to the same provider queue up politely instead of bursting.
    """
    # Minimum gap for this provider (or the default 0.3 s).
    interval = MIN_INTERVAL.get(provider, MIN_INTERVAL["default"])
    # Only one thread at a time reads and updates the request times.
    with _rate_lock:
        # Current time on a clock that only moves forward.
        now = time.monotonic()
        # Time still to wait = time of the previous request + minimum interval - now.
        wait = _last_call.get(provider, 0.0) + interval - now
        # Reserve the next slot for this request (later threads queue behind it).
        _last_call[provider] = max(now, _last_call.get(provider, 0.0) + interval)
    # Sleep OUTSIDE the lock, so that other providers are not blocked meanwhile.
    if wait > 0:
        # Wait the remaining time before sending the request.
        time.sleep(wait)


def get(
    url: str,
    provider: str,
    params: dict | None = None,
    timeout: float = 25.0,
    retries: int = 3,
    headers: dict | None = None,
) -> requests.Response:
    """HTTP GET with rate limiting and retries; returns the response or raises ProviderError.

    Inputs: ``url``, the ``provider`` name (selects the rate limit), optional query ``params``.
    Retry policy: status 429/5xx and network errors are retried ``retries`` times with exponential backoff
    (0.5 s, 1 s, 2 s ...): giving a busy server more time on each attempt. Other status codes (404, 400 ...)
    mean the request itself is wrong, so they fail at once.
    """
    # Circuit breaker: this provider did not answer recently, so fail at once instead of waiting again.
    down_until = _down_until.get(provider, 0.0)
    if time.monotonic() < down_until:
        raise ProviderError(f"{provider} unreachable recently; skipped for {down_until - time.monotonic():.0f} s more")
    # Remember the last error, to report it if every attempt fails.
    last_exc: Exception | None = None
    # Number of network failures (timeout, connection refused) during this call.
    network_failures = 0
    # First attempt + `retries` new attempts.
    for attempt in range(retries + 1):
        # Respect the provider's minimum gap between requests.
        _throttle(provider)
        try:
            # The actual HTTP request, through the shared session. timeout=(connect, read): at most 8 s to reach
            # the server, then up to `timeout` seconds for the answer (large files take time, a dead server does not).
            resp = session().get(url, params=params, timeout=(min(8.0, timeout), timeout), headers=headers)
            # 200 = OK: success, return the response immediately.
            if resp.status_code == 200:
                return resp
            # 429 = too many requests, 5xx = server error: temporary, worth retrying.
            if resp.status_code in (429, 500, 502, 503, 504):
                # Temporary error: remember it and try again.
                last_exc = ProviderError(f"{provider} HTTP {resp.status_code}")
            else:
                # Any other code (404 not found, 400 bad request...): retrying would not help, fail now.
                raise ProviderError(f"{provider} HTTP {resp.status_code} for {url}")
        # Network problems (timeout, connection reset): also temporary, retry.
        except requests.RequestException as exc:
            # Network error: remember it.
            last_exc = exc
            network_failures += 1
            # Second network failure in a row: the server is not answering us (some providers silently ignore
            # requests from cloud servers). Waiting for more timeouts would freeze the page for minutes, so the
            # provider is switched off for BREAKER_SECONDS and every request to it fails at once meanwhile.
            if network_failures >= 2:
                _down_until[provider] = time.monotonic() + BREAKER_SECONDS
                log.warning("%s not answering (%s): skipped for %d s", provider, _redact(exc, params), BREAKER_SECONDS)
                raise ProviderError(f"{provider} not answering: {_redact(exc, params)}") from None
        # Wait before the next attempt (not after the last one).
        if attempt < retries:
            # Exponential backoff: wait 0.5 s, then 1 s, then 2 s before the next attempt.
            time.sleep(0.5 * (2**attempt))
    # Every attempt failed: give up with a clear message.
    raise ProviderError(f"{provider} request failed after {retries + 1} attempts: {_redact(last_exc, params)}")


def _redact(err: object, params: dict | None) -> str:
    """Error text with every secret query value (any parameter whose name contains "key") replaced by ***.

    Network error messages from ``requests`` can contain the full URL, query string included: without this,
    an API key could end up in the logs or in the update log stored in the database.
    """
    text = str(err)
    for name, value in (params or {}).items():
        # Only secret parameters (api_key, apikey...) with a real value are hidden.
        if "key" in name.lower() and value:
            text = text.replace(str(value), "***")
    return text


# ############################################################################
# PART B - YAHOO FINANCE (MARKET PRICES, COMPANY DATA, NEWS)
# ############################################################################
# Yahoo Finance client (through the open-source yfinance library): prices, company data, futures contracts.
#
# What it provides
#     * Daily OHLCV bars (open, high, low, close, adjusted close, volume) for indices, futures, ETFs, FX,
#       crypto and stocks - many tickers per request.
#     * Company profile, financial statements, analyst data, news and ticker search (Single Stock page).
#     * The tickers of individual futures contracts (e.g. CLF27.NYM) for the commodity futures curve.
#
# Data conventions
#     * auto_adjust=False: we keep both the raw Close and the split/dividend-adjusted "Adj Close".
#       Price returns in the dashboard use the raw close (what the market quotes); adj_close is stored too.
#     * Dates are the exchange's local trading date, stored without a time zone.
#
# Terms and limits
#     Yahoo data is for personal, non-commercial use; quotes may be delayed (often 15-20 minutes).
#     yfinance is an unofficial library: if Yahoo changes its website, a call can fail. Every function therefore
#     converts failures into ProviderError (or an empty result) so that the page keeps showing stored data.


# ============================================================================
# 3. LAZY IMPORT OF YFINANCE
# ============================================================================

# yfinance prints pandas deprecation warnings that are not our concern; hide them.
warnings.filterwarnings("ignore", category=FutureWarning, module="yfinance")


class _LazyYF:
    """Stand-in object that imports yfinance only when one of its attributes is first used.

    Importing yfinance takes about a second; most page renders only read the local database and never need it.
    On first access, ``__getattr__`` imports the real library and replaces the module-level ``yf`` name with it,
    so later calls go straight to yfinance.
    """

    def __getattr__(self, name):
        import yfinance

        # Replace the stand-in object with the real library for all later calls.
        globals()["yf"] = yfinance
        return getattr(yfinance, name)


# Module-level name `yf`: looks like yfinance, but imports it only when first used.
yf = _LazyYF()


# ============================================================================
# 4. DAILY PRICE BARS
# ============================================================================

def download_daily(symbols: list[str], start: date | None = None, period: str | None = None) -> dict[str, pd.DataFrame]:
    """Download daily OHLCV bars for many symbols in one batched request.

    Inputs
        symbols: Yahoo tickers (e.g. ["^GSPC", "EURUSD=X"]).
        start:   first date wanted (incremental update) - or None for a full history download of ``period``.
    Output
        {symbol: DataFrame indexed by date with columns open, high, low, close, adj_close, volume}.
        Symbols without data are simply absent; the caller records them as failures.

    Batching (``group_by="ticker"``, ``threads=True``) downloads up to 25 tickers in parallel in one call,
    much faster than one request per ticker.
    """
    # No symbols: nothing to download.
    if not symbols:
        return {}
    # Request settings: daily bars, raw AND adjusted close (auto_adjust=False), no dividends/splits
    # columns, no progress bar, one column group per ticker, parallel threads, 30 s timeout.
    kwargs: dict = dict(interval="1d", auto_adjust=False, actions=False, progress=False,
                        group_by="ticker", threads=True, timeout=30)
    # Incremental update: only the bars from `start` to tomorrow (end date is exclusive).
    if start is not None:
        # Dates as text "2026-11-24" (isoformat), as yfinance expects.
        kwargs["start"] = start.isoformat()
        # End date = tomorrow, because the end date itself is excluded.
        kwargs["end"] = (date.today() + timedelta(days=1)).isoformat()
    else:
        # First download: the whole available history.
        kwargs["period"] = period or "max"
    try:
        # One call for all symbols of the batch.
        raw = yf.download(symbols, **kwargs)
    except Exception as exc:  # noqa: BLE001 - yfinance raises many exception types
        # `from exc` keeps the original error attached, useful when reading the log.
        raise ProviderError(f"yfinance download failed: {exc}") from exc
    # Yahoo returned nothing at all.
    if raw is None or raw.empty:
        return {}
    # Result: {Yahoo symbol: its bars}.
    out: dict[str, pd.DataFrame] = {}
    # Split the combined result back into one DataFrame per symbol.
    for sym in symbols:
        try:
            # With several tickers the columns are two-level (ticker, field); with one ticker they are not.
            frame = raw[sym] if isinstance(raw.columns, pd.MultiIndex) else raw
        except KeyError:
            continue
        # Clean the bars of this symbol into our standard format.
        frame = _normalise_bars(frame)
        # Keep it only if some bars are left.
        if not frame.empty:
            out[sym] = frame
    return out


def _normalise_bars(frame: pd.DataFrame) -> pd.DataFrame:
    """Convert a raw yfinance frame into the storage format used everywhere in the app.

    Renames columns to lower case, drops rows without a close, fills missing columns (some FX/index series have
    no volume), removes time-zone information and the time of day (one row per trading date) and keeps the last
    row if Yahoo returned duplicates.
    """
    # Yahoo column names -> our lower-case column names.
    cols = {"Open": "open", "High": "high", "Low": "low", "Close": "close", "Adj Close": "adj_close", "Volume": "volume"}
    # Rename the columns.
    f = frame.rename(columns=cols)
    # Keep only the six known columns (Yahoo sometimes adds others).
    f = f[[c for c in cols.values() if c in f.columns]].copy()
    # No close column at all: unusable.
    if "close" not in f:
        return pd.DataFrame()
    # A bar without a close price is useless (e.g. a day the market was closed).
    f = f.dropna(subset=["close"])
    # FX rates and some indices have no adjusted close: use the close itself.
    if "adj_close" not in f:
        # No adjusted close (FX, some indices): copy the close.
        f["adj_close"] = f["close"]
    # Missing columns are added and filled with NaN, so every frame has the same six columns.
    for c in ["open", "high", "low", "volume"]:
        if c not in f:
            f[c] = np.nan
    # Dates: remove the time zone, then the time of day (normalize -> midnight).
    idx = pd.DatetimeIndex(f.index)
    # Remove the time zone if the dates have one.
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    # normalize() sets every time to midnight: one row per trading date.
    f.index = idx.normalize()
    # If Yahoo sent the same date twice, keep the most recent version.
    f = f[~f.index.duplicated(keep="last")]
    # Name of the index column, used as the column name when stored.
    f.index.name = "date"
    return f.astype(float)


# ============================================================================
# 5. COMPANY DATA (SINGLE STOCK PAGE)
# ============================================================================

def company_info(ticker: str, retry: bool = True) -> dict:
    """Company profile as a dict (name, sector, market cap, valuation ratios, ...); raises ProviderError if empty.

    NaN values are replaced by None so the dict can be stored as JSON in the database.

    yfinance builds the profile from two Yahoo requests: a detailed one (sector, industry, enterprise value,
    employees, description...) and a short quote (price, market cap, P/E...). When Yahoo refuses the detailed
    request (rate limit, frequent on shared cloud servers), yfinance silently returns the quote fields only.
    Such a profile is flagged with ``"_partial": True`` so the caller keeps the older, complete profile.
    """
    # Two tries (one if retry=False): a refused detailed request often succeeds a couple of seconds later.
    for attempt in range(2 if retry else 1):
        try:
            # Yahoo's company profile as a dictionary (`or {}` replaces None by an empty dict).
            info = yf.Ticker(ticker).info or {}
        except Exception as exc:  # noqa: BLE001
            # Any yfinance error becomes a ProviderError.
            raise ProviderError(f"info failed for {ticker}: {exc}") from exc
        # "maxAge" only comes from the detailed request: present = complete profile, stop trying.
        if "maxAge" in info:
            break
        # First try, with a second one to come: wait 2 seconds before asking again.
        if attempt == 0 and retry:
            time.sleep(2)
    # Yahoo returns an almost empty dict for unknown tickers: treat that as an error.
    if not info or (info.get("regularMarketPrice") is None and info.get("longName") is None and info.get("shortName") is None):
        # Not even a name or a price: the ticker is probably wrong.
        raise ProviderError(f"No profile data for {ticker}")
    # JSON has no NaN: replace it by None (null) so the profile can be stored.
    out = {k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in info.items()}
    # Still no detailed data after two tries: flag the profile as incomplete.
    if "maxAge" not in info:
        out["_partial"] = True
    return out


def financial_statements(ticker: str) -> pd.DataFrame:
    """Income statement, balance sheet and cash flow (annual and quarterly) in "long" format.

    ``table.stack()`` turns Yahoo's wide tables (one column per period) into one row per (item, period), which is
    easy to store in a single database table and to filter later.
    """
    # yfinance object for this company.
    tk = yf.Ticker(ticker)
    # One long table per statement, combined at the end.
    frames = []
    # (statement, frequency) -> name of the yfinance attribute that holds the table.
    sources = {
        ("income", "annual"): "income_stmt", ("income", "quarterly"): "quarterly_income_stmt",
        ("balance", "annual"): "balance_sheet", ("balance", "quarterly"): "quarterly_balance_sheet",
        ("cashflow", "annual"): "cashflow", ("cashflow", "quarterly"): "quarterly_cashflow",
    }
    # Loop over the six (statement, frequency) combinations.
    for (statement, freq), attr in sources.items():
        try:
            # getattr(tk, "income_stmt") is the same as tk.income_stmt, with the name held in a variable.
            table = getattr(tk, attr)
        except Exception as exc:  # noqa: BLE001
            # This statement failed: log it and continue with the others.
            log.warning("%s %s failed: %s", ticker, attr, exc)
            continue
        # Not published by this company: skip it.
        if table is None or table.empty:
            continue
        # Wide table (items x periods) -> long table: one row per (item, period, value).
        long = table.stack().reset_index()
        # Give the three columns clear names.
        long.columns = ["item", "period_end", "value"]
        # Add which statement, which frequency and which company each row belongs to.
        long["statement"], long["freq"], long["ticker"] = statement, freq, ticker
        frames.append(long)
    # No statement at all: empty table.
    if not frames:
        return pd.DataFrame()
    # Combine all statements into one table.
    df = pd.concat(frames, ignore_index=True)
    # Period end dates without time.
    df["period_end"] = pd.to_datetime(df["period_end"]).dt.date
    # Non-numeric cells become NaN and are dropped on the next line.
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    return df.dropna(subset=["value"])


def analyst_data(ticker: str) -> dict[str, pd.DataFrame | dict]:
    """Recommendations, price targets, upgrades/downgrades and the corporate calendar."""
    # yfinance object for this company; each item below is read separately.
    tk = yf.Ticker(ticker)
    # Result: {item name: its data}.
    out: dict[str, pd.DataFrame | dict] = {}
    # Each item is fetched separately: one missing item must not prevent the others.
    for key, attr in [("recommendations", "recommendations"), ("targets", "analyst_price_targets"),
                      ("upgrades", "upgrades_downgrades"), ("calendar", "calendar"),
                      ("eps_trend", "eps_trend"), ("revisions", "eps_revisions"), ("dividends", "dividends")]:
        try:
            # Read the attribute (e.g. tk.analyst_price_targets).
            out[key] = getattr(tk, attr)
        except Exception as exc:  # noqa: BLE001
            # Missing for this company: log it and continue.
            log.info("%s %s unavailable: %s", ticker, attr, exc)
    return out


def news(ticker: str) -> list[dict]:
    try:
        return yf.Ticker(ticker).news or []
    except Exception as exc:  # noqa: BLE001
        # No news: return an empty list rather than an error.
        log.info("news unavailable for %s: %s", ticker, exc)
        return []


def search(query: str, max_results: int = 10) -> list[dict]:
    """Ticker search returning symbol, name, exchange, type."""
    try:
        # Yahoo search: up to `max_results` quotes, no news.
        quotes = yf.Search(query, max_results=max_results, news_count=0).quotes
    except Exception as exc:  # noqa: BLE001
        # Search failed: return an empty list.
        log.info("search failed for %s: %s", query, exc)
        # Keep four readable fields per result; skip results without a ticker symbol.
        return []
    return [
        {"symbol": q.get("symbol"), "name": q.get("longname") or q.get("shortname"), "exchange": q.get("exchDisp") or q.get("exchange"),
         "type": q.get("typeDisp") or q.get("quoteType")}
        for q in quotes if q.get("symbol")
    ]


# ============================================================================
# 6. INDIVIDUAL FUTURES CONTRACTS (FUTURES CURVE)
# ============================================================================

def futures_contract_symbols(root: str, exchange: str, n: int = 12, today: date | None = None) -> list[tuple[str, date]]:
    """Build the tickers of the next ``n`` monthly futures contracts, e.g. ``CLF27.NYM`` = WTI January 2027.

    Futures codes = root + month letter (F=Jan, G=Feb, H=Mar, J=Apr, K=May, M=Jun, N=Jul, Q=Aug, U=Sep, V=Oct,
    X=Nov, Z=Dec) + 2-digit year + exchange suffix. These are only *candidates*: the caller downloads them and
    drops contracts without data (expired or not listed). A missing contract is never interpolated.
    """
    from terminal.catalog import MONTH_CODES

    # Today, unless a test passes another date.
    today = today or date.today()
    out = []
    # Start from the current year and month.
    y, m = today.year, today.month
    # Start with the current month (it may already be expired) and walk forward month by month.
    for _ in range(n + 1):
        # e.g. root CL + F (January) + 27 + .NYM -> CLF27.NYM, paired with its delivery month.
        out.append((f"{root}{MONTH_CODES[m - 1]}{str(y)[-2:]}.{exchange}", date(y, m, 1)))
        # Next month.
        m += 1
        # After December comes January of the next year.
        if m > 12:
            # After month 12: back to January of the next year.
            m, y = 1, y + 1
    return out


# ############################################################################
# PART C - OFFICIAL STATISTICS (CENTRAL BANKS, STATISTICAL OFFICES, TREASURY, EIA)
# ############################################################################
# Clients for official statistical sources (central banks, statistics offices, treasuries, energy agency).
#
# Output format (the same for every source)
#     * A single series -> pd.Series indexed by observation date (DatetimeIndex, no time zone), float values.
#     * A yield curve   -> "long" DataFrame with columns date, tenor (e.g. "10Y"), tenor_years (10.0), value (%).
#     Missing values published as ".", "-" or "" are dropped, never filled.
#
# Sources (all free; verified December 2026)
#     FRED (St. Louis Fed)    US macro, rates, credit spreads, Treasury CMT yields   fredgraph.csv (no key)
#     ECB Data Portal         policy rates, euro AAA curve, balance sheet, M3         SDMX REST API (CSV)
#     Eurostat                euro-area inflation, GDP, unemployment                 JSON-stat API
#     SNB data portal         Swiss policy rate, SARON, Swiss CPI, Confederation curve
#     ONS                     UK CPI and core CPI
#     OECD Data Explorer      China CPI
#     Bank of England         Bank Rate, SONIA, gilt par yields                      IADB CSV
#     Bank of Canada          policy rate                                            Valet API
#     Bundesbank              German Bund zero-coupon curve
#     Japan Ministry of Finance  JGB curve
#     US Treasury             same-day Treasury par curve
#     US EIA                  weekly crude oil inventories and production
#
# "Observation date" = the period the statistic refers to (e.g. 01 Oct 2026 for October CPI), which is not the
# publication date. The free APIs do not provide publication timestamps, so the app never claims one.


# ============================================================================
# 7. COMMON CLEANING STEP
# ============================================================================

def _clean(s: pd.Series) -> pd.Series:
    """Normalise a raw series: numeric values only, one row per date, sorted, no time zone.

    ``pd.to_numeric(errors="coerce")`` turns placeholders such as "." or "NA" into NaN, which are then dropped.
    """
    # Text placeholders (".", "NA") -> NaN -> dropped.
    s = pd.to_numeric(s, errors="coerce").dropna()
    # Dates without time zone and without time of day.
    s.index = pd.DatetimeIndex(s.index).tz_localize(None).normalize()
    # One value per date (the last one wins), in chronological order.
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s.astype(float)


# ============================================================================
# 8. FRED (US DATA)
# ============================================================================

def fred_series(codes: list[str], start: date | None = None) -> dict[str, pd.Series]:
    """Download one or several FRED series (e.g. ["DGS10", "CPIAUCSL"]) in a single request.

    Output: {code: Series}. FRED's public ``fredgraph.csv`` export accepts comma-separated ids and needs no key.
    Robustness: if one id in the batch is invalid, FRED answers HTTP 404 for the whole request; the series are
    then retried one by one so that the valid ones are still returned.
    """
    # With a (free) FRED API key: use the official API, which also answers cloud servers.
    if fred_key():
        return _fred_api(codes, start)
    try:
        return _fred_csv(codes, start)
    except ProviderError as exc:
        # One unknown id makes the whole batched request fail (HTTP 404): retry one by one so
        # that valid series are not taken down by an invalid neighbour.
        # A single series, or an error other than 404: nothing better to try, re-raise.
        if len(codes) == 1 or "404" not in str(exc):
            # `raise` alone re-throws the current error unchanged.
            raise
        # Results of the one-by-one retries.
        out: dict[str, pd.Series] = {}
        # Retry each id alone; invalid ones are skipped.
        for c in codes:
            try:
                # Download this id alone and add it to the result.
                out.update(_fred_csv([c], start))
            except ProviderError:
                continue
        # Even one by one, nothing worked: report the original error.
        if not out:
            raise
        return out


def fred_key() -> str:
    """The FRED API key, read at each call (not only at start-up).

    SETTINGS is built once when the app starts. A key added later in the Secrets of Streamlit Community Cloud
    would then be ignored until a restart; reading it here again makes it work as soon as it is saved.
    """
    return SETTINGS.fred_api_key or _secret("FRED_API_KEY")


def _fred_api(codes: list[str], start: date | None) -> dict[str, pd.Series]:
    """Download FRED series through the official API (one request per series), parsed into {code: Series}.

    Why: the keyless ``fredgraph.csv`` export does not answer requests coming from cloud servers (such as
    Streamlit Community Cloud), while the official API does. It needs a free personal key (FRED_API_KEY).
    Same data as the CSV export: FRED marks a missing observation with "." and those rows are dropped.
    """
    # Result: {FRED code: series}.
    out: dict[str, pd.Series] = {}
    for code in codes:
        # Query: which series, the key, answer as JSON, and optionally the first date wanted.
        params = {"series_id": code, "api_key": fred_key(), "file_type": "json"}
        if start is not None:
            params["observation_start"] = start.isoformat()
        try:
            resp = get("https://api.stlouisfed.org/fred/series/observations", "fred", params=params, timeout=25)
        except ProviderError as exc:
            # One series failing (e.g. unknown id, HTTP 400) must not take down the others, unless FRED
            # itself is unreachable (circuit breaker messages), in which case the whole batch fails at once.
            if len(codes) == 1 or "not answering" in str(exc) or "unreachable" in str(exc):
                raise
            continue
        # "observations" = list of {"date": "2026-10-01", "value": "3.1"} rows.
        obs = pd.DataFrame(resp.json().get("observations", []))
        if obs.empty:
            continue
        # Dates as the index, values as numbers ("." = missing -> NaN by errors="coerce").
        s = pd.Series(pd.to_numeric(obs["value"], errors="coerce").values, index=pd.to_datetime(obs["date"]))
        out[code] = _clean(s)
    # Nothing at all came back: report it like any provider failure.
    if not out:
        raise ProviderError(f"fred API returned no data for {codes}")
    return out


def _fred_csv(codes: list[str], start: date | None) -> dict[str, pd.Series]:
    """Call fredgraph.csv and parse the answer into {code: Series}.

    ``cosd`` (coverage start date) limits the download to recent observations for incremental updates. When the
    requested series have different frequencies, FRED returns a ZIP file containing one CSV per frequency.
    """
    # Several series in one request: id=DGS10,DGS2,...
    params = {"id": ",".join(codes)}
    # Incremental update: only observations from `start`.
    if start is not None:
        params["cosd"] = start.isoformat()
    # FRED's public CSV export (no key needed).
    # Provider "fred_web" (not "fred"): if the website does not answer, only the website is skipped.
    resp = get("https://fred.stlouisfed.org/graph/fredgraph.csv", "fred_web", params=params, timeout=25)
    # Mixed-frequency requests come back as a ZIP archive with one CSV per frequency.
    # "PK" are the first two bytes of every ZIP file.
    if resp.content[:2] == b"PK":
        # Open the ZIP in memory (io.BytesIO) and read each CSV inside it.
        with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
            texts = [zf.read(n).decode("utf-8") for n in zf.namelist() if n.endswith(".csv")]
    else:
        # Normal case: a single CSV.
        texts = [resp.text]
    # Result: {FRED code: series}.
    out: dict[str, pd.Series] = {}
    # Read each CSV into a table.
    for text in texts:
        # Each CSV: first column = date, then one column per series id.
        df = pd.read_csv(io.StringIO(text))
        # Empty or malformed file: skip it.
        if df.empty or len(df.columns) < 2:
            continue
        # The first column holds the dates.
        date_col = df.columns[0]
        # Turn the text into dates (invalid ones become NaT and are dropped).
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
        df = df.dropna(subset=[date_col]).set_index(date_col)
        # Pick the requested series out of this CSV (a ZIP holds several CSVs).
        for c in codes:
            # Keep the requested series that are in this CSV, cleaned.
            if c in df.columns:
                out[c] = _clean(df[c])
    # Nothing usable came back.
    if not out:
        raise ProviderError(f"FRED returned no data for {codes}")
    return out


# ============================================================================
# 9. ECB AND SDMX PERIOD PARSING
# ============================================================================

def ecb_series(flow_key: str, start: date | None = None) -> pd.Series:
    """One ECB series identified as ``FLOW/KEY`` (e.g. ``FM/D.U2.EUR.4F.KR.DFR.LEV`` = deposit facility rate).

    The start period must match the series frequency: ISO week ``2026-W45`` for weekly series, ``2026-11`` for
    monthly, a date for daily data.
    """
    # "FM/D.U2..." -> dataflow "FM" and series key "D.U2..."; the key's first letter is the
    # frequency (D daily, W weekly, M monthly).
    flow, key = flow_key.split("/", 1)
    # Ask the ECB for CSV data.
    params = {"format": "csvdata"}
    # Incremental update: the start period must use the series' own frequency format.
    if start is not None:
        if key.startswith("W."):  # weekly series require an ISO-week period (YYYY-Www)
            # isocalendar() gives (year, week number, weekday).
            iso = start.isocalendar()
            # e.g. "2026-W45"; :02d writes the week on two digits (W05).
            params["startPeriod"] = f"{iso[0]}-W{iso[1]:02d}"
        elif key.startswith("M."):
            # Monthly series: "2026-11".
            params["startPeriod"] = start.strftime("%Y-%m")
        else:
            # Daily series: "2026-11-24".
            params["startPeriod"] = start.isoformat()
    # ECB Data Portal address of this series.
    resp = get(f"https://data-api.ecb.europa.eu/service/data/{flow}/{key}", "ecb", params=params, timeout=45)
    # Empty answer = no new data.
    if not resp.text.strip():
        return pd.Series(dtype=float)
    # The SDMX CSV has many columns; only the period and the value are needed.
    df = pd.read_csv(io.StringIO(resp.text), usecols=["TIME_PERIOD", "OBS_VALUE"])
    # Convert the ECB period labels into dates.
    idx = _parse_period(df["TIME_PERIOD"])
    return _clean(pd.Series(df["OBS_VALUE"].values, index=idx)[idx.notna()])


def ecb_curve(start: date | None = None, tenors: tuple = ()) -> pd.DataFrame:
    """Euro-area AAA government yield curve (ECB Svensson spot rates) for all tenors in one request.

    ``+`` in an SDMX key means "OR", so one call returns every maturity; the result is a long DataFrame.
    """
    # Series key of the euro area AAA curve; "+".join adds every maturity code to the same request.
    key = "B.U2.EUR.4F.G_N_A.SV_C_YM." + "+".join(code for _, _, code in tenors)
    # CSV format, optionally from a start date.
    params = {"format": "csvdata"}
    if start is not None:
        params["startPeriod"] = start.isoformat()
    # One request for every maturity (longer timeout: the file is large).
    resp = get(f"https://data-api.ecb.europa.eu/service/data/YC/{key}", "ecb", params=params, timeout=90)
    # Keep the maturity code, the date and the value.
    df = pd.read_csv(io.StringIO(resp.text), usecols=["DATA_TYPE_FM", "TIME_PERIOD", "OBS_VALUE"])
    # ECB maturity code (e.g. SR_10Y) -> (our label "10Y", 10.0 years).
    code_map = {code: (label, yrs) for label, yrs, code in tenors}
    # Keep only the maturities we track.
    df = df[df["DATA_TYPE_FM"].isin(code_map)]
    return pd.DataFrame({
        "date": pd.to_datetime(df["TIME_PERIOD"]).dt.date,
        "tenor": df["DATA_TYPE_FM"].map(lambda c: code_map[c][0]),
        "tenor_years": df["DATA_TYPE_FM"].map(lambda c: code_map[c][1]),
        "value": pd.to_numeric(df["OBS_VALUE"], errors="coerce"),
    }).dropna(subset=["value"])


def _parse_period(p: pd.Series) -> pd.DatetimeIndex:
    """Convert SDMX/statistics period labels into dates.

    Handles 2026-11-30 (day), 2026-11 (month -> first day), 2026-Q3 (quarter -> first day of the quarter) and
    2026-W45 (ISO week -> the Friday of that week).
    """
    # Work on the labels as text, numbered 0, 1, 2...
    p = pd.Series(p).astype(str).reset_index(drop=True)
    # Start with "no date" everywhere, then fill each format below.
    out = pd.Series(pd.NaT, index=p.index, dtype="datetime64[ns]")
    # Which labels are quarters (2026-Q3) and which are ISO weeks (2026-W45).
    q = p.str.match(r"^\d{4}-?Q\d$")
    # Regular expression: 4 digits, "-W", 2 digits (an ISO week label).
    w = p.str.match(r"^\d{4}-W\d{2}$")  # ISO week (ECB weekly data) -> Friday of that week
    # Quarters: "2026-Q3" -> first day of the quarter (1 July 2026).
    if q.any():
        out[q] = [pd.Period(x.replace("-", ""), freq="Q").start_time for x in p[q]]
    if w.any():
        # fromisocalendar(year, week, 5) = the Friday of that ISO week.
        out[w] = [pd.Timestamp(date.fromisocalendar(int(x[:4]), int(x[6:8]), 5)) for x in p[w]]
    # Everything that is neither a quarter nor a week.
    rest = ~q & ~w
    if rest.any():
        # Everything else (days, months) is understood by pandas directly.
        out[rest] = pd.to_datetime(p[rest], errors="coerce", format="mixed")
    return pd.DatetimeIndex(out)


# ============================================================================
# 10. EUROSTAT
# ============================================================================

def eurostat_series(code: str, start: date | None = None) -> pd.Series:
    """Read one series from the Eurostat API (JSON-stat 2.0 format).

    ``code`` looks like ``prc_hicp_minr?unit=RCH_A&coicop18=TOTAL&geo=EA``: the filters must fix every dimension
    except time, so that exactly one series comes back. JSON-stat stores values in a flat dict keyed by position;
    the "time" dimension maps each position back to its period label.
    """
    # "dataset?filter=..&filter=.." -> dataset name and its filters.
    dataset, _, query = code.partition("?")
    # Split "unit=RCH_A&geo=EA" into pairs ("unit", "RCH_A"), ("geo", "EA").
    params: list[tuple[str, str]] = [tuple(kv.split("=", 1)) for kv in query.split("&") if kv]  # type: ignore[misc]
    # Labels in English.
    params.append(("lang", "EN"))
    # Incremental update: only periods since `start`.
    if start is not None:
        params.append(("sinceTimePeriod", start.strftime("%Y-%m")))
    # Eurostat dissemination API.
    resp = get(f"https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/{dataset}", "eurostat",
               params=params, timeout=60)  # type: ignore[arg-type]
    # The answer is JSON: read it as a Python dictionary.
    js = resp.json()
    # No "value" key means Eurostat returned an error message.
    if "value" not in js:
        raise ProviderError(f"Eurostat error for {code}: {str(js)[:200]}")
    # Number of values in each dimension (geo, unit, time...).
    sizes = js["size"]
    # Every dimension except time must have exactly one value, otherwise several series came back.
    bad = {dim: sz for dim, sz in zip(js["id"], sizes) if dim != "time" and sz != 1}
    # Several values in a non-time dimension: the filters were not precise enough.
    if bad:
        raise ProviderError(f"Eurostat query {code} does not select exactly one series: {bad}")
    # Position of each period: {"2026-10": 0, "2026-11": 1, ...}.
    time_index = js["dimension"]["time"]["category"]["index"]
    # JSON-stat gives period -> position; invert it to position -> period.
    pos_to_period = {v: k for k, v in time_index.items()}
    # The values are keyed by position ("0", "1"...): turn them into period -> value.
    values = {pos_to_period[int(k)]: v for k, v in js["value"].items() if int(k) in pos_to_period}
    # No observation: empty series.
    if not values:
        return pd.Series(dtype=float)
    # The period labels, converted into dates.
    periods = pd.Series(list(values.keys()))
    idx = _parse_period(periods)
    return _clean(pd.Series(list(values.values()), index=idx))


# ============================================================================
# 11. SWISS NATIONAL BANK
# ============================================================================

def snb_cube(cube: str) -> pd.DataFrame:
    """Download an SNB data cube as a DataFrame with columns Date, D0 (series code) and Value.

    The CSV starts with a few metadata lines, so parsing starts at the line beginning with "Date".
    """
    # SNB data portal: the whole cube as CSV.
    resp = get(f"https://data.snb.ch/api/cube/{cube}/data/csv/en", "snb", timeout=60)
    # utf-8-sig also removes the invisible byte-order mark at the start of the file.
    text = resp.content.decode("utf-8-sig")
    # Split the file into lines.
    lines = text.splitlines()
    # Index of the header line ("Date";...); the lines above it are metadata.
    start = next((i for i, ln in enumerate(lines) if ln.startswith('"Date"')), None)
    # No header found: the format has changed.
    if start is None:
        raise ProviderError(f"SNB cube {cube}: unexpected format")
    # Read the CSV from the header line; columns are separated by ";".
    df = pd.read_csv(io.StringIO("\n".join(lines[start:])), sep=";")
    # Convert the SNB period labels into dates.
    df["Date"] = _parse_period(df["Date"])
    return df


# ============================================================================
# 12. UK OFFICE FOR NATIONAL STATISTICS
# ============================================================================

def ons_series(code: str, start: date | None = None) -> pd.Series:
    """UK ONS time series, ``code`` = ``<series>/<dataset>`` (e.g. ``d7g7/mm23`` = CPI annual rate)."""
    # "d7g7/mm23" -> series "d7g7", dataset "mm23".
    sid, ds = code.split("/", 1)
    # ONS time-series address (JSON).
    resp = get(f"https://www.ons.gov.uk/economy/inflationandpriceindices/timeseries/{sid}/{ds}/data", "ons", timeout=45)
    try:
        # Monthly observations of the answer (empty list if none).
        months = resp.json().get("months", [])
    except ValueError as exc:
        # The answer was not valid JSON.
        raise ProviderError(f"ONS {code}: invalid JSON") from exc
    # No monthly data.
    if not months:
        raise ProviderError(f"ONS {code}: no monthly observations")
    # ONS monthly labels look like "2026 Oct".
    idx = pd.to_datetime([m["date"] for m in months], format="%Y %b", errors="coerce")
    # Values as numbers, indexed by month, cleaned.
    s = _clean(pd.Series(pd.to_numeric([m["value"] for m in months], errors="coerce"), index=idx))
    # The ONS API always returns the full history; keep only the requested part.
    return s[s.index >= pd.Timestamp(start)] if start else s


# ============================================================================
# 13. OECD
# ============================================================================

def oecd_series(code: str, start: date | None = None) -> pd.Series:
    """OECD Data Explorer series, ``code`` = ``<agency,dataflow,version>/<key>``."""
    # "agency,flow,version/key" -> dataflow and series key.
    flow, key = code.split("/", 1)
    # CSV format, optionally from a start month.
    params = {"format": "csv"}
    if start:
        params["startPeriod"] = start.strftime("%Y-%m")
    # OECD Data Explorer (SDMX) address.
    resp = get(f"https://sdmx.oecd.org/public/rest/data/{flow}/{key}", "oecd", params=params, timeout=60)
    # The OECD answers with plain text when nothing matches: that means "no new data", not an error.
    if resp.text.startswith("NoRecords") or resp.text.startswith("NoResults"):
        return pd.Series(dtype=float)
    try:
        # Read the CSV answer.
        df = pd.read_csv(io.StringIO(resp.text))
    except (ValueError, pd.errors.ParserError) as exc:
        # Not a CSV: unexpected answer.
        raise ProviderError(f"OECD {key}: unexpected payload") from exc
    # `<=` between sets means "is contained in": both columns must exist.
    if not {"TIME_PERIOD", "OBS_VALUE"} <= set(df.columns):
        raise ProviderError(f"OECD {key}: unexpected columns")
    return _clean(pd.Series(pd.to_numeric(df["OBS_VALUE"], errors="coerce").values, index=_parse_period(df["TIME_PERIOD"])))


# ============================================================================
# 14. BANK OF ENGLAND
# ============================================================================

def boe_series(codes: list[str], start: date | None = None) -> dict[str, pd.Series]:
    """Several Bank of England IADB series in one CSV request; returns {code: Series}."""
    # IADB query: dates as 01/Jan/1990, several series codes, CSV output with codes as column names.
    params = {
        "csv.x": "yes", "Datefrom": (start or date(1990, 1, 1)).strftime("%d/%b/%Y"), "Dateto": "now",
        "SeriesCodes": ",".join(codes), "CSVF": "TN", "UsingCodes": "Y", "VPD": "Y", "VFD": "N",
    }
    # Bank of England statistical database (CSV export).
    resp = get("https://www.bankofengland.co.uk/boeapps/database/_iadb-fromshowcolumns.asp", "boe", params=params, timeout=45)
    # The BoE answers errors with an HTML page: check that the CSV header is there.
    if "DATE" not in resp.text[:200].upper():
        # The answer is not the expected CSV.
        raise ProviderError("BoE IADB returned an unexpected payload")
    # Read the CSV: one DATE column, then one column per series code.
    df = pd.read_csv(io.StringIO(resp.text))
    # BoE dates look like "01 Dec 2026".
    df["DATE"] = pd.to_datetime(df["DATE"], format="%d %b %Y", errors="coerce")
    # Drop invalid dates and use DATE as the index.
    df = df.dropna(subset=["DATE"]).set_index("DATE")
    return {c: _clean(df[c]) for c in codes if c in df.columns}


# ============================================================================
# 15. BANK OF CANADA
# ============================================================================

def boc_series(code: str, start: date | None = None) -> pd.Series:
    """One Bank of Canada Valet series (JSON)."""
    # From `start`, or from 1990 for a full download.
    params = {"start_date": (start or date(1990, 1, 1)).isoformat()}
    # Bank of Canada Valet API (JSON).
    js = get(f"https://www.bankofcanada.ca/valet/observations/{code}/json", "boc", params=params).json()
    # List of observations.
    obs = js.get("observations", [])
    # Each observation looks like {"d": "2026-11-30", "V39079": {"v": "2.25"}}.
    return _clean(pd.Series({o["d"]: o.get(code, {}).get("v") for o in obs}))


# ============================================================================
# 16. BUNDESBANK (GERMAN BUND CURVE)
# ============================================================================

def bundesbank_curve(tenors: tuple, start: date | None = None) -> pd.DataFrame:
    """German government zero-coupon yields (Bundesbank Svensson estimates), one request per tenor."""
    # One small table per maturity, combined at the end.
    frames = []
    # Each tenor = (label, maturity in years, Bundesbank code).
    for label, years, code in tenors:
        # Bundesbank series key of this maturity.
        key = f"D.I.ZST.ZI.EUR.S1311.B.A604.{code}.R.A.A._Z._Z.A"
        # CSV in English, optionally from a start date.
        params = {"format": "csv", "lang": "en"}
        if start is not None:
            params["startPeriod"] = start.isoformat()
        # One request per maturity.
        resp = get(f"https://api.statistiken.bundesbank.de/rest/data/BBSIS/{key}", "bundesbank", params=params, timeout=60)
        # Keep only the data lines (they start with a date); the first lines are metadata.
        rows = [ln.split(",")[:2] for ln in resp.text.splitlines() if re.match(r"^\d{4}-\d{2}-\d{2},", ln)]
        # No data for this maturity: skip it.
        if not rows:
            continue
        # Table (date, value) with numeric values and no gaps.
        df = pd.DataFrame(rows, columns=["date", "value"])
        df["value"] = pd.to_numeric(df["value"], errors="coerce")
        df = df.dropna()
        # Dates without time.
        df["date"] = pd.to_datetime(df["date"]).dt.date
        # Add the maturity label and years to every row.
        df["tenor"], df["tenor_years"] = label, years
        frames.append(df)
    # No maturity at all: error.
    if not frames:
        raise ProviderError("Bundesbank returned no curve data")
    return pd.concat(frames, ignore_index=True)


# ============================================================================
# 17. JAPAN MINISTRY OF FINANCE (JGB CURVE)
# ============================================================================

def mof_jgb_curve(full_history: bool) -> pd.DataFrame:
    """Japanese Government Bond yields from the Ministry of Finance CSV files.

    The full history file (since 1974) is downloaded once; afterwards only the small current-month file.
    """
    # Ministry of Finance folder holding the JGB files.
    base = "https://www.mof.go.jp/english/policy/jgbs/reference/interest_rate/"
    # Big history file the first time, small current-month file afterwards.
    url = base + ("historical/jgbcme_all.csv" if full_history else "jgbcme.csv")
    resp = get(url, "mof", timeout=60)
    # Bytes -> text; errors="ignore" skips any character that is not valid UTF-8.
    text = resp.content.decode("utf-8", errors="ignore")
    lines = text.splitlines()
    # Skip the title lines above the column header.
    hdr = next((i for i, ln in enumerate(lines) if ln.startswith("Date")), None)
    # No header line: the format has changed.
    if hdr is None:
        raise ProviderError("MOF JGB file: header not found")
    # Read the CSV from the header; "-" and empty cells are missing values.
    df = pd.read_csv(io.StringIO("\n".join(lines[hdr:])), na_values=["-", ""])
    # Dates in several possible formats (format="mixed").
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce", format="mixed")
    df = df.dropna(subset=["Date"])
    # Wide (one column per maturity) -> long (one row per date and maturity).
    long = df.melt(id_vars="Date", var_name="tenor", value_name="value").dropna()
    # Keep the maturity columns only ("1Y", "10Y"...).
    long = long[long["tenor"].str.match(r"^\d+Y$")]
    # Yields as numbers; drop missing ones.
    long["value"] = pd.to_numeric(long["value"], errors="coerce")
    long = long.dropna()
    # "10Y" -> 10.0 years (used to place the point on the curve chart).
    long["tenor_years"] = long["tenor"].str[:-1].astype(float)
    # Dates without time.
    long["date"] = long["Date"].dt.date
    return long[["date", "tenor", "tenor_years", "value"]]


# ============================================================================
# 18. US TREASURY (SAME-DAY PAR CURVE)
# ============================================================================

def treasury_par_curve(year: int) -> pd.DataFrame:
    """US Treasury par yield curve for one calendar year from treasury.gov.

    Used to append the latest days, which treasury.gov publishes before FRED.
    """
    # treasury.gov CSV address for one calendar year.
    url = (
        "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/daily-treasury-rates.csv/"
        f"{year}/all?type=daily_treasury_yield_curve&field_tdr_date_value={year}&page&_format=csv"
    )
    # Download and read the CSV.
    resp = get(url, "treasury", timeout=45)
    df = pd.read_csv(io.StringIO(resp.text))
    # Treasury dates look like "12/01/2026" (month/day/year).
    df["Date"] = pd.to_datetime(df["Date"], format="%m/%d/%Y", errors="coerce")
    # treasury.gov column -> (our tenor label, maturity in years).
    mapping = {"1 Mo": ("1M", 1 / 12), "3 Mo": ("3M", 0.25), "6 Mo": ("6M", 0.5), "1 Yr": ("1Y", 1.0),
               "2 Yr": ("2Y", 2.0), "3 Yr": ("3Y", 3.0), "5 Yr": ("5Y", 5.0), "7 Yr": ("7Y", 7.0),
               "10 Yr": ("10Y", 10.0), "20 Yr": ("20Y", 20.0), "30 Yr": ("30Y", 30.0)}
    # Wide (one column per maturity) -> long (one row per date and maturity).
    long = df.melt(id_vars="Date", var_name="col", value_name="value")
    # Keep the maturities we track; drop missing values.
    long = long[long["col"].isin(mapping)].dropna(subset=["value", "Date"])
    # Our tenor label and maturity in years, from the mapping above.
    long["tenor"] = long["col"].map(lambda c: mapping[c][0])
    long["tenor_years"] = long["col"].map(lambda c: mapping[c][1])
    long["date"] = long["Date"].dt.date
    return long[["date", "tenor", "tenor_years", "value"]]


# ============================================================================
# 19. US ENERGY INFORMATION ADMINISTRATION
# ============================================================================

def eia_series(series_id: str, start: date | None = None) -> pd.Series:
    """Weekly US petroleum data from the EIA API v2 (e.g. ``PET.WCESTUS1.W`` = commercial crude stocks).

    A free EIA_API_KEY can be set in .env; without it the public, heavily rate-limited DEMO_KEY is used.
    """
    # The key is sent to EIA only (never logged or displayed).
    params = {"api_key": SETTINGS.eia_api_key or "DEMO_KEY", "length": "5000"}
    # Incremental update: only from `start`.
    if start is not None:
        params["start"] = start.isoformat()
    # EIA API v2 address of this series (JSON).
    js = get(f"https://api.eia.gov/v2/seriesid/{series_id}", "eia", params=params, timeout=45).json()
    # The observations are under response -> data (empty list if missing).
    data = js.get("response", {}).get("data", [])
    # No data: error with the start of the answer for diagnosis.
    if not data:
        raise ProviderError(f"EIA returned no data for {series_id}: {str(js)[:150]}")
    # Each record has a period (week date) and a value.
    return _clean(pd.Series({d["period"]: d.get("value") for d in data}))


# ############################################################################
# PART D - NEWS FEEDS AND RELEASE CALENDARS
# ############################################################################
# News headlines (RSS feeds) and official event calendars (central-bank meetings, key data releases).
#
# (a) RSS headlines
#    Public feeds from central banks, statistics offices and news sites (BBC, MarketWatch). Only the headline,
#    link, time and the short description provided by the publisher are kept - never full articles, and
#    paywalls are never bypassed. All text is treated as untrusted data: HTML is stripped and length-limited.
#    Simple keyword rules tag each headline with a category, a region and the instruments it mentions.
#
# (b) Central-bank meeting calendars
#    Fed (FOMC), ECB, Bank of England, SNB and Bank of Japan dates are read from each bank's official web page.
#    The parsers are defensive: if a page layout changes they return nothing, and the app shows the official
#    link instead of inventing dates.
#
# (c) Key economic releases
#    US release dates come from the FRED release calendar (11 market-moving releases), UK dates from the ONS
#    release-calendar API. These feed the Economic Calendar page and the "next catalyst" sentence of briefings.
#
# Used by data_updates.py (sync_news, sync_calendar) and the Economic Calendar page (release lists, links).


# ============================================================================
# 20. RSS FEEDS: LIST OF SOURCES
# ============================================================================

@dataclass(frozen=True)
class Feed:
    """Description of one RSS feed: id, publisher, URL, default category/region, official source or not."""
    # Internal id, publisher name and address of the feed.
    key: str
    source: str
    url: str
    # Default category and region of the feed's headlines.
    category: str
    region: str
    # True for central banks and statistics offices.
    official: bool = False


# Every RSS feed read by the app.
FEEDS: list[Feed] = [
    Feed("fed_all", "Federal Reserve", "https://www.federalreserve.gov/feeds/press_all.xml", "Central banks", "North America", True),
    Feed("fed_monetary", "Federal Reserve", "https://www.federalreserve.gov/feeds/press_monetary.xml", "Central banks", "North America", True),
    Feed("ecb_press", "European Central Bank", "https://www.ecb.europa.eu/rss/press.html", "Central banks", "Europe", True),
    Feed("boe_news", "Bank of England", "https://www.bankofengland.co.uk/rss/news", "Central banks", "United Kingdom", True),
    Feed("snb_news", "Swiss National Bank", "https://www.snb.ch/public/en/rss/news", "Central banks", "Switzerland", True),
    Feed("bis_press", "BIS", "https://www.bis.org/doclist/all_pressrels.rss", "Central banks", "Global", True),
    Feed("bea", "US BEA", "https://apps.bea.gov/rss/rss.xml", "Macroeconomics", "North America", True),
    Feed("bbc_business", "BBC News", "https://feeds.bbci.co.uk/news/business/rss.xml", "Global markets", "Global"),
    Feed("bbc_world", "BBC News", "https://feeds.bbci.co.uk/news/world/rss.xml", "Geopolitics", "Global"),
    Feed("mw_top", "MarketWatch", "https://feeds.content.dowjones.io/public/rss/mw_topstories", "Global markets", "North America"),
    Feed("mw_realtime", "MarketWatch", "https://feeds.content.dowjones.io/public/rss/mw_realtimeheadlines", "US markets", "North America"),
]
# Feeds evaluated and excluded (Dec 2026): CNBC (HTTP 403 to automated clients), Yahoo Finance RSS
# (HTTP 429), swissinfo.ch business feed (HTTP 410 - discontinued).


# ============================================================================
# 21. HEADLINE CLEANING AND KEYWORD TAGGING
# ============================================================================

_TAG_RE = re.compile(r"<[^>]+>")
# Regular expressions: <[^>]+> matches any HTML tag, \s+ any run of spaces or line breaks.
_WS_RE = re.compile(r"\s+")

# Keyword rules for transparent topic/region/instrument tagging (case-insensitive word match).
TOPIC_RULES: dict[str, list[str]] = {
    "Equities": ["stock", "shares", "equit", "s&p", "nasdaq", "dow", "index", "rally", "selloff", "ipo", "stoxx", "nikkei"],
    "Fixed income": ["bond", "yield", "treasur", "gilt", "bund", "debt", "credit", "spread"],
    "FX": ["dollar", "euro", "yen", "franc", "sterling", "currency", "forex", "fx ", "yuan", "peso"],
    "Commodities": ["oil", "crude", "opec", "gold", "silver", "copper", "gas", "commodit", "wheat", "metal"],
    "Central banks": ["fed ", "federal reserve", "ecb", "central bank", "rate cut", "rate hike", "boe", "snb", "boj", "fomc", "powell", "lagarde", "monetary policy"],
    "Macroeconomics": ["inflation", "gdp", "jobs", "payroll", "unemployment", "cpi", "pmi", "recession", "retail sales", "economy", "tariff"],
    "Corporate earnings": ["earnings", "profit", "revenue", "quarterly results", "guidance", "eps"],
    "Geopolitics": ["war", "sanction", "election", "geopolit", "conflict", "ukraine", "russia", "china", "middle east", "trade war"],
}
# Region keywords (same principle as the topics above).
REGION_RULES: dict[str, list[str]] = {
    "North America": ["u.s.", "us ", "america", "wall street", "fed ", "canada", "treasur"],
    "Europe": ["europe", "euro", "ecb", "germany", "france", "italy", "spain", "eu "],
    "Switzerland": ["swiss", "switzerland", "snb", "zurich", "franc", "nestle", "ubs", "novartis", "roche"],
    "United Kingdom": ["uk ", "britain", "british", "london", "boe", "bank of england", "sterling", "ftse"],
    "Asia-Pacific": ["china", "japan", "asia", "hong kong", "india", "korea", "australia", "boj", "nikkei"],
    "Emerging Markets": ["emerging", "brazil", "mexico", "turkey", "south africa", "argentina", "indonesia"],
}
# Instrument keywords: e.g. "bitcoin" tags the headline with $BTC.
INSTRUMENT_RULES: dict[str, list[str]] = {
    "SPX": ["s&p 500", "s&p500"], "NDX": ["nasdaq"], "INDU": ["dow jones", "the dow"], "SXXP": ["stoxx 600"],
    "DAX": ["dax"], "UKX": ["ftse 100"], "SMI": ["smi ", "swiss market index"], "NKY": ["nikkei"], "HSI": ["hang seng"],
    "CL1": ["crude", "wti", "oil price", "opec"], "GC1": ["gold"], "UST10Y": ["10-year", "treasury yield"],
    "EURUSD": ["euro "], "USDJPY": ["yen"], "USDCHF": ["swiss franc"], "BTC": ["bitcoin"], "VIX": ["vix", "volatility index"],
}


def sanitize(text: str | None, max_len: int = 600) -> str:
    """Turn untrusted HTML text into short plain text: remove tags, decode entities (&amp; -> &), collapse spaces."""
    # Empty text: return an empty string.
    if not text:
        return ""
    # Remove every <tag>, then turn entities such as &amp; back into characters.
    t = html.unescape(_TAG_RE.sub(" ", str(text)))
    # Collapse runs of spaces/newlines into single spaces, then cut to `max_len` characters.
    t = _WS_RE.sub(" ", t).strip()
    return t[:max_len]


def _match(text: str, rules: dict[str, list[str]]) -> list[str]:
    """Return the rule names (e.g. "FX", "Europe") whose keywords appear in the text (case-insensitive)."""
    # Lower case, padded with spaces so that keywords like "fed " also match at the very end.
    low = f" {text.lower()} "
    return [k for k, words in rules.items() if any(w in low for w in words)]


def classify(title: str, summary: str, feed: Feed) -> tuple[str, str, str]:
    """Tag a headline: (category, region, tags) using the transparent keyword rules above.

    Official feeds keep their own category (a Fed press release is "Central banks"); for news sites the first
    matching topic is used. Instruments mentioned are added as "$SPX"-style tags.
    """
    # Search the keywords in the title and the summary together.
    text = f"{title} {summary}"
    topics = _match(text, TOPIC_RULES)
    regions = _match(text, REGION_RULES)
    instruments = _match(text, INSTRUMENT_RULES)
    # Official feeds keep their category; news sites get the first matching topic.
    category = feed.category if feed.official or not topics else topics[0]
    # Only global feeds are re-assigned to the region the headline mentions.
    region = regions[0] if regions and feed.region == "Global" else feed.region
    # Topics plus "$" instrument tags, without duplicates (set), sorted alphabetically.
    tags = sorted(set(topics + [f"${i}" for i in instruments]))
    return category, region, ",".join(tags)


def news_id(link: str, title: str) -> str:
    """Stable id used to remove duplicates: SHA-1 hash of the link without its query string (or of the title).

    The same story often appears in several feeds; storing it under one id avoids repeated headlines.
    """
    # Same article with different tracking parameters (?utm=...) -> same key.
    key = (link or "").split("?")[0].strip().lower() or re.sub(r"\W+", "", title.lower())
    return hashlib.sha1(key.encode()).hexdigest()[:20]


# ============================================================================
# 22. DOWNLOADING ONE FEED
# ============================================================================

def fetch_feed(feed: Feed) -> pd.DataFrame:
    """Download and parse one RSS feed into a DataFrame (one row per headline, at most 100).

    feedparser handles the many RSS/Atom dialects; publication times are converted to UTC.
    """
    # Download the feed (one retry only: feeds are not critical).
    resp = get(feed.url, "rss", timeout=20, retries=1)
    # feedparser understands RSS 0.9x/1.0/2.0 and Atom.
    parsed = feedparser.parse(resp.content)
    # One dictionary per headline.
    rows = []
    # Download time, stamped on each headline.
    now = datetime.now(timezone.utc)
    # At most 100 headlines per feed.
    for e in parsed.entries[:100]:
        # Clean title (at most 300 characters); headlines without a title are skipped.
        title = sanitize(e.get("title"), 300)
        if not title:
            continue
        # Link to the article (cut to 1000 characters).
        link = str(e.get("link", ""))[:1000]
        # Short description given by the publisher (at most 600 characters).
        summary = sanitize(e.get("summary") or e.get("description"), 600)
        # Publication time, if the feed gives one.
        published = None
        # Publication time if given, otherwise the last update time (both in UTC).
        for attr in ("published_parsed", "updated_parsed"):
            # Time as a tuple (year, month, day, hour, minute, second, ...).
            tm = e.get(attr)
            if tm:
                # *tm[:6] passes the first six numbers as separate arguments to datetime().
                published = datetime(*tm[:6], tzinfo=timezone.utc)
                break
        # Category, region and tags from the keyword rules.
        category, region, tags = classify(title, summary, feed)
        # One row in the format of the news table.
        rows.append({
            "id": news_id(link, title), "title": title, "link": link, "source": feed.source, "feed": feed.key,
            "published": published, "summary": summary, "category": category, "region": region, "tags": tags,
            "fetched_at": now,
        })
    return pd.DataFrame(rows)


# ============================================================================
# 23. CENTRAL-BANK MEETING CALENDARS
# ============================================================================

FOMC_URL = "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm"
ECB_URL = "https://www.ecb.europa.eu/press/calendars/mgcgc/html/index.en.html"
# Official calendar pages of each central bank (shown as links).
OFFICIAL_LINKS = {
    "Federal Reserve (FOMC)": FOMC_URL,
    "European Central Bank": ECB_URL,
    "Bank of England (MPC)": "https://www.bankofengland.co.uk/monetary-policy/upcoming-mpc-dates",
    "Swiss National Bank": "https://www.snb.ch/en/services-events/digital-services/event-schedule",
    "Bank of Japan": "https://www.boj.or.jp/en/mopo/mpmsche_minu/index.htm",
    "Bank of Canada": "https://www.bankofcanada.ca/press/upcoming-events/",
    "Reserve Bank of Australia": "https://www.rba.gov.au/schedules-events/board-meeting-schedules.html",
}

# {"january": 1, ..., "december": 12}: enumerate(..., 1) numbers the months from 1.
_MONTHS = {m: i for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"], 1)}


def fomc_meetings() -> pd.DataFrame:
    """FOMC meetings from the Federal Reserve calendar page; the date kept is the decision (last) day.

    Meetings marked with "*" include the Summary of Economic Projections (the "dot plot").
    """
    # Download the Fed's calendar page (HTML).
    html = get(FOMC_URL, "fed", timeout=30).text
    # One dictionary per meeting.
    rows = []
    # The page has one block per year ("2027 FOMC Meetings"); split it so each date gets its year.
    for block in re.split(r"(?=\b\d{4} FOMC Meetings)", html):
        # Year at the start of the block.
        ym = re.match(r"(\d{4}) FOMC Meetings", block)
        # A block without a year heading is skipped.
        if not ym:
            continue
        # group(1) = the part of the text matched by the first (...) of the pattern: the year.
        year = int(ym.group(1))
        # Find each (month, days) pair of the block in the HTML.
        for month_txt, day_txt in re.findall(
            r"fomc-meeting__month[^>]*>\s*<strong>([^<]+)</strong>.*?fomc-meeting__date[^>]*>([^<]+)<", block, flags=re.S
        ):
            # "Apr/May" meetings span two months: the decision falls in the second one.
            month_name = month_txt.split("/")[-1].strip().lower()
            # All numbers in the day text ("28-29*" -> ["28", "29"]).
            days = re.findall(r"\d+", day_txt)
            # Unknown month or no day: skip it.
            if month_name not in _MONTHS or not days:
                continue
            try:
                # Last day of the meeting ("28-29" -> 29) = decision day.
                d = date(year, _MONTHS[month_name], int(days[-1]))
            except ValueError:
                continue
            # "*" marks meetings with economic projections (the "dot plot").
            rows.append({"bank": "Federal Reserve", "date": d, "detail": f"FOMC meeting {month_txt.strip()} {day_txt.strip()}",
                         "sep": "*" in day_txt, "url": FOMC_URL})
    # One row per date (the page can list a meeting twice).
    df = pd.DataFrame(rows).drop_duplicates(subset=["date"]) if rows else pd.DataFrame()
    # Nothing found: the page layout has probably changed; the app then shows the official link.
    if df.empty:
        log.warning("FOMC calendar parse returned no rows (layout change?)")
    return df


def ecb_meetings() -> pd.DataFrame:
    """ECB monetary-policy meetings (day 2 = decision and press conference) from the ECB calendar page."""
    # Download the ECB's calendar page.
    html = get(ECB_URL, "ecb", timeout=30).text
    rows = []
    # Each (date, description) pair of the page's list.
    for d_txt, desc in re.findall(r"(\d{2}/\d{2}/\d{4})\s*</dt>\s*<dd[^>]*>(.*?)</dd>", html, flags=re.S):
        # Remove HTML tags and extra spaces from the description.
        text = re.sub(r"<[^>]+>", " ", desc)
        text = re.sub(r"\s+", " ", text).strip()
        # Keep only the decision day of monetary-policy meetings (not the other events on the page).
        if "monetary policy meeting" in text.lower() and ("day 2" in text.lower() or "press conference" in text.lower()):
            # strptime reads "10/12/2026" with the format day/month/year.
            rows.append({"bank": "European Central Bank", "date": datetime.strptime(d_txt, "%d/%m/%Y").date(),
                         "detail": text[:200], "sep": False, "url": ECB_URL})
    # One row per date; log a warning if nothing was found.
    df = pd.DataFrame(rows).drop_duplicates(subset=["date"]) if rows else pd.DataFrame()
    if df.empty:
        log.warning("ECB calendar parse returned no rows (layout change?)")
    return df


# Official calendar pages of the BoE, SNB and BoJ.
BOE_URL = "https://www.bankofengland.co.uk/monetary-policy/upcoming-mpc-dates"
SNB_URL = "https://www.snb.ch/en/services-events/digital-services/event-schedule"
BOJ_URL = "https://www.boj.or.jp/en/mopo/mpmsche_minu/index.htm"
# First three letters of each month: {"jan": 1, ...}.
_MON3 = {m[:3]: i for m, i in _MONTHS.items()}


def _text(fragment: str) -> str:
    """Remove HTML tags and non-breaking spaces from a page fragment."""
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", fragment).replace("&nbsp;", " ")).strip()


def boe_mpc_dates() -> pd.DataFrame:
    """Bank of England MPC announcement dates: one table per year, after a "YYYY confirmed dates" heading."""
    # Download the BoE page.
    html = get(BOE_URL, "boe", timeout=30).text
    rows = []
    # One table per year, each after a heading such as "2027 confirmed dates".
    for m in re.finditer(r"(\d{4}) (?:confirmed|provisional) dates(.*?)</table>", html, flags=re.S | re.I):
        # Year of this table.
        year = int(m.group(1))
        # Each row of the table...
        for cells in re.findall(r"<tr[^>]*>(.*?)</tr>", m.group(2), flags=re.S):
            # ...split into its cells, as plain text.
            tds = [_text(t) for t in re.findall(r"<td[^>]*>(.*?)</td>", cells, flags=re.S)]
            # First cell, e.g. "Thursday 4 February" -> day 4, month February.
            dm = re.search(r"(\d{1,2}) ([A-Za-z]+)", tds[0]) if tds else None
            # First cell must contain a day and a month name.
            if not dm or dm.group(2).lower() not in _MONTHS:
                continue
            # One row per MPC decision date.
            rows.append({"bank": "Bank of England", "date": date(year, _MONTHS[dm.group(2).lower()], int(dm.group(1))),
                         "detail": f"BoE MPC decision · {tds[1] if len(tds) > 1 else ''}".strip(" ·"), "url": BOE_URL})
    return pd.DataFrame(rows).drop_duplicates(subset=["date"]) if rows else pd.DataFrame()


def snb_assessments() -> pd.DataFrame:
    """SNB quarterly monetary policy assessments, read from the SNB event schedule page."""
    # Download the SNB event schedule.
    html = get(SNB_URL, "snb", timeout=30).text
    rows = []
    # Find every "Monetary policy assessment of 11 December 2026" in the page text.
    for d, mon, y in re.findall(r"Monetary policy assessment of (\d{1,2}) ([A-Za-z]+) (\d{4})", _text(html)):
        if mon.lower() in _MONTHS:
            rows.append({"bank": "Swiss National Bank", "date": date(int(y), _MONTHS[mon.lower()], int(d)),
                         "detail": "SNB monetary policy assessment", "url": SNB_URL})
    return pd.DataFrame(rows).drop_duplicates(subset=["date"]) if rows else pd.DataFrame()


def boj_meetings() -> pd.DataFrame:
    """Bank of Japan Monetary Policy Meetings; meetings last two days and the decision is on the last day."""
    # Download the BoJ schedule page.
    html = get(BOJ_URL, "default", timeout=30).text
    rows = []
    # One table per year ("Table : 2027").
    for year_txt, body in re.findall(r"Table : (\d{4})</caption>(.*?)</table>", html, flags=re.S):
        year = int(year_txt)
        # Each row of the table, split into cells.
        for cells in re.findall(r"<tr[^>]*>(.*?)</tr>", body, flags=re.S):
            tds = re.findall(r"<td[^>]*>(.*?)</td>", cells, flags=re.S)
            # Empty row: skip it.
            if not tds:
                continue
            # Text of the first cell, e.g. "Sept. 21 (Tues.), 22 (Wed.)".
            first = _text(tds[0])
            # e.g. "Sept. 21 (Tues.), 22 (Wed.)" -> [("Sept", 21), ("", 22)]: the month appears once,
            # the last day found is the decision day.
            parts = re.findall(r"(?:([A-Z][a-z]+)\.?\s*)?(\d{1,2}) \(", first)
            # Read the (month, day) pairs; the month is written only once, the last day is the decision.
            month = None
            last_day = None
            for mon, day in parts:
                if mon:
                    month = _MON3.get(mon[:3].lower())
                last_day = int(day)
            # Both found: build the date (invalid dates are skipped).
            if month and last_day:
                try:
                    rows.append({"bank": "Bank of Japan", "date": date(year, month, last_day), "detail": f"BoJ Monetary Policy Meeting ({first.split('[')[0].strip()})",
                                 "url": BOJ_URL})
                except ValueError:
                    continue
    return pd.DataFrame(rows).drop_duplicates(subset=["date"]) if rows else pd.DataFrame()


# ============================================================================
# 24. KEY ECONOMIC DATA RELEASES (US AND UK)
# ============================================================================

# Key US releases: (FRED release id, display name, importance, related econ series, official release time ET).
# Dates come from the FRED release calendar; FRED's own clock times are when FRED updates its database (often
# later than the agency release), so the agencies' standard release times are used instead.
FRED_KEY_RELEASES = [
    (10, "US CPI inflation", "High", "US_CPI", "08:30"),
    (50, "US Employment report (payrolls, unemployment)", "High", "US_UNRATE", "08:30"),
    (53, "US GDP", "High", "US_GDP_QOQ", "08:30"),
    (54, "US Personal income & outlays (PCE inflation)", "High", "US_CORE_PCE", "08:30"),
    (9, "US Retail sales", "Medium", "US_RETAIL", "08:30"),
    (46, "US Producer prices (PPI)", "Medium", "US_PPI", "08:30"),
    (192, "US Job openings (JOLTS)", "Medium", "US_JOLTS", "10:00"),
    (13, "US Industrial production", "Medium", "US_INDPRO", "09:15"),
    (180, "US Weekly jobless claims", "Medium", "US_CLAIMS", "08:30"),
    (91, "US Consumer sentiment (University of Michigan)", "Medium", "US_UMCSENT", "10:00"),
    (27, "US Housing starts", "Low", "US_HOUST", "08:30"),
]
# FRED's public release calendar.
FRED_CAL_URL = "https://fred.stlouisfed.org/releases/calendar"


def fred_release_schedule(rid: int, start: date, end: date) -> list[tuple[date, str]]:
    """Scheduled dates of one US release (FRED release id) between ``start`` and ``end``.

    Returns [(date, FRED clock time)]. The clock time is when FRED updates its database (often later than the
    agency release), so the calendar shows the agencies' standard release times from FRED_KEY_RELEASES instead.

    With a FRED API key, the dates come from the official API (release/dates), which answers cloud servers; the
    clock time is then empty (unused anyway). Without a key, the public calendar page is read instead.
    """
    if fred_key():
        # Official API: scheduled dates of the release in the window, future dates included.
        params = {"release_id": rid, "api_key": fred_key(), "file_type": "json", "realtime_start": start.isoformat(),
                  "realtime_end": end.isoformat(), "include_release_dates_with_no_data": "true", "sort_order": "asc"}
        rows = get("https://api.stlouisfed.org/fred/release/dates", "fred", params=params, timeout=25).json().get("release_dates", [])
        # Keep the dates inside the window, as (date, "") pairs like the page reader below.
        days = [date.fromisoformat(r["date"]) for r in rows]
        return [(d, "") for d in days if start <= d <= end]
    # Calendar page of one release (rid) between two dates. Provider "fred_web": see MIN_INTERVAL.
    html = get(FRED_CAL_URL, "fred_web", params={"rid": rid, "vs": start.isoformat(), "ve": end.isoformat()}, timeout=25).text
    # The calendar is an HTML table: keep its body only.
    body = html.split("<tbody", 1)[-1].split("</tbody>", 1)[0]
    # Result list, and the date header currently being read.
    out, current = [], None
    # Split the table into rows (each chunk starts with <tr).
    for chunk in re.split(r"(?=<tr)", body):
        # Bold rows are date headers ("Thursday December 10, 2026"): remember the current date.
        dm = re.search(r"font-weight: bold;\">\s*[A-Za-z]+ ([A-Za-z]+) (\d{1,2}), (\d{4})", chunk)
        # A date header row: remember its date.
        if dm and dm.group(1).lower() in _MONTHS:
            # date(year, month, day) from the three parts found.
            current = date(int(dm.group(3)), _MONTHS[dm.group(1).lower()], int(dm.group(2)))
            continue
        # Clock time in this row, e.g. "7:30 am".
        tm = re.search(r"(\d{1,2}):(\d{2}) ([ap]m)", chunk)
        # A row linking to this release id, under the current date header = one release date.
        if current and f"rid={rid}\"" in chunk:
            # Add (date, time); the time is empty if none was found.
            out.append((current, f"{tm.group(1)}:{tm.group(2)} {tm.group(3)}" if tm else ""))
    return out


ONS_KEY_RELEASES = [  # (search query, title pattern, display name, importance, related econ series)
    ("consumer price inflation", r"^Consumer price inflation, UK: [A-Z][a-z]+ \d{4}$", "UK CPI inflation", "High", "GB_CPI"),
    ("gdp monthly estimate", r"^GDP monthly estimate, UK: [A-Z][a-z]+ \d{4}$", "UK monthly GDP", "Medium", "GB_GDP"),
    ("labour market", r"^UK Labour Market:? [A-Z][a-z]+ \d{4}$", "UK labour market (unemployment, wages)", "High", "GB_UNEMP"),
]


def ons_upcoming(query: str, title_pattern: str) -> list[tuple[date, str, str]]:
    """Upcoming UK releases whose title matches ``title_pattern``: [(date, London time, release URL)]."""
    # ONS release-calendar API: upcoming releases matching the query.
    resp = get("https://api.beta.ons.gov.uk/v1/search/releases", "ons",
               params={"query": query, "release-type": "type-upcoming", "limit": 50}, timeout=30)
    # Result: (date, London time, link).
    out = []
    # Each release returned by the API.
    for r in resp.json().get("releases", []):
        # Its description (title, release date, cancelled flag...).
        d = r.get("description", {})
        # Keep only the main release (e.g. "Consumer price inflation, UK: November 2026"), not
        # the many related articles; skip cancelled releases.
        if not re.match(title_pattern, d.get("title", "")) or d.get("cancelled"):
            continue
        # Release time is given in UTC; show it in London time (7:00 for most ONS releases).
        ts = pd.Timestamp(d["release_date"]).tz_convert("Europe/London")
        # Date, time and full link of the release page.
        out.append((ts.date(), ts.strftime("%H:%M"), "https://www.ons.gov.uk" + r.get("uri", "")))
    return out
