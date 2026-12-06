"""Application configuration, logging and the house date format.

What this file does
    1. Reads settings from environment variables (optionally from a local ``.env`` file): where the data lives,
       optional API keys, cloud mode, log level.
    2. Defines how long each type of data stays "fresh" before the app tries to download it again.
    3. Creates the loggers used everywhere (console + rotating file in ``data/logs``).
    4. Formats dates the same way everywhere in the dashboard: ``dd mmm yyyy`` (e.g. ``01 Dec 2026``).

Why it exists
    Every tunable constant lives here, so no other module hardcodes a path, a time-to-live or a secret.
    It is imported by almost every module, so it deliberately has no heavy dependency (only pandas).

Used by
    storage.py (database path), data_updates.py (freshness, batch sizes), data sources (API keys),
    every module that logs, and every page that displays dates.
"""

from __future__ import annotations

import logging
import os
import threading
from dataclasses import dataclass, field
from datetime import date, datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path

import pandas as pd

# ============================================================================
# 1. ENVIRONMENT AND SECRETS
# ============================================================================

# A ".env" file (git-ignored) can hold optional keys such as EIA_API_KEY. python-dotenv copies its lines into
# os.environ at import time; if the package is missing the app simply runs without it.
try:
    from dotenv import load_dotenv

    # __file__ = this file; .resolve().parent.parent = the project root; / ".env" joins the path.
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
except ImportError:  # pragma: no cover
    pass

# terminal/config.py -> parent = terminal/ -> parent.parent = project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _secret(name: str, default: str = "") -> str:
    """Return a secret (API key) from the environment, or from Streamlit secrets when deployed online.

    Order of precedence: environment variable / .env file first, then ``.streamlit/secrets.toml``
    (the mechanism Streamlit Community Cloud uses). Secrets are never logged or displayed.
    """
    # 1st choice: environment variable (or a line of the .env file).
    value = os.environ.get(name, "")
    # An empty string counts as "not set".
    if value:
        return value
    try:
        import streamlit as st

        # 2nd choice: Streamlit secrets file (used when the app is hosted online).
        if name in st.secrets:  # raises if no secrets file exists
            return str(st.secrets[name])
    except Exception:  # noqa: BLE001 - absence of a secrets file is not an error
        pass
    return default


# ============================================================================
# 2. SETTINGS AND DATA FRESHNESS POLICIES
# ============================================================================

@dataclass(frozen=True)
class FreshnessPolicy:
    """How long (in seconds) stored data is considered fresh before a new download is attempted.

    The values follow how often each *source* really publishes new data: re-downloading a monthly CPI
    series every few minutes would waste requests and risk being rate-limited by the provider, while
    daily prices keep changing during the trading session and are refreshed every 20 minutes.
    """

    # 20 minutes, written as 20 * 60 seconds.
    daily_prices: int = 20 * 60  # the latest daily bar keeps changing during the session
    # 3 hours (3 x 3600 seconds) for government yield curves.
    government_yields: int = 3 * 3600
    # 12 hours for macro statistics (they are published monthly or quarterly).
    macro_releases: int = 12 * 3600
    # 24 hours for company profiles and financial statements.
    fundamentals: int = 24 * 3600
    # 15 minutes for news headlines.
    news: int = 15 * 60
    # 12 hours for the calendars of central banks and data releases.
    calendar: int = 12 * 3600


@dataclass(frozen=True)
class Settings:
    """All application settings in one immutable object (``frozen=True`` prevents accidental changes).

    ``field(default_factory=...)`` evaluates the default when the object is created, i.e. after the
    .env file has been loaded above.
    """

    # Folder holding the database and logs: GMT_DATA_DIR if set, otherwise <project>/data.
    data_dir: Path = field(default_factory=lambda: Path(os.environ.get("GMT_DATA_DIR", PROJECT_ROOT / "data")))
    # Name of the database file inside that folder.
    db_filename: str = "terminal.duckdb"
    # Reduced history for free online hosting. Read like a secret, so it can be set either as an environment
    # variable or as GMT_CLOUD_MODE = "1" in the Secrets field of Streamlit Community Cloud.
    cloud_mode: bool = field(default_factory=lambda: _secret("GMT_CLOUD_MODE", "0") == "1")
    # Optional EIA key (US energy data), read with _secret so it is never hard-coded.
    eia_api_key: str = field(default_factory=lambda: _secret("EIA_API_KEY"))
    # Optional free FRED key (US data). Without it, FRED's keyless CSV export is used, which works on a personal
    # computer but does not answer cloud servers (e.g. Streamlit Community Cloud): set it there in Secrets.
    fred_api_key: str = field(default_factory=lambda: _secret("FRED_API_KEY"))
    # How detailed the logs are (DEBUG, INFO, WARNING, ERROR).
    log_level: str = os.environ.get("GMT_LOG_LEVEL", "INFO")
    # The freshness rules defined above.
    freshness: FreshnessPolicy = field(default_factory=FreshnessPolicy)
    # History requested the first time a series is downloaded (Yahoo "period" strings).
    default_history: str = "max"
    # History downloaded in cloud mode (5 years instead of everything).
    cloud_history: str = "5y"
    # Concurrency limits: a few parallel requests speed up downloads without triggering provider protections.
    max_workers: int = 4
    # At most 25 tickers in one Yahoo request.
    yahoo_batch_size: int = 25  # tickers per Yahoo request

    @property
    def db_path(self) -> Path:
        return self.data_dir / self.db_filename

    @property
    def log_dir(self) -> Path:
        return self.data_dir / "logs"

    @property
    def history_period(self) -> str:
        return self.cloud_history if self.cloud_mode else self.default_history


# The single settings instance imported by the rest of the application.
SETTINGS = Settings()


def ensure_dirs() -> None:
    """Create the local data directories if they do not exist (safe to call repeatedly)."""
    # The data folder and its logs subfolder.
    for path in (SETTINGS.data_dir, SETTINGS.log_dir):
        # parents=True also creates missing parent folders; exist_ok=True: no error if it already exists.
        path.mkdir(parents=True, exist_ok=True)


# ============================================================================
# 3. LOGGING
# ============================================================================

_CONFIGURED = False
# Protects the one-time logger set-up below.
_LOCK = threading.Lock()  # several threads (page + background downloads) may ask for a logger at the same time


def get_logger(name: str) -> logging.Logger:
    """Return the logger ``terminal.<name>``; the first call configures the output handlers.

    Logs go to the console and to ``data/logs/terminal.log``. ``RotatingFileHandler`` starts a new file
    when the current one reaches 2 MB and keeps the last 3, so the log can never fill the disk.
    """
    # Module-level flag: the handlers must be attached once only, or every line would be printed twice.
    global _CONFIGURED
    # Only one thread at a time may run the set-up.
    with _LOCK:
        # Already configured: skip straight to returning the logger.
        if not _CONFIGURED:
            # The log file goes into data/logs, which must exist.
            ensure_dirs()
            # Parent logger: every get_logger("x") returns "terminal.x", which inherits these handlers.
            root = logging.getLogger("terminal")
            # Lines below this level (e.g. DEBUG when the level is INFO) are ignored.
            root.setLevel(SETTINGS.log_level)
            # Line format: time, level (INFO/WARNING/ERROR), logger name, message.
            fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s | %(message)s", "%Y-%m-%d %H:%M:%S")
            # Handler 1: print log lines in the console.
            console = logging.StreamHandler()
            console.setFormatter(fmt)
            root.addHandler(console)
            try:
                # Handler 2: write them to data/logs/terminal.log.
                file_handler = RotatingFileHandler(
                    SETTINGS.log_dir / "terminal.log", maxBytes=2_000_000, backupCount=3, encoding="utf-8"
                )
                file_handler.setFormatter(fmt)
                root.addHandler(file_handler)
            except OSError:  # read-only filesystem (some cloud hosts)
                pass
            # Do not also send our lines to Python's root logger (avoids duplicates in the console).
            root.propagate = False
            # Remember that the set-up is done.
            _CONFIGURED = True
    return logging.getLogger(f"terminal.{name}")


# ============================================================================
# 4. DATE FORMATTING (HOUSE STYLE: dd mmm yyyy)
# ============================================================================

DATE_FMT = "%d %b %Y"            # 01 Dec 2026
# strftime codes: %d day, %b month abbreviation, %Y year, %H:%M hours:minutes.
DATETIME_FMT = "%d %b %Y %H:%M"  # 01 Dec 2026 14:30
PLOTLY_DATE_FMT = "%d %b %Y"     # same tokens in Plotly's d3 time format (used for chart axes)


def fmt_date(value: object, na: str = "N/A") -> str:
    """Format any date-like value (date, datetime, Timestamp, ISO string) as ``dd mmm yyyy``; ``N/A`` if missing.

    ``pd.Timestamp(value)`` accepts all those input types, which is why it is used as a universal converter.
    """
    # Missing values (None or NaN) are shown as N/A.
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return na
    try:
        # pd.Timestamp understands dates, datetimes and text such as "2026-12-01".
        ts = pd.Timestamp(value)
    except (ValueError, TypeError):
        return str(value)
    return na if pd.isna(ts) else ts.strftime(DATE_FMT)


def fmt_datetime(value: object, na: str = "N/A", utc_label: bool = True) -> str:
    """Format a timestamp as ``dd mmm yyyy HH:MM UTC``.

    Time-zone-aware timestamps are converted to UTC first, so times from different sources are comparable.
    """
    # No value: N/A.
    if value is None:
        return na
    try:
        ts = pd.Timestamp(value)
    except (ValueError, TypeError):
        return str(value)
    # pandas' "not a time" (NaT) is also treated as missing.
    if pd.isna(ts):
        return na
    # Convert time-zone-aware times to UTC; naive times are assumed to be UTC already.
    if ts.tzinfo is not None:
        # tz_convert changes the time zone, e.g. 09:00 in New York -> 14:00 UTC.
        ts = ts.tz_convert("UTC")
    return ts.strftime(DATETIME_FMT) + (" UTC" if utc_label else "")


def dates_to_str(df: pd.DataFrame, cols: list[str] | None = None, with_time: bool = False) -> pd.DataFrame:
    """Return a copy of ``df`` with its date columns rendered as text in the house style (for tables).

    If ``cols`` is None, every datetime64 column and every object column containing only date/datetime
    values is converted. The original DataFrame is not modified.
    """
    # Work on a copy: the caller's table is left untouched.
    out = df.copy()
    # No columns given: find the date columns automatically.
    if cols is None:
        # Auto-detect the date columns: real datetime columns, or text columns holding only dates.
        cols = [c for c in out.columns
                if pd.api.types.is_datetime64_any_dtype(out[c])
                or (out[c].dtype == object and out[c].dropna().map(lambda v: isinstance(v, (date, datetime, pd.Timestamp))).all()
                    and out[c].notna().any())]
    # Pick the formatting function: date and time, or date only.
    f = fmt_datetime if with_time else fmt_date
    # Format every value of each date column; missing values become "N/A".
    for c in cols:
        if c in out.columns:
            out[c] = out[c].map(lambda v: f(v) if v is not None and not (isinstance(v, float) and pd.isna(v)) else "N/A")
    return out
