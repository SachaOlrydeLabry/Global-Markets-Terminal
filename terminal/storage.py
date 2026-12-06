"""Local database: every downloaded number is stored in data/terminal.duckdb and read back from there.

Why a local database?
    The dashboard must open instantly and keep working when a provider is down. Data are downloaded once,
    stored, and afterwards only the missing days are fetched ("incremental updates", see data_updates.py).
    Pages always read from this database, never directly from the internet.

Why DuckDB?
    DuckDB is an embedded analytical database ("SQLite for analytics"): no server to install, one single
    file, very fast on column-oriented queries (e.g. "latest date per instrument"), and it exchanges data
    with pandas DataFrames directly (through Apache Arrow, without copying row by row).

Tables (main ones)
    prices_daily     one row per (instrument, date): open, high, low, close, adj_close, volume
    econ_obs         one row per (economic series, date): value      + econ_revisions (changed values)
    curve_points     one row per (curve, date, tenor): yield in %
    company_info, fundamentals   Yahoo company profiles and financial statements (Single Stock page)
    news, calendar_events        headlines and scheduled events
    briefings        cached Market Briefing paragraphs
    series_meta      bookkeeping per dataset: last successful update, first/last observation, status
    update_log       audit trail of every download attempt

Two rules that keep the data clean
    * No duplicates: every table has a PRIMARY KEY (e.g. instrument_id + date) and writes use
      INSERT OR REPLACE, so re-downloading an overlapping window replaces rows instead of duplicating them.
    * No SQL injection: values are always passed as "?" parameters, never pasted into the SQL text.

Concurrency
    Streamlit serves each browser session in its own thread and downloads run in background threads.
    DuckDB allows one read-write connection per process: every thread gets its own cursor from that shared
    connection, and writes are serialised by a lock so two threads never write the same rows at once.

The rest of the application never writes SQL: it calls the functions of this file.
"""


from __future__ import annotations

import json
import threading
from contextlib import contextmanager
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Iterator, Sequence

import duckdb
import numpy as np
import pandas as pd

from terminal.config import SETTINGS, ensure_dirs, get_logger

# Logger of this module: messages appear as "terminal.storage" in the log file.
log = get_logger("storage")


# ============================================================================
# 1. DATABASE SCHEMA (TABLE DEFINITIONS)
# ============================================================================

# Version number of the table layout, written once into schema_info (for future migrations).
SCHEMA_VERSION = 1

# SQL that creates every table. "IF NOT EXISTS" makes it safe to run at every start: existing
# tables and their data are left untouched. PRIMARY KEY = the columns that identify a row uniquely.
SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS prices_daily (
    instrument_id VARCHAR NOT NULL,
    date DATE NOT NULL,
    open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE, adj_close DOUBLE, volume DOUBLE,
    PRIMARY KEY (instrument_id, date)
);
CREATE TABLE IF NOT EXISTS econ_obs (
    series_id VARCHAR NOT NULL,
    date DATE NOT NULL,
    value DOUBLE,
    PRIMARY KEY (series_id, date)
);
CREATE TABLE IF NOT EXISTS econ_revisions (
    series_id VARCHAR NOT NULL,
    date DATE NOT NULL,
    old_value DOUBLE,
    new_value DOUBLE,
    detected_at TIMESTAMPTZ DEFAULT now()
);
CREATE TABLE IF NOT EXISTS curve_points (
    curve_id VARCHAR NOT NULL,
    date DATE NOT NULL,
    tenor VARCHAR NOT NULL,
    tenor_years DOUBLE NOT NULL,
    value DOUBLE,
    PRIMARY KEY (curve_id, date, tenor)
);
CREATE TABLE IF NOT EXISTS company_info (
    ticker VARCHAR PRIMARY KEY,
    payload JSON,
    fetched_at TIMESTAMPTZ
);
CREATE TABLE IF NOT EXISTS fundamentals (
    ticker VARCHAR NOT NULL,
    statement VARCHAR NOT NULL,     -- income | balance | cashflow
    freq VARCHAR NOT NULL,          -- annual | quarterly
    period_end DATE NOT NULL,
    item VARCHAR NOT NULL,
    value DOUBLE,
    fetched_at TIMESTAMPTZ,
    PRIMARY KEY (ticker, statement, freq, period_end, item)
);
CREATE TABLE IF NOT EXISTS news (
    id VARCHAR PRIMARY KEY,
    title VARCHAR, link VARCHAR, source VARCHAR, feed VARCHAR,
    published TIMESTAMPTZ, summary VARCHAR,
    category VARCHAR, region VARCHAR, tags VARCHAR,
    fetched_at TIMESTAMPTZ
);
CREATE TABLE IF NOT EXISTS calendar_events (
    id VARCHAR PRIMARY KEY,
    event_date DATE, event_time VARCHAR, tz VARCHAR,
    country VARCHAR, event VARCHAR, category VARCHAR, importance VARCHAR,
    actual VARCHAR, previous VARCHAR, consensus VARCHAR,
    source VARCHAR, url VARCHAR, fetched_at TIMESTAMPTZ
);
CREATE TABLE IF NOT EXISTS series_meta (
    series_key VARCHAR PRIMARY KEY,   -- e.g. 'px:SPX', 'econ:US_CPI', 'curve:UST'
    kind VARCHAR, provider VARCHAR,
    first_obs DATE, last_obs DATE, n_obs BIGINT,
    last_attempt TIMESTAMPTZ, last_success TIMESTAMPTZ,
    status VARCHAR, message VARCHAR
);
CREATE TABLE IF NOT EXISTS update_log (
    ts TIMESTAMPTZ DEFAULT now(),
    series_key VARCHAR, provider VARCHAR, action VARCHAR,
    rows_written BIGINT, duration_ms DOUBLE, status VARCHAR, message VARCHAR
);
CREATE TABLE IF NOT EXISTS briefings (
    asset VARCHAR PRIMARY KEY,
    text VARCHAR, sources VARCHAR, as_of VARCHAR, method VARCHAR,
    generated_at TIMESTAMPTZ, fingerprint VARCHAR
);
CREATE TABLE IF NOT EXISTS schema_info (version INTEGER);
"""


# ============================================================================
# 2. CONNECTION, QUERIES AND SAFE WRITES
# ============================================================================

# Lock held during every write. RLock = re-entrant: a thread that already holds it may take it
# again (write_cursor inside execute) without blocking itself.
_WRITE_LOCK = threading.RLock()
# The one connection of this process (opened lazily by get_connection).
_CONN: duckdb.DuckDBPyConnection | None = None
# A Lock lets only one thread at a time run the code inside `with _CONN_LOCK:`.
_CONN_LOCK = threading.Lock()


def _connect(path: Path) -> duckdb.DuckDBPyConnection:
    """Open (or create) the database file and make sure every table exists (``CREATE TABLE IF NOT EXISTS``)."""
    # The data/ folder must exist before DuckDB can create the file inside it.
    ensure_dirs()
    # Opens the file, or creates an empty database if it does not exist yet.
    conn = duckdb.connect(str(path))
    # Create any missing table.
    conn.execute(SCHEMA_SQL)
    # Brand-new database: record the schema version.
    if conn.execute("SELECT count(*) FROM schema_info").fetchone()[0] == 0:
        # "?" is a placeholder: DuckDB inserts the value safely (never pasted into the SQL text).
        conn.execute("INSERT INTO schema_info VALUES (?)", [SCHEMA_VERSION])
    # Write a line in the log; %s is replaced by the path.
    log.info("DuckDB opened at %s", path)
    return conn


def get_connection(path: Path | None = None) -> duckdb.DuckDBPyConnection:
    """Return the single DuckDB connection of this process, opening it on first use."""
    # `global` lets this function replace the module-level variable _CONN (not a local copy).
    global _CONN
    # Two threads starting at the same time must not open two connections.
    with _CONN_LOCK:
        # First call: no connection yet, so open it. Later calls reuse the same one.
        if _CONN is None:
            # `path or SETTINGS.db_path`: use the given path, or the default one if none was given.
            _CONN = _connect(path or SETTINGS.db_path)
        return _CONN


def reset_connection_for_tests(path: Path) -> duckdb.DuckDBPyConnection:
    """Point the module at a fresh database file (used by the automated tests only)."""
    # Same `global` mechanism as in get_connection.
    global _CONN
    with _CONN_LOCK:
        # Close the previous database before switching to the test file.
        if _CONN is not None:
            _CONN.close()
        _CONN = _connect(path)
        return _CONN


def query_df(sql: str, params: list | tuple | None = None) -> pd.DataFrame:
    """Run a read-only SQL query and return the result as a pandas DataFrame.

    Each call uses its own cursor (a lightweight handle on the shared connection), which makes concurrent reads
    from different threads safe. Values must be passed in ``params`` and referenced as ``?`` in the SQL.
    """
    # A cursor per call: threads can read at the same time without interfering.
    cur = get_connection().cursor()
    try:
        # Run the query with its "?" parameters and convert the result to a pandas DataFrame.
        return cur.execute(sql, params or []).df()
    # Always release the cursor, even if the query failed.
    finally:
        # Release the cursor (frees memory on the database side).
        cur.close()


def execute(sql: str, params: list | tuple | None = None) -> None:
    """Run one write statement (DELETE, INSERT ...) while holding the global write lock."""
    # Take the write lock: other threads that want to write wait here until we are done.
    with _WRITE_LOCK:
        # A new cursor on the shared connection.
        cur = get_connection().cursor()
        try:
            # Run the statement; `params or []` passes an empty list when there are no parameters.
            cur.execute(sql, params or [])
        finally:
            # Always release the cursor, even if the statement failed.
            cur.close()


@contextmanager
def write_cursor() -> Iterator[duckdb.DuckDBPyConnection]:
    """Context manager for multi-statement writes: holds the write lock and wraps everything in a transaction.

    Used as ``with write_cursor() as cur: ...``. If any statement fails, ROLLBACK undoes the partial writes, so
    the database is never left half-updated. ``@contextmanager`` turns this generator into a with-block helper.
    """
    # Hold the write lock for the whole transaction.
    with _WRITE_LOCK:
        cur = get_connection().cursor()
        try:
            # Everything after this line is applied all together or not at all.
            cur.execute("BEGIN TRANSACTION")
            # Hand the cursor to the code inside the `with` block; execution resumes here when it ends.
            yield cur
            # Everything went well: make the writes permanent.
            cur.execute("COMMIT")
        except Exception:
            # An error happened in the block: cancel every write of this transaction, then re-raise.
            cur.execute("ROLLBACK")
            # `raise` alone re-throws the same error so that the caller knows the write failed.
            raise
        finally:
            cur.close()


def upsert_df(table: str, df: pd.DataFrame, columns: list[str]) -> int:
    """Insert-or-replace the rows of a DataFrame into ``table`` and return the number of rows.

    The DataFrame is registered as a virtual table ("_incoming") that DuckDB reads directly from memory; a
    single set-based INSERT OR REPLACE statement then writes everything - much faster than inserting rows one
    by one. Rows whose primary key already exists are replaced (this is how provider corrections are absorbed).
    Only table names from _ALLOWED_TABLES are accepted, because a table name cannot be passed as a parameter.
    """
    # Nothing to write.
    if df is None or df.empty:
        return 0
    # The table name is inserted into the SQL text, so only known names are allowed.
    if table not in _ALLOWED_TABLES:
        # {table!r} prints the name with quotes, e.g. Unknown table 'pricez'.
        raise ValueError(f"Unknown table {table!r}")
    # Keep only the table's columns, in the table's order.
    frame = df[columns].copy()
    # "col1, col2, col3": the column list used twice in the SQL below.
    col_list = ", ".join(columns)
    # `with write_cursor() as cur:` = lock + transaction; committed automatically at the end of the block.
    with write_cursor() as cur:
        # Expose the DataFrame to SQL under the name _incoming (no copy, read from memory).
        cur.register("_incoming", frame)
        # One statement writes all rows; a row with an existing primary key replaces the old one.
        cur.execute(f"INSERT OR REPLACE INTO {table} ({col_list}) SELECT {col_list} FROM _incoming")
        # Remove the temporary name _incoming.
        cur.unregister("_incoming")
    return len(frame)


# Tables that upsert_df may write to (a table name cannot be a SQL parameter, so it is whitelisted).
_ALLOWED_TABLES = {
    "prices_daily",
    "econ_obs",
    "curve_points",
    "company_info",
    "fundamentals",
    "news",
    "calendar_events",
    "series_meta",
}


# ============================================================================
# 3. DATASET BOOKKEEPING (SERIES_META, UPDATE_LOG)
# ============================================================================

def utcnow() -> datetime:
    """Current time in UTC (all stored timestamps are UTC)."""
    return datetime.now(timezone.utc)


def get_meta(keys: Sequence[str] | None = None) -> pd.DataFrame:
    """Bookkeeping rows of ``series_meta`` for the given keys ("px:SPX", "econ:US_CPI", "curve:UST" ...)."""
    # No keys given: return the bookkeeping of every dataset.
    if keys is None:
        return query_df("SELECT * FROM series_meta ORDER BY series_key")
    # An empty list of keys: return an empty table (SQL "IN ()" would be invalid).
    if not keys:
        return pd.DataFrame()
    # "?,?,?" - one parameter marker per key, so the keys are never pasted into the SQL.
    placeholders = ",".join("?" * len(keys))
    return query_df(f"SELECT * FROM series_meta WHERE series_key IN ({placeholders})", list(keys))


def record_attempt(
    series_key: str,
    kind: str,
    provider: str,
    *,
    success: bool,
    message: str = "",
    rows: int = 0,
    duration_ms: float = 0.0,
    action: str = "update",
    stats_table: str | None = None,
    stats_key_col: str | None = None,
    stats_key: str | None = None,
    stats_date_col: str = "date",
) -> None:
    """Record the outcome of one download attempt in ``series_meta`` and ``update_log``.

    On success, the first/last observation dates and the number of rows are recomputed from the data table
    itself, so the bookkeeping can never drift from what is really stored. ``last_success`` is what the
    freshness checks in data_updates.py compare with the freshness policy.
    """
    # Same timestamp for every field written by this call.
    now = utcnow()
    # Statistics are left empty unless the download succeeded (computed just below).
    first_obs = last_obs = None
    n_obs = None
    # After a successful download, recompute first/last date and row count from the data table.
    if success and stats_table and stats_key_col and stats_key is not None:
        # One SQL query: first date, last date and number of rows of this dataset in its data table.
        stats = query_df(
            f"SELECT min({stats_date_col})::DATE AS f, max({stats_date_col})::DATE AS l, count(*) AS n "
            f"FROM {stats_table} WHERE {stats_key_col} = ?",
            [stats_key],
        )
        # Read the three numbers from the single row of the result.
        if not stats.empty:
            first_obs, last_obs, n_obs = stats.iloc[0]["f"], stats.iloc[0]["l"], int(stats.iloc[0]["n"])
    # All the bookkeeping writes below happen in one transaction.
    with write_cursor() as cur:
        # Is there already a bookkeeping row for this dataset?
        existing = cur.execute("SELECT * FROM series_meta WHERE series_key = ?", [series_key]).fetchone()
        # First time: create the row (last_success stays empty if the first attempt failed).
        if existing is None:
            # INSERT: 10 values in the column order of series_meta.
            cur.execute(
                "INSERT INTO series_meta VALUES (?,?,?,?,?,?,?,?,?,?)",
                [
                    series_key, kind, provider, _d(first_obs), _d(last_obs), n_obs,
                    now, now if success else None, "ok" if success else "error", message[:500],
                ],
            )
        # Success: refresh the statistics and the success time. coalesce(new, old) keeps the old value
        # when the new one is missing.
        elif success:
            # UPDATE after a success.
            cur.execute(
                "UPDATE series_meta SET kind=?, provider=?, first_obs=coalesce(?, first_obs), "
                "last_obs=coalesce(?, last_obs), n_obs=coalesce(?, n_obs), last_attempt=?, last_success=?, "
                "status='ok', message=? WHERE series_key=?",
                [kind, provider, _d(first_obs), _d(last_obs), n_obs, now, now, message[:500], series_key],
            )
        # Failure: keep last_success (the stored data are still valid) and record the error message.
        else:
            # UPDATE after a failure: only the attempt time, status and message change.
            cur.execute(
                "UPDATE series_meta SET last_attempt=?, status='error', message=? WHERE series_key=?",
                [now, message[:500], series_key],
            )
        # Append one line to the audit log.
        cur.execute(
            # Every attempt, successful or not, is appended to the audit trail.
            "INSERT INTO update_log (ts, series_key, provider, action, rows_written, duration_ms, status, message) "
            "VALUES (?,?,?,?,?,?,?,?)",
            [now, series_key, provider, action, rows, duration_ms, "ok" if success else "error", message[:500]],
        )


def _d(value: object) -> date | None:
    """Convert a value to a Python date, or None if it is missing."""
    # None, NaN and pandas NaT all mean "no date".
    if value is None or (isinstance(value, float) and np.isnan(value)) or pd.isna(value):
        return None
    return pd.Timestamp(value).date()


# ============================================================================
# 4. DAILY PRICES
# ============================================================================

PRICE_COLUMNS = ["instrument_id", "date", "open", "high", "low", "close", "adj_close", "volume"]


def upsert_prices(df: pd.DataFrame) -> int:
    """Store daily bars (long format: one row per instrument and date)."""
    return upsert_df("prices_daily", df, PRICE_COLUMNS)


def read_prices(ids: Sequence[str], start: date | None = None, field: str | None = None) -> pd.DataFrame:
    """Read daily bars for several instruments in "long" format (columns: instrument_id, date, fields).

    ``field`` restricts the query to one column (e.g. "close") - less data to read. It is checked against a
    fixed list because column names cannot be passed as SQL parameters.
    """
    # No ids: return an empty table with the right columns.
    if not ids:
        return pd.DataFrame(columns=PRICE_COLUMNS)
    # Read one column only when `field` is given (less data to transfer).
    cols = "instrument_id, date, " + (field if field else "open, high, low, close, adj_close, volume")
    # Column names go into the SQL text: only the six known ones are allowed.
    if field and field not in {"open", "high", "low", "close", "adj_close", "volume"}:
        # Unknown column name: stop with an error (protects the SQL text).
        raise ValueError(field)
    # "?,?,?" - one placeholder per id.
    placeholders = ",".join("?" * len(ids))
    # f-string: {cols} and {placeholders} are inserted into the SQL text (both built by us, never from users).
    sql = f"SELECT {cols} FROM prices_daily WHERE instrument_id IN ({placeholders})"
    # The ids themselves are passed as parameters.
    params: list = list(ids)
    # Optional lower date bound, passed as a parameter.
    if start is not None:
        # Optional date filter.
        sql += " AND date >= ?"
        params.append(start)
    # Sorted by instrument then date, so each series comes out in chronological order.
    sql += " ORDER BY instrument_id, date"
    return query_df(sql, params)


def last_price_dates(ids: Sequence[str]) -> dict[str, date]:
    """Latest stored date per instrument, in one GROUP BY query: {instrument_id: date}."""
    # No ids: empty result.
    if not ids:
        return {}
    # One placeholder per id.
    placeholders = ",".join("?" * len(ids))
    # max(date) per instrument, computed by the database in one query.
    df = query_df(
        # GROUP BY: one row per instrument with its latest date, computed by the database.
        f"SELECT instrument_id, max(date) AS d FROM prices_daily WHERE instrument_id IN ({placeholders}) "
        "GROUP BY instrument_id",
        list(ids),
    )
    return {r.instrument_id: pd.Timestamp(r.d).date() for r in df.itertuples()}


def read_overlap(instrument_id: str, start: date) -> pd.DataFrame:
    """Stored closes from ``start`` onwards; compared with a new download to detect corporate actions."""
    return query_df(
        "SELECT date, close, adj_close FROM prices_daily WHERE instrument_id = ? AND date >= ? ORDER BY date",
        [instrument_id, start],
    )


def delete_econ_series(series_id: str) -> None:
    """Delete one economic series and its revision log (used when its data source changes)."""
    # Remove every stored observation and logged revision of this series.
    execute("DELETE FROM econ_obs WHERE series_id = ?", [series_id])
    execute("DELETE FROM econ_revisions WHERE series_id = ?", [series_id])


def delete_series(instrument_id: str) -> None:
    """Delete one instrument's price history (before a full re-download after a split/dividend adjustment)."""
    # Remove every stored price of this instrument.
    execute("DELETE FROM prices_daily WHERE instrument_id = ?", [instrument_id])


# ============================================================================
# 5. ECONOMIC SERIES AND YIELD CURVES
# ============================================================================

def upsert_econ(series_id: str, s: pd.Series) -> tuple[int, int]:
    """Store an economic series and log the observations that were revised by the publisher.

    Statistical agencies often revise past figures (GDP, payrolls ...). Before writing, the new values are
    compared with the stored ones on the same dates; changed values are written to ``econ_revisions``.
    Returns (rows written, number of revisions).
    """
    # Ignore missing values.
    s = s.dropna()
    # Nothing to store: 0 rows written, 0 revisions.
    if s.empty:
        return 0, 0
    # Long format expected by the econ_obs table: series id, date, value.
    new = pd.DataFrame({"series_id": series_id, "date": pd.to_datetime(s.index).date, "value": s.values.astype(float)})
    # Values already stored for the same period, to detect revisions.
    old = query_df(
        "SELECT date, value FROM econ_obs WHERE series_id = ? AND date >= ?", [series_id, new["date"].min()]
    )
    # Number of revised values found (0 if nothing was stored before).
    n_rev = 0
    # Compare only if old values exist for these dates.
    if not old.empty:
        # Same date type on both sides, so that the merge matches the rows.
        old["date"] = pd.to_datetime(old["date"]).dt.date
        # Put the new and old value of each date side by side.
        merged = new.merge(old, on="date", suffixes=("", "_old"))
        # A revision = a difference larger than a tiny relative tolerance (avoids flagging rounding noise).
        changed = merged[(merged["value"] - merged["value_old"]).abs() > 1e-9 * (1 + merged["value_old"].abs())]
        # Number of revised observations.
        n_rev = len(changed)
        # At least one revision: log them all in one transaction.
        if n_rev:
            with write_cursor() as cur:
                # Log each revision: series, date, old value, new value (detected_at is filled automatically).
                cur.executemany(
                    "INSERT INTO econ_revisions (series_id, date, old_value, new_value) VALUES (?,?,?,?)",
                    [[series_id, r.date, r.value_old, r.value] for r in changed.itertuples()],
                )
    # Then store the new values (replacing the revised ones).
    upsert_df("econ_obs", new, ["series_id", "date", "value"])
    return len(new), n_rev


def read_econ(series_ids: Sequence[str], start: date | None = None) -> pd.DataFrame:
    """Read economic observations (long format: series_id, date, value)."""
    # No ids: empty table with the expected columns.
    if not series_ids:
        return pd.DataFrame(columns=["series_id", "date", "value"])
    # Build "SELECT ... WHERE series_id IN (?,?,...)" with one placeholder per id.
    placeholders = ",".join("?" * len(series_ids))
    sql = f"SELECT series_id, date, value FROM econ_obs WHERE series_id IN ({placeholders})"
    params: list = list(series_ids)
    # Optional lower date bound.
    if start is not None:
        sql += " AND date >= ?"
        params.append(start)
    return query_df(sql + " ORDER BY series_id, date", params)


def econ_revisions(series_id: str | None = None, limit: int = 200) -> pd.DataFrame:
    """Most recent logged revisions (all series or one series)."""
    # One series or all of them, newest revisions first.
    if series_id:
        return query_df(
            "SELECT * FROM econ_revisions WHERE series_id = ? ORDER BY detected_at DESC LIMIT ?", [series_id, limit]
        )
    return query_df("SELECT * FROM econ_revisions ORDER BY detected_at DESC LIMIT ?", [limit])


def upsert_curve(df: pd.DataFrame) -> int:
    """Store yield-curve points (curve_id, date, tenor, tenor_years, value)."""
    return upsert_df("curve_points", df, ["curve_id", "date", "tenor", "tenor_years", "value"])


def read_curve(curve_id: str, start: date | None = None) -> pd.DataFrame:
    """All stored points of one curve, ordered by date and maturity."""
    # Every point of one curve, optionally from a start date.
    sql = "SELECT date, tenor, tenor_years, value FROM curve_points WHERE curve_id = ?"
    params: list = [curve_id]
    if start is not None:
        sql += " AND date >= ?"
        params.append(start)
    return query_df(sql + " ORDER BY date, tenor_years", params)


def econ_last_dates(series_ids: Sequence[str]) -> dict[str, date]:
    """Latest stored observation date per economic series, in one query."""
    # No ids: empty result.
    if not series_ids:
        return {}
    # `ph` = placeholders "?,?,?".
    ph = ",".join("?" * len(series_ids))
    # Latest date per series, computed by the database.
    df = query_df(f"SELECT series_id, max(date) AS d FROM econ_obs WHERE series_id IN ({ph}) GROUP BY series_id", list(series_ids))
    # itertuples() gives one lightweight object per row; empty series are skipped.
    return {r.series_id: pd.Timestamp(r.d).date() for r in df.itertuples() if pd.notna(r.d)}


def curve_last_dates(curve_ids: Sequence[str]) -> dict[str, date]:
    """Latest stored date per yield curve, in one query."""
    # Same as econ_last_dates, for yield curves.
    if not curve_ids:
        return {}
    ph = ",".join("?" * len(curve_ids))
    df = query_df(f"SELECT curve_id, max(date) AS d FROM curve_points WHERE curve_id IN ({ph}) GROUP BY curve_id", list(curve_ids))
    return {r.curve_id: pd.Timestamp(r.d).date() for r in df.itertuples() if pd.notna(r.d)}


# ============================================================================
# 6. COMPANY DATA (SINGLE STOCK PAGE)
# ============================================================================

def save_company_info(ticker: str, payload: dict) -> None:
    """Store a Yahoo company profile as JSON (only JSON-compatible values are kept)."""
    # Drop values JSON cannot represent (e.g. pandas objects) before saving.
    clean = {k: v for k, v in payload.items() if _jsonable(v)}
    # INSERT OR REPLACE: a newer profile replaces the old one (ticker is the primary key).
    with write_cursor() as cur:
        cur.execute(
            "INSERT OR REPLACE INTO company_info VALUES (?,?,?)", [ticker, json.dumps(clean, default=str), utcnow()]
        )


def _jsonable(v: object) -> bool:
    """True if a value can be written as JSON."""
    return isinstance(v, (str, int, float, bool, type(None), list, dict))


def load_company_info(ticker: str) -> tuple[dict, datetime | None]:
    """Stored profile of one company and when it was downloaded."""
    # Stored profile and download time of one company.
    df = query_df("SELECT payload, fetched_at FROM company_info WHERE ticker = ?", [ticker])
    # Never downloaded: empty profile, no date.
    if df.empty:
        return {}, None
    # JSON text back to a Python dict, plus the download time.
    return json.loads(df.iloc[0]["payload"]), pd.Timestamp(df.iloc[0]["fetched_at"]).to_pydatetime()


def load_company_infos(tickers: Sequence[str]) -> dict[str, dict]:
    """Stored profiles of many companies at once: {ticker: profile}."""
    # No tickers: empty result.
    if not tickers:
        return {}
    # One placeholder per ticker, then one query for all of them.
    placeholders = ",".join("?" * len(tickers))
    # json.loads below turns each stored JSON text back into a Python dictionary.
    df = query_df(f"SELECT ticker, payload FROM company_info WHERE ticker IN ({placeholders})", list(tickers))
    return {r.ticker: json.loads(r.payload) for r in df.itertuples()}


def save_fundamentals(df: pd.DataFrame) -> int:
    """Store financial statement items (long format)."""
    return upsert_df(
        "fundamentals", df, ["ticker", "statement", "freq", "period_end", "item", "value", "fetched_at"]
    )


def load_fundamentals(ticker: str) -> pd.DataFrame:
    """Stored financial statement items of one company."""
    return query_df(
        "SELECT statement, freq, period_end, item, value, fetched_at FROM fundamentals WHERE ticker = ?", [ticker]
    )


# ============================================================================
# 7. NEWS AND CALENDAR
# ============================================================================

NEWS_COLUMNS = ["id", "title", "link", "source", "feed", "published", "summary", "category", "region", "tags", "fetched_at"]


def save_news(df: pd.DataFrame) -> int:
    """Store headlines (duplicates are replaced thanks to the id primary key)."""
    return upsert_df("news", df, NEWS_COLUMNS)


def load_news(limit: int = 1000, since: datetime | None = None) -> pd.DataFrame:
    """Most recent headlines, newest first."""
    # Build the query step by step: optional filter, then order and limit.
    sql = "SELECT * FROM news"
    params: list = []
    # Only headlines published after `since`, if given.
    if since is not None:
        sql += " WHERE published >= ?"
        params.append(since)
    # Newest first; headlines without a publication time go last.
    return query_df(sql + " ORDER BY published DESC NULLS LAST LIMIT ?", params + [limit])


# Column order of the calendar_events table (used by save_calendar).
CAL_COLUMNS = [
    "id", "event_date", "event_time", "tz", "country", "event", "category", "importance",
    "actual", "previous", "consensus", "source", "url", "fetched_at",
]


def save_calendar(df: pd.DataFrame) -> int:
    """Store calendar events."""
    return upsert_df("calendar_events", df, CAL_COLUMNS)


def load_calendar(start: date | None = None, end: date | None = None) -> pd.DataFrame:
    """Calendar events between two dates (inclusive), ordered by date and time."""
    # "WHERE 1=1" is always true: it lets the optional conditions below all start with "AND".
    sql = "SELECT * FROM calendar_events WHERE 1=1"
    # Parameters added as the optional filters are appended.
    params: list = []
    # Optional start and end dates (inclusive).
    if start:
        sql += " AND event_date >= ?"
        params.append(start)
    if end:
        sql += " AND event_date <= ?"
        params.append(end)
    return query_df(sql + " ORDER BY event_date, event_time", params)


# ============================================================================
# 8. MARKET BRIEFINGS CACHE
# ============================================================================

def save_briefing(asset: str, text: str, sources: list[str], asof: str, method: str, fingerprint: str) -> None:
    """Store (or replace) the briefing paragraph of one page with its sources and input fingerprint."""
    # Store the briefing text, its sources (as JSON text), dates, method and input fingerprint.
    execute("INSERT OR REPLACE INTO briefings VALUES (?,?,?,?,?,?,?)",
               [asset, text, json.dumps(sources), asof, method, utcnow(), fingerprint])


def load_briefing(asset: str) -> dict | None:
    """Stored briefing of one page, or None."""
    # Stored briefing of this page.
    df = query_df("SELECT * FROM briefings WHERE asset = ?", [asset])
    # None means "no briefing stored yet".
    if df.empty:
        return None
    # First (and only) row as a dictionary {column: value}.
    r = df.iloc[0].to_dict()
    # Sources are stored as a JSON list in a text column.
    r["sources"] = json.loads(r["sources"] or "[]")
    # Rename the column as_of -> asof (pop removes the old key and returns its value).
    r["asof"] = r.pop("as_of")
    return r


# ============================================================================
# 9. DATA VERSION (CACHE KEY FOR THE WHOLE APP)
# ============================================================================

def data_version() -> str:
    """Fingerprint of the stored data: the latest successful update time and the number of datasets.

    It changes whenever a download writes new data. market_data.py passes it as an extra argument to every
    cached read: when it changes, Streamlit's cache sees new arguments and recomputes - so pages always show the
    latest data without ever clearing the cache by hand.
    """
    # Latest successful download time + number of datasets: changes whenever new data are stored.
    df = query_df("SELECT max(last_success) AS m, count(*) AS n FROM series_meta")
    return f"{df.iloc[0]['m']}|{df.iloc[0]['n']}"
