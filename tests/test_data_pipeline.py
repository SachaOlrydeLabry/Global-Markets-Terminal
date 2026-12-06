"""Database, incremental update, duplicate prevention, revisions, provider failure isolation.

The Yahoo/FRED providers are monkeypatched with SYNTHETIC frames: these tests verify the
pipeline logic, not market data.
"""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from terminal.data_sources import ProviderError


def _bars(start, n, base=100.0, adj_factor=1.0):
    idx = pd.bdate_range(start, periods=n)
    close = base + np.arange(n, dtype=float)
    return pd.DataFrame({"open": close, "high": close + 1, "low": close - 1, "close": close,
                         "adj_close": close * adj_factor, "volume": 1000.0}, index=pd.DatetimeIndex(idx, name="date"))


def test_upsert_prevents_duplicates(tmp_db):
    from terminal import storage

    df = _bars("2026-01-01", 5).reset_index()
    df["instrument_id"] = "SPX"
    df["date"] = df["date"].dt.date
    storage.upsert_prices(df)
    storage.upsert_prices(df)  # same rows again
    out = storage.read_prices(["SPX"])
    assert len(out) == 5
    df.loc[4, "close"] = 999.0  # provider correction
    storage.upsert_prices(df)
    assert storage.read_prices(["SPX"])["close"].iloc[-1] == 999.0


def test_incremental_update_requests_only_overlap(tmp_db, monkeypatch):
    from terminal import data_updates, storage

    calls = []

    def fake_download(symbols, start=None, period=None):
        calls.append(start)
        if start is None:
            return {s: _bars("2026-01-01", 20) for s in symbols}
        return {s: _bars("2026-01-01", 25).loc[pd.Timestamp(start):] for s in symbols}

    monkeypatch.setattr(data_updates.data_sources, "download_daily", fake_download)
    data_updates.sync_prices(["SPX"], force=True)
    assert calls[-1] is None and len(storage.read_prices(["SPX"])) == 20
    data_updates.sync_prices(["SPX"], force=True)
    assert calls[-1] is not None and calls[-1] < date(2026, 1, 28)  # overlap start, not full history
    assert len(storage.read_prices(["SPX"])) == 25
    meta = storage.get_meta(["px:SPX"])
    assert int(meta.iloc[0]["n_obs"]) == 25


def test_fresh_series_not_redownloaded(tmp_db, monkeypatch):
    from terminal import data_updates

    n = {"calls": 0}

    def fake(symbols, start=None, period=None):
        n["calls"] += 1
        return {s: _bars("2026-01-01", 10) for s in symbols}

    monkeypatch.setattr(data_updates.data_sources, "download_daily", fake)
    data_updates.sync_prices(["SPX"])
    data_updates.sync_prices(["SPX"])  # within freshness policy -> no request
    assert n["calls"] == 1


def test_corporate_action_triggers_full_reload(tmp_db, monkeypatch):
    from terminal import data_updates, storage

    state = {"factor": 1.0, "starts": []}

    def fake(symbols, start=None, period=None):
        state["starts"].append(start)
        b = _bars("2026-01-01", 30, adj_factor=state["factor"])
        return {s: (b.loc[pd.Timestamp(start):] if start else b) for s in symbols}

    monkeypatch.setattr(data_updates.data_sources, "download_daily", fake)
    data_updates.sync_prices(["EQ:TEST"], force=True)
    state["factor"] = 0.98  # dividend re-adjusts the whole adj_close history
    data_updates.sync_prices(["EQ:TEST"], force=True)
    assert state["starts"][-1] is None  # full reload issued
    stored = storage.read_prices(["EQ:TEST"])
    assert stored["adj_close"].iloc[0] == pytest.approx(100 * 0.98)


def test_provider_failure_isolated(tmp_db, monkeypatch):
    from terminal import data_updates, storage

    def boom(symbols, start=None, period=None):
        raise ProviderError("network down")

    monkeypatch.setattr(data_updates.data_sources, "download_daily", boom)
    res = data_updates.sync_prices(["SPX"], force=True)
    assert res["SPX"].startswith("error")
    meta = storage.get_meta(["px:SPX"])
    assert meta.iloc[0]["status"] == "error"


def test_missing_symbol_recorded(tmp_db, monkeypatch):
    from terminal import data_updates

    monkeypatch.setattr(data_updates.data_sources, "download_daily", lambda symbols, start=None, period=None: {})
    res = data_updates.sync_prices(["SPX"], force=True)
    assert "no data" in res["SPX"]


def test_econ_revisions_logged(tmp_db, monkeypatch):
    from terminal import data_updates, storage

    idx = pd.date_range("2025-01-01", periods=6, freq="MS")
    vals = {"v": [1.0, 2, 3, 4, 5, 6]}
    monkeypatch.setattr(data_updates.data_sources, "fred_series",
                        lambda codes, start=None: {c: pd.Series(vals["v"], idx, dtype=float) for c in codes})
    data_updates.sync_econ(["US_UNRATE"], force=True)
    vals["v"] = [1.0, 2, 3, 4, 5.5, 6]  # revision of one observation
    out = data_updates.sync_econ(["US_UNRATE"], force=True)
    assert "1 revisions" in out["US_UNRATE"]
    assert len(storage.econ_revisions("US_UNRATE")) == 1
    assert len(storage.read_econ(["US_UNRATE"])) == 6


def test_quality_flags_but_keeps_extreme_moves():
    from terminal.data_updates import validate_bars

    b = _bars("2026-01-01", 5)
    b.iloc[3, b.columns.get_loc("close")] = 50.0  # -50% move (kept, flagged)
    b.iloc[4, b.columns.get_loc("close")] = -1.0  # impossible price (dropped)
    clean, issues = validate_bars("px:X", b, "index")
    assert len(clean) == 4
    kinds = {i[2] for i in issues}
    assert "abnormal_move" in kinds and "non_positive_price" in kinds


def test_staleness():
    from terminal.data_updates import staleness

    assert staleness(date(2026, 11, 30), "D", date(2026, 12, 1)) == "fresh"
    assert staleness(date(2026, 9, 1), "M", date(2026, 10, 20)) == "fresh"
    assert staleness(None, "D") == "missing"


def test_sql_injection_safe(tmp_db):
    from terminal import storage

    evil = "x'); DROP TABLE prices_daily; --"
    storage.save_briefing(evil, "text", ["src"], "01 Dec 2026", "rule-based", "fp")
    assert storage.load_briefing(evil)["text"] == "text"   # stored as plain data (parameterised query)
    assert storage.read_prices(["SPX"]).empty               # the table still exists


def test_registry_integrity():
    from terminal.catalog import CURVES, ECON_SERIES, INSTRUMENTS

    assert len({i.symbol for i in INSTRUMENTS.values()}) == len(INSTRUMENTS)
    for inst in INSTRUMENTS.values():
        assert inst.currency and inst.units and inst.asset_class
        if inst.is_proxy:
            assert inst.proxy_for, inst.id
    for s in ECON_SERIES.values():
        assert s.units and s.frequency in {"D", "W", "M", "Q"}
    assert "UST" in CURVES


def test_rss_sanitize_and_dedup():
    from terminal.data_sources import news_id, sanitize

    assert sanitize("<b>Hello</b> &amp; <script>alert(1)</script>world") == "Hello & alert(1) world"
    assert news_id("https://x.com/a?utm=1", "t") == news_id("https://x.com/a", "other")


def test_sdmx_period_parsing():
    from terminal.data_sources import _parse_period

    out = _parse_period(pd.Series(["2026-11-30", "2026-11", "2026-Q3", "2026-W45"]))
    assert list(out.date) == [date(2026, 11, 30), date(2026, 11, 1), date(2026, 7, 1), date(2026, 11, 6)]


def test_fred_batch_isolates_invalid_code(monkeypatch):
    from terminal import data_sources

    def fake(codes, start):
        if "BAD" in codes:
            raise ProviderError("fred HTTP 404 for url")
        return {c: pd.Series([1.0], index=pd.to_datetime(["2026-01-01"])) for c in codes}

    monkeypatch.setattr(data_sources, "_fred_csv", fake)
    # Keyless mode (CSV export), whatever key the local .env file may hold.
    monkeypatch.setattr(data_sources, "fred_key", lambda: "")

    out = data_sources.fred_series(["A", "BAD", "C"])
    assert set(out) == {"A", "C"}


def test_fred_api_parses_and_isolates_invalid_code(monkeypatch):
    """API mode (with a key): "." = missing value dropped; an invalid id does not take down the others."""
    from terminal import data_sources

    class FakeResponse:
        def json(self):
            return {"observations": [{"date": "2026-01-01", "value": "1.5"}, {"date": "2026-02-01", "value": "."}]}

    def fake_get(url, provider, params=None, **kw):
        if params["series_id"] == "BAD":
            raise ProviderError("fred HTTP 400 for url")
        return FakeResponse()

    monkeypatch.setattr(data_sources, "get", fake_get)
    monkeypatch.setattr(data_sources, "fred_key", lambda: "TEST")

    out = data_sources.fred_series(["A", "BAD", "C"])
    assert set(out) == {"A", "C"} and out["A"].tolist() == [1.5]


def test_api_key_is_redacted_from_errors():
    from terminal.data_sources import _redact

    assert _redact("GET /x?api_key=SECRET123&id=1", {"api_key": "SECRET123"}) == "GET /x?api_key=***&id=1"


def test_fred_website_outage_does_not_block_fred_api(monkeypatch):
    # Production incident: FRED's website (calendar page) ignored cloud servers, its circuit breaker was shared with
    # the official API under the name "fred", and every US series went N/A. The website now has its own breaker.
    import time

    from terminal import data_sources

    calls = []

    class Resp:
        status_code = 200

        def json(self):
            return {"release_dates": [{"date": "2026-12-10"}]}

    def fake_session_get(url, **kwargs):
        calls.append(url)
        return Resp()

    monkeypatch.setattr(data_sources, "fred_key", lambda: "TEST")
    monkeypatch.setattr(data_sources.session(), "get", fake_session_get)
    # The website is switched off by its breaker...
    monkeypatch.setitem(data_sources._down_until, "fred_web", time.monotonic() + 600)
    # ...but the release calendar still comes from the API.
    out = data_sources.fred_release_schedule(10, date(2026, 12, 6), date(2027, 3, 6))
    assert out == [(date(2026, 12, 10), "")]
    assert calls and "api.stlouisfed.org" in calls[0]


def test_house_date_format():
    from terminal.config import dates_to_str, fmt_date, fmt_datetime

    assert fmt_date(date(2026, 12, 1)) == "01 Dec 2026"
    assert fmt_date(pd.Timestamp("2026-03-05 14:00")) == "05 Mar 2026"
    assert fmt_date(None) == "N/A" and fmt_date(float("nan")) == "N/A"
    assert fmt_datetime(pd.Timestamp("2026-12-01 17:29", tz="Europe/Zurich")) == "01 Dec 2026 16:29 UTC"
    df = dates_to_str(pd.DataFrame({"d": [date(2026, 1, 2), None], "x": [1, 2]}), ["d"])
    assert df["d"].tolist() == ["02 Jan 2026", "N/A"]


def test_briefing_cache_regenerates_only_on_change(tmp_db, monkeypatch):
    from terminal import briefings

    calls = {"n": 0}

    def gen():
        calls["n"] += 1
        return ["The **dollar strengthened** (synthetic).", "*Consistent with rates* (synthetic).", "Next catalyst: test."], "01 Dec 2026"

    monkeypatch.setitem(briefings.GENERATORS, "fx", gen)
    fp = {"v": "a"}
    monkeypatch.setattr(briefings, "fingerprint", lambda asset: fp["v"])
    b1 = briefings.get_briefing("fx")
    briefings.get_briefing("fx")                     # same inputs, within TTL -> cached, no regeneration
    assert calls["n"] == 1 and "dollar" in b1["text"]
    fp["v"] = "b"                            # an input changed -> regenerate
    briefings.get_briefing("fx")
    assert calls["n"] == 2
    briefings.get_briefing("fx", force=True)         # manual refresh
    assert calls["n"] == 3

    def boom():
        raise RuntimeError("provider down")

    monkeypatch.setitem(briefings.GENERATORS, "fx", boom)
    stale = briefings.get_briefing("fx", force=True)  # failure keeps the last valid briefing, flagged stale
    assert stale["stale"] and "dollar" in stale["text"]
    monkeypatch.setitem(briefings.GENERATORS, "fx", lambda: None)
    assert briefings.get_briefing("fx", force=True) is None  # insufficient data -> hidden


def test_briefing_word_limit():
    from terminal.briefings import MAX_WORDS, _trim

    long = [" ".join(["word"] * 25) + "." for _ in range(4)] + ["Next catalyst: the **FOMC**."]
    out = _trim(long)
    assert len(out.split()) <= MAX_WORDS + 5 and out.endswith("Next catalyst: the **FOMC**.")


def test_econ_source_migration_replaces_history(tmp_db, monkeypatch):
    """When a series moves to another provider, the old provider's history is dropped, not mixed with the new one."""
    from terminal import catalog, data_updates, storage

    old_idx = pd.date_range("1990-01-01", periods=5, freq="MS")
    storage.upsert_econ("CH_CPI", pd.Series([100.0, 101, 102, 103, 104], old_idx))
    storage.record_attempt("econ:CH_CPI", "econ", "fred", success=True, rows=5)
    new_idx = pd.date_range("2026-01-01", periods=3, freq="MS")
    monkeypatch.setattr(data_updates.data_sources, "snb_cube", lambda cube: pd.DataFrame(
        {"Date": new_idx, "D0": "VVP", "Value": [0.1, 0.2, 0.3]}))
    assert catalog.ECON_SERIES["CH_CPI"].provider == "snb"
    data_updates.sync_econ(["CH_CPI"])
    stored = storage.read_econ(["CH_CPI"])
    assert len(stored) == 3 and stored["value"].max() < 1
    assert storage.econ_revisions("CH_CPI").empty


def test_macro_readings():
    from terminal import analytics

    assert analytics.inflation_reading(3.7, -0.3, 2.0) == "Above the 2% target · falling over 3 months"
    assert analytics.inflation_reading(2.2, 0.0, 2.0) == "Near the 2% target · stable over 3 months"
    assert analytics.unemployment_reading(0.4).endswith("cooling")
    assert analytics.policy_reading(-0.5) == "Cut 50 bp over 6 months"
    assert analytics.real_rate_reading(-0.5).startswith("Accommodative")
    s = pd.Series([1.0, 2.0, 3.0, 4.0], pd.date_range("2026-01-01", periods=4, freq="MS"))
    assert analytics.change_over(s, 3) == 3.0
    assert not analytics.is_current(s, "M", today=date(2027, 1, 1))
    assert analytics.is_current(s, "M", today=date(2026, 6, 1))


def test_calendar_parsers(monkeypatch):
    from terminal import data_sources

    # Without an API key the FRED calendar is read from its web page (the path parsed below).
    monkeypatch.setattr(data_sources, "fred_key", lambda: "")

    class R:
        def __init__(self, text):
            self.text = text

    boj = ('<caption class="non-caption">Table : 2027</caption><tbody><tr><td>June 10\n (Thurs.), 11 (Fri.)</td><td>-</td></tr>'
           '<tr><td>Sept. 21 (Tues.), 22 (Wed.)</td><td>-</td></tr></tbody></table>')
    monkeypatch.setattr(data_sources, "get", lambda *a, **k: R(boj))
    assert [d.isoformat() for d in data_sources.boj_meetings()["date"]] == ["2027-06-11", "2027-09-22"]
    boe = "<h2>2027 confirmed dates</h2><table><tr><td>Thursday&nbsp;4 February</td><td>February MPC Summary</td></tr></table>"
    monkeypatch.setattr(data_sources, "get", lambda *a, **k: R(boe))
    assert data_sources.boe_mpc_dates()["date"].iloc[0].isoformat() == "2027-02-04"
    fred = ('<tbody><tr class="odd"><td><span style="font-weight: bold;">Thursday December 10, 2026</span></td></tr>'
            '<tr><td>7:30 am</td><td><a href="/release?rid=10">Consumer Price Index</a></td></tr></tbody>')
    monkeypatch.setattr(data_sources, "get", lambda *a, **k: R(fred))
    assert data_sources.fred_release_schedule(10, date(2026, 12, 1), date(2026, 12, 31)) == [(date(2026, 12, 10), "7:30 am")]


def test_every_module_imports():
    """Regression guard for the restructuring: every module of the package imports without error."""
    import importlib
    import pkgutil

    import terminal

    names = [m.name for m in pkgutil.walk_packages(terminal.__path__, "terminal.")]
    assert {"terminal.market_data", "terminal.analytics", "terminal.data_sources", "terminal.catalog"} <= set(names)
    for name in names:
        importlib.import_module(name)


def test_unavailable_instruments_are_hidden():
    from terminal.catalog import (
        INSTRUMENTS,
        UNAVAILABLE_IDS,
        filter_instruments,
        is_available,
    )

    assert all(not is_available(INSTRUMENTS[i]) for i in UNAVAILABLE_IDS if i in INSTRUMENTS)
    shown = {i.id for i in filter_instruments(asset_class="FX")}
    assert "USDCNH" not in shown and "EURUSD" in shown
