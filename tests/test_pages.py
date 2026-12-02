"""Page rendering tests (integration): every page must render without an exception.

Uses Streamlit's AppTest against the local database in ``data/``. Pages may download real data
on first run, so these tests are marked ``network``; run with ``pytest -m network``.
"""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

PAGES = ["market_overview", "equity_markets", "single_stock", "fixed_income", "fx_markets", "commodities", "macro",
         "economic_calendar"]  # the 8 pages of the navigation


@pytest.mark.network
@pytest.mark.parametrize("page", PAGES)
def test_page_renders(page):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=600)
    at.run()
    at.switch_page(f"views/{page}.py")
    at.run()
    assert not at.exception, [e.value for e in at.exception]


SECTIONS = {
    "equity_markets": ("eq_section", ["Indices", "Sectors & styles", "Movers & screener", "Switzerland focus"]),
    "single_stock": ("ss_section", ["Overview", "Fundamentals", "Valuation", "Peers", "Earnings & analysts", "News"]),
    "fixed_income": ("fi_sec", ["Yield curves", "Curve analytics", "Sovereign spreads", "Monetary policy"]),
    "fx_markets": ("fx_tab", ["FX Market Overview", "FX Market Drivers"]),
    "commodities": ("cm_sec", ["Dashboard", "Analytics", "Futures curve", "Market drivers"]),
    "macro": ("mc_sec", ["Overview", "Inflation & central banks", "Growth & jobs", "Liquidity", "Release monitor"]),
}
CASES = [(p, k, v) for p, (k, vals) in SECTIONS.items() for v in vals]


@pytest.mark.network
@pytest.mark.parametrize("page,key,value", CASES, ids=[f"{p}:{v}" for p, _, v in CASES])
def test_page_sections_render(page, key, value):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=600)
    at.run()
    at.switch_page(f"views/{page}.py")
    at.session_state[key] = value
    at.run()
    assert not at.exception, [e.value for e in at.exception][:1]


ANALYTICS = ["Performance", "Volatility", "Drawdowns", "Correlation", "Distribution", "Monthly heatmap", "Risk table"]
SUBVIEWS = [("equity_markets", {"eq_section": "Indices", "eq_Global_view": v}) for v in ANALYTICS] + [
    ("equity_markets", {"eq_section": "Sectors & styles", "eq_sec_view": v}) for v in
    ["Ranking", "Correlation"]] + [
    ("equity_markets", {"eq_section": "Switzerland focus", "ch_view": v}) for v in
    ["Swiss stocks", "Sector breakdown", "Rates, SNB & CHF", "Macro", "News"]] + [
    ("market_overview", {"ov_heat": v}) for v in ["Equity indices", "US sectors", "Europe sectors",
                                                    "Currencies vs USD", "Commodities", "Cross-asset"]] + [
    ("market_overview", {"ov_moves": v}) for v in ["Largest moves", "Near 52w highs / lows", "Yields (bp)"]] + [
    ("macro", {"mc_sec": sec, k: c}) for sec, k in [("Overview", "mc_ov_c"), ("Inflation & central banks", "mc_in_c"), ("Growth & jobs", "mc_gr_c")]
    for c in ["Switzerland", "Japan", "China"]] + [
    ("fx_markets", {"fx_tab": "FX Market Overview", "fx_grp": v}) for v in ["Major pairs", "All pairs"]] + [
    ("fx_markets", {"fx_tab": "FX Market Overview", "fx_rank_ref": r}) for r in ["Basket", "CHF"]] + [
    ("fx_markets", {"fx_tab": "FX Market Drivers", "fx_dr_tenor": t, "fx_dr_corr": True}) for t in ["2Y", "5Y", "10Y"]] + [
    ("fx_markets", {"fx_tab": "FX Market Drivers", "fx_dr_tenor": "2Y", "fx_dr_pair_2Y": p}) for p in ["USDJPY", "USDCHF", "EURCHF"]] + [
    ("economic_calendar", {"ec_t": t, "ec_h": "Next 90 days"}) for t in ["All", "Central banks", "Data releases"]]


@pytest.mark.network
@pytest.mark.parametrize("page,state", SUBVIEWS, ids=[f"{p}:{list(s.values())[-1]}" for p, s in SUBVIEWS])
def test_subviews_render(page, state):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=600)
    at.run()
    at.switch_page(f"views/{page}.py")
    for k, v in state.items():
        at.session_state[k] = v
    at.run()
    assert not at.exception, [e.value for e in at.exception][:1]
