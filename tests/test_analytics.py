"""Unit tests of terminal/analytics.py: each calculation is checked against a known textbook value or a manual computation.

Part A: returns, volatility, drawdowns, Sharpe, VaR/ES, beta, RSI, snapshot table.
Part B: yield-curve spreads and bull/bear labels; currency conventions and divergence flags.
"""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from terminal import analytics

# ----------------------------------------------------------------------- returns and risk


def test_horizon_change_pct_and_bp():
    idx = pd.bdate_range("2025-01-01", "2026-06-30")
    s = pd.Series(np.linspace(100, 200, len(idx)), index=idx)
    ytd_ref = s.loc[:"2025-12-31"].iloc[-1]
    assert analytics.horizon_change(s, "YTD") == pytest.approx((s.iloc[-1] / ytd_ref - 1) * 100)
    assert analytics.horizon_change(s, "1D") == pytest.approx((s.iloc[-1] / s.iloc[-2] - 1) * 100)
    y = pd.Series([4.0, 4.1], index=pd.to_datetime(["2026-01-01", "2026-01-02"]))
    assert analytics.horizon_change(y, "1D", "bp") == pytest.approx(10.0)
    assert np.isnan(analytics.horizon_change(s, "5Y"))  # not enough history -> NaN, not a fake number


def test_annualised_volatility_known_value():
    r = pd.Series([0.01, -0.01] * 50)
    expected = np.std(r, ddof=1) * np.sqrt(252)
    assert analytics.annualised_volatility(r) == pytest.approx(expected)
    assert analytics.annualised_volatility(r, 365) == pytest.approx(np.std(r, ddof=1) * np.sqrt(365))


def test_rsi_bounds_and_trend():
    up = pd.Series(np.arange(1, 40, dtype=float))
    assert analytics.rsi(up).iloc[-1] == pytest.approx(100.0)
    rng = np.random.default_rng(1)
    noisy = pd.Series(100 + np.cumsum(rng.normal(size=300)))
    v = analytics.rsi(noisy).dropna()
    assert ((v >= 0) & (v <= 100)).all()


def test_drawdown():
    p = pd.Series([100, 120, 90, 95, 130.0], index=pd.bdate_range("2024-01-01", periods=5))
    assert analytics.max_drawdown(p) == pytest.approx(90 / 120 - 1)
    d = analytics.drawdown_details(p)
    assert d["peak_date"] == p.index[1] and d["trough_date"] == p.index[2] and d["recovery_date"] == p.index[4]


def test_sharpe_sortino():
    r = pd.Series([0.01, 0.02, -0.01, 0.005, 0.0, -0.002] * 20)
    assert analytics.sharpe_ratio(r) == pytest.approx(r.mean() / r.std(ddof=1) * np.sqrt(252))
    dd = np.sqrt(np.mean(np.minimum(r, 0) ** 2))
    assert analytics.sortino_ratio(r) == pytest.approx(r.mean() / dd * np.sqrt(252))


def test_beta_and_correlation():
    rng = np.random.default_rng(3)
    m = pd.Series(rng.normal(0, 0.01, 500))
    a = 1.5 * m + pd.Series(rng.normal(0, 0.002, 500))
    assert analytics.beta(a, m) == pytest.approx(1.5, abs=0.05)


def test_var_es_normal():
    rng = np.random.default_rng(0)
    r = pd.Series(rng.normal(0, 0.01, 200_000))
    assert analytics.historical_var(r, 0.99) == pytest.approx(-stats.norm.ppf(0.01) * 0.01, rel=0.02)
    assert analytics.parametric_var(r, 0.95) == pytest.approx(1.6449 * 0.01, rel=0.02)
    es_theory = 0.01 * stats.norm.pdf(stats.norm.ppf(0.05)) / 0.05
    assert analytics.expected_shortfall(r, 0.95) == pytest.approx(es_theory, rel=0.02)
    assert analytics.expected_shortfall(r, 0.95) > analytics.historical_var(r, 0.95)


def test_var_needs_data():
    assert np.isnan(analytics.historical_var(pd.Series([0.01] * 5)))


def test_monthly_table(synthetic_prices):
    t = analytics.monthly_returns_table(synthetic_prices)
    assert "Year" in t.columns and len(t) >= 3


def test_normalise():
    df = pd.DataFrame({"a": [np.nan, 50.0, 100.0], "b": [10.0, 20.0, 5.0]})
    n = analytics.normalise(df)
    assert n["a"].iloc[1] == 100 and n["a"].iloc[2] == 200 and n["b"].iloc[2] == 50


def test_vectorised_snapshot_matches_reference(synthetic_prices):
    """The fast NumPy snapshot must equal the reference pandas implementations."""
    from terminal.market_data import _snapshot_row

    g = pd.DataFrame({"date": synthetic_prices.index.date, "close": synthetic_prices.values})
    row = _snapshot_row("EQ:SYNTH", g, None)
    for h in ["1D", "1W", "1M", "3M", "6M", "YTD", "1Y"]:
        assert row[h] == pytest.approx(analytics.horizon_change(synthetic_prices, h), nan_ok=True), h
    r = synthetic_prices.pct_change().dropna()
    assert row["vol_1m"] == pytest.approx(analytics.annualised_volatility(r.iloc[-21:]) * 100)
    # move z-score: latest daily return / standard deviation of the previous 252 daily returns
    assert row["move_z"] == pytest.approx(r.iloc[-1] / r.iloc[-253:-1].std(ddof=1))
    assert row["move_pctile"] == pytest.approx(analytics.percentile_rank_last(r.abs(), 252))
    assert row["vs_ma200"] == pytest.approx((synthetic_prices.iloc[-1] / synthetic_prices.rolling(200).mean().iloc[-1] - 1) * 100)
    y = synthetic_prices / 20  # treat as a yield level for the bp branch
    from terminal import market_data

    market_data.INSTRUMENTS  # noqa: B018 - registry loaded
    gy = pd.DataFrame({"date": y.index.date, "close": y.values})
    row_y = _snapshot_row("UST10Y", gy, None)
    assert row_y["1M"] == pytest.approx(analytics.horizon_change(y, "1M", "bp"))




# ---------------------------------------------------------------------------- fixed income
def test_curve_spread_and_classification():
    idx = pd.date_range("2026-01-01", periods=3)
    s2, s10 = pd.Series([4.0, 4.1, 4.2], idx), pd.Series([4.5, 4.4, 4.3], idx)
    assert analytics.curve_spread_bp(s10, s2).tolist() == pytest.approx([50, 30, 10])
    assert analytics.classify_curve_move(-20, -5) == "Bull steepening"
    assert analytics.classify_curve_move(20, 5) == "Bear flattening"
    assert analytics.classify_curve_move(5, 20) == "Bear steepening"
    assert analytics.classify_curve_move(-5, -20) == "Bull flattening"
    inv = analytics.inversion_periods(pd.Series([10, -5, -8, 3, -1], pd.date_range("2026-01-01", periods=5)))
    assert len(inv) == 2 and inv.iloc[0]["min_bp"] == -8


# --------------------------------------------------------------------------------------- FX


def test_currency_changes_exact_and_green_means_appreciation():
    idx = pd.date_range("2026-01-01", periods=3)
    legs = {"EURUSD": ("EUR", "USD"), "USDJPY": ("USD", "JPY"), "USDCHF": ("USD", "CHF")}
    lv = {"EURUSD": pd.Series([1.10, 1.10, 1.21], idx), "USDJPY": pd.Series([150.0, 150, 150], idx), "USDCHF": pd.Series([0.90, 0.90, 0.99], idx)}
    v = analytics.usd_value_frame(lv, legs)
    vs_usd = analytics.currency_changes(v, "USD", idx[0])
    assert vs_usd["EUR"] == pytest.approx(10.0)           # EUR/USD +10% -> EUR appreciated 10% vs USD
    assert vs_usd["CHF"] == pytest.approx((1 / 1.1 - 1) * 100)  # USD/CHF +10% -> CHF depreciated 9.09%, not 10%
    vs_eur = analytics.currency_changes(v, "EUR", idx[0])
    assert vs_eur["USD"] == pytest.approx((1 / 1.1 - 1) * 100)
    m = analytics.cross_change_matrix(v, ["USD", "EUR", "CHF"], idx[0])
    assert m.loc["EUR", "CHF"] == pytest.approx((1.21 / 1.10 * 0.99 / 0.90 - 1) * 100)  # EUR vs CHF via levels
    basket = analytics.currency_changes(v, "Basket", idx[0])
    assert basket.idxmax() == "EUR"


def test_divergence_flags():
    idx = pd.bdate_range("2026-01-01", periods=30)
    fx = pd.Series(np.linspace(1.0, 1.05, 30), idx)            # pair up 5%
    diff = pd.Series(np.linspace(100, 60, 30), idx)             # differential down 40 bp -> divergence
    flags = analytics.divergence_flags(fx, diff, 10, 1.0, 10.0)
    assert flags.iloc[-1] and not flags.iloc[:10].any()
    same = analytics.divergence_flags(fx, pd.Series(np.linspace(60, 100, 30), idx), 10, 1.0, 10.0)
    assert not same.any()
    assert analytics.flag_periods(flags)[0][1] == idx[-1]
