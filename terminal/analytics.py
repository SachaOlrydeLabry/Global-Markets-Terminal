"""All the financial and statistical calculations of the dashboard, in one file.

What this file does
    It turns price, yield and economic series into the numbers shown on the pages: performance over a horizon,
    volatility, drawdowns, Sharpe ratio, Value at Risk, correlations, beta, RSI, yield-curve spreads, currency
    performance and plain-language macro readings.

Rules every function follows
    * Pure functions: pandas/NumPy data in, a number or a pandas object out. Nothing is downloaded, stored or
      displayed here, which makes the maths easy to read and to unit-test (tests/test_analytics.py).
    * Missing data stay missing (NaN): no invented values, no zero returns on holidays.
    * Units are stated in every docstring: % for returns, basis points (bp) for yield changes.

Contents
    PART A  Returns, volatility and risk   (sections 1-12)
    PART B  Fixed income: yield curves     (sections 13-14)
    PART C  Currencies (FX)                (sections 15-17)
    PART D  Macro readings                 (sections 18-19)

Used by
    market_data.py (snapshot table), ui.py (analytics workspace), briefings.py and the pages in views/.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

# ############################################################################
# PART A - RETURNS, VOLATILITY AND RISK
# ############################################################################
# Returns, volatility, drawdowns, risk-adjusted performance, VaR, correlation, beta and technical indicators.
#
# All functions are pure (pandas/NumPy in, numbers or pandas out). Used by the snapshot table (market_data.py),
# the analytics workspace shared by the Equity and Commodity pages (ui.multi_asset_analytics), the FX and
# Commodities "drivers" sections, the macro release monitor and the briefings.
#
# Key conventions
#     * Simple return    r_t = P_t / P_(t-1) - 1. Used for performance: it is what an investor earns, and the
#                        return of a portfolio is the weighted sum of its assets' simple returns.
#     * Log return       l_t = ln(P_t / P_(t-1)). Adds up over time (sum of daily log returns = log return of the
#                        period), convenient in models. For small moves l_t ~ r_t.
#     * Yields are not prices: a move from 4.00% to 4.10% is a CHANGE of +10 basis points (1 bp = 0.01 percentage
#       point), not a return of +2.5%. Yield series are therefore differenced and shown in bp.
#     * Annualisation: daily statistics are scaled with the number of observations per year - 252 trading days for
#       exchange-traded assets, 365 for crypto (trades every day), 52 weekly, 12 monthly.
#     * Missing data are never filled with zero returns: a missing day stays NaN, and series are aligned on common
#       dates (inner join) before computing correlations or betas.
#     * Correlations are computed on returns/changes, never on price levels: two unrelated trending series show a
#       high but meaningless correlation of levels ("spurious correlation").


# ============================================================================
# 1. CONVENTIONS: LOOK-BACK HORIZONS
# ============================================================================

# Look-back horizons used across the dashboard (pd.DateOffset = calendar offset).
HORIZONS: dict[str, pd.DateOffset | str] = {
    "1D": "1D", "1W": pd.DateOffset(weeks=1), "1M": pd.DateOffset(months=1), "3M": pd.DateOffset(months=3),
    "6M": pd.DateOffset(months=6), "YTD": "YTD", "1Y": pd.DateOffset(years=1), "3Y": pd.DateOffset(years=3),
    "5Y": pd.DateOffset(years=5),
}


# ============================================================================
# 2. PERFORMANCE OVER A HORIZON (1D, 1W, 1M, YTD ...)
# ============================================================================

def horizon_start(last: pd.Timestamp, horizon: str) -> pd.Timestamp | None:
    """Reference date of a horizon measured back from the last date ``last``.

    1W/1M/3M/6M/1Y/3Y/5Y: same calendar day one week/month/... earlier (pd.DateOffset handles month lengths).
    YTD (year to date): 31 December of the previous year, i.e. the close of the last trading day of last year.
    """
    # Year-to-date is measured from the last close of the previous year, not from 1 January
    # (1 January is a holiday: there is no price on that day).
    if horizon == "YTD":
        return pd.Timestamp(year=last.year - 1, month=12, day=31)
    # Look up the calendar offset of the horizon (e.g. 1M -> one month).
    off = HORIZONS.get(horizon)
    # Unknown horizon, or "1D" which is not a calendar offset (handled by horizon_change): no date.
    if off is None or isinstance(off, str):
        return None
    # Subtracting a DateOffset moves the date back on the calendar: 31 Mar - 1 month = 28/29 Feb.
    return last - off


def value_asof(s: pd.Series, when: pd.Timestamp) -> float:
    """Last observation on or before ``when`` ("as-of" lookup).

    If ``when`` is a holiday or weekend, the previous available close is used. Never uses a later observation,
    which would introduce look-ahead (using information not yet available at that date).
    """
    # Ignore missing values so that the lookup returns a real observation.
    s = s.dropna()
    # Keep only the observations dated on or before `when` (label slicing includes `when`).
    sub = s.loc[:when]
    # The last of them is the as-of value; NaN if the series starts after `when`.
    return float(sub.iloc[-1]) if not sub.empty else np.nan


def horizon_change(s: pd.Series, horizon: str, kind: str = "pct") -> float:
    """Change over ``horizon`` from the last observation.

    kind="pct": simple return in %, (last / reference - 1) x 100 - for prices.
    kind="bp":  difference in basis points, (last - reference) x 100 - for yields and spreads in %.
    1D compares the last two observations (previous trading day, not the previous calendar day).
    """
    # dropna() removes the missing values (NaN) so that iloc[-1] really is the last price.
    s = s.dropna()
    # At least two prices are needed to measure a change.
    if len(s) < 2:
        return np.nan
    # iloc[-1] = the last element by position (Python counts -1 from the end).
    last = float(s.iloc[-1])
    # 1D = latest observation vs the one before it (the previous trading day).
    if horizon == "1D":
        # iloc[-2] = the element just before the last one.
        ref = float(s.iloc[-2])
    else:
        # Other horizons: find the reference date, then the price on or before that date.
        start = horizon_start(s.index[-1], horizon)
        # Not enough history (e.g. 5Y asked on a 2-year series): return N/A rather than a wrong number.
        if start is None or start < s.index[0]:
            return np.nan
        # Price on (or just before) the start date of the horizon.
        ref = value_asof(s, start)
    # No price found at that date (np.isnan tests for "not a number"): no change can be computed.
    if np.isnan(ref):
        return np.nan
    # Yields: difference of two percentages x 100 = basis points (4.00% -> 4.10% = +10 bp).
    if kind == "bp":
        return (last - ref) * 100.0
    # A % change from a zero or negative level is meaningless (e.g. negative rates, spreads).
    if ref <= 0:
        return np.nan
    # Prices: simple return in percent.
    return (last / ref - 1.0) * 100.0


# ============================================================================
# 3. BASE-100 NORMALISATION AND PERIOD RETURNS
# ============================================================================

def normalise(prices: pd.DataFrame | pd.Series, base: float = 100.0) -> pd.DataFrame | pd.Series:
    """Rebase each series to ``base`` (100) at its first valid observation.

    Formula: rebased_t = 100 x P_t / P_first. A value of 112 means +12% since the start of the window. This puts
    assets with very different price levels (S&P 500 at 6,000 points vs gold at 3,600 USD) on one chart.
    """
    # Single series: divide by its first valid value and multiply by 100.
    if isinstance(prices, pd.Series):
        # Series case: find the first real (non-missing) value.
        first = prices.dropna()
        return prices / first.iloc[0] * base if not first.empty else prices
    # DataFrame case: build a dictionary {column name: rebased series}, then turn it into a table.
    out = {}
    # Several series (one per column): each one is rebased at ITS OWN first valid value, so series that
    # start on different dates can still be compared from 100.
    for c in prices.columns:
        # One column = one instrument.
        s = prices[c]
        first = s.dropna()
        # Divide every price by the first one and multiply by 100; empty column -> left unchanged.
        out[c] = s / first.iloc[0] * base if not first.empty else s
    return pd.DataFrame(out, index=prices.index)


def annualised_return(prices: pd.Series) -> float:
    """Compound annual growth rate (CAGR) between the first and last observation.

    CAGR = (P_end / P_start)^(1 / years) - 1, with years = calendar days / 365.25. It is the constant yearly
    return that would turn P_start into P_end; it ignores the path (volatility) in between.
    """
    # Remove missing values before measuring the first and last price.
    s = prices.dropna()
    # Need two prices, and a positive starting price (we divide by it).
    if len(s) < 2 or s.iloc[0] <= 0:
        return np.nan
    # Length of the sample in years; 365.25 accounts for leap years.
    years = (s.index[-1] - s.index[0]).days / 365.25
    # Both prices on the same day: no time has passed, no annual rate.
    if years <= 0:
        return np.nan
    # Geometric (compound) average: the n-th root of total growth, minus 1.
    return float((s.iloc[-1] / s.iloc[0]) ** (1.0 / years) - 1.0)


def monthly_returns_table(prices: pd.Series) -> pd.DataFrame:
    """Year x month table of monthly returns in %, plus a full-year column (monthly heatmap).

    Uses month-end prices (``resample("ME").last()``): return of month m = P_end(m) / P_end(m-1) - 1. The first
    month of the sample is NaN (no previous month-end); the first year is measured from the first observation.
    """
    # Monthly table: start from the price series without gaps.
    s = prices.dropna()
    # Nothing to show.
    if s.empty:
        return pd.DataFrame()
    # Month-end price: "ME" groups the dates by calendar month and .last() keeps the last close.
    m = s.resample("ME").last()
    # Return of each month = this month-end / previous month-end - 1, in %.
    r = m.pct_change(fill_method=None) * 100
    # Reshape to a Year x Month grid: one row per year, one column per month.
    df = pd.DataFrame({"year": r.index.year, "month": r.index.month, "ret": r.values})
    # pivot: rows = years, columns = months (1..12), cells = monthly returns.
    table = df.pivot(index="year", columns="month", values="ret")
    # Rename the month numbers 1..12 to Jan..Dec.
    table.columns = [pd.Timestamp(2000, int(c), 1).strftime("%b") for c in table.columns]
    # Full-year returns from year-end prices ("YE" = year end).
    y = s.resample("YE").last()
    # Return of each calendar year = year-end price / previous year-end price - 1, in %.
    yr = y.pct_change(fill_method=None) * 100
    # first calendar year: return from first observation
    if len(y) > 0:
        # Fix the first year (no previous year-end): measure it from the very first price.
        yr.iloc[0] = (y.iloc[0] / s.iloc[0] - 1) * 100
    # Add the yearly return as a last column, aligned on the year of each row.
    table["Year"] = pd.Series(yr.values, index=y.index.year).reindex(table.index)
    return table


# ============================================================================
# 4. VOLATILITY
# ============================================================================

class _LazyStats:
    """Stand-in object that imports scipy.stats on first use (it takes ~2 s to import and most page renders
    never need it). Afterwards the module-level name ``stats`` points to the real scipy.stats.
    """

    def __getattr__(self, name):
        from scipy import stats as _s

        # Replace this stand-in by the real module so later calls go straight to scipy.
        globals()["stats"] = _s
        return getattr(_s, name)


# Module-level name `stats`: behaves like scipy.stats but imports it only when first used.
stats = _LazyStats()


def annualised_volatility(returns: pd.Series, periods_per_year: float = 252) -> float:
    """Annualised volatility: sigma_annual = std(r, ddof=1) x sqrt(periods_per_year).

    Volatility measures how widely returns fluctuate around their average. ``ddof=1`` gives the sample standard
    deviation (divides by n-1). Square-root-of-time scaling: the variance of a sum of independent returns grows
    linearly with time, so the standard deviation grows with sqrt(time); 252 trading days -> x sqrt(252) ~ 15.9.
    Assumption: returns are independent and identically distributed. With autocorrelated or smoothed series, or
    when volatility changes a lot over the window, the annualised figure can misstate the true risk.
    """
    # Missing days are dropped, not replaced by 0% (a fake 0% return would lower the volatility).
    r = returns.dropna()
    # A standard deviation needs at least two numbers.
    if len(r) < 2:
        return np.nan
    # Daily standard deviation x sqrt(252) = annual volatility (square-root-of-time rule).
    return float(r.std(ddof=1) * np.sqrt(periods_per_year))


def rolling_volatility(returns: pd.Series, window: int = 21, periods_per_year: float = 252) -> pd.Series:
    """Annualised volatility over a moving window of ``window`` observations (e.g. 21 days ~ 1 month).

    Shows how risk changes through time. ``min_periods`` = 80% of the window, so a few missing days do not blank
    out the result.
    """
    return returns.rolling(window, min_periods=max(2, int(window * 0.8))).std(ddof=1) * np.sqrt(periods_per_year)


def ewma_volatility(returns: pd.Series, lam: float = 0.94, periods_per_year: float = 252) -> pd.Series:
    """Exponentially weighted (RiskMetrics) volatility, annualised.

    sigma^2_t = lambda x sigma^2_(t-1) + (1 - lambda) x r_t^2, with lambda = 0.94 (J.P. Morgan RiskMetrics daily).
    Recent returns get more weight than old ones (weights decay by 6% per day), so the estimate reacts faster to
    volatility shocks than a simple rolling window. Note: the estimate at date t includes that day's return.
    """
    # Exponentially weighted average of squared returns = the variance estimate. alpha = 1 - lambda
    # is the weight of the newest observation (6%); adjust=False gives the recursive RiskMetrics formula.
    var = (returns**2).ewm(alpha=1 - lam, adjust=False).mean()
    # Annualise the variance, then take the square root to get a volatility.
    return np.sqrt(var * periods_per_year)


# ============================================================================
# 5. DRAWDOWNS
# ============================================================================

def drawdown_series(prices: pd.Series) -> pd.Series:
    """Drawdown at each date: P_t / max(P_s for s <= t) - 1 (zero or negative).

    The loss from the highest price reached so far. ``cummax()`` is the running maximum. -20% means the asset is
    20% below its previous peak.
    """
    # Drawdowns are computed on the prices without gaps.
    p = prices.dropna()
    # cummax() = highest price seen so far; price / that peak - 1 = how far below the peak we are.
    return p / p.cummax() - 1.0


def max_drawdown(prices: pd.Series) -> float:
    """Largest peak-to-trough loss in the sample (most negative drawdown)."""
    # Full drawdown history, then its minimum = the worst loss.
    dd = drawdown_series(prices)
    return float(dd.min()) if not dd.empty else np.nan


def drawdown_details(prices: pd.Series) -> dict | None:
    """Peak date, trough date, recovery date (back to the previous peak, if reached) and durations of the
    worst drawdown.
    """
    # Prices without gaps.
    p = prices.dropna()
    # Drawdowns are only defined for strictly positive prices.
    if p.empty or (p <= 0).any():
        return None
    # Drawdown at each date (same formula as drawdown_series).
    dd = p / p.cummax() - 1
    # Date of the deepest drawdown (the trough).
    trough = dd.idxmin()
    # The peak is the highest price BEFORE the trough.
    peak = p.loc[:trough].idxmax()
    # Prices from the trough onwards (to look for the recovery).
    after = p.loc[trough:]
    # Recovery = first date after the trough when the price is back at (or above) the old peak.
    rec = after[after >= p.loc[peak]]
    # Date of the recovery, or None if the price never got back to its peak.
    recovery = rec.index[0] if not rec.empty else None
    return {
        "max_drawdown": float(dd.min()), "peak_date": peak, "trough_date": trough, "recovery_date": recovery,
        "peak_to_trough_days": int((trough - peak).days),
        "recovery_days": int((recovery - trough).days) if recovery is not None else None,
    }


# ============================================================================
# 6. RISK-ADJUSTED RETURNS
# ============================================================================

def sharpe_ratio(returns: pd.Series, rf_per_period: float | pd.Series = 0.0, periods_per_year: float = 252) -> float:
    """Annualised Sharpe ratio = mean(r - rf) / std(r - rf) x sqrt(N).

    Average excess return earned per unit of volatility. ``rf_per_period`` is the risk-free return per observation
    (an annual 4% rate on daily data -> (1.04)^(1/252) - 1). Scaling: the mean grows with N, the standard
    deviation with sqrt(N), so the ratio grows with sqrt(N).
    """
    # Excess return = return above the risk-free rate (what you earn for taking risk).
    ex = (returns - rf_per_period).dropna()
    # A ratio is undefined without at least two observations or with zero volatility.
    if len(ex) < 2 or ex.std(ddof=1) == 0:
        return np.nan
    return float(ex.mean() / ex.std(ddof=1) * np.sqrt(periods_per_year))


def sortino_ratio(returns: pd.Series, rf_per_period: float = 0.0, periods_per_year: float = 252) -> float:
    """Annualised Sortino ratio = mean(r - rf) / downside deviation x sqrt(N).

    Like Sharpe, but only returns below the target (rf) count as risk: downside deviation =
    sqrt(mean(min(r - rf, 0)^2)) computed over all observations. Investors usually do not mind upside volatility.
    """
    # Excess return of each period over the risk-free rate.
    ex = (returns - rf_per_period).dropna()
    # Need at least two observations.
    if len(ex) < 2:
        return np.nan
    # Downside deviation: only negative excess returns count (positive ones are set to 0).
    dd = np.sqrt(np.mean(np.minimum(ex, 0.0) ** 2))
    # No negative excess return at all: the ratio would divide by zero.
    if dd == 0:
        return np.nan
    return float(ex.mean() / dd * np.sqrt(periods_per_year))


def calmar_ratio(prices: pd.Series) -> float:

    """Calmar ratio = CAGR / |maximum drawdown|: annual return earned per unit of worst loss."""
    # Worst loss (negative number) and annual growth rate, both computed above.
    mdd = max_drawdown(prices)
    cagr = annualised_return(prices)
    # Undefined when there was no drawdown at all (division by zero).
    return float(cagr / abs(mdd)) if mdd and not np.isnan(mdd) and mdd != 0 else np.nan


# ============================================================================
# 7. VALUE AT RISK AND EXPECTED SHORTFALL
# ============================================================================

def historical_var(returns: pd.Series, confidence: float = 0.95) -> float:
    """Historical Value at Risk, as a positive loss: VaR = -quantile(r, 1 - c).

    "With 95% confidence, the daily loss should not exceed VaR": the 5% worst observed days start beyond it.
    Model-free (uses the actual return distribution) but assumes the look-back window is representative of the
    future, and says nothing about how bad losses are beyond the threshold.
    """
    # Returns without gaps.
    r = returns.dropna()
    # Fewer than 20 observations cannot give a meaningful 5% tail: return N/A.
    if len(r) < 20:
        return np.nan
    # The 5% quantile of returns (a negative number) is flipped to a positive loss.
    return float(-np.quantile(r, 1 - confidence))


def parametric_var(returns: pd.Series, confidence: float = 0.95) -> float:
    """Gaussian (parametric) VaR = -(mu + z_(1-c) x sigma), with z_0.05 = -1.645.

    Assumes normally distributed returns. Real returns have fat tails (extreme moves happen more often than the
    normal distribution predicts), so this usually understates tail risk compared with historical VaR.
    """
    # Returns without gaps; at least 20 are needed for a meaningful estimate.
    r = returns.dropna()
    if len(r) < 20:
        return np.nan
    # z = quantile of the standard normal distribution: -1.645 at 95%, -2.326 at 99%.
    z = stats.norm.ppf(1 - confidence)
    # VaR = -(mean + z x standard deviation), as a positive loss.
    return float(-(r.mean() + z * r.std(ddof=1)))


def expected_shortfall(returns: pd.Series, confidence: float = 0.95) -> float:
    """Historical Expected Shortfall (CVaR): the average loss on the days beyond the VaR threshold.

    Answers "when things go badly, how badly on average?". Unlike VaR it is sub-additive (diversification never
    increases it), which is why the Basel FRTB framework uses ES for bank market risk.
    """
    # Returns without gaps; at least 20 are needed.
    r = returns.dropna()
    if len(r) < 20:
        return np.nan
    # Same threshold as historical VaR...
    q = np.quantile(r, 1 - confidence)
    # ...then keep only the days at or beyond it (the worst 5%)...
    tail = r[r <= q]
    # ...and average them: the expected loss on a bad day.
    return float(-tail.mean()) if len(tail) else np.nan


# ============================================================================
# 8. BETA, CORRELATION AND RELATIVE PERFORMANCE
# ============================================================================

def beta(asset: pd.Series, benchmark: pd.Series) -> float:
    """Beta of an asset versus a benchmark: Cov(r_asset, r_benchmark) / Var(r_benchmark).

    Equivalent to the slope of a regression of the asset's returns on the benchmark's returns (CAPM beta).
    Beta 1.2: the asset moved on average 1.2% when the benchmark moved 1%. Returns are first aligned on common
    dates (inner join); at least 10 observations are required.
    """
    # Align both return series on the dates they have in common (inner join).
    df = pd.concat([asset, benchmark], axis=1, join="inner").dropna()
    # Too few common dates, or a benchmark that never moved (variance 0 -> division by zero).
    if len(df) < 10 or df.iloc[:, 1].var(ddof=1) == 0:
        return np.nan
    # Covariance between asset and benchmark divided by the benchmark's variance.
    return float(df.cov(ddof=1).iloc[0, 1] / df.iloc[:, 1].var(ddof=1))


# ============================================================================
# 9. HOW UNUSUAL IS THE LATEST VALUE? (Z-SCORE, PERCENTILE)
# ============================================================================

def zscore_last(series: pd.Series, window: int | None = None) -> float:
    """z-score of the last value: (x_last - mean) / standard deviation over the window.

    How many standard deviations the latest value is from its average: |z| > 2 is unusual under a normal
    distribution (about 5% of observations).
    """
    # Remove missing values.
    s = series.dropna()
    # Optionally restrict the statistics to the last `window` observations (e.g. 252 = one year).
    if window:
        # Keep only the last `window` values (e.g. the last 252 = one year).
        s = s.iloc[-window:]
    # At least 10 values, and some variation, are needed.
    if len(s) < 10 or s.std(ddof=1) == 0:
        return np.nan
    # Distance of the last value from the mean, in units of standard deviation.
    return float((s.iloc[-1] - s.mean()) / s.std(ddof=1))


def percentile_rank_last(series: pd.Series, window: int | None = None) -> float:
    """Percentile (0-100) of the last value within the window: 90 means the value is higher than 90% of
    the observations. Distribution-free, so it works for skewed series such as the VIX.
    """
    # Same preparation as zscore_last: no gaps, optional window, at least 10 values.
    s = series.dropna()
    if window:
        s = s.iloc[-window:]
    if len(s) < 10:
        return np.nan
    # kind="weak": share of observations lower than OR equal to the last value.
    return float(stats.percentileofscore(s.values, s.iloc[-1], kind="weak"))


# ============================================================================
# 10. RISK SUMMARY TABLE
# ============================================================================

def risk_summary(prices: pd.Series, periods_per_year: float = 252, confidence: float = 0.95, rf_annual: float = 0.0) -> dict:
    """Bundle of risk statistics for one price series (risk table of the analytics workspace).

    CAGR, annualised volatility, Sharpe and Sortino (risk-free rate optional), max drawdown, Calmar, historical and
    parametric VaR, historical ES, skewness and excess kurtosis (scipy: kurtosis of a normal distribution = 0).
    """

    # Daily simple returns from the price series (first day has no return and is dropped).
    r = prices.dropna().pct_change(fill_method=None).dropna()
    # Convert an annual risk-free rate into the equivalent rate per observation (compounded).
    rf = (1 + rf_annual) ** (1 / periods_per_year) - 1 if rf_annual else 0.0
    return {
        "cagr": annualised_return(prices),
        "vol": annualised_volatility(r, periods_per_year),
        "sharpe": sharpe_ratio(r, rf, periods_per_year),
        "sortino": sortino_ratio(r, rf, periods_per_year),
        "max_dd": max_drawdown(prices),
        "calmar": calmar_ratio(prices),
        "var_hist": historical_var(r, confidence),
        "var_param": parametric_var(r, confidence),
        "es_hist": expected_shortfall(r, confidence),
        # Skewness < 0: large losses are more frequent than large gains (typical of equities).
        "skew": float(stats.skew(r)) if len(r) > 3 else np.nan,
        # Excess kurtosis > 0: fatter tails than a normal distribution (extreme days happen more often).
        "kurt": float(stats.kurtosis(r)) if len(r) > 3 else np.nan,
        "n": len(r),
    }


# ============================================================================
# 11. CROSS-ASSET STATISTICS (CHANGES, CORRELATION)
# ============================================================================

def to_changes(df: pd.DataFrame, kinds: dict[str, str], freq: str = "D", log: bool = False) -> pd.DataFrame:
    """Convert price/yield levels into period changes, ready for correlation analysis.

    kinds[col]: "pct" -> % returns (prices), "bp" -> changes x 100 (yields in %), "diff" -> plain differences
    (levels such as the VIX). freq "W" resamples to Friday closes and "M" to month-ends before differencing:
    weekly data reduce the noise from markets closing at different times (Tokyo closes before New York opens).
    """
    # Work on a copy so that the caller's DataFrame is never modified.
    levels = df.copy()
    # Optional lower frequency: keep the last level of each week (Friday) or month.
    if freq in ("W", "M"):
        # "W-FRI" = weeks ending on Friday, "ME" = month ends.
        rule = "W-FRI" if freq == "W" else "ME"
        # resample(...).last(): one row per week (or month) holding the last level of that period.
        levels = levels.resample(rule).last()
    # Dictionary {column: series of changes}, turned into a DataFrame at the end.
    out = {}
    # Process each instrument separately (each has its own kind of change).
    for c in levels.columns:
        s = levels[c]
        # How to measure the change of this column (default: % return, for prices).
        k = kinds.get(c, "pct")
        # Choose the formula according to the kind of series.
        if k == "bp":
            # Yields in %: difference x 100 = change in basis points.
            out[c] = s.diff() * 100
        # Index levels such as the VIX: plain difference in points.
        elif k == "diff":
            out[c] = s.diff()
        else:
            # Prices: log or simple return, in %.
            out[c] = (np.log(s / s.shift(1)) if log else s.pct_change(fill_method=None)) * 100
    # Drop dates where every column is missing (e.g. the first row).
    return pd.DataFrame(out).dropna(how="all")


def correlation_matrix(changes: pd.DataFrame, method: str = "pearson", min_periods: int = 20) -> pd.DataFrame:
    """Pairwise correlation of change series (Pearson by default; at least 20 common observations)."""
    return changes.corr(method=method, min_periods=min_periods)


# ============================================================================
# 12. TECHNICAL INDICATORS
# ============================================================================

def rsi(s: pd.Series, n: int = 14) -> pd.Series:
    """Relative Strength Index (Wilder, 14 days): 100 - 100 / (1 + RS), RS = average gain / average loss.

    Averages use Wilder's smoothing (an EMA with alpha = 1/n). RSI above 70 is conventionally "overbought", below
    30 "oversold". It describes recent momentum; it is not a forecast.
    """
    # Daily price changes.
    d = s.diff()
    # Average gain: negative changes set to 0, then Wilder's smoothing (EMA with alpha = 1/n).
    gain = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    # Average loss: positive changes set to 0, sign flipped so that losses are positive numbers.
    loss = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    # Relative strength = average gain / average loss.
    rs = gain / loss
    # RSI formula: 100 - 100 / (1 + RS), always between 0 and 100.
    out = 100 - 100 / (1 + rs)
    # No losses at all -> RSI = 100 by definition; before n observations -> NaN.
    return out.where(loss != 0, 100.0).where(gain.notna())


def momentum_score(s: pd.Series) -> float:
    """12-1 momentum: return from 12 months ago to 1 month ago, in % (the last month is skipped).

    The classic academic momentum signal: the most recent month is excluded because very short-term returns tend
    to reverse. Uses positions (252 and 21 trading days back).
    """
    # Prices without gaps; at least ~1 year (260 days) is needed for 12-1 momentum.
    s = s.dropna()
    if len(s) < 260:
        return np.nan
    # Price 21 trading days ago (~1 month) vs 252 trading days ago (~12 months).
    return float((s.iloc[-21] / s.iloc[-252] - 1) * 100)


# ############################################################################
# PART B - FIXED INCOME: YIELD CURVES
# ############################################################################
# Fixed income analytics: yield-curve spreads, inversion episodes and bull/bear curve-move labels.
#
# Used by the Fixed Income page (curve spreads, inversions, bull/bear steepening labels) and the briefings.
#
# Units
#     Yields are stored and displayed in percent (4.25 = 4.25%) and converted to decimals inside formulas.
#     Spreads and yield changes are reported in basis points: 1 bp = 0.01 percentage point.
#
# Key ideas
#     * Bond prices and yields move in opposite directions: when yields rise, the fixed coupons are worth less.
#     * The yield curve plots yields against maturity. Its slope (e.g. 10Y - 2Y, "2s10s") reflects expectations of
#       future policy rates plus a term premium; an inverted curve (2Y above 10Y) has often preceded recessions.


# ============================================================================
# 13. YIELD-CURVE SHAPE: SPREADS
# ============================================================================

def curve_spread_bp(long_yield: pd.Series, short_yield: pd.Series) -> pd.Series:
    """Spread between two yields in basis points, e.g. 2s10s = (10Y - 2Y) x 100.

    Only dates where both yields exist are used (inner join). Negative = inverted curve.
    """
    # Put both yields side by side and keep only the dates where both exist.
    df = pd.concat([long_yield, short_yield], axis=1, join="inner").dropna()
    # Long yield minus short yield, both in %, times 100 = spread in basis points.
    return (df.iloc[:, 0] - df.iloc[:, 1]) * 100


# ============================================================================
# 14. DESCRIBING CURVE MOVES (BULL/BEAR, STEEPENING/FLATTENING)
# ============================================================================

def classify_curve_move(d_short_bp: float, d_long_bp: float, threshold_bp: float = 1.0) -> str:
    """Label a curve move from the changes (in bp) of a short and a long yield.

    Bull = yields fall on average (bond prices rise); Bear = yields rise.
    Steepening = the long - short spread widens; Flattening = it narrows.
    Bull steepener: short yields fall more (markets price rate cuts). Bear flattener: short yields rise more
    (typical of a hiking cycle). Moves of the spread below ``threshold_bp`` are "parallel" or "little changed".
    """
    # If either change is missing, no label can be given.
    if any(np.isnan(v) for v in (d_short_bp, d_long_bp)):
        return "N/A"
    # Change of the slope: positive = the long end rose more (or fell less) = steepening.
    d_slope = d_long_bp - d_short_bp
    # Average move of the two yields: negative = yields down = bond prices up = "bull".
    avg = (d_short_bp + d_long_bp) / 2
    # Slope almost unchanged: the whole curve moved in parallel (or did not move).
    if abs(d_slope) < threshold_bp:
        return "Parallel shift up" if avg > threshold_bp else ("Parallel shift down" if avg < -threshold_bp else "Little changed")
    # Yields down on average = bond prices up = "Bull"; yields up = "Bear".
    direction = "Bull" if avg < 0 else "Bear"
    # Spread wider = steeper curve; spread narrower = flatter curve.
    shape = "steepening" if d_slope > 0 else "flattening"
    return f"{direction} {shape}"


def inversion_periods(spread_bp: pd.Series) -> pd.DataFrame:
    """Continuous periods where a spread was negative (curve inverted): start, end, length and deepest level.

    ``(inv != inv.shift()).cumsum()`` gives a new group number every time the inverted/not-inverted state flips,
    so each inversion episode can be summarised separately.
    """
    # Spread history without gaps.
    s = spread_bp.dropna()
    # True on the days when the curve is inverted (short yield above long yield).
    inv = s < 0
    # inv.any() is False when the curve was never inverted: return an empty table.
    if not inv.any():
        return pd.DataFrame(columns=["start", "end", "days", "min_bp"])
    # Episode number: increases by 1 each time the state switches between inverted and normal.
    grp = (inv != inv.shift()).cumsum()
    # One dictionary per inversion episode, collected in a list, then turned into a table.
    rows = []
    # One row per inversion episode: first day, last day, length and deepest spread.
    for _, g in s[inv].groupby(grp[inv]):
        # First day, last day, length in calendar days, and most negative spread of the episode.
        rows.append({"start": g.index[0], "end": g.index[-1], "days": (g.index[-1] - g.index[0]).days + 1, "min_bp": g.min()})
    return pd.DataFrame(rows)


# ############################################################################
# PART C - CURRENCIES (FX)
# ############################################################################
# Currency (FX) analytics: quoting conventions, each currency's own performance, rate differentials.
#
# Quoting convention - the key to every FX calculation
#     A pair BASE/QUOTE, e.g. EUR/USD = 1.08, is the number of QUOTE units (USD) for one BASE unit (EUR).
#     EUR/USD up = euro up, dollar down. USD/JPY up = dollar up, yen down.
#
# Why everything is computed from price LEVELS
#     The return of an inverted pair is not the opposite of the original return. If EUR/USD rises 10%,
#     USD/EUR = 1 / EUR/USD falls by 1/1.10 - 1 = -9.09%, not -10%. Likewise, a cross rate such as EUR/CHF is
#     obtained by dividing USD values: EUR/CHF = (USD per EUR) / (USD per CHF). So this module first converts every
#     currency into its USD value per unit, computes cross levels exactly, and only then derives % changes.
#
# Used by the FX page (pairs table, currency heatmap and strength ranking, FX vs yield-differential chart with
# divergence flags) and the FX briefing.


# ============================================================================
# 15. QUOTING CONVENTIONS AND INVERSIONS
# ============================================================================

def inverse_return(ret: float | pd.Series) -> float | pd.Series:
    """Return of the inverted pair given the original pair's simple return r: 1 / (1 + r) - 1.

    Used to show the performance of the yen or the franc themselves from USD/JPY or USD/CHF: USD/JPY +5% means
    the yen lost 1/1.05 - 1 = -4.76% against the dollar.
    """
    return 1.0 / (1.0 + ret) - 1.0


# ============================================================================
# 16. CURRENCY PERFORMANCE (FX MARKET OVERVIEW)
# ============================================================================

def usd_value_frame(pair_levels: dict[str, pd.Series], legs: dict[str, tuple[str, str]]) -> pd.DataFrame:
    """USD value of one unit of each currency over time, from the USD pairs (one column per currency).

    ``legs[pair] = (base, quote)``. For EUR/USD the euro's USD value is the rate itself; for USD/JPY the yen's USD
    value is 1 / rate. USD is added as a constant column of 1. Dates are combined with an outer join: a currency
    is NaN on days its pair has no quote.
    """
    # Result: {currency code: its value in USD over time}.
    out: dict[str, pd.Series] = {}
    # `legs.items()` gives each pair with its (base, quote) currencies, e.g. ("EURUSD", ("EUR", "USD")).
    for pair, (base, quote) in legs.items():
        # Price history of this pair (None if it was not loaded).
        s = pair_levels.get(pair)
        # No data for this pair: skip it.
        if s is None or s.dropna().empty:
            continue
        # EUR/USD = USD per 1 EUR: the rate IS the euro's value in dollars.
        if quote == "USD":
            # EUR/USD = USD per EUR, so the euro's USD value is the rate itself.
            out[base] = s
        # USD/JPY = JPY per 1 USD: one yen is worth 1 / rate dollars.
        elif base == "USD":
            # USD/JPY = JPY per USD, so one yen is worth 1 / rate dollars.
            out[quote] = 1.0 / s
    # One column per currency, aligned on dates.
    df = pd.DataFrame(out)
    # One dollar is always worth one dollar (needed to measure currencies against USD).
    df["USD"] = 1.0
    return df.sort_index()


def currency_changes(usd_values: pd.DataFrame, reference: str, start: pd.Timestamp) -> pd.Series:
    """% change of each currency against ``reference`` between ``start`` and the last date.

    Value of currency i in reference units = V_i / V_ref (V = USD value), so the change
    (V_i/V_ref)_now / (V_i/V_ref)_start - 1 is exact for direct, inverse and cross quotes.
    Positive = the currency APPRECIATED against the reference. ``reference="Basket"`` = the equal-weighted average
    of its changes against all other currencies (a simple trade-weighted-style strength measure).
    ``start`` is an as-of lookup (last available date on or before it). Small gaps in the levels (holidays,
    up to 3 days) are filled with the previous level so that currencies can be compared on the same date.
    """
    # Carry the last level over at most 3 missing days (holidays differ between countries).
    v = usd_values.ffill(limit=3).dropna(how="all")
    # No data at all: return an empty result.
    if v.empty:
        return pd.Series(dtype=float)
    # Latest USD value of every currency...
    now = v.iloc[-1]
    # All values dated on or before the start date...
    hist = v.loc[:start]
    # ...none: the data start after the requested date.
    if hist.empty:
        return pd.Series(dtype=float)
    # ...and the USD value on (or just before) the start date.
    then = hist.iloc[-1]
    # Only currencies that have a value at both dates can be compared.
    ccys = [c for c in v.columns if pd.notna(now[c]) and pd.notna(then[c])]
    # Basket: average change of currency i against each of the other currencies.
    if reference == "Basket":
        # Basket method: for each currency, average its change against every other currency.
        res = {}
        # Currency whose strength we measure.
        for i in ccys:
            # Change of currency i against each other currency j (list comprehension = a loop written in one line).
            ch = [((now[i] / now[j]) / (then[i] / then[j]) - 1) * 100 for j in ccys if j != i]
            # Average of those changes = strength against the basket.
            res[i] = float(np.mean(ch)) if ch else np.nan
        return pd.Series(res).sort_values(ascending=False)
    # The reference currency has no data: nothing to compare against.
    if reference not in ccys:
        return pd.Series(dtype=float)
    # Value of i in reference units now vs then, minus 1, in %.
    res = {i: ((now[i] / now[reference]) / (then[i] / then[reference]) - 1) * 100 for i in ccys if i != reference}
    return pd.Series(res).sort_values(ascending=False)


def cross_change_matrix(usd_values: pd.DataFrame, ccys: list[str], start: pd.Timestamp) -> pd.DataFrame:
    """Heatmap matrix: M[row, col] = % change of the ROW currency against the COLUMN currency since ``start``."""
    return pd.DataFrame({ref: currency_changes(usd_values[ccys], ref, start) for ref in ccys}).reindex(index=ccys, columns=ccys)


# ============================================================================
# 17. FX VS INTEREST-RATE DIFFERENTIAL (FX MARKET DRIVERS)
# ============================================================================

def divergence_flags(fx: pd.Series, diff_bp: pd.Series, window: int, fx_threshold_pct: float, diff_threshold_bp: float) -> pd.Series:
    """Flag dates where the FX move and the interest-rate differential move disagree.

    Economic intuition (interest-rate parity / carry): when BASE rates rise relative to QUOTE rates, BASE/QUOTE
    tends to rise, because higher yields attract capital. Over ``window`` observations we compare the FX return
    (%) with the change of the differential (bp). A divergence = both moves are large (above the thresholds) but
    in opposite directions. It only describes a disagreement; it does not explain its cause.
    """
    # Align the FX rate and the rate differential on common dates.
    df = pd.concat([fx.rename("fx"), diff_bp.rename("d")], axis=1, join="inner").dropna()
    # FX return over the last `window` observations, in %.
    fx_ret = (df["fx"] / df["fx"].shift(window) - 1) * 100
    # Change of the rate differential over the same window, in bp.
    d_chg = df["d"] - df["d"].shift(window)
    # Divergence = opposite signs AND both moves bigger than their thresholds. fillna(False):
    # the first `window` dates cannot be evaluated and are not flagged.
    return ((np.sign(fx_ret) != np.sign(d_chg)) & (fx_ret.abs() >= fx_threshold_pct) & (d_chg.abs() >= diff_threshold_bp)).fillna(False)


def flag_periods(flags: pd.Series) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Convert a True/False series into (start, end) periods of consecutive True values (for chart shading)."""
    # Make sure the flags are True/False values.
    f = flags.astype(bool)
    # No flag at all: no period to shade.
    if not f.any():
        return []
    # Same grouping trick as inversion_periods: a new group each time the flag switches on/off.
    grp = (f != f.shift()).cumsum()
    return [(g.index[0], g.index[-1]) for _, g in f[f].groupby(grp[f])]


# ############################################################################
# PART D - MACRO READINGS
# ############################################################################
# Plain-language readings of headline macro indicators (used by the Macroeconomics "Overview" cards).
#
# Each function turns a number into a short, descriptive label - e.g. "Above the 2% target - falling over 3 months"
# - with deliberately simple, stated thresholds. The labels describe the latest data; they do not forecast.
#
# Economic background
#     * Inflation vs target: most central banks aim for 2% inflation. Inflation well above target usually means
#       higher-for-longer policy rates; below target, room to cut.
#     * Unemployment trend: a rising unemployment rate is the clearest sign of a cooling economy.
#     * Real policy rate = policy rate - inflation. Positive: monetary policy restrains demand ("restrictive");
#       negative: it supports demand ("accommodative"). Here inflation is the latest realised rate, a simplification
#       of the theoretical concept (which uses expected inflation).


# ============================================================================
# 18. DATA RECENCY AND CHANGES
# ============================================================================

# Maximum age (days) of the latest observation before an indicator is treated as unavailable.
# Monthly data are published with a lag of ~2-6 weeks, quarterly data with ~1-3 months.
MAX_AGE = {"D": 30, "W": 45, "M": 150, "Q": 270}


def is_current(s: pd.Series, freq: str, today: date | None = None) -> bool:
    """False if the series is empty or its latest observation is older than MAX_AGE for its frequency.

    Some free sources stop updating (e.g. Japanese CPI): such data are shown as N/A instead of as if current.
    """
    # No series, or only missing values: not current.
    if s is None or s.dropna().empty:
        return False
    # `today` can be passed in by tests; otherwise the real date is used.
    today = today or date.today()
    # Age of the latest observation in days, compared with the limit for the series' frequency.
    return (today - s.dropna().index[-1].date()).days <= MAX_AGE.get(freq, 150)


def change_over(s: pd.Series, months: int) -> float:
    """Change of the latest value versus the value ``months`` calendar months earlier (as-of lookup, no interpolation)."""
    # Remove missing values.
    s = s.dropna()
    # Empty series: no change.
    if s.empty:
        return np.nan
    # All observations dated at least `months` months before the latest one; the last of them is the reference.
    ref = s.loc[: s.index[-1] - pd.DateOffset(months=months)]
    return float(s.iloc[-1] - ref.iloc[-1]) if len(ref) else np.nan


def trend_word(delta: float, tol: float) -> str:
    """"rising" / "falling" / "stable" depending on whether the change exceeds the tolerance ``tol``."""
    # np.isfinite is False for NaN or infinity: no trend word in that case.
    if not np.isfinite(delta):
        return ""
    return "rising" if delta > tol else "falling" if delta < -tol else "stable"


# ============================================================================
# 19. READINGS
# ============================================================================

def inflation_reading(value: float, delta_3m: float, target: float | None) -> str:
    """Inflation label: position vs target (within +/- 0.5 pp = "near") and the 3-month trend (+/- 0.2 pp)."""
    # The label is built from up to two parts joined with " · ".
    parts = []
    # Part 1 (only if the economy has a target and the value is known): position vs target.
    if target is not None and np.isfinite(value):
        # Distance from the central bank's target, in percentage points.
        gap = value - target
        # More than 0.5 point above the target = "Above", more than 0.5 below = "Below", else "Near".
        parts.append(f"Above the {target:g}% target" if gap > 0.5 else f"Below the {target:g}% target" if gap < -0.5 else f"Near the {target:g}% target")
    # Part 2: direction over the last 3 months (rising / falling / stable).
    t = trend_word(delta_3m, 0.2)
    if t:
        parts.append(f"{t} over 3 months")
    return " · ".join(parts)


def unemployment_reading(delta_6m: float) -> str:
    """Unemployment label: a rise of more than 0.2 pp in 6 months = labour market cooling; a fall = tightening."""
    # Unknown change: no label.
    if not np.isfinite(delta_6m):
        return ""
    # Unemployment up more than 0.2 point in 6 months = the labour market is cooling.
    if delta_6m > 0.2:
        return f"Up {delta_6m:.1f} pp in 6 months · labour market cooling"
    # Down more than 0.2 point = tightening (fewer people looking for work).
    if delta_6m < -0.2:
        return f"Down {abs(delta_6m):.1f} pp in 6 months · labour market tightening"
    return "Stable over 6 months"


def growth_reading(value: float) -> str:
    """Real GDP growth label (developed-economy scale): < 0 contraction, < 1% weak, < 2.5% moderate, else strong."""
    # Unknown value: no label.
    if not np.isfinite(value):
        return ""
    # Negative growth = the economy is shrinking.
    if value < 0:
        return "Contraction"
    return "Weak growth" if value < 1 else "Moderate growth" if value < 2.5 else "Strong growth"


def policy_reading(delta_6m: float) -> str:
    """Policy-rate label: change over 6 months in basis points ("Cut 50 bp over 6 months")."""
    # Unknown change: no label.
    if not np.isfinite(delta_6m):
        return ""
    # Change of the policy rate in % x 100 = basis points (0.25% = 25 bp).
    bp = round(delta_6m * 100)
    # No change at all over 6 months.
    if bp == 0:
        return "Unchanged over 6 months"
    return f"{'Cut' if bp < 0 else 'Raised'} {abs(bp)} bp over 6 months"


def real_rate_reading(real: float) -> str:
    """Real policy rate label: > 1% restrictive, 0-1% mildly restrictive, < 0 accommodative."""
    # Unknown value: no label.
    if not np.isfinite(real):
        return ""
    # Thresholds: above 1% restrictive, 0 to 1% mildly restrictive, below 0 accommodative.
    if real > 1:
        return "Restrictive: rates well above inflation"
    if real >= 0:
        return "Mildly restrictive"
    return "Accommodative: rates below inflation"
