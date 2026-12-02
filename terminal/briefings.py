"""Market Briefings: the short paragraph (about 4 sentences, at most ~70 words) at the top of six pages.

Goal
    Add analysis on top of the tables instead of repeating them: say whether a move is significant, connect
    moves across assets (equities vs yields, gold vs real yields, EUR/USD vs rate differentials, safe-haven
    currencies vs the VIX), point out divergences and name the next scheduled catalyst.

How a briefing is generated - deterministic rules, no AI
    Each page has a generator (_gen_overview, _gen_equities, _gen_rates, _gen_fx, _gen_commodities, _gen_macro).
    Every sentence comes from an explicit rule applied to stored data, and is only written when its inputs
    exist, are recent and the signal is material. A quiet market therefore gives a shorter briefing - or none
    (hidden when fewer than two sentences survive).
    * Significance ("sigma"): a move is divided by its typical size, i.e. the 1-month realised volatility scaled
      to the horizon: z = move / (annual vol x sqrt(days / 252)). 1.7 sigma = 1.7 times a typical move.
    * Style: facts in plain or **bold** text; interpretation in *italics*.
    * Headlines are deliberately not used to explain moves: free RSS headlines cannot be reliably linked to price
      moves, and the dashboard never claims a cause it cannot support.

Caching (why the briefing does not change on every click)
    The text is stored in the database with a "fingerprint" of its inputs (latest observation date of each
    input). It is regenerated only when an input changes, after TTL_SECONDS (3 hours), or when the user clicks
    the refresh icon. If regeneration fails, the last valid briefing is shown with a warning.

Used by ui.market_briefing(), which displays the box and starts background downloads of missing inputs.
"""


from __future__ import annotations

import re
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd

from terminal import analytics, market_data, storage
from terminal.analytics import classify_curve_move
from terminal.catalog import INSTRUMENTS, filter_instruments, ids
from terminal.config import fmt_date, get_logger

# Logger of this module.
log = get_logger("briefings")


# ============================================================================
# 1. SETTINGS, INPUTS AND SOURCES OF EACH BRIEFING
# ============================================================================

# A stored briefing is regenerated after 3 hours at the latest.
TTL_SECONDS = 3 * 3600
# Longest briefing allowed; lower-priority sentences are dropped beyond it (see _trim).
MAX_WORDS = 70

# Inputs per briefing: price ids, curves and economic series (used for the fingerprint and to
# download anything missing in the background).
INPUTS: dict[str, dict[str, list[str]]] = {
    "overview": {"px": ["SPX", "SXXP", "NKY", "VIX", "UST10Y", "DXY", "CO1", "GC1", "HG1", "EURUSD", "USDJPY", "BTC"], "curves": [], "econ": []},
    "equities": {"px": ["SPX", "NDX", "SXXP", "SMI", "NKY", "HSI", "EEM", "RSP", "SPY", "UST10Y", "VIX"]
                 + ids(filter_instruments(asset_class="Sector", region="North America")), "curves": [], "econ": []},
    "rates": {"px": [], "curves": ["UST", "DE"], "econ": ["US_REAL10", "US_BE10", "US_EFFR", "US_HY_OAS"]},
    "fx": {"px": ["DXY", "EURUSD", "USDJPY", "USDCHF", "GBPUSD", "AUDUSD", "USDCAD", "NZDUSD", "VIX"], "curves": ["UST", "DE"], "econ": []},
    "commodities": {"px": ["CL1", "CO1", "GC1", "SI1", "HG1", "DXY"], "curves": [], "econ": ["US_REAL10", "US_CRUDE_STOCKS"]},
    "macro": {"px": [], "curves": [], "econ": ["US_CPI", "US_CORE_PCE", "US_UNRATE", "US_FF_UPPER", "EA_HICP"]},
}
# Sources listed under each briefing, so the reader knows where the facts come from.
SOURCES = {
    "overview": ["Yahoo Finance (delayed daily closes)", "Fed & ECB meeting calendars"],
    "equities": ["Yahoo Finance indices & sector ETFs (delayed daily closes)", "Fed & ECB meeting calendars"],
    "rates": ["FRED / US Treasury (CMT curve, TIPS, breakevens, EFFR, ICE BofA OAS)", "Deutsche Bundesbank (Bund curve)", "Fed & ECB meeting calendars"],
    "fx": ["Yahoo Finance FX & DXY (delayed)", "FRED / Bundesbank 2Y yields (German Bund as EUR proxy)", "Fed & ECB meeting calendars"],
    "commodities": ["Yahoo Finance front-month futures (delayed)", "U.S. EIA weekly petroleum data", "FRED 10Y TIPS real yield"],
    "macro": ["FRED (BLS, BEA, Federal Reserve)", "Eurostat (HICP)", "Fed & ECB meeting calendars"],
}
# Trading days in each horizon, used to scale volatility to the horizon (_sigma).
WINDOW_DAYS = {"1W": 5, "1M": 21}


# ============================================================================
# 2. HELPERS: DATA ACCESS, SIGNIFICANCE AND FORMATTING
# ============================================================================

def _snap(px: list[str]) -> pd.DataFrame:
    """Snapshot rows (market_data.snapshot) of the given instruments, indexed by id."""
    # Snapshot rows (last value, changes, volatility...) of the briefing's instruments.
    s = market_data.snapshot([i for i in px if i in INSTRUMENTS])
    return s.set_index("id") if not s.empty else s


def _ok(s: pd.DataFrame, i: str, h: str = "1M") -> bool:
    """True if instrument ``i`` has a last value and a change over horizon ``h``."""
    return not s.empty and i in s.index and pd.notna(s.loc[i].get("last")) and pd.notna(s.loc[i].get(h))


def _sigma(s: pd.DataFrame, i: str, h: str = "1M") -> float:
    """Significance of the move over horizon ``h``: move / (1M annualised vol x sqrt(trading days in h / 252)).

    The square-root-of-time rule scales an annual volatility to the horizon (1M = 21 trading days). Works for
    prices (% and % vol) and for yields (bp and bp vol) alike.
    """
    # Snapshot row of instrument i (its last value, changes, volatility...).
    r = s.loc[i]
    # 1-month annualised volatility of the instrument (in % for prices, bp for yields).
    vol = r.get("vol_1m")
    # Volatility missing or zero: significance cannot be measured.
    if not (pd.notna(vol) and vol > 0):
        return np.nan
    # Move / volatility expected over the horizon = number of "typical moves" (sigma).
    return float(r[h] / (vol * np.sqrt(WINDOW_DAYS.get(h, 21) / 252)))


def _sig_txt(z: float) -> str:
    """Text for the significance: ", a 2.3 sigma move" when |z| >= 2, ", about 1.4 sigma" when |z| >= 1.2, else nothing."""
    # Unknown significance: say nothing.
    if not np.isfinite(z):
        return ""
    # 2 sigma or more: clearly unusual.
    if abs(z) >= 2:
        return f", a {abs(z):.1f}σ move"
    # Between 1.2 and 2 sigma: worth mentioning approximately.
    if abs(z) >= 1.2:
        return f", about {abs(z):.1f}σ"
    return ""


def _pct(v: float) -> str:
    """Format a % change with its sign (+1.2%)."""
    return f"{v:+.1f}%"


def _bp(v: float) -> str:
    """Format a basis-point change with its sign (+12 bp)."""
    return f"{v:+.0f} bp"


def _next_catalyst(days: int = 14, categories: tuple[str, ...] = ("Central bank",)) -> str | None:
    """Sentence naming the next central-bank decision in the next ``days`` days (from the stored calendar)."""
    # Scheduled events from today to `days` days ahead.
    cal = storage.load_calendar(date.today(), date.today() + timedelta(days=days))
    # Nothing scheduled in the window.
    if cal.empty:
        return None
    # Keep only the requested event types (central-bank decisions by default).
    cal = cal[cal["category"].isin(categories)]
    if cal.empty:
        return None
    # The earliest one.
    r = cal.sort_values("event_date").iloc[0]
    # Short name for the Fed and the ECB; otherwise the first 40 characters of the event title.
    who = {"Federal Reserve": "FOMC decision", "ECB": "ECB decision"}.get(str(r["source"]), str(r["event"])[:40])
    return f"Next catalyst: the **{who} on {fmt_date(r['event_date'])}**."


def _curve_change(cid: str, tenor: str, days: int = 30) -> tuple[float, float, pd.Timestamp] | None:
    """(latest yield, change in bp over ``days`` calendar days, date) for one tenor of a curve."""
    # Yield curve history (one column per maturity).
    w = market_data.curve_wide(cid)
    # Curve or maturity not available.
    if w.empty or tenor not in w:
        return None
    # History of this maturity without gaps; at least 5 points are needed.
    s = w[tenor].dropna()
    if len(s) < 5:
        return None
    # Yields at least `days` days before the latest one; the last of them is the reference.
    ref = s.loc[: s.index[-1] - pd.Timedelta(days=days)]
    # History shorter than `days`: no change can be measured.
    if ref.empty:
        return None
    # Latest yield (%), change in bp, date of the latest yield.
    return float(s.iloc[-1]), float((s.iloc[-1] - ref.iloc[-1]) * 100), s.index[-1]


def _econ_change(sid: str, days: int = 30) -> tuple[float, float, pd.Timestamp] | None:
    """(latest value, change over ``days`` calendar days, date) for an economic series (display units)."""
    # Economic series as displayed (e.g. % y/y); at least 3 points are needed.
    s = market_data.econ_display(sid)
    if len(s) < 3:
        return None
    # Values at least `days` days before the latest one; the last of them is the reference.
    ref = s.loc[: s.index[-1] - pd.Timedelta(days=days)]
    if ref.empty:
        return None
    return float(s.iloc[-1]), float(s.iloc[-1] - ref.iloc[-1]), s.index[-1]


def _fresh(d, max_days: int = 7) -> bool:
    """True if a date is at most ``max_days`` old (stale data must not drive a "today" narrative)."""
    return d is not None and pd.notna(d) and (date.today() - pd.Timestamp(d).date()).days <= max_days


def _trim(sentences: list[str]) -> str:
    """Join the sentences and drop the lowest-priority ones (kept in priority order) until <= MAX_WORDS.

    The "Next catalyst" sentence is kept last; the sentence before it is dropped first.
    """
    # Generators return "" for sentences that did not apply: remove them.
    out = [x for x in sentences if x]
    # Count words without the ** and * markdown marks; drop sentences until short enough.
    while len(out) > 2 and len(re.sub(r"[*_]", "", " ".join(out)).split()) > MAX_WORDS:
        # Drop the second-to-last sentence if the last one is "Next catalyst", else the last one.
        out.pop(-2 if out[-1].startswith("Next catalyst") else -1)
    return " ".join(out)


# ============================================================================
# 3. GENERATORS: ONE SET OF RULES PER PAGE
# ============================================================================

def _gen_fx() -> tuple[list[str], str] | None:
    """FX rules: dollar trend over 1M with significance; strongest/weakest G10 currency (basket method);
    EUR/USD vs the US-German 2Y spread (consistent with rate differentials or not); safe-haven pattern
    (VIX up while CHF and JPY gain).
    """
    # Snapshot rows of the FX inputs.
    s = _snap(INPUTS["fx"]["px"])
    # No recent dollar index: no FX briefing at all (better nothing than a stale story).
    if not _ok(s, "DXY") or not _fresh(s.loc["DXY"]["last_date"]):
        return None
    # Sentences of the briefing, in priority order.
    out = []
    # (base, quote) of each USD pair, stored in the instrument's tags.
    legs = {i: INSTRUMENTS[i].tags for i in ["EURUSD", "USDJPY", "USDCHF", "GBPUSD", "AUDUSD", "USDCAD", "NZDUSD"] if i in INSTRUMENTS}
    # USD value of each currency over time (see analytics.usd_value_frame).
    v = analytics.usd_value_frame({i: market_data.series(i) for i in legs}, legs)
    # 1-month change of each currency against the average of the others (strongest first).
    strength = analytics.currency_changes(v, "Basket", analytics.horizon_start(v.dropna(how="all").index[-1], "1M")) if not v.empty else pd.Series(dtype=float)
    # 1-month change of the dollar index and its significance.
    dxy, z = s.loc["DXY"]["1M"], _sigma(s, "DXY")
    word = "strengthened" if dxy > 0 else "weakened"
    # Extra sentence about the strongest/weakest currency (empty if not enough data).
    lead = ""
    # Name the strongest and weakest G10 currencies.
    if len(strength) >= 4:
        # First and last of the ranking (sorted from strongest to weakest).
        top, bot = strength.index[0], strength.index[-1]
        if top == "USD":
            lead = f" It was the strongest G10 currency; **{bot}** was the weakest."
        elif bot == "USD":
            lead = f" It was the weakest G10 currency; **{top}** was the strongest."
        else:
            lead = f" **{top}** led and **{bot}** lagged the G10 basket."
    # Sentence 1: the dollar's move, its significance and the G10 leaders.
    out.append(f"The **dollar {word}** over the month (DXY {_pct(dxy)}{_sig_txt(z)}).{lead}")
    # 2-year yields drive short-term rate differentials (Germany stands in for the euro area).
    us = _curve_change("UST", "2Y")
    # 2-year yields of the US and Germany: (level, 1-month change in bp, date).
    de = _curve_change("DE", "2Y")
    # Only if both yields and EUR/USD are available.
    if us and de and _ok(s, "EURUSD"):
        # Change of the US-German 2Y spread over the month, in bp.
        d_spread = us[1] - de[1]
        # 1-month change of EUR/USD, in %.
        eurusd_1m = s.loc["EURUSD"]["1M"]
        # Only comment when both moves are material (>= 5 bp and >= 0.5%).
        if abs(d_spread) >= 5 and abs(eurusd_1m) >= 0.5:
            # Did the US-German spread widen or narrow?
            verb = "widened" if d_spread > 0 else "narrowed"
            # Wider US-minus-German spread usually means a weaker EUR/USD: opposite signs = consistent.
            if np.sign(eurusd_1m) == -np.sign(d_spread):
                # Sentence 2: EUR/USD compared with the rate differential.
                out.append(f"EUR/USD {_pct(eurusd_1m)} as the US–German 2Y spread {verb} {abs(d_spread):.0f} bp: *consistent with rate differentials*.")
            else:
                out.append(f"EUR/USD {_pct(eurusd_1m)} although the US–German 2Y spread {verb} {abs(d_spread):.0f} bp: *rate differentials do not explain the move*.")
    # Sentence 3 (if the data exist): safe-haven behaviour of CHF and JPY.
    if _ok(s, "VIX") and _ok(s, "USDCHF") and _ok(s, "USDJPY"):
        # Change of the VIX in points, recovered from its % change: last - last / (1 + r).
        vix_pts = s.loc["VIX"]["last"] - s.loc["VIX"]["last"] / (1 + s.loc["VIX"]["1M"] / 100)
        # Performance of the franc and the yen themselves (inverse of USD/CHF and USD/JPY).
        chf = analytics.inverse_return(s.loc["USDCHF"]["1M"] / 100) * 100
        jpy = analytics.inverse_return(s.loc["USDJPY"]["1M"] / 100) * 100
        # VIX up 3+ points while both CHF and JPY gain more than 0.5% = a classic safe-haven pattern.
        if vix_pts >= 3 and chf > 0.5 and jpy > 0.5:
            out.append(f"With VIX up {vix_pts:.1f} pts, **CHF** ({_pct(chf)}) and **JPY** ({_pct(jpy)}) gained vs USD: *a safe-haven pattern*.")
        elif vix_pts >= 3 and jpy < -0.5:
            out.append(f"JPY fell {abs(jpy):.1f}% vs USD despite VIX rising {vix_pts:.1f} pts: *the yen is not trading as a haven this month*.")
        elif vix_pts <= -3 and chf < -0.5 and jpy < -0.5:
            out.append(f"Havens softened (CHF {_pct(chf)}, JPY {_pct(jpy)} vs USD) as VIX fell {abs(vix_pts):.1f} pts: *risk-on conditions*.")
    # Last sentence: the next central-bank decision ("" if none is scheduled).
    out.append(_next_catalyst() or "")
    return out, fmt_date(s.loc["DXY"]["last_date"])


def _gen_equities() -> tuple[list[str], str] | None:
    """Equity rules: regional leader/laggard over 1M; US sector spread and cyclical vs defensive tilt;
    equal-weight vs cap-weight S&P 500 (a breadth proxy: narrow rallies are led by a few mega caps);
    unusual S&P 500 + VIX co-movement.
    """
    # Snapshot rows of the equity inputs.
    s = _snap(INPUTS["equities"]["px"])
    # Six regional benchmarks; at least four are needed for a global statement.
    core = [i for i in ["SPX", "SXXP", "SMI", "NKY", "HSI", "EEM"] if _ok(s, i)]
    # Fewer than 4 regions with data, or stale S&P 500 data: no briefing.
    if len(core) < 4 or not _fresh(s.loc["SPX"]["last_date"] if "SPX" in s.index else None):
        return None
    # Sentences of the briefing, in priority order.
    out = []
    # 1-month returns of the regional benchmarks.
    r = s.loc[core, "1M"].astype(float)
    # idxmax / idxmin give the id of the best and the worst performer.
    best, worst = r.idxmax(), r.idxmin()
    # The median move gives the overall tone (robust to one extreme market).
    tone = "higher" if r.median() > 0.5 else "lower" if r.median() < -0.5 else "little changed"
    # Sentence 1: overall tone, leader and laggard.
    out.append(f"Global equities are **{tone}** over the month (median {_pct(r.median())}), led by **{s.loc[best]['name']}** ({_pct(r[best])}) "
               f"while **{s.loc[worst]['name']}** lagged ({_pct(r[worst])}).")
    # US sector ETFs with data.
    sec = [i for i in ids(filter_instruments(asset_class="Sector", region="North America")) if _ok(s, i)]
    # At least 6 sectors are needed for a meaningful comparison.
    if len(sec) >= 6:
        # 1-month returns of the sectors; best and worst.
        sr = s.loc[sec, "1M"].astype(float)
        top, bot = sr.idxmax(), sr.idxmin()
        # Sector ETFs tagged cyclical vs defensive in the catalogue.
        cyc = [i for i in sec if INSTRUMENTS[i].tags and "Cyclical" in INSTRUMENTS[i].tags[0]]
        # Sectors tagged defensive in the catalogue.
        dfn = [i for i in sec if INSTRUMENTS[i].tags and "Defensive" in INSTRUMENTS[i].tags[0]]
        # Average cyclical return minus average defensive return, in percentage points.
        tilt = s.loc[cyc, "1M"].mean() - s.loc[dfn, "1M"].mean() if cyc and dfn else np.nan
        # Name the tilt only if the gap exceeds 1.5 points.
        tilt_txt = (", *a cyclical tilt*" if tilt > 1.5 else ", *a defensive tilt*" if tilt < -1.5 else "") if np.isfinite(tilt) else ""
        # Sentence 2: gap between the best and worst sector, plus the tilt.
        out.append(f"In the US, **{s.loc[top]['sub_class']}** outpaced **{s.loc[bot]['sub_class']}** by {sr[top] - sr[bot]:.1f} pp{tilt_txt}.")
    # Sentence 3: breadth, from equal-weight vs cap-weight S&P 500.
    if _ok(s, "RSP") and _ok(s, "SPY"):
        # Equal-weight (RSP) minus cap-weight (SPY) S&P 500 return.
        gap = s.loc["RSP"]["1M"] - s.loc["SPY"]["1M"]
        # Equal-weight lagging by 1.5 points or more: a few big stocks drive the index.
        if gap <= -1.5:
            out.append(f"Equal-weight S&P lagged cap-weight by {abs(gap):.1f} pp: *leadership is narrow*.")
        elif gap >= 1.5:
            out.append(f"Equal-weight S&P beat cap-weight by {gap:.1f} pp: *participation is broadening*.")
    # S&P 500 up more than 1% while the VIX rose more than 10%: unusual.
    if _ok(s, "SPX") and _ok(s, "VIX") and s.loc["SPX"]["1M"] > 1 and s.loc["VIX"]["1M"] > 10:
        out.append("*Unusually*, the S&P 500 and VIX rose together, *a sign of hedging demand into the rally*.")
    # Last sentence: next central-bank decision or earnings event within 14 days.
    out.append(_next_catalyst(14, ("Central bank", "Earnings")) or "")
    return out, fmt_date(s.loc["SPX"]["last_date"])


def _gen_rates() -> tuple[list[str], str] | None:
    """Rates rules: bull/bear steepening or flattening of 2Y vs 10Y; 10Y change split into real yield and
    breakeven inflation (nominal = real + breakeven); 2Y vs fed funds (cuts or hikes priced); US-Bund spread;
    high-yield credit spreads.
    """
    # 2Y and 10Y Treasury yields: (level, 1-month change in bp, date).
    two, ten = _curve_change("UST", "2Y"), _curve_change("UST", "10Y")
    # Missing or stale: no rates briefing.
    if not two or not ten or not _fresh(ten[2]):
        return None
    # Sentences of the briefing, in priority order.
    out = []
    # Bull/bear steepening or flattening from the 2Y and 10Y changes.
    regime = classify_curve_move(two[1], ten[1], threshold_bp=3)
    # Sentence 1: curve move with the levels and changes of the 2Y and 10Y.
    out.append(f"Treasuries show a **{regime.lower()}** over the month: 2Y {_bp(two[1])} to {two[0]:.2f}%, 10Y {_bp(ten[1])} to {ten[0]:.2f}%.")
    # 10Y real yield and 10Y breakeven inflation (nominal yield = real + breakeven).
    real, be = _econ_change("US_REAL10"), _econ_change("US_BE10")
    # Only when the 10Y moved at least 8 bp.
    if real and be and abs(ten[1]) >= 8:
        # Changes of the real yield and of breakeven inflation, converted from % to bp.
        dr, db = real[1] * 100, be[1] * 100
        # Which part explains most of the move?
        main = "real yields" if abs(dr) >= abs(db) else "inflation breakevens"
        out.append(f"The 10Y move came mainly from **{main}** (real {_bp(dr)}, breakeven {_bp(db)}), "
                   f"*{'a growth / policy repricing' if main == 'real yields' else 'an inflation-expectations story'}*.")
    # Effective fed funds rate (the Fed's overnight rate).
    effr = market_data.econ_raw("US_EFFR")
    if len(effr):
        # 2Y yield minus the effective fed funds rate, in bp: negative = market expects cuts.
        gap = (two[0] - effr.iloc[-1]) * 100
        # Comment only if the gap is at least 20 bp.
        if abs(gap) >= 20:
            out.append(f"The 2Y sits {abs(gap):.0f} bp {'below' if gap < 0 else 'above'} the fed funds rate, "
                       f"*consistent with markets pricing {'cuts' if gap < 0 else 'hikes'}* (term premium included).")
    # German 10Y: compare its move with the US 10Y.
    bund = _curve_change("DE", "10Y")
    if bund and abs(ten[1] - bund[1]) >= 10:
        out.append(f"Bunds moved {_bp(bund[1])}, so the US–German 10Y spread {'widened' if ten[1] > bund[1] else 'narrowed'} {abs(ten[1] - bund[1]):.0f} bp.")
    # US high-yield credit spread: comment if it moved 25 bp or more.
    hy = _econ_change("US_HY_OAS")
    if hy and abs(hy[1] * 100) >= 25:
        out.append(f"High-yield spreads {'widened' if hy[1] > 0 else 'tightened'} {abs(hy[1] * 100):.0f} bp, *{'a risk-off signal from credit' if hy[1] > 0 else 'supportive credit conditions'}*.")
    # Last sentence: the next central-bank decision.
    out.append(_next_catalyst() or "")
    return out, fmt_date(ten[2])


def _gen_commodities() -> tuple[list[str], str] | None:
    """Commodity rules: biggest 1M move with significance; crude stocks vs their 5-year seasonal norm;
    gold vs real yields; dollar headwind/tailwind; contract-roll warning when Brent and WTI diverge > 5 pp.
    """
    # Snapshot rows of the commodity inputs.
    s = _snap(INPUTS["commodities"]["px"])
    # Brent and gold needed, with recent Brent data.
    if not (_ok(s, "CO1") and _ok(s, "GC1")) or not _fresh(s.loc["CO1"]["last_date"]):
        return None
    # Sentences of the briefing, in priority order.
    out = []
    # Brent and WTI usually move together; a large gap signals a contract-roll distortion.
    roll_gap = abs(s.loc["CO1"]["1M"] - s.loc["CL1"]["1M"]) if _ok(s, "CL1") else 0.0
    # If Brent and WTI disagree a lot, use WTI as the oil reference.
    oil = "CL1" if roll_gap > 5 else "CO1"  # Brent vs WTI gap > 5 pp: continuous-contract roll likely distorts one series
    # Candidates for "biggest move": oil, gold, copper, silver (those with data).
    cands = [i for i in [oil, "GC1", "HG1", "SI1"] if _ok(s, i)]
    # The commodity with the largest absolute 1M move.
    lead = max(cands, key=lambda k: abs(s.loc[k]["1M"]))
    # Short text listing the other commodities' moves.
    others = ", ".join(f"{s.loc[i]['name'].split(' (')[0]} {_pct(s.loc[i]['1M'])}" for i in cands if i != lead)
    # Sentence 1: the biggest move with its significance, then the others.
    out.append(f"The month's biggest move is **{s.loc[lead]['name']}** ({_pct(s.loc[lead]['1M'])}{_sig_txt(_sigma(s, lead))}); {others}.")
    # Warn about contract rolls when Brent and WTI differ by more than 5 points.
    if roll_gap > 5:
        out.append(f"Brent and WTI front-month series differ by {roll_gap:.0f} pp over the month, *so treat oil returns with care: contract rolls distort continuous futures*.")
    # Weekly US crude inventories (EIA).
    inv = market_data.econ_raw("US_CRUDE_STOCKS")
    # More than ~6 years of weekly data are needed for a 5-year seasonal comparison.
    if len(inv) > 300:
        # Latest inventory level.
        last = inv.iloc[-1]
        # Seasonal comparison: same ISO week in each of the previous 5 years.
        wk = inv.index[-1].isocalendar().week
        # Same week of the year in each of the previous 5 years.
        hist = inv[(inv.index.isocalendar().week.values == wk) & (inv.index.year >= inv.index[-1].year - 5) & (inv.index.year < inv.index[-1].year)]
        # At least 3 comparable years.
        if len(hist) >= 3:
            # Inventories vs their 5-year average for this week of the year, in %.
            dev = (last / hist.mean() - 1) * 100
            # Comment only if inventories differ by 3% or more from the norm.
            if abs(dev) >= 3:
                side = "above" if dev > 0 else "below"
                # High stocks with falling oil (or low stocks with rising oil) = consistent.
                fit = (dev > 0) == (s.loc["CO1"]["1M"] < 0)
                out.append(f"US crude stocks are {abs(dev):.0f}% {side} their 5-year seasonal norm, "
                           f"*{'consistent with' if fit else 'at odds with'} the oil price move*.")
    # 1-month change of the 10Y real yield.
    real = _econ_change("US_REAL10")
    # Comment if real yields moved 10 bp or more and gold moved 1% or more.
    if real and abs(real[1] * 100) >= 10 and abs(s.loc["GC1"]["1M"]) >= 1:
        # Gold usually falls when real yields rise (it pays no interest): opposite signs = usual link.
        inverse = np.sign(real[1]) != np.sign(s.loc["GC1"]["1M"])
        out.append(f"Gold {'rose' if s.loc['GC1']['1M'] > 0 else 'fell'} as 10Y real yields moved {_bp(real[1] * 100)}: "
                   f"*{'in line with its usual inverse link' if inverse else 'decoupled from real yields, pointing to other demand drivers'}*.")
    # Comment on the dollar if the DXY moved 1% or more.
    if _ok(s, "DXY") and abs(s.loc["DXY"]["1M"]) >= 1:
        out.append(f"The dollar's {_pct(s.loc['DXY']['1M'])} move is a {'headwind' if s.loc['DXY']['1M'] > 0 else 'tailwind'} for USD-priced commodities.")
    # Last sentence: the weekly EIA report is always the next oil catalyst.
    out.append("Next catalyst: the **EIA weekly petroleum report** (usually Wednesday).")
    return out, fmt_date(s.loc["CO1"]["last_date"])


def _gen_macro() -> tuple[list[str], str] | None:
    """Macro rules: US CPI 3-month trend; unemployment change; real policy rate (fed funds - core PCE);
    US vs euro-area inflation divergence; next catalyst.
    """
    # US CPI inflation (% y/y) and unemployment rate.
    cpi = market_data.econ_display("US_CPI")
    un = market_data.econ_display("US_UNRATE")
    # No macro briefing when CPI is older than ~2.5 months (it would describe old news).
    if len(cpi) < 5 or len(un) < 5 or (date.today() - cpi.index[-1].date()).days > 75:
        return None
    # Sentences of the briefing, in priority order.
    out = []
    # Change of the inflation rate over three monthly releases, in percentage points.
    d3 = cpi.iloc[-1] - cpi.iloc[-4]
    # Trend word from the 3-month change of inflation.
    trend = "eased" if d3 <= -0.2 else "picked up" if d3 >= 0.2 else "held steady"
    # Sentence 1: latest inflation, its month and the level three months earlier.
    out.append(f"US CPI inflation **{trend}** at {cpi.iloc[-1]:.1f}% y/y in {cpi.index[-1]:%b %Y} ({cpi.iloc[-4]:.1f}% three months earlier).")
    # Change of unemployment over three months.
    du = un.iloc[-1] - un.iloc[-4]
    # Comment only if it moved 0.2 point or more.
    if abs(du) >= 0.2:
        out.append(f"Unemployment {'rose' if du > 0 else 'fell'} {abs(du):.1f} pp in three months to {un.iloc[-1]:.1f}%, "
                   f"*{'a cooling labour market' if du > 0 else 'a tightening labour market'}*.")
    # Core PCE inflation and the upper bound of the fed funds target range.
    pce, ff = market_data.econ_display("US_CORE_PCE"), market_data.econ_raw("US_FF_UPPER")
    # Both available: compute the real policy rate.
    if len(pce) and len(ff):
        # Real policy rate = upper fed funds target - core PCE inflation.
        real = ff.iloc[-1] - pce.iloc[-1]
        out.append(f"With core PCE at {pce.iloc[-1]:.1f}%, the real policy rate is about {real:+.1f}%, "
                   f"*{'restrictive' if real > 0.5 else 'accommodative' if real < -0.5 else 'close to neutral'}*.")
    # Euro-area inflation: does it move the other way from US inflation?
    ea = market_data.econ_display("EA_HICP")
    if len(ea) >= 4:
        # 3-month change of euro-area inflation.
        dea = ea.iloc[-1] - ea.iloc[-4]
        # Opposite directions, both material: a divergence worth noting.
        if np.sign(dea) != np.sign(d3) and abs(dea) >= 0.2 and abs(d3) >= 0.2:
            out.append(f"Euro-area inflation moved the other way ({ea.iloc[-4]:.1f}% → {ea.iloc[-1]:.1f}%), *a policy divergence to watch*.")
    # Last sentence: next central-bank decision within 21 days.
    out.append(_next_catalyst(21) or "")
    return out, fmt_date(cpi.index[-1])


def _gen_overview() -> tuple[list[str], str] | None:
    """Overview rules: weekly risk tone (S&P 500, VIX in points); stocks vs 10Y yields consistency;
    the most unusual daily move (|z| >= 2); next central-bank decision.
    """
    # Snapshot rows of the overview inputs.
    s = _snap(INPUTS["overview"]["px"])
    # No recent weekly S&P 500 data: no overview briefing.
    if not _ok(s, "SPX", "1W") or not _fresh(s.loc["SPX"]["last_date"]):
        return None
    # Sentences of the briefing, in priority order.
    out = []
    # 1-week S&P 500 return.
    spx = s.loc["SPX"]["1W"]
    # Weekly VIX change in points (see _gen_fx).
    vix = s.loc["VIX"]["last"] - s.loc["VIX"]["last"] / (1 + s.loc["VIX"]["1W"] / 100) if _ok(s, "VIX", "1W") else np.nan
    # Tone: improved, deteriorated or mixed, from the S&P 500 and the VIX.
    tone = "improved" if spx > 0.5 and not (vix > 2) else "deteriorated" if spx < -0.5 else "was mixed"
    # Sentence 1: weekly risk tone.
    out.append(f"Risk appetite **{tone}** this week: S&P 500 {_pct(spx)}" + (f", VIX {vix:+.1f} pts." if np.isfinite(vix) else "."))
    # Stocks vs yields: only if the 10Y moved 8 bp or more and stocks 0.5% or more.
    if _ok(s, "UST10Y", "1W") and abs(s.loc["UST10Y"]["1W"]) >= 8 and abs(spx) >= 0.5:
        # 1-week change of the 10Y yield, in bp.
        y = s.loc["UST10Y"]["1W"]
        # Four combinations of stocks up/down and yields up/down, each with its usual reading.
        if spx > 0 and y > 0:
            out.append(f"Stocks rose despite a {_bp(y)} rise in 10Y yields, *consistent with growth optimism rather than rate relief*.")
        elif spx > 0 > y:
            out.append(f"Lower 10Y yields ({_bp(y)}) *coincided with* the equity gains.")
        elif spx < 0 < y:
            out.append(f"Higher 10Y yields ({_bp(y)}) and falling stocks *point to rate pressure*.")
        else:
            out.append(f"Stocks and yields ({_bp(y)}) fell together, *a growth-scare pattern*.")
    # Today's move z-score of each input; the largest |z| >= 2 is mentioned.
    z = {i: s.loc[i].get("move_z") for i in s.index if pd.notna(s.loc[i].get("move_z"))}
    # At least one instrument has a z-score.
    if z:
        # The instrument with the largest absolute z-score.
        i = max(z, key=lambda k: abs(z[k]))
        # Mention it only if |z| >= 2.
        if abs(z[i]) >= 2:
            out.append(f"The most unusual daily move was **{s.loc[i]['name']}** ({_pct(s.loc[i]['1D']) if s.loc[i].get('change_unit') != 'bp' else _bp(s.loc[i]['1D'])}, {abs(z[i]):.1f}σ).")
    # Last sentence: the next central-bank decision.
    out.append(_next_catalyst() or "")
    return out, fmt_date(s.loc["SPX"]["last_date"])


# Page name -> generator function.
GENERATORS = {"overview": _gen_overview, "equities": _gen_equities, "rates": _gen_rates, "fx": _gen_fx,
              "commodities": _gen_commodities, "macro": _gen_macro}


# ============================================================================
# 4. CACHE AND PUBLIC FUNCTIONS
# ============================================================================

def fingerprint(asset: str) -> str:
    """Fingerprint of a briefing's inputs: today's date + latest observation date of every input dataset.

    Read from series_meta (one cheap query). If nothing new was stored, the fingerprint is unchanged and the
    cached text is reused.
    """
    # Inputs of this briefing (prices, curves, economic series).
    spec = INPUTS[asset]
    # Bookkeeping keys of every input dataset of this briefing.
    keys = [f"px:{i}" for i in spec["px"]] + [f"curve:{c}" for c in spec["curves"]] + [f"econ:{e}" for e in spec["econ"]]
    # Their bookkeeping rows (last observation date of each).
    meta = storage.get_meta(keys)
    # "px:SPX:2026-12-01|px:VIX:2026-12-01|...": changes as soon as any input has a new observation.
    obs = "" if meta.empty else "|".join(f"{r.series_key}:{r.last_obs}" for r in meta.sort_values("series_key").itertuples())
    return f"{date.today()}|{obs}"


def missing_inputs(asset: str) -> dict[str, list[str]]:
    """Inputs of a briefing that were never downloaded (the UI downloads them in the background)."""
    # Inputs of this briefing.
    spec = INPUTS[asset]
    # Instruments with stored prices; the others are missing.
    have_px = storage.last_price_dates(spec["px"])
    return {"px": [i for i in spec["px"] if i not in have_px],
            "curves": [c for c in spec["curves"] if c not in storage.curve_last_dates(spec["curves"])],
            "econ": [e for e in spec["econ"] if e not in storage.econ_last_dates(spec["econ"])]}


def generate(asset: str) -> dict | None:
    """Run the generator of ``asset``; None if fewer than two sentences could be produced."""
    # Run this page's generator function.
    res = GENERATORS[asset]()
    # The generator found its key data missing or stale.
    if res is None:
        return None
    # The generator returns (list of sentences, date of the data).
    sentences, asof = res
    # Join the sentences and shorten to MAX_WORDS.
    text = _trim(sentences)
    # One sentence is not a briefing: show nothing instead.
    if len([x for x in sentences if x]) < 2:
        return None
    return {"text": text, "asof": asof, "sources": SOURCES[asset], "method": "rule-based"}


def get_briefing(asset: str, force: bool = False) -> dict | None:
    """Return the briefing of ``asset``: from the cache when still valid, otherwise regenerated and stored.

    Valid = same fingerprint and younger than TTL_SECONDS, unless ``force`` (refresh icon). If generation raises
    an error, the previous briefing is returned with stale=True so the page never breaks because of it.
    """
    # Stored briefing (None if none) and the current fingerprint of its inputs.
    cached = storage.load_briefing(asset)
    fp = fingerprint(asset)
    # Reuse the stored text if its inputs are unchanged and it is less than 3 hours old.
    if cached and not force:
        # Age of the stored briefing in seconds.
        age = (datetime.now(timezone.utc) - pd.Timestamp(cached["generated_at"]).to_pydatetime()).total_seconds()
        # Same inputs and younger than 3 hours: reuse it.
        if cached["fingerprint"] == fp and age < TTL_SECONDS:
            return cached
    try:
        # Otherwise build a new one.
        b = generate(asset)
    except Exception as exc:  # noqa: BLE001 - never break a page because of a briefing
        # Log the error; the page keeps working.
        log.warning("briefing %s failed: %s", asset, exc)
        # Generation failed: show the previous text, flagged as possibly outdated.
        return {**cached, "stale": True} if cached else None
    # Not enough material for a briefing: show nothing.
    if b is None:
        return None
    # Store the new text with its fingerprint, then read it back (same format as the cached path).
    storage.save_briefing(asset, b["text"], b["sources"], b["asof"], b["method"], fp)
    # Read back what was stored (same format as the cached path).
    out = storage.load_briefing(asset)
    return out
