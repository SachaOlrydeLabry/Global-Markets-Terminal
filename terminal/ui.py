"""Streamlit building blocks shared by the pages: formatting, headers, selectors, cards, tables, charts and the
analytics workspace, plus the Market Briefing box.

How a Streamlit page works (useful to read the pages)
    A page is a plain Python script executed from top to bottom. Every widget call (st.segmented_control,
    st.selectbox ...) returns the user's current choice. When the user clicks something, Streamlit RE-RUNS the
    whole script with the new value - there are no callbacks. Two consequences shape the code:
      * Expensive work must be cached (see market_data.py), otherwise every click would recompute it.
      * Sections are chosen with segmented controls (view_selector) rather than st.tabs: only the selected
        branch of the script runs, so hidden sections cost nothing.
    Each widget has a unique ``key``; Streamlit stores its value in st.session_state under that key.

HTML components
    Cards, the ticker tape and stat tiles are small HTML snippets (rendered with unsafe_allow_html=True) styled by
    the CSS in charts.py (part A). They only contain our own numbers and labels; any external text (headlines) is escaped
    with html.escape so it cannot inject markup.
"""


from __future__ import annotations

import html
import math
from datetime import date, datetime
from typing import Iterable

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from terminal import analytics, briefings, charts, data_updates, market_data
from terminal.catalog import INSTRUMENTS, REGIONS
from terminal.charts import PLOTLY_CONFIG, direction_color, palette, plotly_template
from terminal.config import fmt_date, fmt_datetime
from terminal.data_updates import get_background

# ============================================================================
# 1. NUMBER FORMATTING
# ============================================================================

def is_num(v) -> bool:
    """True for a finite int/float (NaN and infinity count as missing)."""
    return isinstance(v, (int, float, np.integer, np.floating)) and math.isfinite(float(v))


def fmt_num(v, d: int = 2, na: str = "N/A") -> str:
    """Compact number: 1.23T / 4.56B / 7.89M above a million, thousands separators otherwise."""
    # Missing value: show "N/A" (or the text passed as `na`).
    if not is_num(v):
        return na
    # Pick the unit from the size of the number (T = trillion, B = billion, M = million).
    av = abs(v)
    # 1e12 = 1,000,000,000,000 (a trillion): show e.g. "2.35T".
    if av >= 1e12:
        return f"{v / 1e12:,.2f}T"
    # Billions: "4.56B".
    if av >= 1e9:
        return f"{v / 1e9:,.2f}B"
    # Millions: "7.89M".
    if av >= 1e6:
        return f"{v / 1e6:,.2f}M"
    # Ten thousand or more: no decimals, with thousands separators (12,345).
    if av >= 10000:
        return f"{v:,.0f}"
    return f"{v:,.{d}f}"


def fmt_level(v, quote_type: str = "") -> str:
    """Price level for display: 4 decimals for FX rates below 20, "4.215%" for yields, 2 decimals otherwise."""
    # Missing value: N/A.
    if not is_num(v):
        return "N/A"
    # FX rates need 4 decimals (EUR/USD 1.0842), except large ones such as USD/JPY 155.20.
    if quote_type == "fx":
        return f"{v:,.4f}" if v < 20 else f"{v:,.2f}"
    # Yields: three decimals and a % sign (4.215%).
    if quote_type == "yield":
        return f"{v:.3f}%"
    return f"{v:,.2f}"


def fmt_change(v, unit: str = "%", d: int = 2) -> str:
    """Signed change with an arrow: "▲ +1.25%" for returns, "▲ +12.0 bp" for yields."""
    # Missing value: N/A.
    if not is_num(v):
        return "N/A"
    # Arrow shape repeats the sign for readers who cannot rely on colours.
    arrow = "▲" if v > 0 else ("▼" if v < 0 else "■")
    # Yields: change in basis points with one decimal.
    if unit == "bp":
        return f"{arrow} {v:+.1f} bp"
    return f"{arrow} {v:+.{d}f}%"


def chg_html(v, unit: str = "%", price_like: bool = True) -> str:
    """Coloured HTML for a change (green/red for prices, blue/amber for yields and volatility)."""
    return f'<span style="color:{direction_color(v, price_like)}">{fmt_change(v, unit)}</span>'


def sparkline_svg(values: list[float], w: int = 62, h: int = 22, price_like: bool = True) -> str:
    """Tiny inline SVG line chart of the last 90 closes (drawn as text, much lighter than a Plotly chart)."""
    # Not a list of numbers: no sparkline.
    if not isinstance(values, (list, tuple, np.ndarray)):
        return ""
    # Keep only real numbers.
    vals = [v for v in values if is_num(v)]
    # A line needs at least two points.
    if len(vals) < 2:
        return ""
    # Scale the values to the small box: lowest value at the bottom, highest at the top.
    lo, hi = min(vals), max(vals)
    # Height of the range; `or 1.0` avoids dividing by zero when the line is flat.
    rng = hi - lo or 1.0
    # SVG polyline points "x,y x,y ...": x spreads the values evenly over the width; y is flipped
    # because SVG's y axis points down.
    pts = " ".join(f"{i * (w - 2) / (len(vals) - 1) + 1:.1f},{h - 1 - (v - lo) / rng * (h - 2):.1f}" for i, v in enumerate(vals))
    # Line colour = direction of the change over the 90 days.
    color = direction_color(vals[-1] - vals[0], price_like)
    return f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}"><polyline fill="none" stroke="{color}" stroke-width="1.3" points="{pts}"/></svg>'


# ============================================================================
# 2. PAGE LAYOUT: HEADERS, SECTIONS, NOTES
# ============================================================================

def page_header(title: str, subtitle: str = "", right: str = "") -> None:
    """Page title bar with subtitle and an optional right-aligned text (e.g. date and time)."""
    # unsafe_allow_html=True lets Streamlit display our HTML instead of showing it as text.
    st.markdown(
        # html.escape turns <, > and & into safe text, so labels can never be read as HTML.
        f'<div class="gmt-header"><h1>{html.escape(title)}</h1><span class="gmt-sub">{html.escape(subtitle)}</span>'
        f'<span class="gmt-sub" style="margin-left:auto">{right}</span></div>',
        unsafe_allow_html=True,
    )


def section(title: str, help_text: str | None = None) -> None:
    """Section title, with an optional ⓘ tooltip explaining the section."""
    # Optional ⓘ icon whose tooltip (title attribute) explains the section.
    tip = f' <span title="{html.escape(help_text)}" style="cursor:help;opacity:.6">ⓘ</span>' if help_text else ""
    # Section title styled by the .gmt-section CSS class.
    st.markdown(f'<div class="gmt-section">{html.escape(title)}{tip}</div>', unsafe_allow_html=True)


def source_note(text: str) -> None:
    """Small grey note citing the data sources and caveats."""
    # Small grey source note.
    st.markdown(f'<div class="gmt-source">{html.escape(text)}</div>', unsafe_allow_html=True)


def badge(text: str, cls: str = "") -> str:
    """Small label (PROXY, STALE ...) as HTML."""
    return f'<span class="gmt-badge {cls}">{html.escape(text)}</span>'


# ============================================================================
# 3. RENDERING CHARTS
# ============================================================================

def _has_date_x(fig: go.Figure) -> bool:
    """True if the figure's x-axis holds dates (to apply the house date format)."""
    # Look at the first x value of each trace (heatmaps and distributions have no date axis).
    for tr in fig.data:
        # These chart types have no date axis: skip them.
        if tr.type in ("heatmap", "surface", "treemap", "scatter3d", "histogram", "box", "violin"):
            continue
        # x values of the trace (None if it has none).
        x = getattr(tr, "x", None)
        # Look at the first x value only.
        if x is not None and len(x):
            v = x[0]
            # A date-like value means the x axis shows dates.
            if isinstance(v, (datetime, date, np.datetime64, pd.Timestamp)):
                return True
    return False


def plot(fig: go.Figure, key: str | None = None) -> None:
    """Render a Plotly figure full-width with the shared toolbar settings and the house date format."""
    # Date axis: use the house format (01 Dec 2026).
    if _has_date_x(fig):
        fig.update_xaxes(hoverformat="%d %b %Y", tickformat="%d %b %Y")
    # Full page width; `key` lets Streamlit keep the same chart object between reruns.
    st.plotly_chart(fig, width="stretch", config=PLOTLY_CONFIG, key=key)


# ============================================================================
# 4. SELECTORS (REGION, SECTION, HORIZON, PERIOD)
# ============================================================================

def region_selector(key: str, options: list[str] | None = None, default: str | None = None) -> str:
    """Region buttons (Global, North America, Europe ...); returns the selected region."""
    # Options: the given list, or all regions by default.
    opts = options or REGIONS
    # Default choice: Global.
    default = default or "Global"
    # Row of buttons; returns the selected value (None if the user un-selects it).
    val = st.segmented_control("Region", opts, default=default if default in opts else opts[0], key=key,
                               label_visibility="collapsed")
    # Never return None: fall back to the first option.
    return val or opts[0]


def view_selector(key: str, options: list[str], default: str | None = None, label: str = "View") -> str:
    """Section buttons; returns the selected option. Used instead of tabs so only the chosen section runs."""
    # Row of buttons; label_visibility="collapsed" hides the label above it.
    val = st.segmented_control(label, options, default=default or options[0], key=key, label_visibility="collapsed")
    return val or options[0]


# Horizons offered on cards and tables (YTD = since the last close of the previous year).
HORIZON_OPTIONS = ["1D", "1W", "1M", "3M", "6M", "YTD", "1Y"]


def horizon_selector(key: str, default: str = "1D") -> str:
    """Horizon buttons 1D ... 1Y for cards and tables."""
    # Horizon buttons; returns the one clicked (or the default).
    val = st.segmented_control("Period", HORIZON_OPTIONS, default=default, key=key, label_visibility="collapsed")
    return val or default


# Look-back windows offered on charts (the numbers are approximate trading days; only the keys are used).
PERIODS = {"1M": 21, "3M": 63, "6M": 126, "YTD": None, "1Y": 252, "3Y": 756, "5Y": 1260, "10Y": 2520, "MAX": 0}


def slice_period(df: pd.DataFrame | pd.Series, period: str) -> pd.DataFrame | pd.Series:
    """Keep the last ``period`` of a time series (1M ... 10Y by calendar offset; YTD = since 1 January; MAX = all).

    YTD keeps four extra days before 1 January so the last close of the previous year is included as the base.
    """
    # Nothing to cut, or "MAX" = keep everything.
    if df is None or len(df) == 0 or period == "MAX":
        return df
    # Windows are measured back from the latest date of the data, not from today.
    last = df.index.max()
    # YTD: from 1 January (minus 4 days, to include last year's final close).
    if period == "YTD":
        return df.loc[df.index >= pd.Timestamp(year=last.year, month=1, day=1) - pd.Timedelta(days=4)]
    # Calendar offset of each window.
    offsets = {"1M": pd.DateOffset(months=1), "3M": pd.DateOffset(months=3), "6M": pd.DateOffset(months=6),
               "1Y": pd.DateOffset(years=1), "3Y": pd.DateOffset(years=3), "5Y": pd.DateOffset(years=5), "10Y": pd.DateOffset(years=10)}
    # Keep the rows dated within the window (calendar offset: 1M = one calendar month).
    return df.loc[df.index >= last - offsets[period]]


# Every period selector opens on 1Y when 1Y is one of its options; otherwise on the page's own default.
DEFAULT_PERIOD = "1Y"


def period_selector(key: str, default: str = "1Y", options: list[str] | None = None) -> str:
    """Look-back window buttons for charts.

    Note: the window opens on 1Y whenever 1Y is one of the options (DEFAULT_PERIOD); ``default`` is used only when
    1Y is not offered. This reproduces the app's established behaviour.
    """
    # Options: the given list, or every window by default.
    opts = options or list(PERIODS)
    # Opening choice: 1Y if offered, else the page's default (see the docstring).
    d = DEFAULT_PERIOD
    # Buttons; the starting choice is 1Y when available (see docstring).
    val = st.segmented_control("Window", opts, default=d if d in opts else default, key=key, label_visibility="collapsed")
    return val or default


# ============================================================================
# 5. DATA WIDGETS: TICKER TAPE, CARDS, TABLES, TILES
# ============================================================================

def ticker_tape(snap: pd.DataFrame) -> None:
    """Scrolling band of instruments with level and 1D change (Market Overview). Pure CSS animation."""
    # Nothing to show.
    if snap.empty:
        return
    # One HTML snippet per instrument.
    items = []
    # One item per instrument: bold name, level and coloured 1D change.
    for r in snap.to_dict("records"):
        # Skip instruments without a price.
        if not is_num(r.get("last", np.nan)):
            continue
        # Unit of the change: bp for yields, % otherwise.
        unit = "bp" if r.get("change_unit") == "bp" else "%"
        # Yields and the VIX use neutral colours (up is not "good").
        price_like = r.get("quote_type", "") not in ("yield", "vol_index")
        # Coloured 1D change.
        chg = chg_html(r.get("1D", np.nan), unit, price_like)
        # Bold name, level and change.
        items.append(f'<span class="gmt-tape-item"><b>{html.escape(str(r.get("name")))}</b>{fmt_level(r["last"], r.get("quote_type", ""))} {chg}</span>')
    # The CSS animation in charts.py makes the inner strip scroll.
    st.markdown(f'<div class="gmt-tape"><div class="gmt-tape-inner">{"".join(items)}</div></div>', unsafe_allow_html=True)


def cards(snap: pd.DataFrame, horizon: str = "1D", max_cards: int | None = None) -> None:
    """Grid of quote cards: name, level, change over ``horizon`` (% or bp), date, market status, sparkline and
    badges (PROXY for ETF stand-ins, DELAYED/STALE when the last bar is old).
    """
    # Nothing stored yet: show a blue information box instead.
    if snap.empty:
        st.info("No data stored yet for this selection.")
        return
    # HTML of each card, joined at the end.
    out = []
    # Build one HTML card per instrument, then send them all to the page in one call (fast).
    for r in snap.head(max_cards or len(snap)).to_dict("records"):
        # Unit of the change (bp or %).
        unit = "bp" if r.get("change_unit") == "bp" else "%"
        # Price-like series use green/red; yields and the VIX use neutral colours.
        price_like = r.get("quote_type") not in ("yield", "vol_index")
        # Last level.
        last = r.get("last")
        # Small labels added after the name.
        badges = ""
        # ETF used as a stand-in for an index: PROXY label.
        if r.get("is_proxy"):
            badges += badge("PROXY", "proxy")
        # Freshness status of the data (fresh, delayed, stale, missing).
        stt = r.get("status", "missing")
        # DELAYED / STALE / MISSING badge when the latest bar is old.
        if stt != "fresh":
            badges += badge(stt.upper(), stt)
        # Market status (Open, Closed...) and date of the last price, shown at the bottom of the card.
        mkt = r.get("market_status", "")
        date_txt = fmt_date(r.get("last_date"))
        # Build the card's HTML from its parts.
        out.append(
            # Card layout: title + badges, level, change, date and market status, sparkline. The title
            # attribute shows units and currency on hover.
            f'<div class="gmt-card" title="{html.escape(str(r.get("units", "")))} · {html.escape(str(r.get("currency", "")))}">'
            f'<div class="t">{html.escape(str(r.get("name", r.get("id"))))}{badges}</div>'
            f'<div class="v">{fmt_level(last, r.get("quote_type", ""))}</div>'
            f'<div class="c">{chg_html(r.get(horizon), unit, price_like)} <span class="gmt-neu" style="font-weight:400">{horizon}</span></div>'
            f'<div class="m"><span>{date_txt}</span><span>{html.escape(mkt)}</span></div>'
            f'{sparkline_svg(r.get("spark", []) or [], price_like=price_like)}</div>'
        )
    # All cards in one responsive grid, sent to the page in one call.
    st.markdown(f'<div class="gmt-grid">{"".join(out)}</div>', unsafe_allow_html=True)


def _style_changes(df: pd.DataFrame, cols: Iterable[str], price_like_mask: pd.Series | None = None):
    """pandas Styler that colours change columns (green/red for prices, blue/amber for yields and volatility)."""
    # Colours of the active theme.
    pal = palette()

    # CSS colour of one cell, following the same colour rules as the cards.
    def color(v, price_like=True):
        # Zero or missing: neutral grey.
        if not is_num(v) or v == 0:
            return f"color:{pal.neutral}"
        # Prices: green up, red down.
        if price_like:
            return f"color:{pal.pos}" if v > 0 else f"color:{pal.neg}"
        return f"color:{pal.up_neutral}" if v > 0 else f"color:{pal.down_neutral}"

    # pandas Styler: a table that carries formatting rules.
    styler = df.style
    # Ignore requested columns that do not exist.
    cols = [c for c in cols if c in df.columns]
    # Same rule for every row...
    if price_like_mask is None:
        # Apply the colour rule to every cell of those columns.
        styler = styler.map(color, subset=cols)
    else:
        # ...or row by row, when some rows are yields (neutral colours).
        def row_style(row):
            # Is this row price-like? (True by default).
            pl = bool(price_like_mask.loc[row.name]) if row.name in price_like_mask.index else True
            return [color(v, pl) if c in cols else "" for c, v in row.items()]
        # Apply the rule row by row.
        styler = styler.apply(row_style, axis=1)
    return styler


def perf_table(snap: pd.DataFrame, horizons: list[str] | None = None, extra: list[str] | None = None, height: int | None = None,
               key: str | None = None, show_status: bool = True) -> None:
    """Performance table from snapshot rows: level, changes over several horizons, optional extra statistics,
    90-day sparkline and "as of" date. Yields are shown in bp, prices in %.
    """
    # Nothing to show: information box.
    if snap.empty:
        st.info("No data available.")
        return
    # Default horizons and extra columns when none are given.
    horizons = horizons or ["1D", "1W", "1M", "3M", "YTD", "1Y"]
    extra = extra or []
    # Copy, so that the shared snapshot table is never modified.
    df = snap.copy()
    # Level formatted according to its quote type (FX 4 decimals, yields with %).
    df["Level"] = [fmt_level(v, q) for v, q in zip(df["last"], df.get("quote_type", pd.Series([""] * len(df))))]
    # Unit column: bp for yields, % otherwise.
    df["Unit"] = np.where(df.get("change_unit", "pct") == "bp", "bp", "%")
    # ⓟ marks ETF proxies.
    df["Name"] = df["name"] + np.where(df.get("is_proxy", False) == True, " ⓟ", "")  # noqa: E712
    # Column order of the table; columns that do not exist are skipped.
    cols = ["Name", "Level"] + horizons + ["Unit"] + extra + ["spark", "last_date"] + (["status"] if show_status else [])
    # Keep only the columns that exist.
    cols = [c for c in cols if c in df.columns]
    # Dates as text in the house format.
    if "last_date" in df.columns:
        df["last_date"] = df["last_date"].map(fmt_date)
    # Index by id, keep the chosen columns in order.
    view = df.set_index("id")[cols]
    # True for price rows, False for yields and volatility indices (colouring).
    price_like = (df.set_index("id").get("quote_type", pd.Series(index=view.index, dtype=str)) != "yield") & \
                 (df.set_index("id").get("quote_type", pd.Series(index=view.index, dtype=str)) != "vol_index")
    # Number formats: changes with a sign and 2 decimals, volatility with 1 decimal.
    fmt = {h: "{:+.2f}" for h in horizons}
    # Same format for the extra columns (except volatility).
    fmt.update({c: "{:+.2f}" for c in extra if c in view.columns and c not in ("vol_1m",)})
    # Volatility: one decimal, no sign.
    if "vol_1m" in view.columns:
        fmt["vol_1m"] = "{:.1f}"
    # Colour the change columns, then apply the number formats (missing -> N/A).
    styled = _style_changes(view, horizons + [c for c in extra if c.startswith(("dist", "vs_", "move"))], price_like).format(fmt, na_rep="N/A")
    # Display the table full width.
    st.dataframe(
        styled, height=height or "auto", width="stretch", key=key,
        # Column titles, widths and tooltips; "spark" is drawn as a small line chart.
        column_config={
            "spark": st.column_config.LineChartColumn("90D", width="small"),
            "last_date": st.column_config.TextColumn("As of", width="small"),
            "status": st.column_config.TextColumn("Fresh", width="small"),
            "Name": st.column_config.TextColumn("Instrument", width="medium"),
            "dist_52w_high": st.column_config.NumberColumn("vs 52w high", help="% below 52-week high (bp for yields)"),
            "vs_ma200": st.column_config.NumberColumn("vs 200DMA %"),
            "vs_ma50": st.column_config.NumberColumn("vs 50DMA %"),
            "vol_1m": st.column_config.NumberColumn("1M vol", help="Annualised realised volatility over 21 trading days (%; bp/yr normal vol for yields)"),
            "move_z": st.column_config.NumberColumn("Move z", help="Last daily move divided by the standard deviation of daily moves over the previous year"),
        },
    )


def csv_download(df: pd.DataFrame, filename: str, label: str = "Export CSV", key: str | None = None) -> None:
    """Button to download a DataFrame as CSV."""
    # The CSV is built in memory; the browser downloads it when the button is clicked.
    st.download_button(label, df.to_csv(index=True).encode("utf-8"), file_name=filename, mime="text/csv",
                       key=key or f"dl-{filename}", icon=":material/download:")


def stat_tiles(items: list[tuple[str, str, str, str]]) -> None:
    """Row of tiles: (label, value, sub-text, sub-text colour)."""
    # One card per tile: label, value, coloured sub-text.
    cells = "".join(
        f'<div class="gmt-card"><div class="t">{html.escape(lab)}</div><div class="v">{html.escape(val)}</div>'
        f'<div class="c" style="color:{col or "var(--gmt-muted)"};font-weight:500">{html.escape(sub)}</div></div>'
        for lab, val, sub, col in items)
    # Tiles in a grid with wider columns (190 px minimum).
    st.markdown(f'<div class="gmt-grid" style="grid-template-columns:repeat(auto-fill,minmax(190px,1fr))">{cells}</div>', unsafe_allow_html=True)


def kv_grid(items: dict[str, str]) -> None:
    """Grid of label/value pairs (company key data)."""
    # One small block per (label, value) pair.
    cells = "".join(f"<div><span>{html.escape(k)}</span>{html.escape(str(v))}</div>" for k, v in items.items())
    # Displayed as a grid.
    st.markdown(f'<div class="gmt-kv">{cells}</div>', unsafe_allow_html=True)


def news_list(df: pd.DataFrame, limit: int = 30, show_summary: bool = True) -> None:
    """List of headlines with source, time (UTC), region and tags; all external text is escaped."""
    # No headline stored yet.
    if df.empty:
        st.caption("No headlines stored yet.")
        return
    # HTML of each headline.
    rows = []
    # itertuples gives one row at a time, with the columns as attributes (r.title, r.link...).
    for r in df.head(limit).itertuples():
        # Publication time in UTC, or "time N/A".
        when = fmt_datetime(r.published, na="time N/A")
        # Links come from external feeds: escaped, opened in a new tab without passing our page
        # (rel="noopener noreferrer").
        link = html.escape(str(r.link or "#"), quote=True)
        # Short summary (first 260 characters), escaped.
        summ = f'<div class="sum">{html.escape(str(r.summary)[:260])}</div>' if show_summary and r.summary else ""
        # Tags as small badges.
        tags = " ".join(badge(t) for t in str(r.tags or "").split(",") if t)[:600]
        # Headline link (opens a new tab), then source, time, region and tags.
        rows.append(f'<div class="gmt-news"><a href="{link}" target="_blank" rel="noopener noreferrer">{html.escape(str(r.title))}</a>'
                    f'<div class="meta">{html.escape(str(r.source))} · {when} · {html.escape(str(r.region or ""))} {tags}</div>{summ}</div>')
    # All headlines in one block.
    st.markdown("".join(rows), unsafe_allow_html=True)


def methodology(text: str, title: str = "Methodology & limitations") -> None:
    """Expandable "Methodology & limitations" box."""
    # st.expander = a box the user can open and close.
    with st.expander(title, icon=":material/info:"):
        st.markdown(text)


# ============================================================================
# 6. ANALYTICS WORKSPACE (EQUITY AND COMMODITY PAGES)
# ============================================================================

ANALYTICS_VIEWS = ["Performance", "Volatility", "Drawdowns", "Correlation", "Distribution", "Monthly heatmap", "Risk table"]


def label(i: str) -> str:
    """Display name of an instrument id ("EQ:AAPL" -> "AAPL")."""
    # Catalogue instruments use their name; single stocks show their ticker.
    return INSTRUMENTS[i].label if i in INSTRUMENTS else i.replace("EQ:", "")


def ppy(i: str) -> int:
    """Observations per year for annualisation: 365 for crypto (trades every day), 252 otherwise."""
    return 365 if i in INSTRUMENTS and INSTRUMENTS[i].quote_type == "crypto" else 252


def multi_asset_analytics(ids: list[str], key: str, default_view: str = "Performance", field: str = "close",
                          benchmark: str | None = None, views: list[str] | None = None) -> None:
    """Interactive analytics workspace for a set of instruments (used by Equity Markets and Commodities).

    Views (``views`` restricts the list):
      Performance      base-100 / cumulative % / absolute levels (analytics.normalise)
      Volatility       rolling annualised volatility, optional EWMA (RiskMetrics lambda = 0.94)
      Drawdowns        drawdown from running peak and worst drawdown details
      Correlation      correlation matrix of daily/weekly/monthly returns (not levels)
      Distribution     histogram vs normal distribution with historical VaR lines, box or violin plots
      Monthly heatmap  year x month return table
      Risk table       CAGR, volatility, Sharpe (rf = 0), Sortino, max drawdown, Calmar, VaR, ES, skew, kurtosis, beta
    Only the selected view is computed.
    """
    # Nothing selected: ask the user to pick instruments.
    if not ids:
        st.info("Select at least one instrument.")
        return
    # Views offered (all of them unless the page restricts the list).
    views = views or ANALYTICS_VIEWS
    # Two columns side by side (widths 3:2): view buttons on the left, period buttons on the right.
    c1, c2 = st.columns([3, 2])
    with c1:
        # View buttons (shown only if there is more than one view).
        view = view_selector(f"{key}_view", views, default_view if default_view in views else views[0], "Analysis") if len(views) > 1 else views[0]
    with c2:
        # Time window buttons.
        period = period_selector(f"{key}_per")
    # Full price history of the selected instruments (one column each).
    prices = market_data.close_wide(ids, field)
    # No stored prices for this selection.
    if prices.empty:
        st.warning("No stored prices for this selection yet.")
        return
    # The same history cut to the selected window.
    win = slice_period(prices, period)
    # Display name of each instrument.
    labels = {i: label(i) for i in ids}

    # Only the selected view below is computed (if/elif chain).
    if view == "Performance":
        # Two columns: mode on the left (wide), log-scale toggle on the right.
        a, b = st.columns([3, 1])
        # Radio buttons: base 100, cumulative return or raw levels.
        mode = a.radio("Mode", ["Base 100", "% return", "Absolute"], horizontal=True, key=f"{key}_mode")
        # Toggle switch for a logarithmic y axis.
        log = b.toggle("Log scale", key=f"{key}_log", value=False)
        # Base 100: every line starts at 100. % return: the same minus 100. Absolute: raw levels.
        if mode == "Base 100":
            data, yt = analytics.normalise(win.dropna(how="all")), "Rebased (first obs = 100)"
        elif mode == "% return":
            data, yt = (analytics.normalise(win.dropna(how="all")) - 100), "Cumulative price return (%)"
        else:
            data, yt = win, "Level (local units)"
        # Line chart; log scale only makes sense for positive values (not for % return).
        fig = charts.line_chart(data, yaxis_title=yt, labels=labels, log=log and mode != "% return", uirev=f"{key}-{period}-{mode}", height=430)
        plot(fig, key=f"{key}-perf")
        # Button to download the prices of the window as CSV.
        csv_download(win, f"prices_{key}.csv", key=f"{key}-dl")
    elif view == "Volatility":
        # Slider to choose the volatility window (in trading days).
        w = st.select_slider("Window (trading days)", [10, 21, 63, 126, 252], value=21, key=f"{key}_vw")
        # Toggle to add the EWMA volatility.
        ew = st.toggle("Add EWMA (λ = 0.94, RiskMetrics)", key=f"{key}_ewma")
        # Rolling volatility on the FULL history (so the first days of the window are not blank), x 100 = %.
        vol = pd.DataFrame({i: analytics.rolling_volatility(prices[i].dropna().pct_change(fill_method=None), w, ppy(i)) * 100 for i in ids})
        # Add one EWMA line per instrument.
        if ew:
            for i in ids:
                vol[f"{i} EWMA"] = analytics.ewma_volatility(prices[i].dropna().pct_change(fill_method=None).dropna(), 0.94, ppy(i)) * 100
        # Chart of the volatility over the selected period.
        plot(charts.line_chart(slice_period(vol, period), yaxis_title="Annualised realised volatility (%)",
                            labels={**labels, **{f"{i} EWMA": f"{labels[i]} EWMA" for i in ids}}, uirev=f"{key}-vol"), key=f"{key}-vol")
        # Formula reminder under the chart.
        st.caption("σ_annual = stdev(daily simple returns) × √252 (√365 for crypto). Square-root-of-time assumes i.i.d. returns.")
    elif view == "Drawdowns":
        # Drawdowns measured from the all-time running peak, in %.
        dd = pd.DataFrame({i: analytics.drawdown_series(prices[i].dropna()) * 100 for i in ids})
        # Drawdown chart (filled area when there is a single instrument).
        plot(charts.line_chart(slice_period(dd, period), yaxis_title="Drawdown from running peak (%)", labels=labels, area=len(ids) == 1,
                            uirev=f"{key}-dd"), key=f"{key}-dd")
        # Table of the worst drawdown of each instrument.
        rows = []
        for i in ids:
            # Worst drawdown WITHIN the selected window.
            d = analytics.drawdown_details(slice_period(prices[i].dropna(), period))
            # drawdown_details returns None when it cannot be computed.
            if d:
                rows.append({"Instrument": labels[i], "Max drawdown %": d["max_drawdown"] * 100, "Peak": fmt_date(d["peak_date"]),
                             "Trough": fmt_date(d["trough_date"]), "Recovered": fmt_date(d["recovery_date"]) if d["recovery_date"] is not None else "Not yet",
                             "Peak→trough (days)": d["peak_to_trough_days"]})
        # Show the table if at least one row exists.
        if rows:
            st.dataframe(pd.DataFrame(rows).style.format({"Max drawdown %": "{:.2f}"}), hide_index=True, width="stretch")
    elif view == "Correlation":
        # Two columns of options.
        a, b = st.columns(2)
        # Daily, weekly or monthly returns.
        freq = a.radio("Return frequency", ["D", "W", "M"], horizontal=True, key=f"{key}_cf",
                       help="Weekly returns reduce the asynchronous-close bias between time zones")
        # Pearson = linear correlation; Spearman = correlation of ranks (less sensitive to outliers).
        meth = b.radio("Method", ["pearson", "spearman"], horizontal=True, key=f"{key}_cm")
        # Returns at the chosen frequency (daily, weekly, monthly), then their correlation matrix.
        ch = analytics.to_changes(win, {i: "pct" for i in ids}, freq)
        # Correlation matrix of the returns.
        corr = analytics.correlation_matrix(ch, meth)
        # Readable names on both axes.
        corr.index = corr.columns = [labels[i] for i in corr.columns]
        # Heatmap with the colour scale fixed between -1 and +1.
        plot(charts.heatmap(corr, fmt=".2f", zmin=-1, zmax=1, height=max(300, 34 * len(ids) + 80)), key=f"{key}-corr")
        st.caption("Correlation of returns (not price levels) on common dates; no forward-filling.")
    elif view == "Distribution":
        # Histogram, box plot or violin plot.
        kind = st.radio("Chart", ["Histogram", "Box", "Violin"], horizontal=True, key=f"{key}_dk")
        # Daily returns in % of each instrument, used by the box and violin plots.
        rets = pd.DataFrame({labels[i]: win[i].dropna().pct_change(fill_method=None) * 100 for i in ids}).dropna(how="all")
        # Histogram: one instrument at a time.
        if kind == "Histogram":
            i0 = st.selectbox("Instrument", ids, format_func=label, key=f"{key}_hi")
            # Daily returns in %.
            r = win[i0].dropna().pct_change(fill_method=None).dropna() * 100
            # Histogram with the normal curve and the 95% and 99% VaR lines.
            plot(charts.histogram_with_normal(r, f"{labels[i0]} daily returns (%)",
                                           {"VaR 95%": analytics.historical_var(r, 0.95), "VaR 99%": analytics.historical_var(r, 0.99)}), key=f"{key}-hist")
        else:
            # Box / violin: all instruments side by side on one chart.
            fig = go.Figure()
            for c in rets.columns:
                fig.add_trace(go.Box(y=rets[c], name=c, boxpoints="outliers") if kind == "Box" else go.Violin(y=rets[c], name=c, box_visible=True, meanline_visible=True))
            # Apply the theme and the axis title.
            fig.update_layout(template=plotly_template(), height=420, showlegend=False, yaxis_title="Daily return (%)", margin=dict(l=8, r=8, t=20, b=8))
            plot(fig, key=f"{key}-box")
    elif view == "Monthly heatmap":
        # Monthly heatmap: one instrument.
        i0 = st.selectbox("Instrument", ids, format_func=label, key=f"{key}_mh")
        # Year x month table of returns.
        t = analytics.monthly_returns_table(prices[i0].dropna())
        # Last 25 years at most.
        plot(charts.heatmap(t.tail(25), title=f"{labels[i0]}: monthly price returns (%)", fmt=".1f"), key=f"{key}-mh")
    elif view == "Risk table":
        # Slider for the VaR / ES confidence level.
        conf = st.select_slider("VaR / ES confidence", [0.90, 0.95, 0.975, 0.99], value=0.95, key=f"{key}_conf")
        # One row per instrument.
        rows = []
        # Optional benchmark (e.g. S&P 500) for the beta column.
        bench = market_data.close_wide([benchmark])[benchmark].dropna() if benchmark else None
        # Risk statistics for each instrument.
        for i in ids:
            # Prices of the window without gaps.
            p = win[i].dropna()
            # Fewer than 30 prices: not enough for risk statistics, skip it.
            if len(p) < 30:
                continue
            # All risk statistics of one instrument (see analytics.risk_summary), converted to % below.
            m = analytics.risk_summary(p, ppy(i), conf)
            # Daily returns (for the beta).
            r = p.pct_change(fill_method=None).dropna()
            # Rows of the table, converted to % where relevant.
            row = {"Instrument": labels[i], "CAGR %": m["cagr"] * 100, "Vol %": m["vol"] * 100, "Sharpe (rf=0)": m["sharpe"],
                   "Sortino": m["sortino"], "Max DD %": m["max_dd"] * 100, "Calmar": m["calmar"],
                   f"Hist VaR {conf:.1%} (1d) %": m["var_hist"] * 100, "Param VaR %": m["var_param"] * 100,
                   f"ES {conf:.1%} %": m["es_hist"] * 100, "Skew": m["skew"], "Excess kurt": m["kurt"]}
            # Beta against the benchmark (not computed for the benchmark itself).
            if bench is not None and i != benchmark:
                rb = bench.pct_change(fill_method=None).dropna()
                row["Beta vs bench"] = analytics.beta(r, rb)
            # Add the row.
            rows.append(row)
        # Display the table with 2 decimals.
        if rows:
            df = pd.DataFrame(rows)
            st.dataframe(df.style.format({c: "{:.2f}" for c in df.columns if c != "Instrument"}, na_rep="N/A"), hide_index=True, width="stretch")
        # Explanation under the table.
        st.caption("Sharpe uses a 0% risk-free rate here (comparison across currencies). "
                   "VaR = one-day loss not exceeded with the stated confidence; ES = average loss beyond VaR.")


# ============================================================================
# 7. MARKET BRIEFING BOX
# ============================================================================

def market_briefing(asset: str) -> None:
    """Display the Market Briefing box of a page ("overview", "equities", "rates", "fx", "commodities", "macro").

    Missing inputs are downloaded in the background (the page never waits for a briefing). The refresh icon sets
    a flag in st.session_state and reruns the page, which forces a new generation. Nothing is displayed when no
    reliable briefing can be produced.
    """
    # Inputs never downloaded are fetched in the background; the briefing appears on a later rerun.
    miss = briefings.missing_inputs(asset)
    # At least one input has never been downloaded.
    if any(miss.values()):  # fetch missing inputs in the background; never block the page
        # The background job manager.
        bg = get_background()
        if miss["px"]:
            bg.submit(f"brief-px-{asset}", data_updates.sync_prices, miss["px"])
        if miss["curves"]:
            bg.submit(f"brief-curves-{asset}", data_updates.sync_curves, miss["curves"])
        if miss["econ"]:
            bg.submit(f"brief-econ-{asset}", data_updates.sync_econ, miss["econ"])
    # pop() reads AND clears the flag: the forced regeneration happens only once.
    force = st.session_state.pop(f"brief_force_{asset}", False)
    # Stored briefing, or a new one if needed.
    b = briefings.get_briefing(asset, force=force)
    # No reliable briefing: show nothing.
    if not b:
        return
    # Bordered box around the briefing.
    with st.container(border=True):
        # Title on the left (12 parts wide), refresh icon on the right (1 part).
        h, r = st.columns([12, 1])
        h.markdown("<span style='font-size:.72rem;letter-spacing:.08em;text-transform:uppercase;color:var(--gmt-muted)'>Market Briefing</span>",
                   unsafe_allow_html=True)
        # Refresh icon: remember the request, then rerun the page to regenerate the text.
        if r.button("", icon=":material/refresh:", key=f"brief_btn_{asset}", help="Regenerate this briefing now", type="tertiary"):
            # Remember the request for the next run.
            st.session_state[f"brief_force_{asset}"] = True
            # st.rerun() restarts the page script immediately.
            st.rerun()
        # The briefing text (markdown: ** bold, * italics).
        st.markdown(f"<div style='font-size:.9rem;line-height:1.45'>\n\n{b['text']}\n\n</div>", unsafe_allow_html=True)
        # Warning added if the last regeneration failed.
        stale = " · ⚠ update failed, showing last valid briefing" if b.get("stale") else ""
        # Small grey line: when it was generated and the date of its data.
        st.caption(f"Updated {fmt_datetime(b['generated_at'])} · {'latest data period' if asset == 'macro' else 'data as of'} {b['asof']}{'' if asset == 'macro' else ' (delayed daily closes)'} · {b['method']} · "
                   f"*italics = interpretation*{stale}")
        # Expandable list of sources and rules.
        with st.expander("Sources", icon=":material/info:"):
            st.markdown("\n".join(f"- {s}" for s in b["sources"]) + "\n- Rules: moves judged against 1-month realised volatility (σ); "
                        "sentences appear only when their inputs are recent and the signal is material. No causal claims from headlines.")
