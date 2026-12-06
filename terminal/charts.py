"""Everything visual that is not page layout: the colour theme, the page CSS and the Plotly chart builders.

What this file does
    PART A  defines the dark and light colour palettes, picks the one matching the user's Streamlit theme, and
            injects the CSS used by the custom HTML cards, badges and headers (sections 1-4).
    PART B  builds every chart of the dashboard: time-series lines, heatmaps, treemaps, ranked bars,
            histograms and yield curves (sections 5-10).

Why one file
    Keeping colours and charts together guarantees that every chart, card and table uses the same palette, the
    same date format and the same hover behaviour. Pages only call a builder and pass the result to ui.plot().

Used by
    app.py (theme set-up at start), ui.py (cards and tables), the pages in views/ (charts and colours).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

from terminal.config import PLOTLY_DATE_FMT

# ############################################################################
# PART A - THEME: COLOURS, CSS AND PLOTLY TEMPLATES
# ############################################################################
# Colours and visual theme: one palette for dark mode and one for light mode, shared by CSS, cards and charts.
#
# How the light/dark switch works
#     The two Streamlit themes are declared in .streamlit/config.toml; the user switches with the menu (top-right
#     three dots -> Settings). ``st.context.theme`` tells the app which one is active, and every component (custom
#     HTML cards, CSS, Plotly charts) picks the matching palette, so the whole page changes consistently.
#
# Colour meaning
#     * Green / red are used only for the direction of PRICE returns (up = green).
#     * Yields, inflation or the VIX going up is not "good" or "bad" in itself, so their moves use neutral
#       blue/amber (direction_color with price_like=False).
#     * Series colours (blue, amber, purple, cyan ...) distinguish chart lines and stay readable on both backgrounds.


# ============================================================================
# 1. PALETTES
# ============================================================================

@dataclass(frozen=True)
class Palette:
    """All colours of one theme (background, panels, text, positive/negative, series colours ...)."""
    # Fields of a palette (colour codes such as "#0b1018"):
    #   bg/panel/panel2 = page and card backgrounds, text/muted = main and grey text,
    #   border/grid = lines, pos/neg/neutral = up/down/flat colours for prices,
    #   accent = highlight, warn = warnings, up_neutral/down_neutral = up/down colours for non-price series,
    #   series = colours given in turn to the lines of a chart.
    name: str
    bg: str
    panel: str
    panel2: str
    text: str
    muted: str
    border: str
    grid: str
    pos: str
    neg: str
    neutral: str
    accent: str
    warn: str
    up_neutral: str  # direction colour for non-price series (yields, vol)
    down_neutral: str
    series: tuple[str, ...]


# Dark theme colours.
DARK = Palette(
    "dark", bg="#0b1018", panel="#131b27", panel2="#172131", text="#e2e8f0", muted="#8b9bb0", border="#243244",
    grid="#1c2736", pos="#22c55e", neg="#ef4444", neutral="#94a3b8", accent="#3b82f6", warn="#f59e0b",
    up_neutral="#60a5fa", down_neutral="#f59e0b",
    series=("#3b82f6", "#f59e0b", "#a855f7", "#22d3ee", "#f472b6", "#84cc16", "#fb923c", "#e2e8f0", "#14b8a6", "#eab308"),
)
# Light theme colours (darker greens/reds so they stay readable on white).
LIGHT = Palette(
    "light", bg="#f8fafc", panel="#ffffff", panel2="#eef2f7", text="#0f172a", muted="#526176", border="#d5dce6",
    grid="#e5eaf1", pos="#15803d", neg="#b91c1c", neutral="#64748b", accent="#1d4ed8", warn="#b45309",
    up_neutral="#1d4ed8", down_neutral="#b45309",
    series=("#1d4ed8", "#d97706", "#7c3aed", "#0891b2", "#db2777", "#4d7c0f", "#ea580c", "#334155", "#0f766e", "#a16207"),
)


# ============================================================================
# 2. ACTIVE THEME AND DIRECTION COLOURS
# ============================================================================

def current_mode() -> str:
    """Active theme reported by the browser ("light" or "dark"); dark if it cannot be determined."""
    try:
        # Theme the browser is currently using (set in Streamlit's Settings menu).
        t = st.context.theme.type
        # Only accept the two known values.
        if t in ("light", "dark"):
            return t
    except Exception:  # noqa: BLE001 - st.context unavailable outside a script run
        pass
    # Outside a page run (e.g. in a background thread) fall back to the last known theme.
    return st.session_state.get("theme_mode", "dark")


def palette() -> Palette:
    """Palette of the active theme."""
    return LIGHT if current_mode() == "light" else DARK


def direction_color(value: float, price_like: bool = True) -> str:
    """Colour for a signed value: green/red for price returns, blue/amber for other series, grey for zero/NaN."""
    # Colours of the active theme.
    p = palette()
    # `value != value` is True only for NaN (NaN is not equal to itself): missing -> grey.
    if value is None or value != value or value == 0:
        return p.neutral
    # Prices: up is green, down is red.
    if price_like:
        return p.pos if value > 0 else p.neg
    # Yields, volatility...: blue/amber, because "up" is neither good nor bad by itself.
    return p.up_neutral if value > 0 else p.down_neutral


# ============================================================================
# 3. PLOTLY CHART TEMPLATES
# ============================================================================

def register_plotly_templates() -> None:
    """Register two Plotly templates ("gmt_dark", "gmt_light") with the palette's colours, fonts,
    grid, crosshair spikes and legend position. Charts then only need ``template=plotly_template()``.
    """
    # One template per palette, registered under the names gmt_dark and gmt_light.
    for pal in (DARK, LIGHT):
        # An empty Plotly template, then its layout settings.
        tmpl = go.layout.Template()
        tmpl.layout = go.Layout(
            # Transparent backgrounds: the chart takes the page colour.
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Inter, Segoe UI, Roboto, sans-serif", size=12, color=pal.text),
            # Default colours given in turn to the 1st, 2nd, 3rd... line of a chart.
            colorway=list(pal.series),
            # Spikes = dotted crosshair lines that follow the mouse.
            xaxis=dict(gridcolor=pal.grid, linecolor=pal.border, zerolinecolor=pal.border, showspikes=True,
                       spikecolor=pal.muted, spikethickness=1, spikedash="dot", spikemode="across"),
            yaxis=dict(gridcolor=pal.grid, linecolor=pal.border, zerolinecolor=pal.border, showspikes=True,
                       spikecolor=pal.muted, spikethickness=1, spikedash="dot"),
            hoverlabel=dict(bgcolor=pal.panel, bordercolor=pal.border, font=dict(color=pal.text, size=12)),
            # Horizontal legend above the plot area, aligned left.
            legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=11), orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0),
            margin=dict(l=10, r=10, t=36, b=10),
            title=dict(font=dict(size=13, color=pal.text), x=0, xanchor="left", y=0.98, yanchor="top"),
        )
        # Make the template available to every figure by its name.
        pio.templates[f"gmt_{pal.name}"] = tmpl


def plotly_template() -> str:
    """Name of the Plotly template matching the active theme."""
    return f"gmt_{palette().name}"


# ============================================================================
# 4. PAGE CSS (CARDS, BADGES, HEADERS)
# ============================================================================

def inject_css() -> None:
    """Insert the app's CSS into the page (called once per run in app.py).

    CSS variables (--gmt-pos, --gmt-panel ...) carry the palette colours, so the HTML cards built in ui.py follow
    the theme automatically. ``unsafe_allow_html=True`` lets Streamlit render the <style> block.
    """
    # The CSS below is an f-string: {p.pos} etc. are replaced by the palette's colours;
    # double braces {{ }} produce literal CSS braces. Main blocks:
    #   :root        CSS variables (var(--gmt-pos) ...) used by the HTML cards, so they follow the theme
    #   .gmt-tape    scrolling price ticker (Equity Markets): slides left over 150 s, pauses on hover
    #   .gmt-grid    responsive grid of quote cards (as many 168 px columns as the width allows)
    #   .gmt-card    one quote card: title (.t), value (.v), change (.c), footer (.m), sparkline (svg)
    #   .gmt-badge   small labels: proxy, fresh/stale data, market open/closed
    p = palette()
    # st.markdown with a <style> block injects the CSS into the page.
    st.markdown(
        f"""
<style>
:root {{ --gmt-pos:{p.pos}; --gmt-neg:{p.neg}; --gmt-neutral:{p.neutral}; --gmt-panel:{p.panel};
        --gmt-panel2:{p.panel2}; --gmt-border:{p.border}; --gmt-muted:{p.muted}; --gmt-text:{p.text};
        --gmt-accent:{p.accent}; --gmt-warn:{p.warn}; }}
.block-container {{ padding-top: 1.1rem; padding-bottom: 1.5rem; max-width: 100%; }}
h1, h2, h3 {{ letter-spacing: -0.01em; }}
[data-testid="stSidebarNav"] a span {{ font-size: 0.86rem; }}
[data-testid="stMetricValue"] {{ font-variant-numeric: tabular-nums; }}
div[data-testid="stDataFrame"] * {{ font-variant-numeric: tabular-nums; }}
.gmt-header {{ display:flex; align-items:baseline; gap:.8rem; flex-wrap:wrap; margin-bottom:.15rem; }}
.gmt-header h1 {{ margin:0; padding:0; font-size:1.45rem; }}
.gmt-sub {{ color: var(--gmt-muted); font-size: .82rem; }}
.gmt-tape {{ overflow:hidden; white-space:nowrap; border:1px solid var(--gmt-border); background:var(--gmt-panel);
            border-radius:4px; padding:4px 0; margin: 2px 0 10px 0; }}
.gmt-tape-inner {{ display:inline-block; padding-left:100%; animation: gmt-scroll 150s linear infinite; }}
.gmt-tape:hover .gmt-tape-inner {{ animation-play-state: paused; }}
@keyframes gmt-scroll {{ 0% {{ transform: translateX(0); }} 100% {{ transform: translateX(-100%); }} }}
.gmt-tape-item {{ display:inline-block; margin-right: 26px; font-size:.82rem; font-variant-numeric: tabular-nums; }}
.gmt-tape-item b {{ color: var(--gmt-text); font-weight:600; margin-right:6px; }}
.gmt-grid {{ display:grid; grid-template-columns: repeat(auto-fill, minmax(168px, 1fr)); gap:6px; margin-bottom:8px; }}
.gmt-card {{ background:var(--gmt-panel); border:1px solid var(--gmt-border); border-radius:5px; padding:6px 8px 4px 8px;
            font-variant-numeric: tabular-nums; position:relative; }}
.gmt-card .t {{ font-size:.72rem; color:var(--gmt-muted); white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }}
.gmt-card .v {{ font-size:1.02rem; font-weight:650; color:var(--gmt-text); line-height:1.25; }}
.gmt-card .c {{ font-size:.75rem; font-weight:600; }}
.gmt-card .m {{ font-size:.66rem; color:var(--gmt-muted); display:flex; justify-content:space-between; }}
.gmt-card svg {{ position:absolute; right:6px; top:20px; opacity:.95; }}
.gmt-badge {{ display:inline-block; font-size:.64rem; padding:1px 5px; border-radius:3px; border:1px solid var(--gmt-border);
             color:var(--gmt-muted); margin-left:4px; vertical-align:middle; }}
.gmt-badge.proxy {{ color:var(--gmt-warn); border-color:var(--gmt-warn); }}
.gmt-badge.fresh {{ color:var(--gmt-pos); border-color:var(--gmt-pos); }}
.gmt-badge.stale, .gmt-badge.missing {{ color:var(--gmt-neg); border-color:var(--gmt-neg); }}
.gmt-badge.delayed {{ color:var(--gmt-warn); border-color:var(--gmt-warn); }}
.gmt-badge.open {{ color:var(--gmt-pos); border-color:var(--gmt-pos); }}
.gmt-pos {{ color: var(--gmt-pos); }} .gmt-neg {{ color: var(--gmt-neg); }} .gmt-neu {{ color: var(--gmt-neutral); }}
.gmt-source {{ font-size:.72rem; color:var(--gmt-muted); margin-top:-4px; margin-bottom:8px; }}
.gmt-section {{ font-size:.95rem; font-weight:650; margin: .6rem 0 .25rem 0; padding-bottom:2px;
               border-bottom:1px solid var(--gmt-border); }}
.gmt-news {{ border-bottom:1px solid var(--gmt-border); padding:5px 0; }}
.gmt-news a {{ font-weight:600; text-decoration:none; }}
.gmt-news .meta {{ font-size:.72rem; color:var(--gmt-muted); }}
.gmt-news .sum {{ font-size:.8rem; color:var(--gmt-muted); }}
.gmt-kv {{ display:grid; grid-template-columns: repeat(auto-fill, minmax(150px, 1fr)); gap:4px 14px; font-size:.82rem; }}
.gmt-kv div span {{ color: var(--gmt-muted); display:block; font-size:.7rem; }}
.gmt-brief p, .gmt-brief li {{ font-size:.86rem; }}
section[data-testid="stSidebar"] .stButton button {{ font-size:.8rem; }}
</style>
""",
        unsafe_allow_html=True,
    )


# ############################################################################
# PART B - CHART BUILDERS
# ############################################################################
# Plotly chart builders shared by every page (one place for chart logic and styling).
#
# Why one module?
#     The same kinds of charts appear on many pages (time-series lines, heatmaps, ranked bars, yield curves).
#     Building them here keeps the look consistent (theme, date format, hover, margins) and keeps the pages short.
#
# Plotly basics used here
#     A ``go.Figure`` is a list of traces (go.Scatter for lines, go.Heatmap, go.Bar ...) plus a layout. Streamlit
#     renders it as an interactive chart (zoom, hover, legend toggles) via ui.plot().
#
# Design rules
#     * Unified hover ("x unified"): one tooltip listing all series at the hovered date.
#     * ``uirevision`` keeps the user's zoom when Streamlit reruns the page after a click.
#     * Dates in the house style (dd mmm yyyy) on axes and tooltips.
#     * Long histories are thinned with min/max decimation (downsample) so charts stay fast in the browser while
#       keeping every local extreme (crash lows, spikes) visible.
#     * Diverging heatmaps are centred on zero so colours are comparable across cells (green up / red down).


# ============================================================================
# 5. COMMON LAYOUT SETTINGS
# ============================================================================

def date_axis(fig: go.Figure) -> go.Figure:
    """Apply the house date format (dd mmm yyyy) to the tick labels and hover of date x-axes."""
    # Date format on the axis labels and in the tooltips.
    fig.update_xaxes(hoverformat=PLOTLY_DATE_FMT, tickformat=PLOTLY_DATE_FMT)
    return fig

# Quick zoom buttons above time-series charts ("backward" = the last N units; "todate" = since 1 January).
RANGE_BUTTONS = [
    dict(count=5, label="5D", step="day", stepmode="backward"),
    dict(count=1, label="1M", step="month", stepmode="backward"),
    dict(count=3, label="3M", step="month", stepmode="backward"),
    dict(count=6, label="6M", step="month", stepmode="backward"),
    dict(count=1, label="YTD", step="year", stepmode="todate"),
    dict(count=1, label="1Y", step="year", stepmode="backward"),
    dict(count=3, label="3Y", step="year", stepmode="backward"),
    dict(count=5, label="5Y", step="year", stepmode="backward"),
    dict(count=10, label="10Y", step="year", stepmode="backward"),
    dict(step="all", label="MAX"),
]

# Chart toolbar settings passed to Streamlit (remove the Plotly logo and selection tools, PNG export at 2x).
PLOTLY_CONFIG = {
    "displaylogo": False,
    "scrollZoom": False,
    "modeBarButtonsToRemove": ["lasso2d", "select2d"],
    "toImageButtonOptions": {"format": "png", "scale": 2},
}


# ============================================================================
# 6. FAST RENDERING OF LONG HISTORIES
# ============================================================================

def downsample(df: pd.DataFrame | pd.Series, max_points: int = 3000) -> pd.DataFrame | pd.Series:
    """Reduce a long series to about ``max_points`` points for display, keeping its shape.

    Min/max decimation: the series is cut into buckets; each bucket keeps its first, last, lowest and highest
    point. Unlike keeping every n-th point, extremes such as crash lows are never dropped. Only the display is
    thinned - calculations always use the full data.
    """
    # Number of points of the series.
    n = len(df)
    # Short series are drawn as they are.
    if n <= max_points:
        return df
    # Work on a one-column table, whatever was passed in.
    frame = df.to_frame() if isinstance(df, pd.Series) else df
    # Each bucket keeps up to 4 points (first, last, min, max), so ~max_points in total.
    buckets = max_points // 4
    # Bucket boundaries: positions 0 .. n split into equal slices.
    edges = np.linspace(0, n, buckets + 1).astype(int)
    # Positions of the points to keep (a set ignores duplicates).
    keep = set()
    # The values as a NumPy array.
    vals = frame.iloc[:, 0].to_numpy(dtype=float)
    # zip(edges[:-1], edges[1:]) gives each bucket as (start, end) positions.
    for a, b in zip(edges[:-1], edges[1:]):
        # Empty bucket: skip it.
        if b <= a:
            continue
        # Values of this bucket.
        seg = vals[a:b]
        # First and last point of the bucket (keeps the line continuous).
        keep.update({a, b - 1})
        # Only if the bucket has at least one real number (nanargmin fails on all-NaN).
        if np.isfinite(seg).any():
            # Lowest and highest point of the bucket (keeps the extremes visible).
            keep.add(a + int(np.nanargmin(seg)))
            keep.add(a + int(np.nanargmax(seg)))
    # Keep the selected rows in chronological order.
    out = frame.iloc[sorted(keep)]
    return out.iloc[:, 0] if isinstance(df, pd.Series) else out


# ============================================================================
# 7. TIME-SERIES CHARTS
# ============================================================================

def base_layout(fig: go.Figure, height: int = 380, title: str | None = None, yaxis_title: str | None = None,
                range_selector: bool = True, uirev: str = "keep", log: bool = False, hover: str = "x unified") -> go.Figure:
    """Common layout: template (dark/light), height, unified hover, zoom persistence, axis titles, range buttons."""
    # uirevision: as long as this value stays the same, Plotly keeps the user's zoom on reruns.
    fig.update_layout(template=plotly_template(), height=height, hovermode=hover, uirevision=uirev,
                      title=title or None, margin=dict(l=8, r=8, t=62 if title else 26, b=8))
    # Optional y-axis title.
    if yaxis_title:
        fig.update_yaxes(title_text=yaxis_title, title_font=dict(size=11))
    # Optional logarithmic y axis (equal % moves look equal).
    if log:
        fig.update_yaxes(type="log")
    # Quick-zoom buttons (5D, 1M ... MAX) in the top-right corner of the chart.
    if range_selector:
        # Style the quick-zoom buttons with the theme colours.
        p = palette()
        fig.update_xaxes(rangeselector=dict(buttons=RANGE_BUTTONS, bgcolor=p.panel2, activecolor=p.accent,
                                            font=dict(size=10, color=p.text), x=1, xanchor="right", y=1.0, yanchor="bottom"))
    return fig


def line_chart(df: pd.DataFrame, title: str | None = None, yaxis_title: str | None = None, height: int = 380,
               log: bool = False, range_selector: bool = True, hline: float | None = None, area: bool = False,
               labels: dict[str, str] | None = None, uirev: str = "keep", decimals: int = 2, suffix: str = "") -> go.Figure:
    """Line chart with one trace per DataFrame column (optionally log scale, filled area or a horizontal reference line)."""
    # Empty figure; one line is added per column below.
    fig = go.Figure()
    # Optional display names {column: label}.
    labels = labels or {}
    # One line per column; missing values are dropped and long histories thinned for display.
    for i, c in enumerate(df.columns):
        # Column without gaps, thinned if very long.
        s = downsample(df[c].dropna())
        # Add the line: dates on x, values on y.
        fig.add_trace(go.Scatter(
            x=s.index, y=s.values, mode="lines", name=labels.get(c, str(c)), line=dict(width=1.6),
            fill="tozeroy" if area and len(df.columns) == 1 else None,
            # Tooltip: value with thousands separator and `decimals` decimals; <extra> shows the series name.
            hovertemplate=f"%{{y:,.{decimals}f}}{suffix}<extra>{labels.get(c, str(c))}</extra>",
        ))
    # Optional dotted horizontal reference line (e.g. 0, or a 2% inflation target).
    if hline is not None:
        # Dotted horizontal reference line.
        fig.add_hline(y=hline, line=dict(color=palette().muted, width=1, dash="dot"))
    # Shared layout (theme, height, hover, zoom buttons...).
    fig = base_layout(fig, height, title, yaxis_title, range_selector, uirev, log)
    return date_axis(fig) if isinstance(df.index, pd.DatetimeIndex) else fig


def add_recessions(fig: go.Figure, rec: pd.Series, start: pd.Timestamp | None = None) -> go.Figure:
    """Shade US recession periods (NBER-dated, USREC = 1) behind a chart.

    Consecutive recession months are grouped into one shaded band each.
    """
    # No recession data: return the chart unchanged.
    if rec is None or rec.empty:
        return fig
    # Only the recessions after the chart's start date.
    r = rec[rec.index >= start] if start is not None else rec
    # USREC is 1 during a recession month and 0 otherwise.
    flag = r > 0.5
    # Group consecutive recession months: each group becomes one shaded band.
    grp = (flag != flag.shift()).cumsum()
    # One shaded band per group of consecutive recession months.
    for _, g in r[flag].groupby(grp[flag]):
        # Band from the first recession month to the END of the last one, drawn behind the lines.
        fig.add_vrect(x0=g.index[0], x1=g.index[-1] + pd.offsets.MonthEnd(0), fillcolor=palette().muted, opacity=0.15,
                      line_width=0, layer="below")
    return fig


# ============================================================================
# 8. HEATMAPS, TREEMAPS AND BAR CHARTS
# ============================================================================

def heatmap(matrix: pd.DataFrame, title: str | None = None, zmid: float = 0.0, fmt: str = ".1f", suffix: str = "",
            height: int | None = None, colorscale: str | list | None = None, zmin: float | None = None, zmax: float | None = None,
            reverse: bool = False, arrows: bool = False) -> go.Figure:
    """Coloured matrix (e.g. returns by asset and horizon), centred on ``zmid`` (0) with values printed in the cells.

    ``arrows=True`` adds up/down arrows next to the numbers for readability.
    """
    # Theme colours.
    p = palette()
    # Default colour scale: red (low) -> neutral panel colour (middle) -> green (high).
    scale = colorscale or [[0, p.neg], [0.5, p.panel2], [1, p.pos]]
    # Reversed scale for series where higher is worse.
    if reverse and colorscale is None:
        # Reversed: green for low values, red for high ones.
        scale = [[0, p.pos], [0.5, p.panel2], [1, p.neg]]
    # The matrix as a NumPy array of numbers.
    z = matrix.to_numpy(dtype=float)
    # Real numbers only (used to set the colour range).
    finite = z[np.isfinite(z)]
    # Colour range = 95th percentile of the distance from the centre: one outlier cannot wash out
    # the colours of all the other cells.
    lim = float(np.nanpercentile(np.abs(finite - zmid), 95)) if finite.size else 1.0
    # Function adding an arrow before the number, or nothing if arrows=False.
    arrow = (lambda v: "▲ " if v > 0 else ("▼ " if v < 0 else "")) if arrows else (lambda v: "")
    # Text printed in each cell (empty for missing values).
    text = np.vectorize(lambda v: "" if not np.isfinite(v) else f"{arrow(v)}{v:{fmt}}{suffix}")(z)
    # Heatmap: colour of each cell = its value; the text is printed inside the cell.
    fig = go.Figure(go.Heatmap(
        z=z, x=[str(c) for c in matrix.columns], y=[str(i) for i in matrix.index], text=text, texttemplate="%{text}",
        textfont=dict(size=10), colorscale=scale, zmid=zmid if zmin is None else None,
        zmin=zmin if zmin is not None else zmid - lim, zmax=zmax if zmax is not None else zmid + lim,
        hovertemplate="%{y} · %{x}: %{text}<extra></extra>", showscale=False, xgap=1, ygap=1,
    ))
    # Height grows with the number of rows (24 px per row).
    h = height or max(220, 24 * len(matrix) + 60)
    # Theme, height, optional title.
    fig.update_layout(template=plotly_template(), height=h, title=title, margin=dict(l=8, r=8, t=62 if title else 10, b=8))
    # First row of the matrix at the top, like a table.
    fig.update_yaxes(autorange="reversed")
    # Column labels on top; no crosshair lines on heatmaps.
    fig.update_xaxes(side="top", showspikes=False)
    fig.update_yaxes(showspikes=False)
    return fig


def treemap(df: pd.DataFrame, path: list[str], value_col: str | None, color_col: str, title: str | None = None,
            height: int = 460, suffix: str = "%", hover_cols: list[str] | None = None) -> go.Figure:
    """Treemap: tiles sized by ``value_col`` (or equal sizes) and coloured by ``color_col`` (e.g. 1D return)."""
    # Theme colours.
    p = palette()
    # Rows without a colour value cannot be placed.
    d = df.dropna(subset=[color_col]).copy()
    # Nothing to draw: empty figure.
    if d.empty:
        return go.Figure()
    # Tile size: e.g. market cap, or equal sizes when no size column is given.
    d["_size"] = d[value_col].clip(lower=0) if value_col else 1.0
    # Plotly treemaps need six parallel lists: id, label, parent, size, colour and text of each tile.
    ids, labels, parents, values, colors, texts = [], [], [], [], [], []
    # Build the hierarchy level by level (e.g. sector -> stock): each node needs an id, a label,
    # a parent, a size and a colour.
    for depth in range(len(path)):
        # Group the rows at this depth (e.g. by sector, then by sector + stock).
        grp = d.groupby(path[: depth + 1], dropna=False)
        # Each group becomes one tile.
        for keys, g in grp:
            # groupby returns a single value or a tuple: always make it a tuple.
            keys = keys if isinstance(keys, tuple) else (keys,)
            # Unique id built from the path, e.g. "Energy/Exxon".
            node_id = "/".join(map(str, keys))
            ids.append(node_id)
            # Label shown = the last element of the path.
            labels.append(str(keys[-1]))
            # Parent id = the path without its last element ("" for the top level).
            parents.append("/".join(map(str, keys[:-1])) if depth else "")
            # Size of the tile = sum of the sizes of its rows.
            w = g["_size"]
            values.append(float(w.sum()))
            # Colour of a parent tile = size-weighted average of its children (e.g. sector return).
            cval = float(np.average(g[color_col], weights=w)) if w.sum() > 0 else float(g[color_col].mean())
            # Colour and text ("+1.25%") of the tile.
            colors.append(cval)
            texts.append(f"{cval:+.2f}{suffix}")
    # Symmetric colour range around 0, based on the 90th percentile of absolute values.
    lim = max(1e-9, float(np.nanpercentile(np.abs(d[color_col]), 90)))
    # Build the treemap; branchvalues="total": a parent's size equals the sum of its children.
    fig = go.Figure(go.Treemap(
        ids=ids, labels=labels, parents=parents, values=values, branchvalues="total", text=texts,
        texttemplate="<b>%{label}</b><br>%{text}", hovertemplate="<b>%{label}</b><br>%{text}<extra></extra>",
        marker=dict(colors=colors, colorscale=[[0, p.neg], [0.5, p.panel2], [1, p.pos]], cmid=0, cmin=-lim, cmax=lim,
                    line=dict(color=p.bg, width=1)),
        tiling=dict(pad=2),
    ))
    # Theme, height, small margins.
    fig.update_layout(template=plotly_template(), height=height, title=title, margin=dict(l=4, r=4, t=36 if title else 4, b=4))
    return fig


def ranked_bars(s: pd.Series, title: str | None = None, suffix: str = "%", height: int | None = None,
                price_like: bool = True, labels: dict | None = None, arrows: bool = False) -> go.Figure:
    """Horizontal bars sorted from best to worst (e.g. currency strength ranking)."""
    # Theme colours.
    p = palette()
    # Sorted ascending: Plotly draws horizontal bars bottom-up, so the best ends up on top.
    s = s.dropna().sort_values()
    # Bar colours: green/red for prices, blue/amber otherwise.
    colors = [p.pos if v > 0 else p.neg for v in s.values] if price_like else [p.up_neutral if v > 0 else p.down_neutral for v in s.values]
    # Optional display names for the bars.
    names = [labels.get(i, i) if labels else i for i in s.index]
    # Horizontal bars with the value written outside each bar.
    fig = go.Figure(go.Bar(x=s.values, y=names, orientation="h", marker_color=colors,
                           text=[(("▲ " if v > 0 else "▼ " if v < 0 else "") if arrows else "") + f"{v:+.2f}{suffix}" for v in s.values],
                           textposition="outside", cliponaxis=False,
                           hovertemplate="%{y}: %{x:.2f}" + suffix + "<extra></extra>"))
    # Height grows with the number of bars (20 px per bar).
    fig.update_layout(template=plotly_template(), height=height or max(220, 20 * len(s) + 60), title=title,
                      margin=dict(l=8, r=40, t=36 if title else 8, b=8), hovermode="closest")
    # No crosshair lines on bar charts.
    fig.update_xaxes(showspikes=False)
    fig.update_yaxes(showspikes=False)
    return fig


# ============================================================================
# 9. DISTRIBUTIONS
# ============================================================================

def histogram_with_normal(r: pd.Series, title: str, var_lines: dict[str, float] | None = None, height: int = 330, bins: int = 80) -> go.Figure:
    """Histogram of returns with the normal distribution of the same mean and volatility overlaid.

    The gap between bars and curve shows fat tails: extreme returns are more frequent than a normal law predicts.
    Optional vertical lines mark VaR levels.
    """
    # Theme colours.
    p = palette()
    # Returns without gaps.
    x = r.dropna()
    # Density scale so that the histogram and the normal curve are directly comparable.
    fig = go.Figure(go.Histogram(x=x, nbinsx=bins, histnorm="probability density", marker_color=p.accent, opacity=0.75, name="Empirical"))
    # Enough data: add the matching normal curve.
    if len(x) > 10:
        from scipy.stats import norm

        # Normal density with the same mean and standard deviation as the data, on 300 points.
        grid = np.linspace(x.min(), x.max(), 300)
        # norm.pdf = density of the normal distribution with the data's mean and standard deviation.
        fig.add_trace(go.Scatter(x=grid, y=norm.pdf(grid, x.mean(), x.std(ddof=1)), name="Normal fit", line=dict(color=p.warn, width=1.5)))
    # One vertical line per VaR level (e.g. 95% and 99%).
    for name, v in (var_lines or {}).items():
        if np.isfinite(v):
            # VaR is stored as a positive loss: the line is drawn at the negative return -VaR.
            fig.add_vline(x=-v, line=dict(color=p.neg, dash="dash", width=1), annotation_text=name, annotation_font_size=10)
    # Theme, height, title; bars almost touching (bargap).
    fig.update_layout(template=plotly_template(), height=height, title=title, hovermode="closest", bargap=0.02,
                      margin=dict(l=8, r=8, t=62, b=8))
    return fig


def bar_chart(df: pd.DataFrame, title: str | None = None, barmode: str = "group", height: int = 340, yaxis_title: str | None = None,
              suffix: str = "") -> go.Figure:
    """Grouped or stacked bar chart, one series per column."""
    # Empty figure; one series of bars per column.
    fig = go.Figure()
    for c in df.columns:
        fig.add_trace(go.Bar(x=df.index, y=df[c], name=str(c), hovertemplate=f"%{{y:,.2f}}{suffix}<extra>{c}</extra>"))
    # barmode "group" = side by side, "stack" = on top of each other.
    fig.update_layout(template=plotly_template(), height=height, title=title, barmode=barmode, margin=dict(l=8, r=8, t=62 if title else 10, b=8))
    # Dates on the x axis: use the house date format.
    if isinstance(df.index, pd.DatetimeIndex):
        date_axis(fig)
    # Optional y-axis title.
    if yaxis_title:
        fig.update_yaxes(title_text=yaxis_title)
    return fig


# ============================================================================
# 10. YIELD CURVES
# ============================================================================

def curve_chart(curves: dict[str, pd.Series], title: str, height: int = 380, yaxis_title: str = "Yield (%)") -> go.Figure:
    """Yield curve chart: yield (%) against maturity, one line per date or per country."""
    # Empty figure; one line per curve (one date or one country).
    fig = go.Figure()
    for name, s in curves.items():
        # x = maturity in years, y = yield in %.
        fig.add_trace(go.Scatter(x=s.index, y=s.values, mode="lines+markers", name=name, marker=dict(size=5),
                                 hovertemplate="%{x}Y: %{y:.3f}%<extra>" + name + "</extra>"))
    # Theme, height, title and a single tooltip per maturity.
    fig.update_layout(template=plotly_template(), height=height, title=title, hovermode="x unified", margin=dict(l=8, r=8, t=62, b=8))
    # Log scale for maturities: short tenors (3M, 6M, 1Y) would otherwise be squeezed together.
    fig.update_xaxes(title_text="Maturity (years)", type="log", tickvals=[0.25, 0.5, 1, 2, 3, 5, 7, 10, 20, 30, 40],
                     ticktext=["3M", "6M", "1Y", "2Y", "3Y", "5Y", "7Y", "10Y", "20Y", "30Y", "40Y"])
    # y-axis title.
    fig.update_yaxes(title_text=yaxis_title)
    return fig
