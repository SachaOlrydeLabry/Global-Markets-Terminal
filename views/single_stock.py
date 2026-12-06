"""Single Stock Analysis page - research on one company (any Yahoo ticker).

Flow: search a ticker -> data_updates.sync_company() downloads its profile and financial statements (cached 24 h)
and market_data.ensure_prices() its price history -> sections display them.

Sections: Overview (key data, price chart), Fundamentals (income statement, balance sheet, cash flow), Valuation
(multiples), Peers (comparison and relative performance), Earnings & analysts (price targets, recommendations),
News. Yahoo data are delayed and can be incomplete for some companies: missing items are shown as N/A.
"""

from datetime import date

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from terminal import (
    analytics,
    charts,
    data_sources,
    data_updates,
    market_data,
    storage,
    ui,
)
from terminal.catalog import all_universe_tickers, stock_instrument_id
from terminal.charts import palette, plotly_template
from terminal.config import fmt_date

# Page title and subtitle.
ui.page_header("Single Stock Analysis", "International equities · Yahoo Finance data (delayed)")


# ============================================================================
# 1. CACHED YAHOO LOOKUPS (SEARCH, ANALYSTS, NEWS)
# ============================================================================

@st.cache_data(ttl=3600, show_spinner=False)
def _search(q: str) -> list[dict]:
    """Ticker search on Yahoo (cached 1 hour so typing does not repeat requests)."""
    # @st.cache_data above: the same query within an hour reuses the previous answer.
    return data_sources.search(q, 12)


@st.cache_data(ttl=1800, show_spinner=False)
def _analyst(t: str) -> dict:
    """Analyst recommendations and price targets of a ticker (cached)."""
    return data_sources.analyst_data(t)


@st.cache_data(ttl=1800, show_spinner=False)
def _news(t: str) -> list[dict]:
    """Company news headlines from Yahoo (cached)."""
    return data_sources.news(t)


# ============================================================================
# 2. TICKER SELECTION AND DATA LOADING
# ============================================================================

# Search box, ticker picker and refresh button on one row.
c1, c2, c3 = st.columns([2, 3, 1])
with c1:
    # Free-text search box.
    q = st.text_input("Search company or ticker", value="", placeholder="e.g. Nestle, ASML, AAPL, 7203.T", key="ss_q")
with c2:
    # Start with the last ticker viewed (Nestlé by default), then the search results, then
    # every ticker of the curated universes.
    options = [st.session_state.get("ss_ticker", "NESN.SW")]
    # Display text of each ticker in the drop-down.
    labels = {options[0]: options[0]}
    # If the user typed something, add the search results to the list.
    if q:
        # Cached Yahoo search.
        res = _search(q)
        for r in res:
            # Each result: its ticker, and a label with name, exchange and type.
            options.append(r["symbol"])
            labels[r["symbol"]] = f"{r['symbol']} — {r['name']} ({r['exchange']}, {r['type']})"
    # Add the curated tickers, sorted, without duplicates.
    options = list(dict.fromkeys(options + sorted(all_universe_tickers())))
    # After a search, pre-select the first search result.
    ticker = st.selectbox("Ticker", options, index=1 if q and len(options) > 1 else 0, format_func=lambda x: labels.get(x, x), key="ss_sel")
with c3:
    # Empty line, to align the button with the inputs.
    st.write("")
    # Refresh button: True on the run that follows a click.
    refresh = st.button("Refresh", icon=":material/refresh:", key="ss_ref")
# Remember the choice for the next rerun.
st.session_state["ss_ticker"] = ticker
# Internal id of the stock ("EQ:NESN.SW").
iid = stock_instrument_id(ticker)

# Spinner while prices and company data are loaded.
with st.spinner(f"Loading {ticker}…"):
    # Prices (downloaded now if missing).
    market_data.ensure_prices([iid], ticker)
    # Company profile and statements (re-downloaded only when older than 24 h, or on Refresh).
    data_updates.sync_company(ticker, force=refresh)
# Stored profile (the second value, the download time, is ignored with _).
info, _ = storage.load_company_info(ticker)
# Every stored field (open, high, low, close, volume) of the stock.
bars = market_data.bars(iid)
# No price at all: error message and stop the page.
if bars.empty:
    st.error(f"No price data available for {ticker}. Check the symbol (Yahoo format, e.g. NESN.SW, SAP.DE, 7203.T).")
    st.stop()
# Currency of the quote (empty if unknown).
ccy = info.get("currency", "")
# Closing prices without gaps.
last = bars["close"].dropna()
# Change of the last close vs the previous one, in %.
chg = (last.iloc[-1] / last.iloc[-2] - 1) * 100 if len(last) > 1 else np.nan
# Theme colours.
pal = palette()
# Company name, ticker, exchange, country and currency (### = a markdown heading).
st.markdown(f"### {info.get('longName') or info.get('shortName') or ticker} "
            f"<span class='gmt-sub'>{ticker} · {info.get('fullExchangeName') or info.get('exchange', '')} · {info.get('country', '')} · {ccy}</span>",
            unsafe_allow_html=True)
# Last price in large font, coloured change and date of the close.
st.markdown(f"<span style='font-size:1.6rem;font-weight:700'>{last.iloc[-1]:,.2f} {ccy}</span> &nbsp; {ui.chg_html(chg)} "
            f"<span class='gmt-sub'>close {fmt_date(last.index[-1])}</span>", unsafe_allow_html=True)

# Section buttons: only the selected branch below runs.
section = ui.view_selector("ss_section", ["Overview", "Fundamentals", "Valuation", "Peers", "Earnings & analysts", "News"], label="Section")


# Read a field of the Yahoo profile, with a default when it is missing or None.
def g(k, d=None):
    # Value of field k, or the default d when missing.
    v = info.get(k, d)
    return v if v is not None else d


# ============================================================================
# 3. OVERVIEW
# ============================================================================

if section == "Overview":
    # Grid of key figures (sector, size, volume, valuation...).
    ui.kv_grid({
        "Sector": g("sector", "N/A"), "Industry": g("industry", "N/A"), "Market cap": ui.fmt_num(g("marketCap")) + f" {ccy}",
        "Enterprise value": ui.fmt_num(g("enterpriseValue")) + f" {ccy}", "Volume": ui.fmt_num(g("volume") or g("regularMarketVolume"), 0),
        "Avg volume (3M)": ui.fmt_num(g("averageVolume"), 0), "52w high": ui.fmt_num(g("fiftyTwoWeekHigh")), "52w low": ui.fmt_num(g("fiftyTwoWeekLow")),
        "Dividend yield": f"{g('dividendYield'):.2f}%" if ui.is_num(g("dividendYield")) else "N/A",
        "Trailing P/E": ui.fmt_num(g("trailingPE")), "Forward P/E": ui.fmt_num(g("forwardPE")), "EV/EBITDA": ui.fmt_num(g("enterpriseToEbitda")),
        "Price/Book": ui.fmt_num(g("priceToBook")), "Employees": ui.fmt_num(g("fullTimeEmployees"), 0), "Website": g("website", "N/A"),
    })
    # Business description (empty if none).
    desc = str(g("longBusinessSummary", "") or "")
    # Show a short version if there is one.
    if desc:
        # Keep only the first two sentences of the business description.
        sentences = desc.split(". ")
        # Join the first two sentences and end with a full stop.
        short = ". ".join(sentences[:2]).rstrip(".") + "."
        st.markdown(f"<div style='font-size:.88rem;margin:.6rem 0'>{short}</div>", unsafe_allow_html=True)
    # Full price history chart.
    ui.plot(charts.line_chart(bars[["close"]], yaxis_title=f"Close ({ccy})", labels={"close": ticker}, height=360, uirev=f"ov-{ticker}"), key="ss_ov")
    # Source and caveat.
    ui.source_note("Source: Yahoo Finance quote & profile. Valuation ratios are Yahoo snapshots (not computed point-in-time).")


# ============================================================================
# 4. FUNDAMENTALS
# ============================================================================

elif section == "Fundamentals":
    # Stored financial statement items of the company.
    f = storage.load_fundamentals(ticker)
    # None: warning and stop.
    if f.empty:
        st.warning("No financial statements available from the provider for this company.")
        st.stop()
    # Annual or quarterly figures.
    freq = st.radio("Frequency", ["annual", "quarterly"], horizontal=True, key="ss_freq")
    # Statements of the selected frequency (annual or quarterly).
    ff = f[f["freq"] == freq]

    # Find a line item by trying several names in turn (Yahoo's labels vary between companies).
    def item(names: list[str], stmt: str | None = None) -> pd.Series:
        # All statements, or only one (income, balance, cashflow).
        sub = ff if stmt is None else ff[ff["statement"] == stmt]
        # Try each possible name of the item in turn.
        for n in names:
            # Rows of this item.
            s = sub[sub["item"] == n]
            # Found: return it as a series indexed by period end, oldest first.
            if not s.empty:
                return pd.Series(s["value"].values, index=pd.to_datetime(s["period_end"])).sort_index()
        return pd.Series(dtype=float)

    # Read each line item (several possible names per item).
    rev = item(["Total Revenue", "Operating Revenue"])
    gp = item(["Gross Profit"])
    ebitda = item(["EBITDA", "Normalized EBITDA"])
    ebit = item(["EBIT", "Operating Income"])
    opi = item(["Operating Income"])
    ni = item(["Net Income", "Net Income Common Stockholders"])
    eps = item(["Diluted EPS", "Basic EPS"])
    fcf = item(["Free Cash Flow"])
    ocf = item(["Operating Cash Flow"])
    capex = item(["Capital Expenditure"])
    cash = item(["Cash And Cash Equivalents", "Cash Cash Equivalents And Short Term Investments"])
    debt = item(["Total Debt"])
    eq = item(["Stockholders Equity", "Common Stock Equity"])
    assets = item(["Total Assets"])
    ic = item(["Invested Capital"])
    tax = item(["Tax Rate For Calcs"])
    # Key figures side by side: one column per item, one row per period.
    k = pd.DataFrame({"Revenue": rev, "Gross profit": gp, "EBITDA": ebitda, "Operating income": opi, "Net income": ni, "EPS (diluted)": eps,
                      "Operating cash flow": ocf, "Capex": capex, "Free cash flow": fcf, "Cash & equivalents": cash, "Total debt": debt,
                      "Shareholders' equity": eq})
    # Net debt = total debt - cash; growth and margins are computed from the reported items.
    k["Net debt"] = k["Total debt"] - k["Cash & equivalents"]
    # Growth of revenue vs the previous period, in %.
    k["Revenue growth %"] = k["Revenue"].pct_change(fill_method=None) * 100
    # Each margin = item / revenue x 100.
    for m, base in [("Gross margin %", "Gross profit"), ("EBITDA margin %", "EBITDA"), ("Operating margin %", "Operating income"), ("Net margin %", "Net income")]:
        k[m] = k[base] / k["Revenue"] * 100
    # Return ratios only for annual data (quarterly figures would be misleading).
    if freq == "annual":
        # Return on equity = net income / shareholders' equity; ROA = net income / total assets.
        k["ROE %"] = ni / eq.reindex(k.index) * 100
        # Return on assets = net income / total assets.
        k["ROA %"] = ni / assets.reindex(k.index) * 100
        # ROIC only when both EBIT and invested capital are reported.
        if not ic.empty and not ebit.empty:
            # Return on invested capital = EBIT x (1 - tax rate) / invested capital.
            k["ROIC % (calc.)"] = ebit * (1 - tax.reindex(k.index).fillna(np.nan)) / ic.reindex(k.index) * 100
    # Drop the columns that are entirely empty.
    k = k.dropna(how="all", axis=1)
    # Period end dates as text in the house format.
    k.index = [fmt_date(d) for d in k.index]
    # Transpose: one row per metric, one column per period (the usual layout of financial statements).
    t = k.T
    # Large numbers compactly (1.2B), small ones with 2 decimals, missing ones as N/A.
    st.dataframe(t.style.format(lambda v: ui.fmt_num(v) if ui.is_num(v) and abs(v) >= 1000 else (f"{v:,.2f}" if ui.is_num(v) else "N/A")),
                 width="stretch", height=560)
    # Reporting currency and definitions of the ratios.
    st.caption(f"Reported currency: {info.get('financialCurrency', ccy)}. ROE/ROA use period-end equity/assets; ROIC (calculated) = EBIT × (1 − tax rate) / invested capital, "
               "shown only when all inputs are reported. Growth on the previous period of the same frequency.")
    # Expandable bar chart of revenue, net income and free cash flow.
    with st.expander("Chart: revenue, net income & free cash flow", icon=":material/bar_chart:"):
        ui.plot(charts.bar_chart(k[[c for c in ["Revenue", "Net income", "Free cash flow"] if c in k]]), key="ss_f1")
    # Expandable full statement table.
    with st.expander("Full financial statements", icon=":material/table_view:"):
        # Which statement.
        stmt = st.radio("Statement", ["income", "balance", "cashflow"], horizontal=True, key="ss_stmt")
        # Full statement: line items as rows, periods as columns, newest period first.
        full = ff[ff["statement"] == stmt].pivot_table(index="item", columns="period_end", values="value")
        # Newest period first.
        full = full[sorted(full.columns, reverse=True)]
        # Period end dates as text.
        full.columns = [fmt_date(c) for c in full.columns]
        # Display it, with compact number formatting.
        st.dataframe(full.style.format(ui.fmt_num), width="stretch", height=420)
        # Button to download it as CSV.
        ui.csv_download(full, f"{ticker}_{stmt}_{freq}.csv", key="ss_fdl")


# ============================================================================
# 5. VALUATION
# ============================================================================

elif section == "Valuation":
    # Market capitalisation.
    mc = g("marketCap")
    # Free-cash-flow yield = free cash flow / market cap; earnings yield = 1 / P/E.
    fcf_y = g("freeCashflow") / mc * 100 if ui.is_num(g("freeCashflow")) and ui.is_num(mc) and mc else np.nan
    # Earnings yield = 1 / P/E, in % (only for a positive P/E).
    ey = 100 / g("trailingPE") if ui.is_num(g("trailingPE")) and g("trailingPE") > 0 else np.nan
    # Valuation ratios from the Yahoo profile, plus the two computed yields.
    vals = {"Trailing P/E": g("trailingPE"), "Forward P/E": g("forwardPE"), "PEG ratio": g("trailingPegRatio") or g("pegRatio"),
            "Price / Sales (ttm)": g("priceToSalesTrailing12Months"), "Price / Book": g("priceToBook"), "EV / EBITDA": g("enterpriseToEbitda"),
            "EV / Sales": g("enterpriseToRevenue"), "FCF yield % (calc.)": fcf_y, "Earnings yield % (calc.)": ey,
            "Dividend yield %": g("dividendYield"), "Payout ratio %": g("payoutRatio") * 100 if ui.is_num(g("payoutRatio")) else np.nan}
    # Two-column table: metric and value (missing -> NaN -> N/A).
    df = pd.DataFrame({"Metric": list(vals), "Value": [v if ui.is_num(v) else np.nan for v in vals.values()]})
    # Display it with 2 decimals.
    st.dataframe(df.style.format({"Value": "{:,.2f}"}, na_rep="N/A"), hide_index=True, width="stretch")


# ============================================================================
# 6. PEERS
# ============================================================================

elif section == "Peers":
    # Stored profiles of every curated stock (to suggest peers).
    infos = storage.load_company_infos(all_universe_tickers())
    # Industry and sector of the analysed company.
    ind, sec = g("industry"), g("sector")
    # Suggested peers: up to 6 cached companies of the same industry, else of the same sector.
    suggested = [t for t, i in infos.items() if t != ticker and i.get("industry") == ind][:6] or \
                [t for t, i in infos.items() if t != ticker and i.get("sector") == sec][:6]
    # Explain where the suggestions come from (or how to add peers).
    st.caption(f"Suggested peers: same industry ({ind}) within the cached large-cap universe" if suggested else
               "No cached peers yet (company profiles load in the background on the Equity screener). Add tickers manually.")
    # Editable list of peers, pre-filled with the suggestions.
    manual = st.text_input("Add peers (comma-separated Yahoo tickers)", value=",".join(suggested), key=f"ss_peers_{ticker}")
    # Parse the comma-separated list typed by the user (at most 10 peers).
    peers = [p.strip().upper() for p in manual.split(",") if p.strip()][:10]
    # The company first, then its peers (without duplicates).
    allt = [ticker] + [p for p in peers if p != ticker]
    # Load prices and profiles of every peer (with a spinner).
    with st.spinner("Loading peers…"):
        market_data.ensure_prices([stock_instrument_id(t) for t in allt], "peers")
        # Profiles only (statements=False), downloaded if older than 24 hours.
        for t in allt:
            data_updates.sync_company(t, statements=False)
    # Stored profiles of the company and its peers.
    infos = storage.load_company_infos(allt)
    # One table row per company.
    rows = []
    for t in allt:
        # Profile of this company.
        i = infos.get(t, {})
        # Its price history.
        p = market_data.series(stock_instrument_id(t))
        # Last year of daily returns, for the 1Y volatility column.
        r = p.pct_change(fill_method=None).dropna().iloc[-252:]
        # Valuation, growth, margins, returns and 1-year risk of this company.
        rows.append({"Ticker": t, "Name": i.get("shortName"), "Ccy": i.get("currency"), "Mkt cap": i.get("marketCap"),
                     "P/E ttm": i.get("trailingPE"), "P/E fwd": i.get("forwardPE"), "EV/EBITDA": i.get("enterpriseToEbitda"), "P/B": i.get("priceToBook"),
                     "Rev growth %": (i.get("revenueGrowth") or np.nan) * 100, "Earnings growth %": (i.get("earningsGrowth") or np.nan) * 100,
                     "Gross margin %": (i.get("grossMargins") or np.nan) * 100, "Op margin %": (i.get("operatingMargins") or np.nan) * 100,
                     "ROE %": (i.get("returnOnEquity") or np.nan) * 100, "Div yld %": i.get("dividendYield"),
                     "1Y return %": (p.iloc[-1] / p.iloc[-253] - 1) * 100 if len(p) > 253 else np.nan,
                     "1Y vol %": analytics.annualised_volatility(r) * 100 if len(r) > 20 else np.nan,
                     "1Y max DD %": analytics.max_drawdown(p.iloc[-252:]) * 100 if len(p) > 20 else np.nan})
    # Comparison table.
    pdf = pd.DataFrame(rows)
    # Number formats (market cap in compact form).
    st.dataframe(pdf.style.format({c: ("{:,.2f}" if c not in ("Mkt cap",) else ui.fmt_num) for c in pdf.columns if c not in ("Ticker", "Name", "Ccy")}, na_rep="N/A"),
                 hide_index=True, width="stretch")
    # Caveats.
    st.caption("Growth and margin figures are Yahoo trailing snapshots. Market caps are in each company's quote currency (not converted).")
    # Performance comparison chart of the company and its peers.
    ui.multi_asset_analytics([stock_instrument_id(t) for t in allt], f"peers_{ticker}", "Performance", views=["Performance"])


# ============================================================================
# 7. EARNINGS AND ANALYSTS
# ============================================================================

elif section == "Earnings & analysts":
    # Cached analyst data (targets, recommendations, calendar).
    a = _analyst(ticker)
    # Last closing price.
    price = float(last.iloc[-1])
    # Yahoo returns different types depending on the ticker: check them before use.
    cal = a.get("calendar") if isinstance(a.get("calendar"), dict) else {}
    # Announced earnings dates (empty list if none).
    nd = [d for d in (cal.get("Earnings Date") or []) if d is not None]
    # Price targets (low, mean, median, high), if Yahoo returned a dictionary.
    tg = a.get("targets") if isinstance(a.get("targets"), dict) else {}
    # Monthly recommendation counts (a table), if available.
    rec = a.get("recommendations")
    rec = rec if isinstance(rec, pd.DataFrame) and not rec.empty else None
    # The five rating columns, from strong buy to strong sell.
    rcols = ["strongBuy", "buy", "hold", "sell", "strongSell"]

    # ---- headline tiles
    tiles = []
    # Next earnings tile: date and countdown, or N/A.
    if nd:
        # First announced date.
        d0 = pd.Timestamp(nd[0]).date()
        # Days until (or since) the next earnings date.
        days = (d0 - date.today()).days
        tiles.append(("Next earnings", d0.strftime("%d %b %Y"), f"in {days} days" if days >= 0 else f"{-days} days ago", ""))
    else:
        tiles.append(("Next earnings", "N/A", "not announced", ""))
    # Last price tile.
    tiles.append(("Last price", f"{price:,.2f} {ccy}", f"close {fmt_date(last.index[-1])}", ""))
    # Mean price target tile with the implied upside.
    mean_t = tg.get("mean")
    if ui.is_num(mean_t):
        # Upside implied by the mean analyst target vs the last price, in %.
        up = (mean_t / price - 1) * 100
        tiles.append(("Mean price target", f"{mean_t:,.2f} {ccy}", f"{'▲' if up >= 0 else '▼'} {up:+.1f}% implied", pal.pos if up >= 0 else pal.neg))
    else:
        tiles.append(("Mean price target", "N/A", "", ""))
    # Consensus tile (None until computed).
    score = None
    # Only if the five rating columns exist.
    if rec is not None and set(rcols) <= set(rec.columns):
        # Counts of the latest month.
        cur = rec.iloc[0][rcols].astype(float)
        # Number of analysts.
        n = cur.sum()
        if n > 0:
            # Average rating: strong buy = 1 ... strong sell = 5, weighted by the number of analysts.
            score = float((cur * [1, 2, 3, 4, 5]).sum() / n)
            # Score -> label (1-1.5 strong buy ... 4.5-5 strong sell).
            label = "Strong buy" if score <= 1.5 else "Buy" if score <= 2.5 else "Hold" if score <= 3.5 else "Sell" if score <= 4.5 else "Strong sell"
            # Tile: number of analysts, label and score.
            tiles.append((f"Consensus · {int(n)} analysts", label, f"score {score:.2f} / 5 (1 = strong buy)", ""))
    # No consensus available.
    if score is None:
        tiles.append(("Consensus", "N/A", "", ""))
    # Draw the tiles.
    ui.stat_tiles(tiles)

    # Two columns: price targets on the left, recommendations on the right.
    left, right = st.columns(2)
    # ---- price target range
    with left:
        st.markdown("**Analyst price targets**")
        # Low, high and median targets.
        lo, hi, med = tg.get("low"), tg.get("high"), tg.get("median")
        # A range needs both ends.
        if all(ui.is_num(v) for v in (lo, hi)):
            # Empty figure.
            fig = go.Figure()
            # Thick grey bar from the lowest to the highest target; markers show median, mean and price.
            fig.add_trace(go.Scatter(x=[lo, hi], y=[0, 0], mode="lines", line=dict(color=pal.border, width=14), hoverinfo="skip", showlegend=False))
            # Markers: low (red), high (green), median, mean and the current price.
            pts = [("Low", lo, pal.neg, "circle"), ("High", hi, pal.pos, "circle")]
            if ui.is_num(med):
                pts.append(("Median", med, pal.muted, "line-ns"))
            if ui.is_num(mean_t):
                pts.append(("Mean", mean_t, pal.accent, "diamond"))
            pts.append(("Current", price, pal.warn, "triangle-up"))
            # One marker per point.
            for name, x, col, sym in pts:
                # Only the low and high are labelled on the chart; the others appear in the legend.
                ends = name in ("Low", "High")  # only the range ends are labelled on the chart; others in the legend
                fig.add_trace(go.Scatter(x=[x], y=[0], mode="markers+text" if ends else "markers", name=f"{name} {x:,.2f}",
                                         text=[f"{x:,.2f}"] if ends else None, textposition="top center",
                                         marker=dict(size=16 if sym != "line-ns" else 22, color=col, symbol=sym, line=dict(width=2, color=col)),
                                         hovertemplate=f"{name}: %{{x:,.2f}} {ccy}<extra></extra>"))
            # Margin on each side of the range (12%).
            pad = (hi - lo) * 0.12 or 1
            # Theme, height, x range covering the targets and the price, hidden y axis, legend below.
            fig.update_layout(template=plotly_template(), height=250, margin=dict(l=10, r=10, t=10, b=10),
                              xaxis=dict(range=[min(lo, price) - pad, max(hi, price) + pad], title=ccy, showspikes=False),
                              yaxis=dict(visible=False, range=[-1, 1]), hovermode="closest",
                              legend=dict(orientation="h", yanchor="top", y=-0.35, x=0))
            # Draw the chart.
            ui.plot(fig, key="ss_targets")
            # Caveat: targets are opinions.
            st.caption("Range of 12-month analyst price targets (Yahoo Finance). Targets are opinions, not forecasts validated by this terminal.")
        else:
            # No targets available.
            st.info("No price targets available.")
    # ---- recommendation trend
    with right:
        st.markdown("**Analyst recommendations**")
        # Only if the rating columns exist.
        if rec is not None and set(rcols) <= set(rec.columns):
            # Copy, so the cached data are not modified.
            rr = rec.copy()
            # Readable labels for the months ("0m" = this month).
            names = {"0m": "This month", "-1m": "1 month ago", "-2m": "2 months ago", "-3m": "3 months ago"}
            # Row labels (the period column if present, otherwise the row numbers).
            rr["label"] = rr["period"].map(lambda x: names.get(x, x)) if "period" in rr else rr.index.astype(str)
            # Reverse the rows so the most recent month is drawn at the top.
            rr = rr.iloc[::-1]  # oldest at the bottom
            # Colour of each rating, from dark green to dark red.
            colors = {"strongBuy": "#15803d", "buy": "#4ade80", "hold": pal.neutral, "sell": "#f87171", "strongSell": "#b91c1c"}
            # Display name of each rating.
            titles = {"strongBuy": "Strong buy", "buy": "Buy", "hold": "Hold", "sell": "Sell", "strongSell": "Strong sell"}
            # Stacked horizontal bars: one bar per month, one segment per rating.
            fig = go.Figure()
            for c in rcols:
                # Segment of this rating, with the count written inside.
                fig.add_trace(go.Bar(y=rr["label"], x=rr[c], orientation="h", name=titles[c], marker_color=colors[c],
                                     text=[int(v) if v else "" for v in rr[c]], textposition="inside",
                                     hovertemplate=f"{titles[c]}: %{{x}}<extra></extra>"))
            # Theme, stacking, axis title, legend below.
            fig.update_layout(template=plotly_template(), barmode="stack", height=250, margin=dict(l=10, r=10, t=10, b=10),
                              xaxis=dict(title="Number of analysts", showspikes=False), yaxis=dict(showspikes=False), hovermode="closest",
                              legend=dict(orientation="h", yanchor="top", y=-0.35, x=0))
            # Draw the chart.
            ui.plot(fig, key="ss_recs")
        else:
            # No recommendations available.
            st.info("No analyst recommendations available.")


# ============================================================================
# 8. NEWS
# ============================================================================

else:
    # Cached Yahoo news of the company.
    items = _news(ticker)
    # One row per headline.
    rows = []
    # For each news item...
    for n in items:
        # Yahoo has two news formats (with or without a "content" wrapper): handle both.
        c = n.get("content", n)
        # Title; items without a title are skipped.
        title = c.get("title")
        if not title:
            continue
        # Link: canonical URL if given, otherwise the plain link.
        url = (c.get("canonicalUrl") or {}).get("url") or c.get("link") or ""
        # Publisher name (Yahoo Finance by default).
        prov = (c.get("provider") or {}).get("displayName") or c.get("publisher") or "Yahoo Finance"
        # Publication time, in one of two formats.
        pub = c.get("pubDate") or c.get("providerPublishTime")
        # Publication time is either a Unix timestamp (seconds) or a date string.
        pub = pd.to_datetime(pub, unit="s", utc=True) if isinstance(pub, (int, float)) else pd.to_datetime(pub, utc=True, errors="coerce")
        from terminal.data_sources import Feed, classify, sanitize

        # Clean short description.
        summ = sanitize(c.get("summary") or c.get("description"), 400)
        # Same keyword tagging as the RSS headlines (region and instrument tags).
        cat, reg, tags = classify(title, summ, Feed("yahoo", prov, "", "Corporate earnings", "Global"))
        # Row in the format expected by ui.news_list.
        rows.append({"title": sanitize(title, 300), "link": url, "source": prov, "published": pub, "summary": summ, "region": reg, "tags": tags})
    # Show the headlines, newest first.
    if rows:
        ui.news_list(pd.DataFrame(rows).sort_values("published", ascending=False), 25)
    else:
        # No news returned.
        st.info("No company news returned by the provider.")
    # Source note.
    ui.source_note("Headlines and short descriptions as distributed by Yahoo Finance; follow links for the original articles.")
