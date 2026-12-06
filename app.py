"""Global Markets Terminal - Streamlit entry point (start here when reading the code).

Launch:  uv run streamlit run app.py

What happens on every run of this script
    Streamlit executes app.py from top to bottom each time the user opens the app or clicks a widget.
    1. Page configuration, theme colours and CSS (cheap).
    2. One-time initialisation per server process (@st.cache_resource): open the database and start a background
       thread that pre-computes the shared caches, so the first page visits are fast.
    3. Navigation: st.navigation lists the pages of the sidebar; only the selected page file in views/ is executed.
    4. Sidebar: background-download indicator and the Refresh controls.
    5. pg.run() executes the selected page. Pages read stored data immediately; stale data are refreshed in
       background threads (see terminal/market_data.py and terminal/data_updates.py).
"""

from __future__ import annotations

import threading
from collections import Counter

import streamlit as st
from streamlit.runtime.scriptrunner import add_script_run_ctx

from terminal import storage
from terminal.charts import current_mode, inject_css, register_plotly_templates
from terminal.config import SETTINGS, ensure_dirs, get_logger
from terminal.data_updates import get_background
from terminal.market_data import data_version, warm_up

# Logger of the entry point.
log = get_logger("app")


# ============================================================================
# 1. PAGE CONFIGURATION
# ============================================================================

st.set_page_config(page_title="Global Markets Terminal", page_icon=":material/monitoring:", layout="wide",
                   initial_sidebar_state="expanded")


# ============================================================================
# 2. ONE-TIME INITIALISATION (PER SERVER PROCESS)
# ============================================================================

@st.cache_resource(show_spinner=False)
def _init() -> bool:
    """Create the data folders, open the database, register chart templates and start the cache warm-up.

    @st.cache_resource runs the function once per server process and shares the result with every browser
    session (unlike st.cache_data, it is meant for shared objects such as connections). The warm-up thread
    computes the snapshot table, yield curves and macro series in the background; add_script_run_ctx attaches
    Streamlit's context to the thread so that it can use st.cache_data.
    """
    # data/ and data/logs/ must exist before the database file and the log file are created.
    ensure_dirs()
    # Open (or create) the database file.
    storage.get_connection()
    # Make the dark and light chart styles available to every chart.
    register_plotly_templates()
    # daemon=True: the thread never prevents the server from shutting down.
    t = threading.Thread(target=warm_up, name="terminal-warmup", daemon=True)
    # Give the thread access to Streamlit's cache (otherwise st.cache_data would not work in it).
    add_script_run_ctx(t)
    # Start the warm-up in the background; the page does not wait for it.
    t.start()
    return True


# Run the one-time set-up (instant on every later run: the result is cached).
_init()

# Light/dark theme: the user switches with Streamlit's menu; st.context.theme reports the active theme so that our
# CSS, cards and Plotly templates use the matching palette (see terminal/charts.py, part A).
st.session_state["theme_mode"] = current_mode()
# Insert the page CSS (colours of cards, badges, headers).
inject_css()


# ============================================================================
# 3. NAVIGATION (ONE FILE PER PAGE IN views/)
# ============================================================================

P = "views/"
# Sidebar sections -> list of pages. Each st.Page gives the file, title, icon and URL of a page.
pages = {
    "Markets": [
        st.Page(P + "market_overview.py", title="Market Overview", icon=":material/dashboard:", default=True, url_path="overview"),
        st.Page(P + "equity_markets.py", title="Equity Markets", icon=":material/show_chart:", url_path="equities"),
        st.Page(P + "single_stock.py", title="Single Stock Analysis", icon=":material/query_stats:", url_path="stock"),
        st.Page(P + "fixed_income.py", title="Fixed Income & Rates", icon=":material/account_balance:", url_path="rates"),
        st.Page(P + "fx_markets.py", title="FX Markets", icon=":material/currency_exchange:", url_path="fx"),
        st.Page(P + "commodities.py", title="Commodities", icon=":material/oil_barrel:", url_path="commodities"),
    ],
    "Research": [
        st.Page(P + "macro.py", title="Macroeconomics", icon=":material/public:", url_path="macro"),
        st.Page(P + "economic_calendar.py", title="Economic Calendar", icon=":material/calendar_month:", url_path="calendar"),
    ],
}
# Registers the pages; returns the one selected in the sidebar (or the default page).
pg = st.navigation(pages, position="sidebar", expanded=True)


# ============================================================================
# 4. SIDEBAR: BACKGROUND DOWNLOADS AND REFRESH CONTROLS
# ============================================================================

with st.sidebar:
    # App name at the top of the sidebar, in bold (**...** = markdown bold).
    st.markdown("**GLOBAL MARKETS TERMINAL**")
    # In cloud mode, remind the visitor that the history is shorter.
    if SETTINGS.cloud_mode:
        st.caption("Cloud mode: reduced history")

    @st.fragment(run_every=5)
    def _jobs_status() -> None:
        """Show running background downloads; rerun the page once they have stored new data.

        @st.fragment(run_every=5) re-executes only this small function every 5 seconds, not the whole page.
        The page is rerun only if the data version changed while jobs were running (new data were stored);
        because every cache key contains that version, no cache needs to be cleared.
        """
        # Keys of the downloads still running in background threads.
        running = get_background().running()
        # Downloads in progress: show how many, and remember the data version at that moment.
        if running:
            # Count the jobs per kind: "prices:3f2a..." -> "prices", "infos-us" -> "infos".
            kinds = Counter(k.replace("-", ":").split(":")[0] for k in running)
            # E.g. "Refreshing in background: 3 job(s) (prices 2, econ 1)".
            detail = ", ".join(f"{kind} {n}" for kind, n in kinds.items())
            st.caption(f":material/sync: Refreshing in background: {len(running)} job(s) ({detail})")
            # Remember the data version at the moment the downloads were seen running (only once).
            st.session_state["_bg_version"] = st.session_state.get("_bg_version") or data_version()
            return
        # Downloads finished: if they stored new data, rerun the whole page to show them.
        before = st.session_state.pop("_bg_version", None)
        # Downloads finished and new data stored: rerun the whole page to show them.
        if before is not None and data_version() != before:
            st.rerun(scope="app")

    # Call the fragment once; Streamlit then reruns it by itself every 5 seconds.
    _jobs_status()

    # Collapsible "Refresh" box with two buttons.
    with st.expander("Refresh", icon=":material/refresh:"):
        # "force_refresh" tells the ensure_* functions to re-download this page's data now (see market_data.py).
        if st.button("Refresh current page data", width="stretch", help="Re-download stale datasets used by this page"):
            # Ask the ensure_* functions to download again, clear the cache and rerun the page.
            st.session_state["force_refresh"] = True
            st.cache_data.clear()
            st.rerun()
        # Second button: only empty the in-memory cache (the database is not touched).
        if st.button("Clear in-memory cache", width="stretch", help="Clears Streamlit caches only; the database is untouched"):
            st.cache_data.clear()
            # Small temporary confirmation message.
            st.toast("In-memory cache cleared")


# ============================================================================
# 5. RUN THE SELECTED PAGE
# ============================================================================

pg.run()

# The forced refresh applies to one run only.
st.session_state.pop("force_refresh", None)
