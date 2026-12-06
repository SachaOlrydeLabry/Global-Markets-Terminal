"""terminal - the engine behind the Streamlit dashboard (data, storage, calculations, charts, UI helpers).

The 10 files, from the outside world to the screen:

    data_sources.py   download and parse raw data from free providers (Yahoo, FRED, ECB, SNB, ONS, RSS ...)
    data_updates.py   decide WHAT to download and WHEN (incremental updates, validation, background jobs)
    storage.py        save and read everything in the local DuckDB database (data/terminal.duckdb)
    market_data.py    what the pages call: ensure_*() + cached reads + the multi-horizon "snapshot" table
    analytics.py      pure financial maths (returns, risk, yield curves, FX, macro readings)
    briefings.py      the short rule-based "Market Briefing" paragraphs
    charts.py         colours, CSS and every Plotly chart
    ui.py             Streamlit building blocks shared by the pages (cards, tables, selectors, workspace)

    catalog.py        every instrument, stock universe, economic series and yield curve (id -> provider code)
    config.py         settings, logging and the house date format

The pages themselves live in ``views/`` and the entry point is ``app.py`` at the project root.
See ARCHITECTURE.md for the full data flow and a suggested reading order.
"""
