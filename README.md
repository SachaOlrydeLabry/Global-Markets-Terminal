# Global Markets Terminal

**Live app: https://global-markets-terminal-sachaolrydelabry.streamlit.app/**

A free market dashboard that follows the world's financial markets in one place: equities, interest rates,
currencies, commodities and the economy.

## About me

I'm Sacha Olry de Labry, a finance student with a strong interest in financial markets.

## Why I built this dashboard

Following markets usually means jumping between dozens of websites, and the big professional terminals are far too
expensive for a student. I wanted one screen where I could see, every morning, what moved across all asset classes
and *why it matters* — and building it myself was the best way to really understand how markets fit together:
how a rate decision moves bond yields, how yields move currencies, how the dollar moves gold.

## What you can see

| Page | What it shows |
|---|---|
| **Market Overview** | The morning snapshot: indices, futures, rates, FX, commodities, volatility, crypto, heatmaps and headlines |
| **Equity Markets** | Regional indices, sectors and styles, a stock screener and a Switzerland focus |
| **Single Stock Analysis** | One company: price, financial statements, valuation, peers and analyst views |
| **Fixed Income & Rates** | Government yield curves, curve spreads, sovereign spreads and central-bank policy |
| **FX Markets** | Currency performance, dollar strength, and FX moves compared with interest-rate differentials |
| **Commodities** | Energy, metals and agriculture, futures curves and the key drivers (real yields, dollar, oil stocks) |
| **Macroeconomics** | Inflation, growth, jobs and policy rates for the US, euro area, Switzerland, UK, Japan and China |
| **Economic Calendar** | Upcoming central-bank decisions and key economic releases |

Several pages start with a short **Market Briefing**: a few sentences, written automatically from the data, that say
which moves are unusual and how they connect.

## How it works (in simple terms)

1. **It collects the data.** Every price and statistic comes from free, official sources: Yahoo Finance for markets,
   and central banks and statistics offices (US Federal Reserve, ECB, Swiss National Bank, Eurostat, Bank of England,
   US Treasury…) for rates and the economy.
2. **It stores them.** The data are saved in a small local database, so the dashboard opens quickly and only
   downloads what is new since the last visit.
3. **It does the maths.** Returns, volatility, risk measures, yield-curve spreads and currency moves are computed in
   Python.
4. **It shows the results.** Interactive charts and tables you can filter by region, period or asset.

If a number is not available from a reliable free source, the dashboard shows **N/A** — it never makes one up.

## Built with

Python · Streamlit (web app) · pandas (data) · Plotly (charts) · DuckDB (database)

<details>
<summary>Run it on your own computer</summary>

Install [uv](https://docs.astral.sh/uv/), then in this folder:

```powershell
uv sync
uv run streamlit run app.py
```

The app opens at http://localhost:8501. The first launch downloads the price history (a few minutes); after that,
only new data are downloaded. More technical details (structure, data flow, where each calculation lives) are in
[ARCHITECTURE.md](ARCHITECTURE.md).
</details>
