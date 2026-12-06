"""The catalogue: every instrument, stock, economic series and yield curve the dashboard knows about.

What this file does
    It declares, in one place, WHAT the app tracks and WHERE each item comes from. It contains no logic that
    downloads or computes anything: only descriptions (Python dataclasses) and a few small lookup helpers.

Why it matters
    Pages and calculations always refer to an internal id ("SPX", "US_CPI", "UST") and never to a provider code
    ("^GSPC", "CPIAUCSL", "DGS10"). If a provider changes a ticker, only this file needs to change.

Contents
    PART A  Market instruments (indices, futures, ETFs, FX, rates, commodities, crypto) and stock universes
            (sections 1-5)
    PART B  Economic series (inflation, growth, labour, policy rates ...) and government yield curves
            (sections 6-9)

Used by
    data_updates.py (what to download), market_data.py (what to read and how to label it), the pages and the
    briefings (lists of ids per region or asset class).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

# ############################################################################
# PART A - MARKET INSTRUMENTS AND STOCK UNIVERSES
# ############################################################################
# Registry of every market instrument shown in the dashboard, plus the stock universes.
#
# What it is
#     The single source of truth describing each instrument: an internal id ("SPX"), what it represents
#     (asset class, region, currency, units), where its data comes from (provider + Yahoo symbol "^GSPC") and how
#     to read it (quote type: index, future, ETF, FX rate, yield, volatility index ...). Pages always use the
#     internal id and never hardcode provider tickers, so a symbol can be changed in one place.
#
# Important conventions
#     * quote_type "yield" (e.g. US 10Y) -> changes are shown in basis points; everything else in percent.
#     * Commodities are continuous front-month futures (rolled by Yahoo), not spot prices.
#     * Proxies: when an index is not available for free, an ETF replaces it with is_proxy=True and a proxy_for
#       explanation; the UI shows a "proxy" label.
#     * UNAVAILABLE_IDS lists instruments whose symbol failed a live check; they are hidden rather than replaced.
#
# Stock universes
#     Curated lists of current large caps per region for the screener, movers and peer comparisons. They contain
#     today's constituents only (survivorship bias). Sector and market-cap data are not hardcoded: they come
#     from Yahoo company profiles cached in the database.


# ============================================================================
# 1. INSTRUMENT DESCRIPTION
# ============================================================================

YAHOO_URL = "https://finance.yahoo.com/quote/{symbol}"


@dataclass(frozen=True)
class Instrument:
    """Description of one instrument. ``frozen=True`` makes instances immutable (safe to share and cache).

    Key fields: id (internal), symbol (Yahoo ticker), asset_class, region, currency, units, quote_type,
    session (trading-hours key used for the open/closed badge), tier (1 = downloaded first for the overview),
    is_proxy/proxy_for, sub_class (e.g. "Energy" for commodities), tags (e.g. base/quote currencies of FX pairs).
    """
    # Internal id used everywhere in the app ("SPX"), display name, and Yahoo ticker ("^GSPC").
    id: str
    name: str
    symbol: str
    # What kind of asset it is, where it trades, and its currency.
    asset_class: str  # Equity Index | Equity Future | Sector | Style | Country ETF | Rates | Credit | FX | Commodity | Volatility | Crypto | Equity
    region: str  # Global | North America | Europe | Switzerland | United Kingdom | Asia-Pacific | Emerging Markets
    country: str
    currency: str
    # Unit of the price (shown in card tooltips).
    units: str = "index points"
    # How to read the price: a "yield" moves in bp, everything else in %.
    quote_type: str = "index"  # index | future | etf | fx | yield | crypto | vol_index | equity
    # Data source and frequency (all instruments are daily Yahoo series).
    provider: str = "yahoo"
    frequency: str = "daily"
    # Time zone and trading-session code of its exchange (for the open/closed badge).
    exchange_tz: str = "America/New_York"
    session: str = "US"
    tier: int = 2  # 1 = essential (downloaded first for the Market Overview)
    # ETF used as a stand-in for an index, and what it replaces.
    is_proxy: bool = False
    proxy_for: str = ""
    # Sub-category (e.g. "Energy"), free notes, optional treemap size, and tags (e.g. FX currencies).
    sub_class: str = ""
    notes: str = ""
    weight_hint: float | None = None  # optional size hint for treemaps (documented where used)
    tags: tuple[str, ...] = field(default_factory=tuple)

    @property
    # Link to the instrument's Yahoo page (shown as the data source).
    def source_url(self) -> str:
        return YAHOO_URL.format(symbol=self.symbol) if self.provider == "yahoo" else ""

    @property
    def is_rate(self) -> bool:
        """True for yields: their changes are differences in basis points, not percentage returns."""
        return self.quote_type == "yield"

    @property
    def change_unit(self) -> str:
        """Yields move in basis points; everything else in percent."""
        return "bp" if self.is_rate else "%"

    @property
    def label(self) -> str:
        """Display name, with "(proxy)" appended for ETF stand-ins."""
        return f"{self.name} (proxy)" if self.is_proxy else self.name


def _i(id_, name, symbol, ac, region, country, ccy, **kw) -> Instrument:
    """Short constructor used to keep the instrument list compact (positional arguments)."""
    # Positional arguments in the order of the dataclass fields; the rest by keyword.
    return Instrument(id_, name, symbol, ac, region, country, ccy, **kw)


# ============================================================================
# 2. THE INSTRUMENT LIST
# ============================================================================

# Reusable keyword bundles: `**US` adds the New York time zone and trading session, `**FUT`
# marks an index future, `**ETF` an exchange-traded fund quoted per share.
US = dict(exchange_tz="America/New_York", session="US")
# Same kind of bundles for the European, UK and Swiss exchanges.
EU = dict(exchange_tz="Europe/Paris", session="EU")
UK = dict(exchange_tz="Europe/London", session="UK")
CH = dict(exchange_tz="Europe/Zurich", session="CH")
# Bundles for index futures and for ETFs.
FUT = dict(quote_type="future", units="index points (futures)", sub_class="Index future")
ETF = dict(quote_type="etf", units="USD per share")

# The list of every instrument. Each _i(...) line reads:
# _i(id, name, Yahoo symbol, asset class, region, country, currency, other settings...).
_LIST: list[Instrument] = [
    # ---------------------------------------------------------------- North America equity indices
    _i("SPX", "S&P 500", "^GSPC", "Equity Index", "North America", "United States", "USD", tier=1, **US),
    _i("CCMP", "Nasdaq Composite", "^IXIC", "Equity Index", "North America", "United States", "USD", tier=1, **US),
    _i("NDX", "Nasdaq 100", "^NDX", "Equity Index", "North America", "United States", "USD", tier=1, **US),
    _i("INDU", "Dow Jones Industrial Average", "^DJI", "Equity Index", "North America", "United States", "USD", tier=1, **US),
    _i("RTY", "Russell 2000", "^RUT", "Equity Index", "North America", "United States", "USD", tier=1, **US),
    _i("TSX", "S&P/TSX Composite", "^GSPTSE", "Equity Index", "North America", "Canada", "CAD", exchange_tz="America/Toronto", session="US"),
    # Futures (continuous front-month series on Yahoo - rolled by the provider)
    _i("ES1", "S&P 500 E-mini future", "ES=F", "Equity Future", "North America", "United States", "USD", tier=1, notes="Continuous front-month (provider-rolled).", **US, **FUT),
    _i("NQ1", "Nasdaq 100 E-mini future", "NQ=F", "Equity Future", "North America", "United States", "USD", tier=1, notes="Continuous front-month (provider-rolled).", **US, **FUT),
    _i("YM1", "Dow E-mini future", "YM=F", "Equity Future", "North America", "United States", "USD", notes="Continuous front-month.", **US, **FUT),
    _i("RTY1", "Russell 2000 E-mini future", "RTY=F", "Equity Future", "North America", "United States", "USD", notes="Continuous front-month.", **US, **FUT),
    _i("NKD1", "Nikkei 225 (USD) future", "NKD=F", "Equity Future", "Asia-Pacific", "Japan", "USD", notes="CME USD-denominated Nikkei future.", exchange_tz="America/Chicago", session="US", **FUT),
    # ---------------------------------------------------------------- Europe
    _i("SXXP", "STOXX Europe 600", "^STOXX", "Equity Index", "Europe", "Europe", "EUR", tier=1, **EU),
    _i("SX5E", "EURO STOXX 50", "^STOXX50E", "Equity Index", "Europe", "Euro Area", "EUR", tier=1, **EU),
    _i("CAC", "CAC 40", "^FCHI", "Equity Index", "Europe", "France", "EUR", tier=1, **EU),
    _i("DAX", "DAX", "^GDAXI", "Equity Index", "Europe", "Germany", "EUR", tier=1, notes="DAX is a total-return (performance) index: dividends are reinvested.", **EU),
    _i("FTSEMIB", "FTSE MIB", "FTSEMIB.MI", "Equity Index", "Europe", "Italy", "EUR", **EU),
    _i("IBEX", "IBEX 35", "^IBEX", "Equity Index", "Europe", "Spain", "EUR", **EU),
    _i("AEX", "AEX", "^AEX", "Equity Index", "Europe", "Netherlands", "EUR", **EU),
    _i("BEL20", "BEL 20", "^BFX", "Equity Index", "Europe", "Belgium", "EUR", **EU),
    _i("OMXS30", "OMX Stockholm 30", "^OMX", "Equity Index", "Europe", "Sweden", "SEK", **EU),
    _i("ATX", "ATX", "^ATX", "Equity Index", "Europe", "Austria", "EUR", **EU),
    # ---------------------------------------------------------------- UK
    _i("UKX", "FTSE 100", "^FTSE", "Equity Index", "United Kingdom", "United Kingdom", "GBP", tier=1, **UK),
    _i("MCX", "FTSE 250", "^FTMC", "Equity Index", "United Kingdom", "United Kingdom", "GBP", **UK),
    # ---------------------------------------------------------------- Switzerland
    _i("SMI", "SMI", "^SSMI", "Equity Index", "Switzerland", "Switzerland", "CHF", tier=1, notes="Price index of the 20 largest Swiss stocks.", **CH),
    _i("SPI", "Swiss Performance Index (SPI)", "^SSHI", "Equity Index", "Switzerland", "Switzerland", "CHF", tier=1, notes="SPI is a total-return index (dividends reinvested).", **CH),
    _i("SMIM", "SMI Mid (iShares SMIM ETF)", "CSSMIM.SW", "Country ETF", "Switzerland", "Switzerland", "CHF", units="CHF per share", quote_type="etf",
       is_proxy=True, proxy_for="SMIM index (Yahoo has no ^SMIM history); ETF price includes fees and distributions", **CH),
    _i("EWL", "iShares MSCI Switzerland ETF", "EWL", "Country ETF", "Switzerland", "Switzerland", "USD", is_proxy=True, proxy_for="Swiss equities in USD", **ETF, **US),
    # ---------------------------------------------------------------- Asia-Pacific
    _i("NKY", "Nikkei 225", "^N225", "Equity Index", "Asia-Pacific", "Japan", "JPY", tier=1, exchange_tz="Asia/Tokyo", session="JP"),
    _i("TPX", "TOPIX (NEXT FUNDS TOPIX ETF)", "1306.T", "Country ETF", "Asia-Pacific", "Japan", "JPY", units="JPY per share", quote_type="etf",
       is_proxy=True, proxy_for="TOPIX index (not available on Yahoo); JPY-denominated ETF", exchange_tz="Asia/Tokyo", session="JP"),
    _i("HSI", "Hang Seng", "^HSI", "Equity Index", "Asia-Pacific", "Hong Kong", "HKD", tier=1, exchange_tz="Asia/Hong_Kong", session="HK"),
    _i("HSTECH", "Hang Seng TECH (CSOP ETF)", "3033.HK", "Country ETF", "Asia-Pacific", "Hong Kong", "HKD", units="HKD per share", quote_type="etf",
       is_proxy=True, proxy_for="Hang Seng TECH index (not available on Yahoo); HKD-denominated ETF", exchange_tz="Asia/Hong_Kong", session="HK"),
    _i("SHCOMP", "Shanghai Composite", "000001.SS", "Equity Index", "Asia-Pacific", "China", "CNY", tier=1, exchange_tz="Asia/Shanghai", session="CN"),
    _i("CSI300", "CSI 300", "000300.SS", "Equity Index", "Asia-Pacific", "China", "CNY", exchange_tz="Asia/Shanghai", session="CN"),
    _i("KOSPI", "KOSPI", "^KS11", "Equity Index", "Asia-Pacific", "South Korea", "KRW", tier=1, exchange_tz="Asia/Seoul", session="KR"),
    _i("AS51", "S&P/ASX 200", "^AXJO", "Equity Index", "Asia-Pacific", "Australia", "AUD", tier=1, exchange_tz="Australia/Sydney", session="AU"),
    _i("NIFTY", "Nifty 50", "^NSEI", "Equity Index", "Asia-Pacific", "India", "INR", tier=1, exchange_tz="Asia/Kolkata", session="IN"),
    _i("SENSEX", "BSE Sensex", "^BSESN", "Equity Index", "Asia-Pacific", "India", "INR", exchange_tz="Asia/Kolkata", session="IN"),
    _i("TWSE", "Taiwan Weighted", "^TWII", "Equity Index", "Asia-Pacific", "Taiwan", "TWD", exchange_tz="Asia/Taipei", session="TW"),
    _i("STI", "Straits Times Index", "^STI", "Equity Index", "Asia-Pacific", "Singapore", "SGD", exchange_tz="Asia/Singapore", session="SG"),
    # ---------------------------------------------------------------- Emerging markets
    _i("IBOV", "Bovespa", "^BVSP", "Equity Index", "Emerging Markets", "Brazil", "BRL", tier=1, exchange_tz="America/Sao_Paulo", session="BR"),
    _i("MEXBOL", "S&P/BMV IPC", "^MXX", "Equity Index", "Emerging Markets", "Mexico", "MXN", exchange_tz="America/Mexico_City", session="MX"),
    _i("MERVAL", "S&P Merval", "^MERV", "Equity Index", "Emerging Markets", "Argentina", "ARS", exchange_tz="America/Argentina/Buenos_Aires", session="BR"),
    _i("JCI", "Jakarta Composite", "^JKSE", "Equity Index", "Emerging Markets", "Indonesia", "IDR", exchange_tz="Asia/Jakarta", session="SG"),
    _i("EEM", "iShares MSCI Emerging Markets ETF", "EEM", "Country ETF", "Emerging Markets", "Emerging Markets", "USD", tier=1, is_proxy=True, proxy_for="MSCI Emerging Markets index (USD)", **ETF, **US),
    _i("EWZ", "iShares MSCI Brazil ETF", "EWZ", "Country ETF", "Emerging Markets", "Brazil", "USD", is_proxy=True, proxy_for="Brazilian equities in USD", **ETF, **US),
    _i("EWW", "iShares MSCI Mexico ETF", "EWW", "Country ETF", "Emerging Markets", "Mexico", "USD", is_proxy=True, proxy_for="Mexican equities in USD", **ETF, **US),
    _i("INDA", "iShares MSCI India ETF", "INDA", "Country ETF", "Emerging Markets", "India", "USD", is_proxy=True, proxy_for="Indian equities in USD", **ETF, **US),
    _i("FXI", "iShares China Large-Cap ETF", "FXI", "Country ETF", "Emerging Markets", "China", "USD", is_proxy=True, proxy_for="Chinese large caps (HK-listed) in USD", **ETF, **US),
    _i("EZA", "iShares MSCI South Africa ETF", "EZA", "Country ETF", "Emerging Markets", "South Africa", "USD", is_proxy=True, proxy_for="South African equities in USD", **ETF, **US),
    _i("TUR", "iShares MSCI Turkey ETF", "TUR", "Country ETF", "Emerging Markets", "Turkey", "USD", is_proxy=True, proxy_for="Turkish equities in USD", **ETF, **US),
    _i("EWY", "iShares MSCI South Korea ETF", "EWY", "Country ETF", "Asia-Pacific", "South Korea", "USD", is_proxy=True, proxy_for="Korean equities in USD", **ETF, **US),
    _i("EWT", "iShares MSCI Taiwan ETF", "EWT", "Country ETF", "Asia-Pacific", "Taiwan", "USD", is_proxy=True, proxy_for="Taiwanese equities in USD", **ETF, **US),
    # Global / developed ETF proxies (USD)
    _i("ACWI", "iShares MSCI ACWI ETF", "ACWI", "Country ETF", "Global", "World", "USD", tier=1, is_proxy=True, proxy_for="MSCI All Country World index (USD)", **ETF, **US),
    _i("EFA", "iShares MSCI EAFE ETF", "EFA", "Country ETF", "Global", "Developed ex-US", "USD", is_proxy=True, proxy_for="MSCI EAFE (developed ex-US/Canada, USD)", **ETF, **US),
    _i("VGK", "Vanguard FTSE Europe ETF", "VGK", "Country ETF", "Europe", "Europe", "USD", is_proxy=True, proxy_for="European equities in USD", **ETF, **US),
    _i("EWJ", "iShares MSCI Japan ETF", "EWJ", "Country ETF", "Asia-Pacific", "Japan", "USD", is_proxy=True, proxy_for="Japanese equities in USD", **ETF, **US),
    _i("EWU", "iShares MSCI United Kingdom ETF", "EWU", "Country ETF", "United Kingdom", "United Kingdom", "USD", is_proxy=True, proxy_for="UK equities in USD", **ETF, **US),
    _i("EWG", "iShares MSCI Germany ETF", "EWG", "Country ETF", "Europe", "Germany", "USD", is_proxy=True, proxy_for="German equities in USD", **ETF, **US),
    _i("EWQ", "iShares MSCI France ETF", "EWQ", "Country ETF", "Europe", "France", "USD", is_proxy=True, proxy_for="French equities in USD", **ETF, **US),
    _i("EWC", "iShares MSCI Canada ETF", "EWC", "Country ETF", "North America", "Canada", "USD", is_proxy=True, proxy_for="Canadian equities in USD", **ETF, **US),
    _i("EWA", "iShares MSCI Australia ETF", "EWA", "Country ETF", "Asia-Pacific", "Australia", "USD", is_proxy=True, proxy_for="Australian equities in USD", **ETF, **US),
    _i("SPY", "SPDR S&P 500 ETF", "SPY", "Country ETF", "North America", "United States", "USD", is_proxy=True, proxy_for="S&P 500 (tradable ETF, optionable)", **ETF, **US),
    _i("QQQ", "Invesco QQQ", "QQQ", "Country ETF", "North America", "United States", "USD", is_proxy=True, proxy_for="Nasdaq 100 (tradable ETF)", **ETF, **US),
    _i("IWM", "iShares Russell 2000 ETF", "IWM", "Country ETF", "North America", "United States", "USD", is_proxy=True, proxy_for="Russell 2000 (tradable ETF)", **ETF, **US),
    _i("RSP", "Invesco S&P 500 Equal Weight ETF", "RSP", "Style", "North America", "United States", "USD", is_proxy=True, proxy_for="S&P 500 Equal Weight", **ETF, **US),
    # ---------------------------------------------------------------- US sector ETFs (SPDR Select Sector)
    *[
        _i(f"S_{code}", f"US {name} ({sym})", sym, "Sector", "North America", "United States", "USD",
           sub_class=name, is_proxy=True, proxy_for=f"S&P 500 {name} sector", tags=(cyc,), **ETF, **US)
        for code, name, sym, cyc in [
            ("TECH", "Information Technology", "XLK", "Growth/Cyclical"),
            ("FIN", "Financials", "XLF", "Cyclical"),
            ("HLTH", "Health Care", "XLV", "Defensive"),
            ("ENRG", "Energy", "XLE", "Cyclical"),
            ("INDU", "Industrials", "XLI", "Cyclical"),
            ("COND", "Consumer Discretionary", "XLY", "Cyclical"),
            ("CONS", "Consumer Staples", "XLP", "Defensive"),
            ("UTIL", "Utilities", "XLU", "Defensive"),
            ("MATR", "Materials", "XLB", "Cyclical"),
            ("REAL", "Real Estate", "XLRE", "Rate-sensitive"),
            ("COMM", "Communication Services", "XLC", "Growth/Cyclical"),
        ]
    ],
    # ---------------------------------------------------------------- European sector ETFs (iShares STOXX Europe 600 sector, Xetra)
    *[
        _i(f"ES_{code}", f"Europe {name}", sym, "Sector", "Europe", "Europe", "EUR", sub_class=name, is_proxy=True,
           proxy_for=f"STOXX Europe 600 {name} (iShares UCITS ETF, EUR)", units="EUR per share", quote_type="etf", tags=(cyc,), **EU)
        for code, name, sym, cyc in [
            ("BANK", "Banks", "EXV1.DE", "Cyclical"),
            ("TECH", "Technology", "EXV3.DE", "Growth/Cyclical"),
            ("HLTH", "Health Care", "EXV4.DE", "Defensive"),
            ("ENRG", "Oil & Gas", "EXH1.DE", "Cyclical"),
            ("INSU", "Insurance", "EXH5.DE", "Defensive"),
            ("UTIL", "Utilities", "EXH9.DE", "Defensive"),
            ("INDG", "Industrial Goods", "EXH4.DE", "Cyclical"),
            ("FOOD", "Food & Beverage", "EXH3.DE", "Defensive"),
            ("AUTO", "Automobiles & Parts", "EXV5.DE", "Cyclical"),
            ("CHEM", "Chemicals", "EXV7.DE", "Cyclical"),
            ("TELE", "Telecommunications", "EXV2.DE", "Defensive"),
            ("BRES", "Basic Resources", "EXV6.DE", "Cyclical"),
        ]
    ],
    # ---------------------------------------------------------------- Style / factor ETFs
    _i("IWF", "Russell 1000 Growth (IWF)", "IWF", "Style", "North America", "United States", "USD", sub_class="Growth", is_proxy=True, proxy_for="US large-cap growth", **ETF, **US),
    _i("IWD", "Russell 1000 Value (IWD)", "IWD", "Style", "North America", "United States", "USD", sub_class="Value", is_proxy=True, proxy_for="US large-cap value", **ETF, **US),
    _i("MTUM", "MSCI USA Momentum (MTUM)", "MTUM", "Style", "North America", "United States", "USD", sub_class="Momentum", is_proxy=True, proxy_for="US momentum factor", **ETF, **US),
    _i("QUAL", "MSCI USA Quality (QUAL)", "QUAL", "Style", "North America", "United States", "USD", sub_class="Quality", is_proxy=True, proxy_for="US quality factor", **ETF, **US),
    _i("USMV", "MSCI USA Min Vol (USMV)", "USMV", "Style", "North America", "United States", "USD", sub_class="Low volatility", is_proxy=True, proxy_for="US minimum-volatility factor", **ETF, **US),
    # ---------------------------------------------------------------- Rates (Yahoo CBOE yield indices, percent)
    _i("UST13W", "US 13-week T-bill yield", "^IRX", "Rates", "North America", "United States", "USD", units="% yield", quote_type="yield", tier=1, notes="CBOE index of the 13-week T-bill discount-rate based yield.", **US),
    _i("UST5Y", "US 5Y Treasury yield", "^FVX", "Rates", "North America", "United States", "USD", units="% yield", quote_type="yield", tier=1, **US),
    _i("UST10Y", "US 10Y Treasury yield", "^TNX", "Rates", "North America", "United States", "USD", units="% yield", quote_type="yield", tier=1, **US),
    _i("UST30Y", "US 30Y Treasury yield", "^TYX", "Rates", "North America", "United States", "USD", units="% yield", quote_type="yield", tier=1, **US),
    # Bond / credit ETF proxies
    _i("SHY", "iShares 1-3Y Treasury (SHY)", "SHY", "Credit", "North America", "United States", "USD", sub_class="Govt short", is_proxy=True, proxy_for="Short-dated US Treasuries (price)", **ETF, **US),
    _i("IEF", "iShares 7-10Y Treasury (IEF)", "IEF", "Credit", "North America", "United States", "USD", sub_class="Govt intermediate", is_proxy=True, proxy_for="7-10Y US Treasuries (price)", **ETF, **US),
    _i("TLT", "iShares 20+Y Treasury (TLT)", "TLT", "Credit", "North America", "United States", "USD", tier=1, sub_class="Govt long", is_proxy=True, proxy_for="Long-dated US Treasuries (price)", **ETF, **US),
    _i("TIP", "iShares TIPS Bond (TIP)", "TIP", "Credit", "North America", "United States", "USD", sub_class="Inflation-linked", is_proxy=True, proxy_for="US inflation-linked Treasuries", **ETF, **US),
    _i("LQD", "iShares iBoxx $ IG Corporate (LQD)", "LQD", "Credit", "North America", "United States", "USD", tier=1, sub_class="Investment grade", is_proxy=True, proxy_for="USD investment-grade corporate bonds", **ETF, **US),
    _i("HYG", "iShares iBoxx $ High Yield (HYG)", "HYG", "Credit", "North America", "United States", "USD", tier=1, sub_class="High yield", is_proxy=True, proxy_for="USD high-yield corporate bonds", **ETF, **US),
    _i("EMB", "iShares JPM USD EM Bond (EMB)", "EMB", "Credit", "Emerging Markets", "Emerging Markets", "USD", sub_class="EM sovereign", is_proxy=True, proxy_for="USD-denominated EM sovereign bonds", **ETF, **US),
    _i("IHYG", "iShares EUR High Yield Corp (IHYG)", "IHYG.L", "Credit", "Europe", "Europe", "EUR", sub_class="EUR high yield", is_proxy=True, proxy_for="EUR high-yield corporate bonds (LSE listing)", units="EUR per share", quote_type="etf", **UK),
    _i("IEAC", "iShares Core EUR Corp Bond (IEAC)", "IEAC.L", "Credit", "Europe", "Europe", "EUR", sub_class="EUR investment grade", is_proxy=True, proxy_for="EUR investment-grade corporate bonds (LSE listing)", units="EUR per share", quote_type="etf", **UK),
    # ---------------------------------------------------------------- Volatility
    _i("VIX", "CBOE VIX", "^VIX", "Volatility", "North America", "United States", "USD", units="vol points (annualised %)", quote_type="vol_index", tier=1, notes="30-day implied volatility of S&P 500 options.", **US),
    _i("VIX9D", "CBOE VIX 9-day", "^VIX9D", "Volatility", "North America", "United States", "USD", units="vol points", quote_type="vol_index", tier=1, **US),
    _i("VIX3M", "CBOE VIX 3-month", "^VIX3M", "Volatility", "North America", "United States", "USD", units="vol points", quote_type="vol_index", tier=1, **US),
    _i("VIX6M", "CBOE VIX 6-month", "^VIX6M", "Volatility", "North America", "United States", "USD", units="vol points", quote_type="vol_index", **US),
    _i("VVIX", "CBOE VVIX (vol of VIX)", "^VVIX", "Volatility", "North America", "United States", "USD", units="vol points", quote_type="vol_index", **US),
    _i("MOVE", "ICE BofA MOVE Index", "^MOVE", "Volatility", "North America", "United States", "USD", units="bp (normal vol)", quote_type="vol_index", tier=1, notes="Treasury implied volatility (yield-weighted normal vol, bp).", **US),
    _i("OVX", "CBOE Crude Oil Volatility", "^OVX", "Volatility", "Global", "Global", "USD", units="vol points", quote_type="vol_index", **US),
    _i("GVZ", "CBOE Gold Volatility", "^GVZ", "Volatility", "Global", "Global", "USD", units="vol points", quote_type="vol_index", **US),
    _i("V2X", "VSTOXX (EURO STOXX 50 volatility)", "^V2TX", "Volatility", "Europe", "Euro Area", "EUR", units="vol points", quote_type="vol_index", **EU),
    _i("VXN", "CBOE Nasdaq-100 Volatility", "^VXN", "Volatility", "North America", "United States", "USD", units="vol points", quote_type="vol_index", **US),
    # ---------------------------------------------------------------- Crypto
    _i("BTC", "Bitcoin", "BTC-USD", "Crypto", "Global", "Global", "USD", units="USD per coin", quote_type="crypto", tier=1, exchange_tz="UTC", session="24x7"),
    _i("ETH", "Ethereum", "ETH-USD", "Crypto", "Global", "Global", "USD", units="USD per coin", quote_type="crypto", tier=1, exchange_tz="UTC", session="24x7"),
    # ---------------------------------------------------------------- Dollar index
    _i("DXY", "US Dollar Index (DXY)", "DX-Y.NYB", "FX", "Global", "United States", "USD", units="index points", quote_type="index", tier=1, notes="ICE index of USD vs EUR (57.6%), JPY, GBP, CAD, SEK, CHF.", exchange_tz="America/New_York", session="FX"),
]

# Quote convention: BASE/QUOTE = number of QUOTE currency units per 1 BASE unit.
# Yahoo "EURUSD=X" is EUR/USD; "JPY=X" is USD/JPY.
_FX = [
    ("EURUSD", "EUR", "USD", "EURUSD=X", 1), ("GBPUSD", "GBP", "USD", "GBPUSD=X", 1), ("USDJPY", "USD", "JPY", "JPY=X", 1),
    ("USDCHF", "USD", "CHF", "CHF=X", 1), ("AUDUSD", "AUD", "USD", "AUDUSD=X", 1), ("NZDUSD", "NZD", "USD", "NZDUSD=X", 2),
    ("USDCAD", "USD", "CAD", "CAD=X", 1), ("USDCNY", "USD", "CNY", "CNY=X", 2), ("USDCNH", "USD", "CNH", "CNH=X", 2),
    ("EURCHF", "EUR", "CHF", "EURCHF=X", 1), ("EURGBP", "EUR", "GBP", "EURGBP=X", 2), ("EURJPY", "EUR", "JPY", "EURJPY=X", 2),
    ("GBPCHF", "GBP", "CHF", "GBPCHF=X", 2), ("CHFJPY", "CHF", "JPY", "CHFJPY=X", 2), ("AUDJPY", "AUD", "JPY", "AUDJPY=X", 2),
    ("USDSEK", "USD", "SEK", "SEK=X", 2), ("USDNOK", "USD", "NOK", "NOK=X", 2), ("USDHKD", "USD", "HKD", "HKD=X", 2),
    ("USDSGD", "USD", "SGD", "SGD=X", 2), ("USDMXN", "USD", "MXN", "MXN=X", 2), ("USDBRL", "USD", "BRL", "BRL=X", 2),
    ("USDZAR", "USD", "ZAR", "ZAR=X", 2), ("USDTRY", "USD", "TRY", "TRY=X", 2), ("USDINR", "USD", "INR", "INR=X", 2),
    ("USDKRW", "USD", "KRW", "KRW=X", 2), ("USDPLN", "USD", "PLN", "PLN=X", 2), ("USDIDR", "USD", "IDR", "IDR=X", 2),
    ("USDTWD", "USD", "TWD", "TWD=X", 2), ("USDARS", "USD", "ARS", "ARS=X", 2),
]
# Emerging-market currencies (used to classify the FX pairs).
_EM_CCY = {"CNY", "CNH", "MXN", "BRL", "ZAR", "TRY", "INR", "KRW", "PLN", "IDR", "TWD", "ARS"}
# FX pairs are quoted BASE/QUOTE: EURUSD = 1.08 means 1 euro costs 1.08 US dollars. If the pair
# rises, the base currency (EUR) appreciates. The base and quote currencies are stored in `tags` so the
# FX analytics can derive each currency's own performance.
# Build one Instrument per currency pair from the compact table above.
for pid, base, quote, sym, tier in _FX:
    # A pair involving an emerging-market currency is classified as Emerging Markets.
    region = "Emerging Markets" if (base in _EM_CCY or quote in _EM_CCY) else "Global"
    # Add the pair: (id, name, symbol, "FX", region, country, quote currency, ...).
    _LIST.append(
        _i(pid, f"{base}/{quote}", sym, "FX", region, "", quote, units=f"{quote} per 1 {base}", quote_type="fx",
           tier=tier, sub_class="EM" if region == "Emerging Markets" else ("Major" if "USD" in (base, quote) else "Cross"),
           exchange_tz="America/New_York", session="FX", tags=(base, quote))
    )

# Commodity futures: (id, name, Yahoo symbol, family, units, tier).
_CMD = [
    ("CL1", "WTI crude oil", "CL=F", "Energy", "USD per barrel", 1),
    ("CO1", "Brent crude oil", "BZ=F", "Energy", "USD per barrel", 1),
    ("NG1", "Henry Hub natural gas", "NG=F", "Energy", "USD per MMBtu", 1),
    ("HO1", "Heating oil", "HO=F", "Energy", "USD per gallon", 2),
    ("XB1", "RBOB gasoline", "RB=F", "Energy", "USD per gallon", 2),
    ("GC1", "Gold", "GC=F", "Precious Metals", "USD per troy oz", 1),
    ("SI1", "Silver", "SI=F", "Precious Metals", "USD per troy oz", 1),
    ("PL1", "Platinum", "PL=F", "Precious Metals", "USD per troy oz", 2),
    ("PA1", "Palladium", "PA=F", "Precious Metals", "USD per troy oz", 2),
    ("HG1", "Copper (COMEX)", "HG=F", "Industrial Metals", "USD per lb", 1),
    ("ALI1", "Aluminium (COMEX)", "ALI=F", "Industrial Metals", "USD per metric ton", 2),
    ("W1", "Wheat (CBOT)", "ZW=F", "Agriculture", "US cents per bushel", 2),
    ("C1", "Corn (CBOT)", "ZC=F", "Agriculture", "US cents per bushel", 2),
    ("S1", "Soybeans (CBOT)", "ZS=F", "Agriculture", "US cents per bushel", 2),
    ("KC1", "Coffee arabica (ICE)", "KC=F", "Agriculture", "US cents per lb", 2),
    ("SB1", "Sugar No.11 (ICE)", "SB=F", "Agriculture", "US cents per lb", 2),
    ("CC1", "Cocoa (ICE US)", "CC=F", "Agriculture", "USD per metric ton", 2),
    ("CT1", "Cotton (ICE)", "CT=F", "Agriculture", "US cents per lb", 2),
    ("LC1", "Live cattle (CME)", "LE=F", "Livestock", "US cents per lb", 2),
    ("LH1", "Lean hogs (CME)", "HE=F", "Livestock", "US cents per lb", 2),
]
# Commodity series are continuous front-month futures: Yahoo switches to the next contract near
# expiry ("roll"), which can create an artificial jump on the roll date.
# Build one Instrument per commodity future from the compact table above.
for cid, name, sym, sub, units, tier in _CMD:
    # Add the commodity to the list.
    _LIST.append(
        _i(cid, name, sym, "Commodity", "Global", "Global", "USD", units=units, quote_type="future", sub_class=sub, tier=tier,
           notes="Continuous front-month futures series (provider-rolled); not a spot price.",
           exchange_tz="America/New_York", session="US")
    )


# ============================================================================
# 3. LOOKUP TABLES AND CONSTANTS
# ============================================================================

# Dictionary id -> Instrument for instant lookups (INSTRUMENTS["SPX"]).
INSTRUMENTS: dict[str, Instrument] = {inst.id: inst for inst in _LIST}
# If two instruments shared an id, the dict would silently keep only one: fail loudly instead.
assert len(INSTRUMENTS) == len(_LIST), "duplicate instrument ids"

# Regions offered by the region buttons, in display order.
REGIONS = ["Global", "North America", "Europe", "Switzerland", "United Kingdom", "Asia-Pacific", "Emerging Markets"]

# Futures month codes (exchange convention): F=Jan G=Feb H=Mar J=Apr K=May M=Jun N=Jul Q=Aug U=Sep
# V=Oct X=Nov Z=Dec. Used to build individual contract tickers for the futures curve.
MONTH_CODES = "FGHJKMNQUVXZ"
# Futures available on the Futures curve page.
FUTURES_CURVE_ROOTS = {
    # root: (display name, Yahoo exchange suffix, units)
    "CL": ("WTI crude oil", "NYM", "USD/bbl"),
    "BZ": ("Brent crude oil", "NYM", "USD/bbl"),
    "NG": ("Henry Hub natural gas", "NYM", "USD/MMBtu"),
    "GC": ("Gold", "CMX", "USD/oz"),
    "SI": ("Silver", "CMX", "USD/oz"),
    "HG": ("Copper", "CMX", "USD/lb"),
    "ZC": ("Corn", "CBT", "USc/bu"),
    "ZW": ("Wheat", "CBT", "USc/bu"),
    "ZS": ("Soybeans", "CBT", "USc/bu"),
}


# ============================================================================
# 4. FILTERING HELPERS
# ============================================================================

# Instruments whose provider symbol failed a live verification (Dec 2026): hidden from the pages rather than
# silently replaced by something else. Remove an id from this set to show it again.
UNAVAILABLE_IDS = frozenset({"CSI300", "MERVAL", "V2X", "USDCNH"})


def is_available(inst: Instrument) -> bool:
    """False for instruments listed in UNAVAILABLE_IDS (failed verification); True otherwise."""
    return inst.id not in UNAVAILABLE_IDS


def filter_instruments(
    asset_class: str | Iterable[str] | None = None,
    region: str | None = None,
    tier: int | None = None,
    sub_class: str | None = None,
    available_only: bool = True,
) -> list[Instrument]:
    """Select instruments by asset class, region, tier or sub-class (``region="Global"`` = all regions).

    Unavailable instruments are excluded unless ``available_only=False``.
    """
    # Accept one asset class ("FX") or several (["Commodity", "Crypto"]).
    classes = {asset_class} if isinstance(asset_class, str) else (set(asset_class) if asset_class else None)
    # Instruments that pass every filter.
    out = []
    # Keep an instrument only if it passes every filter that was given.
    for inst in INSTRUMENTS.values():
        # Wrong asset class: skip (`continue` jumps to the next instrument).
        if classes and inst.asset_class not in classes:
            continue
        # Wrong region ("Global" means every region).
        if region and region != "Global" and inst.region != region:
            continue
        # tier=1 keeps only the essential instruments; tier=2 keeps tiers 1 and 2.
        if tier is not None and inst.tier > tier:
            continue
        # Wrong sub-class.
        if sub_class and inst.sub_class != sub_class:
            continue
        # Hidden instrument.
        if available_only and not is_available(inst):
            continue
        # Passed every filter: keep it.
        out.append(inst)
    return out


def ids(instruments: Iterable[Instrument]) -> list[str]:
    """Ids of a list of instruments (convenience)."""
    return [i.id for i in instruments]


# ============================================================================
# 5. STOCK UNIVERSES (SCREENER, MOVERS, PEERS)
# ============================================================================

UNIVERSES: dict[str, dict[str, list[str]]] = {
    "Switzerland": {
        "region": ["Switzerland"],
        "tickers": [
            "NESN.SW", "NOVN.SW", "ROG.SW", "UBSG.SW", "ZURN.SW", "ABBN.SW", "CFR.SW", "LONN.SW", "SIKA.SW",
            "GIVN.SW", "ALC.SW", "HOLN.SW", "SREN.SW", "PGHN.SW", "SLHN.SW", "SCMN.SW", "GEBN.SW", "KNIN.SW",
            "LOGN.SW", "SOON.SW", "STMN.SW", "BAER.SW", "SGSN.SW", "VACN.SW", "TEMN.SW", "BARN.SW", "EMSN.SW",
            "ADEN.SW", "UHR.SW", "LISN.SW", "BALN.SW", "HELN.SW", "SPSN.SW",
        ],
    },
    "United States": {
        "region": ["North America"],
        "tickers": [
            "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "BRK-B", "JPM", "V", "UNH", "XOM", "JNJ", "PG",
            "MA", "HD", "AVGO", "LLY", "COST", "ABBV", "MRK", "PEP", "KO", "WMT", "BAC", "CVX", "ORCL", "CRM", "AMD",
            "NFLX", "ADBE", "TMO", "CSCO", "MCD", "DIS", "INTC", "IBM", "GS", "MS", "CAT", "BA", "GE", "NKE", "PFE",
            "T", "VZ", "C", "WFC", "QCOM", "TXN",
        ],
    },
    "Europe": {
        "region": ["Europe"],
        "tickers": [
            "ASML.AS", "SAP.DE", "MC.PA", "OR.PA", "TTE.PA", "SAN.PA", "AIR.PA", "SU.PA", "BNP.PA", "SIE.DE",
            "ALV.DE", "DTE.DE", "MBG.DE", "BMW.DE", "BAS.DE", "IFX.DE", "ADS.DE", "RMS.PA", "ITX.MC", "SAN.MC",
            "IBE.MC", "ENEL.MI", "ISP.MI", "UCG.MI", "NOVO-B.CO", "INGA.AS", "ABI.BR", "NOKIA.HE", "VOLV-B.ST",
            "DG.PA", "CS.PA", "MUV2.DE", "DBK.DE",
        ],
    },
    "United Kingdom": {
        "region": ["United Kingdom"],
        "tickers": [
            "SHEL.L", "AZN.L", "HSBA.L", "ULVR.L", "BP.L", "GSK.L", "RIO.L", "BATS.L", "DGE.L", "REL.L", "LSEG.L",
            "BARC.L", "LLOY.L", "RR.L", "GLEN.L", "NG.L", "VOD.L", "BA.L", "TSCO.L",
        ],
    },
    "Asia-Pacific": {
        "region": ["Asia-Pacific"],
        "tickers": [
            "7203.T", "6758.T", "9984.T", "8306.T", "6861.T", "9432.T", "8035.T", "0700.HK", "9988.HK", "1299.HK",
            "0005.HK", "3690.HK", "2330.TW", "005930.KS", "000660.KS", "BHP.AX", "CBA.AX", "CSL.AX",
            "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS",
        ],
    },
    "Emerging Markets": {
        "region": ["Emerging Markets"],
        "tickers": ["VALE3.SA", "PETR4.SA", "ITUB4.SA", "WALMEX.MX", "AMXB.MX", "NPN.JO", "2330.TW", "RELIANCE.NS"],
    },
}


def all_universe_tickers() -> list[str]:
    """Every ticker of every universe, without duplicates, in a stable order."""
    # A dict keeps insertion order and ignores duplicates (a stock can be in two universes).
    seen: dict[str, None] = {}
    # Go through every universe and every ticker in it.
    for u in UNIVERSES.values():
        for t in u["tickers"]:
            # setdefault adds the ticker only if it is not already there.
            seen.setdefault(t, None)
    return list(seen)


def universe_for_region(region: str) -> list[str]:
    """Curated tickers for a region ("Global" = every universe)."""
    # Global = every curated ticker.
    if region == "Global":
        return all_universe_tickers()
    # North America uses the US universe.
    if region == "North America":
        return UNIVERSES["United States"]["tickers"]
    return UNIVERSES.get(region, {}).get("tickers", [])


def stock_instrument_id(ticker: str) -> str:
    """Internal id of a single stock in the prices table, e.g. "EQ:AAPL" (prefix avoids clashes with index ids)."""
    return f"EQ:{ticker.upper()}"


# ############################################################################
# PART B - ECONOMIC SERIES AND YIELD CURVES
# ############################################################################
# Registry of economic series (CPI, unemployment, GDP, policy rates ...) and government yield curves.
#
# Economic series
#     Each EconSeries maps an internal id ("US_CPI") to a provider and a provider-specific code:
#         fred      FRED series id                         e.g. CPIAUCSL
#         eurostat  dataset?dimension=value&...            e.g. prc_hicp_minr?unit=RCH_A&coicop18=TOTAL&geo=EA
#         ecb       FLOW/KEY (SDMX)                        e.g. FM/D.U2.EUR.4F.KR.DFR.LEV
#         snb       cube:series                            e.g. snbgwdzid:LZ
#         boe, boc  Bank of England / Bank of Canada series codes
#         ons       series/dataset                         e.g. d7g7/mm23
#         oecd      agency,dataflow,version/key
#         eia       EIA series id                          e.g. PET.WCESTUS1.W
#
#     ``display`` tells the pages how to show the stored values:
#         level  as published (unemployment rate, policy rate)
#         yoy    year-over-year % change computed from an index level (CPI index -> inflation rate)
#         diff   change from the previous period (payrolls: level of employment -> jobs created)
#
# Data-integrity rules encoded here
#     * Units and seasonal adjustment come from the provider documentation.
#     * Consensus forecasts are not available from free sources: always shown as N/A, never estimated.
#     * The observation date (period the figure refers to) is not the publication date; the app never claims
#       a release time it does not know.
#
# Yield curves
#     CURVES lists the government curves (US, Germany, euro AAA, Switzerland, UK, Japan): for each tenor, its
#     label ("10Y"), its maturity in years (10.0) and the provider code. Stored in the curve_points table.


# ============================================================================
# 6. ECONOMIC SERIES DESCRIPTION
# ============================================================================

@dataclass(frozen=True)
class EconSeries:
    """Description of one economic series. Fields: id, name, provider, code, country, category, units,
    frequency (D/W/M/Q), seasonal_adj (SA/NSA), display (level/yoy/diff), notes, higher_is (reading hint).
    """
    # Internal id ("US_CPI"), display name, provider and the provider's own code.
    id: str
    name: str
    provider: str
    code: str
    # Country and category (Inflation, Growth, Labour...).
    country: str
    category: str  # Inflation | Growth | Labour | Consumption | Housing | Liquidity | Rates | Credit | Money Markets | Policy | Energy
    # Units, frequency (D/W/M/Q) and seasonal adjustment (SA = seasonally adjusted).
    units: str
    frequency: str  # D | W | M | Q
    seasonal_adj: str = "SA"
    # How to display it (level, % y/y or change), notes and an optional reading hint.
    display: str = "level"
    notes: str = ""
    higher_is: str = ""  # optional economic reading hint: "hawkish", "stronger growth", "tighter", ...

    @property
    def source_url(self) -> str:
        """Web page where the user can check the series at its official source."""
        # Build the link to the series on its provider's website.
        if self.provider == "fred":
            return f"https://fred.stlouisfed.org/series/{self.code}"
        if self.provider == "eurostat":
            return f"https://ec.europa.eu/eurostat/databrowser/view/{self.code.split('?')[0]}/default/table"
        if self.provider == "ecb":
            return f"https://data.ecb.europa.eu/data/datasets/{self.code.split('/')[0]}"
        if self.provider == "snb":
            return f"https://data.snb.ch/en/topics/ziredev#!/cube/{self.code.split(':')[0]}"
        if self.provider == "boe":
            return "https://www.bankofengland.co.uk/boeapps/database/"
        if self.provider == "boc":
            return f"https://www.bankofcanada.ca/valet/series/{self.code}"
        if self.provider == "ons":
            return f"https://www.ons.gov.uk/economy/inflationandpriceindices/timeseries/{self.code}"
        if self.provider == "oecd":
            return "https://data-explorer.oecd.org/"
        if self.provider == "eia":
            return f"https://www.eia.gov/opendata/browser/seriesid/{self.code}"
        return ""

    @property
    def provider_label(self) -> str:
        """Human-readable provider name for source notes."""
        return {
            "fred": "FRED (St. Louis Fed)", "eurostat": "Eurostat", "ecb": "ECB Data Portal",
            "snb": "Swiss National Bank", "boe": "Bank of England", "boc": "Bank of Canada", "eia": "U.S. EIA",
            "ons": "UK Office for National Statistics", "oecd": "OECD Data Explorer",
        }.get(self.provider, self.provider)


# ============================================================================
# 7. HELPERS TO DECLARE SERIES COMPACTLY
# ============================================================================

def _f(id_, name, code, country, cat, units, freq, sa="SA", display="level", notes="", higher_is=""):
    """Declare a FRED series in one line (FRED is the provider of most US series)."""
    return EconSeries(id_, name, "fred", code, country, cat, units, freq, sa, display, notes, higher_is)


def _ea21(geo: str) -> str:
    """Eurostat code of the euro area: "EA" for HICP and GDP datasets, "EA21" (current 21 members) elsewhere."""
    return "EA21" if geo == "EA" else geo


def _hicp(geo: str, country: str, core: bool = False) -> EconSeries:
    """Eurostat HICP inflation (annual rate of change) for a euro-area country; core = excluding energy, food,
    alcohol and tobacco.
    """
    # COICOP = Eurostat's classification of consumption: total basket or the "core" basket.
    coicop = "TOT_X_NRG_FOOD" if core else "TOTAL"
    label = "Core HICP (ex energy, food, alcohol & tobacco)" if core else "HICP inflation"
    sid = f"{geo}_HICP{'_CORE' if core else ''}"
    return EconSeries(sid, f"{country} {label}", "eurostat",
                      f"prc_hicp_minr?unit=RCH_A&coicop18={coicop}&geo={geo}", country, "Inflation",
                      "% y/y", "M", "NSA", "level", "Eurostat ECOICOP v2 dataset; latest month may be a flash estimate.")


def _unemp(geo: str, country: str) -> EconSeries:
    """Eurostat monthly unemployment rate (% of labour force, seasonally adjusted)."""
    return EconSeries(f"{geo}_UNEMP", f"{country} unemployment rate", "eurostat",
                      f"une_rt_m?s_adj=SA&age=TOTAL&sex=T&unit=PC_ACT&geo={_ea21(geo)}", country, "Labour",
                      "% of labour force", "M", "SA")


def _gdp(geo: str, country: str) -> EconSeries:
    """Eurostat real GDP growth (chain-linked volumes, % change vs same quarter a year earlier)."""
    return EconSeries(f"{geo}_GDP", f"{country} real GDP growth", "eurostat",
                      f"namq_10_gdp?unit=CLV_PCH_SM&s_adj=SCA&na_item=B1GQ&geo={geo}", country, "Growth",
                      "% y/y (chain-linked volumes)", "Q", "SCA")


def _ip(geo: str, country: str) -> EconSeries:
    """Eurostat industrial production (% change vs a year earlier)."""
    return EconSeries(f"{geo}_IP", f"{country} industrial production", "eurostat",
                      f"sts_inpr_m?unit=PCH_SM&s_adj=CA&nace_r2=B-D&geo={_ea21(geo)}", country, "Growth",
                      "% y/y (calendar adjusted)", "M", "CA")


def _esi(geo: str, country: str) -> EconSeries:
    """European Commission Economic Sentiment Indicator (long-run average = 100)."""
    return EconSeries(f"{geo}_ESI", f"{country} Economic Sentiment Indicator", "eurostat",
                      f"ei_bssi_m_r2?indic=BS-ESI-I&s_adj=SA&geo={_ea21(geo)}", country, "Consumption",
                      "index (long-run avg = 100)", "M", "SA", notes="European Commission business & consumer survey composite.")


def _conf(geo: str, country: str) -> EconSeries:
    """European Commission consumer confidence balance (% of positive minus negative answers)."""
    return EconSeries(f"{geo}_CONF", f"{country} consumer confidence", "eurostat",
                      f"ei_bsco_m?indic=BS-CSMCI&s_adj=SA&unit=BAL&geo={_ea21(geo)}", country, "Consumption",
                      "balance (%)", "M", "SA")


# ============================================================================
# 8. THE LIST OF ECONOMIC SERIES
# ============================================================================

_EU_GEOS = [("EA", "Euro Area"), ("DE", "Germany"), ("FR", "France"), ("IT", "Italy"), ("ES", "Spain")]

_SERIES_LIST: list[EconSeries] = [
    # ------------------------------------------------------------------ United States: inflation
    _f("US_CPI", "US CPI (all items)", "CPIAUCSL", "United States", "Inflation", "index 1982-84=100", "M", display="yoy", higher_is="hawkish"),
    _f("US_CORE_CPI", "US core CPI (ex food & energy)", "CPILFESL", "United States", "Inflation", "index 1982-84=100", "M", display="yoy", higher_is="hawkish"),
    _f("US_PCE", "US PCE price index", "PCEPI", "United States", "Inflation", "index 2017=100", "M", display="yoy", higher_is="hawkish"),
    _f("US_CORE_PCE", "US core PCE price index", "PCEPILFE", "United States", "Inflation", "index 2017=100", "M", display="yoy", higher_is="hawkish", notes="The Fed's preferred inflation gauge."),
    _f("US_PPI", "US PPI final demand", "PPIFIS", "United States", "Inflation", "index Nov 2009=100", "M", display="yoy"),
    _f("US_UMICH_INFL", "UMich 1-year inflation expectations", "MICH", "United States", "Inflation", "% (median)", "M", sa="NSA"),
    _f("US_BE5", "US 5Y breakeven inflation", "T5YIE", "United States", "Inflation", "%", "D", sa="NSA", notes="5Y nominal Treasury minus 5Y TIPS yield."),
    _f("US_BE10", "US 10Y breakeven inflation", "T10YIE", "United States", "Inflation", "%", "D", sa="NSA"),
    _f("US_5Y5Y", "US 5Y5Y forward inflation expectation", "T5YIFR", "United States", "Inflation", "%", "D", sa="NSA"),
    # ------------------------------------------------------------------ US growth
    _f("US_GDP", "US real GDP", "GDPC1", "United States", "Growth", "bn chained 2017 USD, SAAR", "Q", display="yoy"),
    _f("US_GDP_QOQ", "US real GDP growth (q/q annualised)", "A191RL1Q225SBEA", "United States", "Growth", "% q/q SAAR", "Q"),
    _f("US_INDPRO", "US industrial production", "INDPRO", "United States", "Growth", "index 2017=100", "M", display="yoy"),
    _f("US_CAPU", "US capacity utilisation", "TCU", "United States", "Growth", "% of capacity", "M"),
    _f("US_CFNAI", "Chicago Fed National Activity Index", "CFNAI", "United States", "Growth", "index (0 = trend growth)", "M", notes="Weighted average of 85 activity indicators."),
    _f("US_PHILLY", "Philadelphia Fed manufacturing (current activity)", "GACDFSA066MSFRBPHI", "United States", "Growth", "diffusion index", "M", notes="Free regional survey used as a transparent proxy: ISM/S&P Global PMIs are proprietary."),
    _f("US_REC", "NBER recession indicator", "USREC", "United States", "Growth", "1 = recession", "M", sa="NSA"),
    # ------------------------------------------------------------------ US labour
    _f("US_NFP", "US nonfarm payrolls", "PAYEMS", "United States", "Labour", "thousands of persons", "M", display="diff", notes="Displayed as the monthly change (thousands)."),
    _f("US_UNRATE", "US unemployment rate", "UNRATE", "United States", "Labour", "%", "M"),
    _f("US_CLAIMS", "US initial jobless claims", "ICSA", "United States", "Labour", "persons", "W"),
    _f("US_AHE", "US average hourly earnings", "CES0500000003", "United States", "Labour", "USD per hour", "M", display="yoy"),
    _f("US_PART", "US labour force participation", "CIVPART", "United States", "Labour", "%", "M"),
    _f("US_JOLTS", "US job openings (JOLTS)", "JTSJOL", "United States", "Labour", "thousands", "M"),
    # ------------------------------------------------------------------ US consumption & confidence
    _f("US_RETAIL", "US retail & food services sales", "RSAFS", "United States", "Consumption", "mn USD", "M", display="yoy"),
    _f("US_UMCSENT", "UMich consumer sentiment", "UMCSENT", "United States", "Consumption", "index 1966Q1=100", "M", sa="NSA"),
    _f("US_PCE_NOM", "US personal consumption expenditures", "PCE", "United States", "Consumption", "bn USD SAAR", "M", display="yoy"),
    _f("US_PI", "US personal income", "PI", "United States", "Consumption", "bn USD SAAR", "M", display="yoy"),
    _f("US_SAVING", "US personal saving rate", "PSAVERT", "United States", "Consumption", "% of disposable income", "M"),
    # ------------------------------------------------------------------ US housing
    _f("US_HOUST", "US housing starts", "HOUST", "United States", "Housing", "thousands of units SAAR", "M"),
    _f("US_PERMIT", "US building permits", "PERMIT", "United States", "Housing", "thousands of units SAAR", "M"),
    _f("US_CASESHILLER", "S&P Case-Shiller US national home price index", "CSUSHPINSA", "United States", "Housing", "index Jan 2000=100", "M", sa="NSA", display="yoy"),
    _f("US_MORT30", "US 30Y fixed mortgage rate (Freddie Mac)", "MORTGAGE30US", "United States", "Housing", "%", "W", sa="NSA"),
    _f("US_NEWHOME", "US new home sales", "HSN1F", "United States", "Housing", "thousands SAAR", "M"),
    # ------------------------------------------------------------------ US liquidity & monetary conditions
    _f("US_WALCL", "Fed total assets (balance sheet)", "WALCL", "United States", "Liquidity", "mn USD", "W", sa="NSA"),
    _f("US_M2", "US M2 money supply", "M2SL", "United States", "Liquidity", "bn USD", "M", display="yoy"),
    _f("US_NFCI", "Chicago Fed National Financial Conditions Index", "NFCI", "United States", "Liquidity", "index (0 = average; >0 tighter)", "W", sa="NSA", higher_is="tighter conditions"),
    _f("US_LOANS", "US bank loans & leases", "TOTLL", "United States", "Liquidity", "bn USD", "W", display="yoy"),
    _f("US_RRP", "Fed overnight reverse repo usage", "RRPONTSYD", "United States", "Liquidity", "bn USD", "D", sa="NSA"),
    # ------------------------------------------------------------------ US rates, money markets, credit
    _f("US_FF_UPPER", "Fed funds target range - upper", "DFEDTARU", "United States", "Policy", "%", "D", sa="NSA"),
    _f("US_FF_LOWER", "Fed funds target range - lower", "DFEDTARL", "United States", "Policy", "%", "D", sa="NSA"),
    _f("US_EFFR", "Effective federal funds rate (EFFR)", "EFFR", "United States", "Money Markets", "%", "D", sa="NSA"),
    _f("US_SOFR", "Secured Overnight Financing Rate (SOFR)", "SOFR", "United States", "Money Markets", "%", "D", sa="NSA"),
    _f("US_REAL5", "US 5Y TIPS real yield", "DFII5", "United States", "Rates", "%", "D", sa="NSA"),
    _f("US_REAL10", "US 10Y TIPS real yield", "DFII10", "United States", "Rates", "%", "D", sa="NSA"),
    _f("US_IG_OAS", "ICE BofA US Corporate (IG) OAS", "BAMLC0A0CM", "United States", "Credit", "% (option-adjusted spread)", "D", sa="NSA", notes="Option-adjusted spread vs Treasuries. FRED only redistributes a rolling window of ICE data.", higher_is="wider / more stress"),
    _f("US_BBB_OAS", "ICE BofA US BBB Corporate OAS", "BAMLC0A4CBBB", "United States", "Credit", "% (OAS)", "D", sa="NSA", higher_is="wider / more stress"),
    _f("US_HY_OAS", "ICE BofA US High Yield OAS", "BAMLH0A0HYM2", "United States", "Credit", "% (OAS)", "D", sa="NSA", higher_is="wider / more stress"),
    _f("EU_HY_OAS", "ICE BofA Euro High Yield OAS", "BAMLHE00EHYIOAS", "Euro Area", "Credit", "% (OAS)", "D", sa="NSA", higher_is="wider / more stress"),
    EconSeries("US_CRUDE_STOCKS", "US commercial crude oil inventories (ex SPR)", "eia", "PET.WCESTUS1.W", "United States", "Energy",
               "thousand barrels", "W", "NSA", notes="EIA Weekly Petroleum Status Report (API v2)."),
    EconSeries("US_CRUDE_PROD", "US crude oil field production", "eia", "PET.WCRFPUS2.W", "United States", "Energy",
               "thousand barrels per day", "W", "NSA", notes="EIA weekly estimate (API v2)."),
    EconSeries("US_GASOLINE_STOCKS", "US total motor gasoline inventories", "eia", "PET.WGTSTUS1.W", "United States", "Energy",
               "thousand barrels", "W", "NSA", notes="EIA Weekly Petroleum Status Report (API v2)."),
    # ------------------------------------------------------------------ International via FRED (OECD MEI mirrors)
    *[
        _f(f"{c}_10Y_M", f"{n} 10Y government bond yield (monthly avg)", f"IRLTLT01{c}M156N", n, "Rates", "%", "M", sa="NSA",
           notes="OECD long-term interest rate (monthly average), via FRED.")
        for c, n in [("DE", "Germany"), ("FR", "France"), ("IT", "Italy"), ("ES", "Spain"), ("GB", "United Kingdom"),
                     ("JP", "Japan"), ("CH", "Switzerland"), ("CA", "Canada"), ("AU", "Australia"), ("NL", "Netherlands"),
                     ("KR", "South Korea"), ("US", "United States")]
    ],
    _f("JP_CPI", "Japan CPI (all items)", "JPNCPIALLMINMEI", "Japan", "Inflation", "index 2015=100", "M", sa="NSA", display="yoy"),
    _f("CN_EXPORTS", "China goods exports (USD value)", "XTEXVA01CNM667S", "China", "Trade", "USD, SA", "M", display="yoy",
       notes="OECD/IMF trade statistics via FRED. Used as a free proxy for Chinese manufacturing activity: official PMIs (NBS, Caixin/S&P Global) "
             "are not available through a free, reachable API."),
    EconSeries("CN_CPI", "China CPI inflation", "oecd", "OECD.SDD.TPS,DSD_PRICES@DF_PRICES_ALL,1.0/CHN.M.N.CPI.PA._T.N.GY", "China", "Inflation", "% y/y", "M", "NSA",
               notes="National Bureau of Statistics data via the OECD Data Explorer."),
    _f("CA_CPI", "Canada CPI (all items)", "CANCPIALLMINMEI", "Canada", "Inflation", "index 2015=100", "M", sa="NSA", display="yoy"),
    _f("AU_CPI", "Australia CPI (all items)", "AUSCPIALLQINMEI", "Australia", "Inflation", "index 2015=100", "Q", sa="NSA", display="yoy"),
    EconSeries("GB_CPI", "UK CPI inflation", "ons", "d7g7/mm23", "United Kingdom", "Inflation", "% y/y", "M", "NSA", notes="ONS series D7G7."),
    EconSeries("GB_CORE_CPI", "UK core CPI inflation (ex energy, food, alcohol & tobacco)", "ons", "dko8/mm23", "United Kingdom", "Inflation", "% y/y", "M", "NSA", notes="ONS series DKO8."),
    EconSeries("CH_CPI", "Switzerland CPI inflation", "snb", "plkopr:VVP", "Switzerland", "Inflation", "% y/y", "M", "NSA",
               notes="Federal Statistical Office CPI, y/y change as published in the SNB data portal (cube plkopr)."),
    _f("JP_UNEMP", "Japan unemployment rate", "LRUN64TTJPM156S", "Japan", "Labour", "%", "M"),
    _f("CA_UNEMP", "Canada unemployment rate", "LRUNTTTTCAM156S", "Canada", "Labour", "%", "M"),
    _f("AU_UNEMP", "Australia unemployment rate", "LRUNTTTTAUM156S", "Australia", "Labour", "%", "M"),
    _f("GB_UNEMP", "UK unemployment rate", "LRHUTTTTGBM156S", "United Kingdom", "Labour", "%", "M"),
    _f("CH_UNEMP", "Switzerland unemployment rate (OECD harmonised)", "LRHUTTTTCHQ156S", "Switzerland", "Labour", "%", "Q"),
    _f("JP_GDP", "Japan real GDP", "JPNRGDPEXP", "Japan", "Growth", "bn chained 2015 JPY", "Q", display="yoy"),
    _f("GB_GDP", "UK real GDP", "NGDPRSAXDCGBQ", "United Kingdom", "Growth", "mn GBP chained", "Q", display="yoy"),
    _f("CA_GDP", "Canada real GDP", "NGDPRSAXDCCAQ", "Canada", "Growth", "mn CAD chained", "Q", display="yoy"),
    _f("AU_GDP", "Australia real GDP", "NGDPRSAXDCAUQ", "Australia", "Growth", "mn AUD chained", "Q", display="yoy"),
    _f("CH_GDP", "Switzerland real GDP", "CLVMNACSCAB1GQCH", "Switzerland", "Growth", "mn CHF chain-linked", "Q", display="yoy"),
    _f("JP_BOJ_ASSETS", "Bank of Japan total assets", "JPNASSETS", "Japan", "Liquidity", "100 mn JPY", "M", sa="NSA"),
    _f("JP_POLICY", "Japan immediate (call money) rate", "IRSTCI01JPM156N", "Japan", "Policy", "%", "M", sa="NSA", notes="OECD call-money rate: a market proxy for the BoJ policy rate."),
    _f("AU_POLICY", "Australia immediate (cash) rate", "IRSTCI01AUM156N", "Australia", "Policy", "%", "M", sa="NSA", notes="OECD interbank cash rate: proxy for the RBA cash-rate target."),
    # ------------------------------------------------------------------ BIS real effective exchange rates (via FRED)
    *[
        _f(f"{c}_REER", f"{n} real effective exchange rate (BIS, broad)", f"RB{c}BIS", n, "FX", "index 2020=100", "M", sa="NSA",
           notes="CPI-deflated trade-weighted index; higher = stronger currency in real terms. Deviation from its long-run mean is a rough PPP-style valuation gauge.")
        for c, n in [("US", "United States"), ("XM", "Euro Area"), ("CH", "Switzerland"), ("JP", "Japan"), ("GB", "United Kingdom"),
                     ("CN", "China"), ("CA", "Canada"), ("AU", "Australia")]
    ],
    # ------------------------------------------------------------------ Euro area & European countries via Eurostat
    *[s for geo, n in _EU_GEOS for s in (_hicp(geo, n), _hicp(geo, n, core=True), _unemp(geo, n), _gdp(geo, n), _ip(geo, n), _esi(geo, n), _conf(geo, n))],
    # ------------------------------------------------------------------ ECB
    EconSeries("EA_DFR", "ECB deposit facility rate", "ecb", "FM/D.U2.EUR.4F.KR.DFR.LEV", "Euro Area", "Policy", "%", "D", "NSA"),
    EconSeries("EA_MRO", "ECB main refinancing rate", "ecb", "FM/D.U2.EUR.4F.KR.MRR_FR.LEV", "Euro Area", "Policy", "%", "D", "NSA"),
    EconSeries("EA_ESTR", "Euro short-term rate (€STR)", "ecb", "EST/B.EU000A2X2A25.WT", "Euro Area", "Money Markets", "%", "D", "NSA"),
    EconSeries("EA_ECB_ASSETS", "Eurosystem total assets", "ecb", "ILM/W.U2.C.T000000.Z5.Z01", "Euro Area", "Liquidity", "mn EUR", "W", "NSA"),
    EconSeries("EA_M3", "Euro area M3 (annual growth)", "ecb", "BSI/M.U2.Y.V.M30.X.I.U2.2300.Z01.A", "Euro Area", "Liquidity", "% y/y", "M", "SA"),
    # ------------------------------------------------------------------ Switzerland (SNB)
    EconSeries("CH_POLICY", "SNB policy rate", "snb", "snbgwdzid:LZ", "Switzerland", "Policy", "%", "D", "NSA"),
    EconSeries("CH_SARON", "SARON (Swiss Average Rate Overnight)", "snb", "snbgwdzid:SARON", "Switzerland", "Money Markets", "%", "D", "NSA"),
    # ------------------------------------------------------------------ United Kingdom (BoE)
    EconSeries("GB_BANKRATE", "Bank of England Bank Rate", "boe", "IUDBEDR", "United Kingdom", "Policy", "%", "D", "NSA"),
    EconSeries("GB_SONIA", "SONIA", "boe", "IUDSOIA", "United Kingdom", "Money Markets", "%", "D", "NSA"),
    # ------------------------------------------------------------------ Canada (BoC)
    EconSeries("CA_POLICY", "Bank of Canada target overnight rate", "boc", "V39079", "Canada", "Policy", "%", "D", "NSA"),
]

# Lookup by id; the assert guarantees two series never share an id.
# Dictionary id -> EconSeries (ECON_SERIES["US_CPI"]).
ECON_SERIES: dict[str, EconSeries] = {s.id: s for s in _SERIES_LIST}
assert len(ECON_SERIES) == len(_SERIES_LIST), "duplicate economic series ids"


# ============================================================================
# 9. GOVERNMENT YIELD CURVES
# ============================================================================

@dataclass(frozen=True)
class CurveSpec:
    """Description of one yield curve: tenors = ((label, years, provider code), ...), frequency, notes."""
    id: str
    name: str
    country: str
    provider: str
    tenors: tuple[tuple[str, float, str], ...]  # (label, years, provider code)
    frequency: str = "D"
    notes: str = ""
    source_url: str = ""


UST_TENORS = (
    ("1M", 1 / 12, "DGS1MO"), ("3M", 0.25, "DGS3MO"), ("6M", 0.5, "DGS6MO"), ("1Y", 1, "DGS1"), ("2Y", 2, "DGS2"),
    ("3Y", 3, "DGS3"), ("5Y", 5, "DGS5"), ("7Y", 7, "DGS7"), ("10Y", 10, "DGS10"), ("20Y", 20, "DGS20"), ("30Y", 30, "DGS30"),
)
# Each tenor = (our label, maturity in years, provider code), e.g. ("10Y", 10.0, "SR_10Y").
_ECB_TENORS = tuple((t, y, f"SR_{t}") for t, y in [
    ("3M", 0.25), ("6M", 0.5), ("1Y", 1), ("2Y", 2), ("3Y", 3), ("5Y", 5), ("7Y", 7), ("10Y", 10), ("15Y", 15), ("20Y", 20), ("30Y", 30)
])
_BBK_TENORS = tuple((f"{y}Y", float(y), f"R{y:02d}XX") for y in (1, 2, 3, 5, 7, 10, 15, 20, 30))
_SNB_TENORS = tuple((f"{y}Y", float(y), f"{y}J") for y in (1, 2, 3, 4, 5, 7, 10, 15, 20, 30))
_BOE_TENORS = (("5Y", 5.0, "IUDSNPY"), ("10Y", 10.0, "IUDMNPY"), ("20Y", 20.0, "IUDLNPY"))
_JGB_TENORS = tuple((f"{y}Y", float(y), f"{y}Y") for y in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 20, 25, 30, 40))

# Notes: CMT/par yields (US, UK, Japan) are yields of bonds priced at par; zero-coupon/spot yields
# (Germany, euro AAA, Switzerland) are the yields of a single payment at maturity. Both are fine for
# comparing levels and changes but differ slightly in definition.
CURVES: dict[str, CurveSpec] = {
    "UST": CurveSpec("UST", "US Treasury par curve (CMT)", "United States", "fred", UST_TENORS,
                     notes="H.15 constant-maturity Treasury yields (bond-equivalent, %). History from FRED; "
                           "latest days appended from treasury.gov.",
                     source_url="https://home.treasury.gov/resource-center/data-chart-center/interest-rates"),
    "DE": CurveSpec("DE", "German Bund curve (Bundesbank, zero-coupon)", "Germany", "bundesbank", _BBK_TENORS,
                    notes="Bundesbank Svensson-estimated zero-coupon yields on listed Federal securities (%).",
                    source_url="https://www.bundesbank.de/en/statistics/money-and-capital-markets/interest-rates-and-yields"),
    "EA_AAA": CurveSpec("EA_AAA", "Euro area AAA sovereign curve (ECB, spot)", "Euro Area", "ecb", _ECB_TENORS,
                        notes="ECB Svensson spot rates for AAA-rated euro area central government bonds (%).",
                        source_url="https://data.ecb.europa.eu/data/datasets/YC"),
    "CH": CurveSpec("CH", "Swiss Confederation curve (SNB, monthly)", "Switzerland", "snb", _SNB_TENORS, frequency="M",
                    notes="SNB spot interest rates on Confederation bonds, month-end (%).",
                    source_url="https://data.snb.ch/en/topics/ziredev#!/cube/rendoblim"),
    "GB": CurveSpec("GB", "UK gilt nominal par yields (BoE)", "United Kingdom", "boe", _BOE_TENORS,
                    notes="Bank of England nominal par yields (5Y, 10Y, 20Y), %.",
                    source_url="https://www.bankofengland.co.uk/statistics/yield-curves"),
    "JP": CurveSpec("JP", "Japanese Government Bond curve (MOF)", "Japan", "mof", _JGB_TENORS,
                    notes="Ministry of Finance JGB interest rates (par yields, %).",
                    source_url="https://www.mof.go.jp/english/policy/jgbs/reference/interest_rate/index.htm"),
}
