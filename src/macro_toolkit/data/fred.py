"""
FRED Data Loader

Provides convenient access to Federal Reserve Economic Data (FRED) with
preset series commonly used in macroeconomic research.

Example:
    >>> from macro_toolkit.data import FREDLoader
    >>> fred = FREDLoader(api_key="your_key")
    >>> data = fred.get_macro_panel(start="1990-01-01")
    >>> data.head()
"""

import os
from typing import Optional, List, Dict, Union
from datetime import datetime
import pandas as pd
import numpy as np

try:
    from fredapi import Fred
except ImportError:
    raise ImportError("fredapi is required. Install with: pip install fredapi")


# Common FRED series for macro research
SERIES_PRESETS = {
    # Policy rates
    "federal_funds_rate": "FEDFUNDS",
    "federal_funds_effective": "DFF",

    # Treasury yields
    "yield_3m": "TB3MS",
    "yield_6m": "TB6MS",
    "yield_1y": "GS1",
    "yield_2y": "GS2",
    "yield_5y": "GS5",
    "yield_10y": "GS10",
    "yield_30y": "GS30",

    # Real activity
    "gdp_real": "GDPC1",              # Real GDP (quarterly, SAAR)
    "gdp_nominal": "GDP",              # Nominal GDP (quarterly)
    "industrial_production": "INDPRO", # Industrial Production Index
    "capacity_utilization": "TCU",     # Capacity Utilization
    "unemployment": "UNRATE",          # Unemployment Rate
    "nonfarm_payrolls": "PAYEMS",      # Total Nonfarm Payrolls

    # Prices
    "cpi": "CPIAUCSL",                 # CPI All Urban Consumers
    "cpi_core": "CPILFESL",            # CPI Less Food & Energy
    "pce": "PCEPI",                    # PCE Price Index
    "pce_core": "PCEPILFE",            # Core PCE Price Index

    # Financial conditions
    "sp500": "SP500",                  # S&P 500
    "vix": "VIXCLS",                   # CBOE VIX
    "baa_spread": "BAA10Y",            # Baa-10Y Treasury Spread
    "ted_spread": "TEDRATE",           # TED Spread

    # Money and credit
    "m2": "M2SL",                      # M2 Money Stock
    "commercial_loans": "BUSLOANS",    # Commercial and Industrial Loans

    # Housing
    "housing_starts": "HOUST",         # Housing Starts
    "case_shiller": "CSUSHPINSA",      # Case-Shiller Home Price Index

    # Consumer
    "retail_sales": "RSAFS",           # Retail Sales
    "consumer_sentiment": "UMCSENT",   # U Michigan Consumer Sentiment
    "consumer_confidence": "CONCCONF", # Conference Board Consumer Confidence
}

# Preset bundles for common use cases
BUNDLES = {
    "macro_core": [
        "federal_funds_rate",
        "gdp_real",
        "industrial_production",
        "unemployment",
        "cpi",
        "pce",
    ],
    "yields": [
        "yield_3m",
        "yield_1y",
        "yield_2y",
        "yield_5y",
        "yield_10y",
    ],
    "financial": [
        "sp500",
        "vix",
        "baa_spread",
    ],
    "monetary_policy": [
        "federal_funds_rate",
        "yield_2y",
        "yield_10y",
        "gdp_real",
        "industrial_production",
        "unemployment",
        "pce",
        "sp500",
    ],
}


class FREDLoader:
    """
    FRED data loader with preset series for macro research.

    Attributes:
        api_key: FRED API key (from environment or passed directly)
        fred: fredapi.Fred instance

    Example:
        >>> fred = FREDLoader()  # Uses FRED_API_KEY env var
        >>> data = fred.get_series("federal_funds_rate")
        >>> panel = fred.get_bundle("macro_core", start="1990-01-01")
    """

    def __init__(self, api_key: Optional[str] = None):
        """
        Initialize FRED loader.

        Args:
            api_key: FRED API key. If None, reads from FRED_API_KEY environment variable.
        """
        self.api_key = api_key or os.environ.get("FRED_API_KEY")
        if not self.api_key:
            raise ValueError(
                "FRED API key required. Either pass api_key or set FRED_API_KEY environment variable. "
                "Get a free key at: https://fred.stlouisfed.org/docs/api/api_key.html"
            )
        self.fred = Fred(api_key=self.api_key)
        self._cache: Dict[str, pd.Series] = {}

    def get_series(
        self,
        name: str,
        start: Optional[str] = None,
        end: Optional[str] = None,
        frequency: Optional[str] = None,
        transform: Optional[str] = None,
        use_cache: bool = True,
    ) -> pd.Series:
        """
        Get a single FRED series by preset name or raw FRED ID.

        Args:
            name: Preset name (e.g., "federal_funds_rate") or raw FRED ID (e.g., "FEDFUNDS")
            start: Start date (YYYY-MM-DD format)
            end: End date (YYYY-MM-DD format)
            frequency: Resample frequency ('ME', 'QE', 'YE'). None keeps original.
            transform: Transformation to apply: 'log', 'log100', 'diff', 'pct_change'
            use_cache: Whether to use cached data (default: True)

        Returns:
            pd.Series with datetime index
        """
        # Resolve preset name to FRED ID
        fred_id = SERIES_PRESETS.get(name, name)

        # Check cache
        cache_key = f"{fred_id}_{start}_{end}"
        if use_cache and cache_key in self._cache:
            series = self._cache[cache_key].copy()
        else:
            series = self.fred.get_series(fred_id, observation_start=start, observation_end=end)
            series.name = name if name in SERIES_PRESETS else fred_id
            if use_cache:
                self._cache[cache_key] = series.copy()

        # Resample if requested
        if frequency:
            series = series.resample(frequency).last()

        # Apply transformation
        if transform:
            series = self._apply_transform(series, transform)

        return series

    def get_bundle(
        self,
        bundle_name: str,
        start: Optional[str] = None,
        end: Optional[str] = None,
        frequency: str = "ME",
    ) -> pd.DataFrame:
        """
        Get a preset bundle of series as a DataFrame.

        Args:
            bundle_name: One of 'macro_core', 'yields', 'financial', 'monetary_policy'
            start: Start date
            end: End date
            frequency: Resample frequency (default: 'ME' for month-end)

        Returns:
            pd.DataFrame with datetime index and series as columns
        """
        if bundle_name not in BUNDLES:
            raise ValueError(f"Unknown bundle: {bundle_name}. Available: {list(BUNDLES.keys())}")

        series_list = BUNDLES[bundle_name]
        return self.get_panel(series_list, start=start, end=end, frequency=frequency)

    def get_panel(
        self,
        series_names: List[str],
        start: Optional[str] = None,
        end: Optional[str] = None,
        frequency: str = "ME",
        transforms: Optional[Dict[str, str]] = None,
    ) -> pd.DataFrame:
        """
        Get multiple series as a panel DataFrame.

        Args:
            series_names: List of preset names or FRED IDs
            start: Start date
            end: End date
            frequency: Resample frequency (default: 'ME')
            transforms: Dict mapping series names to transformations

        Returns:
            pd.DataFrame with datetime index
        """
        transforms = transforms or {}
        data = {}

        for name in series_names:
            try:
                transform = transforms.get(name)
                series = self.get_series(name, start=start, end=end,
                                        frequency=frequency, transform=transform)
                data[series.name] = series
            except Exception as e:
                print(f"Warning: Failed to fetch {name}: {e}")

        df = pd.DataFrame(data)
        df.index = pd.to_datetime(df.index)
        return df.sort_index()

    def get_macro_panel(
        self,
        start: Optional[str] = None,
        end: Optional[str] = None,
        include_yields: bool = True,
        include_financial: bool = True,
        log_transform_levels: bool = True,
    ) -> pd.DataFrame:
        """
        Get a comprehensive macro panel ready for LP estimation.

        This method fetches commonly used macro series and applies standard
        transformations (log*100 for level variables like GDP, IP, prices).

        Args:
            start: Start date
            end: End date
            include_yields: Include Treasury yields
            include_financial: Include financial variables (SP500, VIX)
            log_transform_levels: Apply log*100 to level variables

        Returns:
            pd.DataFrame ready for LP estimation
        """
        # Core macro series
        series_list = [
            "federal_funds_rate",
            "gdp_real",
            "industrial_production",
            "unemployment",
            "pce",
            "cpi",
        ]

        if include_yields:
            series_list.extend(["yield_1y", "yield_2y", "yield_5y", "yield_10y"])

        if include_financial:
            series_list.extend(["sp500"])

        # Define transformations
        transforms = {}
        if log_transform_levels:
            # Apply log*100 to level variables (GDP, IP, prices, SP500)
            for var in ["gdp_real", "industrial_production", "pce", "cpi", "sp500"]:
                if var in series_list:
                    transforms[var] = "log100"

        df = self.get_panel(series_list, start=start, end=end, frequency="ME", transforms=transforms)

        # Rename log-transformed variables
        if log_transform_levels:
            rename_map = {}
            for var in ["gdp_real", "industrial_production", "pce", "cpi", "sp500"]:
                if var in df.columns:
                    rename_map[var] = f"log_{var}"
            df = df.rename(columns=rename_map)

        return df

    def _apply_transform(self, series: pd.Series, transform: str) -> pd.Series:
        """Apply transformation to a series."""
        if transform == "log":
            return np.log(series)
        elif transform == "log100":
            return np.log(series) * 100
        elif transform == "diff":
            return series.diff()
        elif transform == "pct_change":
            return series.pct_change() * 100
        else:
            raise ValueError(f"Unknown transform: {transform}")

    def list_presets(self) -> Dict[str, str]:
        """Return dictionary of preset names and their FRED IDs."""
        return SERIES_PRESETS.copy()

    def list_bundles(self) -> Dict[str, List[str]]:
        """Return dictionary of bundle names and their series."""
        return BUNDLES.copy()

    def search(self, query: str, limit: int = 10) -> pd.DataFrame:
        """
        Search FRED for series matching a query.

        Args:
            query: Search term
            limit: Maximum results to return

        Returns:
            pd.DataFrame with series info
        """
        results = self.fred.search(query, limit=limit)
        return results[["id", "title", "frequency", "units", "seasonal_adjustment"]]


def main():
    """CLI entry point for quick data checks."""
    import argparse

    parser = argparse.ArgumentParser(description="FRED data loader")
    parser.add_argument("--list-presets", action="store_true", help="List preset series")
    parser.add_argument("--list-bundles", action="store_true", help="List bundles")
    parser.add_argument("--get", type=str, help="Get a series by name")
    parser.add_argument("--search", type=str, help="Search FRED")

    args = parser.parse_args()

    if args.list_presets:
        for name, fred_id in SERIES_PRESETS.items():
            print(f"{name:30s} -> {fred_id}")
    elif args.list_bundles:
        for name, series in BUNDLES.items():
            print(f"{name}: {', '.join(series)}")
    elif args.get:
        fred = FREDLoader()
        series = fred.get_series(args.get)
        print(series.tail(10))
    elif args.search:
        fred = FREDLoader()
        results = fred.search(args.search)
        print(results)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
