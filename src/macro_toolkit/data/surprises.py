"""
High-Frequency Monetary Policy Surprises

Provides functions to load and process high-frequency monetary policy surprises
from FOMC announcements. These surprises are commonly used as instruments
in LP-IV estimation to identify causal effects of monetary policy.

Key sources:
    - Jarociński & Karadi (2020): Fed announcements decomposed into monetary/info shocks
    - Bauer & Swanson (2023): Updated HF surprise series
    - Nakamura & Steinsson (2018): Policy news shocks

Example:
    >>> from macro_toolkit.data import load_hf_surprises
    >>> surprises = load_hf_surprises(source="jarocinski_karadi")
    >>> # Or use synthetic data for demonstration
    >>> surprises = load_hf_surprises(source="synthetic")
"""

import os
from typing import Optional, Literal, Tuple
from pathlib import Path
import pandas as pd
import numpy as np
from datetime import datetime

try:
    from fredapi import Fred
except ImportError:
    Fred = None


# Approximate FOMC meeting dates 1990-2024 (for synthetic data generation)
# In practice, you'd load the exact calendar from FOMC website or your database
FOMC_DATES_APPROXIMATE = [
    # 2015
    "2015-01-28", "2015-03-18", "2015-04-29", "2015-06-17",
    "2015-07-29", "2015-09-17", "2015-10-28", "2015-12-16",
    # 2016
    "2016-01-27", "2016-03-16", "2016-04-27", "2016-06-15",
    "2016-07-27", "2016-09-21", "2016-11-02", "2016-12-14",
    # 2017
    "2017-02-01", "2017-03-15", "2017-05-03", "2017-06-14",
    "2017-07-26", "2017-09-20", "2017-11-01", "2017-12-13",
    # 2018
    "2018-01-31", "2018-03-21", "2018-05-02", "2018-06-13",
    "2018-08-01", "2018-09-26", "2018-11-08", "2018-12-19",
    # 2019
    "2019-01-30", "2019-03-20", "2019-05-01", "2019-06-19",
    "2019-07-31", "2019-09-18", "2019-10-30", "2019-12-11",
]


def load_hf_surprises(
    source: Literal["jarocinski_karadi", "synthetic", "auto"] = "auto",
    data_path: Optional[str] = None,
    start: Optional[str] = None,
    end: Optional[str] = None,
    surprise_type: Literal["total", "monetary", "information"] = "monetary",
    frequency: Literal["event", "monthly"] = "event",
) -> pd.DataFrame:
    """
    Load high-frequency monetary policy surprises.

    High-frequency surprises measure the unexpected component of Fed announcements,
    computed from changes in Fed funds futures prices in a narrow window around
    FOMC statements (typically 30 minutes).

    Args:
        source: Data source
            - 'jarocinski_karadi': Jarociński-Karadi (2020) decomposed shocks
            - 'synthetic': Generate synthetic surprises for demonstration
            - 'auto': Try jarocinski_karadi first, fall back to synthetic
        data_path: Path to data file (for 'jarocinski_karadi' source)
        start: Start date (YYYY-MM-DD)
        end: End date (YYYY-MM-DD)
        surprise_type: Type of surprise (for decomposed shocks)
            - 'total': Raw HF surprise (sum of monetary + info)
            - 'monetary': Pure monetary policy shock (Jarociński-Karadi)
            - 'information': Fed information shock (Jarociński-Karadi)

    Returns:
        pd.DataFrame with columns:
            - date: FOMC announcement date
            - surprise: HF surprise (in basis points)
            - Additional columns depending on source

    Example:
        >>> surprises = load_hf_surprises(source="synthetic")
        >>> monthly = aggregate_surprises_monthly(surprises)
        >>> len(monthly)  # One row per month
    """
    if source == "auto":
        # Try to load real data, fall back to synthetic
        try:
            return _load_jarocinski_karadi(data_path, start, end, surprise_type, frequency)
        except (FileNotFoundError, ValueError) as e:
            print(f"Warning: Could not load Jarociński-Karadi data: {e}")
            print("Falling back to synthetic surprises.")
            return _generate_synthetic_surprises(start, end)

    elif source == "jarocinski_karadi":
        return _load_jarocinski_karadi(data_path, start, end, surprise_type, frequency)

    elif source == "synthetic":
        return _generate_synthetic_surprises(start, end)

    else:
        raise ValueError(f"Unknown source: {source}. Use 'jarocinski_karadi', 'synthetic', or 'auto'")


JK_GITHUB_BASE = "https://raw.githubusercontent.com/marekjarocinski/jkshocks_update_fed_202401/main"
JK_EVENT_URL = f"{JK_GITHUB_BASE}/shocks_fed_jk_t.csv"
JK_MONTHLY_URL = f"{JK_GITHUB_BASE}/shocks_fed_jk_m.csv"


def _load_jarocinski_karadi(
    data_path: Optional[str],
    start: Optional[str],
    end: Optional[str],
    surprise_type: str,
    frequency: Literal["event", "monthly"] = "event",
) -> pd.DataFrame:
    """
    Load Jarociński-Karadi (2020) monetary policy surprises.

    The JK decomposition separates Fed announcements into:
    - Monetary policy shocks: Pure policy changes (e.g., surprise rate hikes)
    - Information shocks: Fed reveals private info about the economy

    Data is fetched directly from GitHub:
    https://github.com/marekjarocinski/jkshocks_update_fed_202401

    Columns in the data:
    - pc1: First principal component of HF surprises (raw)
    - SP500: Stock market response
    - MP_median: Monetary policy shock (median target method)
    - CBI_median: Central bank information shock (median target method)
    - MP_pm / CBI_pm: Alternative "poor man's" identification

    Args:
        data_path: Optional local path (if None, fetches from GitHub)
        start: Start date filter
        end: End date filter
        surprise_type: 'total' (pc1), 'monetary' (MP_median), 'information' (CBI_median)
        frequency: 'event' for FOMC-level, 'monthly' for aggregated
    """
    # Try local path first, then GitHub
    if data_path is not None and Path(data_path).exists():
        df = pd.read_csv(data_path)
    else:
        # Fetch from GitHub
        url = JK_MONTHLY_URL if frequency == "monthly" else JK_EVENT_URL
        try:
            df = pd.read_csv(url)
            print(f"Loaded Jarociński-Karadi shocks from GitHub ({len(df)} observations)")
        except Exception as e:
            raise FileNotFoundError(
                f"Could not fetch Jarociński-Karadi data from GitHub: {e}\n"
                f"URL: {url}"
            )

    # Parse dates
    if frequency == "monthly":
        # Monthly data has year/month columns
        df["date"] = pd.to_datetime(df[["year", "month"]].assign(day=1))
        # Use end-of-month for consistency
        df["date"] = df["date"] + pd.offsets.MonthEnd(0)
    else:
        # Event data has 'start' column with datetime
        df["date"] = pd.to_datetime(df["start"]).dt.date
        df["date"] = pd.to_datetime(df["date"])

    # Map surprise_type to column names
    col_mapping = {
        "total": "pc1",           # Raw first PC
        "monetary": "MP_median",  # Monetary policy shock
        "information": "CBI_median",  # Central bank info shock
    }

    surprise_col = col_mapping.get(surprise_type)
    if surprise_col is None or surprise_col not in df.columns:
        available = [c for c in df.columns if c not in ["year", "month", "start", "date"]]
        raise ValueError(
            f"Unknown surprise_type: {surprise_type}. "
            f"Available columns: {available}"
        )

    # Standardize output
    result = pd.DataFrame({
        "date": df["date"],
        "surprise": df[surprise_col],
        "mp_surprise": df["MP_median"] if "MP_median" in df.columns else np.nan,
        "info_surprise": df["CBI_median"] if "CBI_median" in df.columns else np.nan,
        "pc1": df["pc1"] if "pc1" in df.columns else np.nan,
        "sp500": df.get("SP500", df.get("SP500_hf", np.nan)),
    })

    result = result.set_index("date").sort_index()

    # Filter by date range
    if start:
        result = result[result.index >= start]
    if end:
        result = result[result.index <= end]

    return result


def _generate_synthetic_surprises(
    start: Optional[str] = None,
    end: Optional[str] = None,
    n_meetings: int = 80,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Generate synthetic HF surprises for demonstration.

    The synthetic surprises mimic key properties of real HF surprises:
    - Mean near zero (unforecastable)
    - Standard deviation around 5-10 basis points
    - Occasional large surprises (fat tails)
    - No serial correlation (Fama test: shocks are not predictable)

    This is purely for demonstration. For research, use real data.
    """
    np.random.seed(seed)

    # Generate FOMC meeting dates
    if start is None:
        start = "2015-01-01"
    if end is None:
        end = "2019-12-31"

    # Use approximate FOMC dates within range
    meeting_dates = [d for d in FOMC_DATES_APPROXIMATE
                     if start <= d <= end]

    if len(meeting_dates) == 0:
        # Generate generic monthly dates if no FOMC dates in range
        meeting_dates = pd.date_range(start, end, freq="6W").strftime("%Y-%m-%d").tolist()
        meeting_dates = meeting_dates[:n_meetings]

    n = len(meeting_dates)

    # Generate surprises with realistic properties
    # Mix of normal and occasional large moves
    base_surprises = np.random.randn(n) * 5  # ~5 bp standard deviation
    fat_tails = np.random.choice([0, 1], size=n, p=[0.85, 0.15])
    large_shocks = np.random.randn(n) * 15 * fat_tails

    surprises = base_surprises + large_shocks

    # Ensure mean is close to zero (efficiency property)
    surprises = surprises - surprises.mean()

    # Create DataFrame
    df = pd.DataFrame({
        "date": pd.to_datetime(meeting_dates),
        "surprise": surprises,
        "is_scheduled": np.ones(n, dtype=bool),  # All scheduled for simplicity
    })

    return df.sort_values("date").reset_index(drop=True)


def aggregate_surprises_monthly(
    surprises: pd.DataFrame,
    method: Literal["sum", "last", "mean"] = "sum",
    fill_value: float = 0.0,
    date_col: str = "date",
    surprise_col: str = "surprise",
) -> pd.Series:
    """
    Aggregate intra-month HF surprises to monthly frequency.

    Since macro data is typically monthly but FOMC meetings occur 8x per year,
    we need to aggregate surprises to match the macro data frequency.

    Args:
        surprises: DataFrame with date and surprise columns
        method: Aggregation method
            - 'sum': Sum of surprises within month (default, preserves total shock)
            - 'last': Last surprise of the month
            - 'mean': Average surprise in month
        fill_value: Value for months without meetings (default: 0)
        date_col: Name of date column
        surprise_col: Name of surprise column

    Returns:
        pd.Series with monthly datetime index and aggregated surprises

    Example:
        >>> surprises = load_hf_surprises(source="synthetic")
        >>> monthly = aggregate_surprises_monthly(surprises, method="sum")
        >>> monthly.index  # Monthly dates
        >>> monthly.values  # Aggregated surprises
    """
    df = surprises.copy()

    # Handle date as index or column
    if isinstance(df.index, pd.DatetimeIndex):
        df = df.reset_index()
        date_col = "date" if "date" in df.columns else df.columns[0]

    # Ensure date column is datetime
    if date_col in df.columns and not pd.api.types.is_datetime64_any_dtype(df[date_col]):
        df[date_col] = pd.to_datetime(df[date_col])

    # Create month period for grouping
    df["month"] = df[date_col].dt.to_period("M")

    # Aggregate
    if method == "sum":
        monthly = df.groupby("month")[surprise_col].sum()
    elif method == "last":
        monthly = df.groupby("month")[surprise_col].last()
    elif method == "mean":
        monthly = df.groupby("month")[surprise_col].mean()
    else:
        raise ValueError(f"Unknown method: {method}")

    # Convert period index to timestamp (end of month)
    monthly.index = monthly.index.to_timestamp("M")

    # Fill missing months within range
    full_range = pd.date_range(
        start=df[date_col].min().replace(day=1),
        end=df[date_col].max(),
        freq="ME"
    )
    monthly = monthly.reindex(full_range, fill_value=fill_value)
    monthly.name = "hf_surprise"

    return monthly


def merge_surprises_with_macro(
    surprises: pd.DataFrame,
    macro_data: pd.DataFrame,
    method: Literal["sum", "last", "mean"] = "sum",
    surprise_col_name: str = "hf_surprise",
) -> pd.DataFrame:
    """
    Merge monthly HF surprises with macro data panel.

    This is a convenience function that:
    1. Aggregates surprises to monthly
    2. Aligns with macro data index
    3. Fills non-FOMC months with zeros

    Args:
        surprises: DataFrame from load_hf_surprises()
        macro_data: Macro panel with datetime index
        method: Aggregation method (see aggregate_surprises_monthly)
        surprise_col_name: Name for surprise column in output

    Returns:
        pd.DataFrame with macro data + surprise column

    Example:
        >>> from macro_toolkit.data import FREDLoader, load_hf_surprises
        >>> fred = FREDLoader()
        >>> macro = fred.get_macro_panel(start="2015-01-01")
        >>> surprises = load_hf_surprises(source="synthetic")
        >>> data = merge_surprises_with_macro(surprises, macro)
        >>> "hf_surprise" in data.columns
        True
    """
    # Aggregate to monthly
    monthly_surprises = aggregate_surprises_monthly(
        surprises, method=method
    )

    # Ensure macro index is datetime
    if not isinstance(macro_data.index, pd.DatetimeIndex):
        macro_data = macro_data.copy()
        macro_data.index = pd.to_datetime(macro_data.index)

    # Align with macro data
    # Reindex surprises to macro dates
    aligned = monthly_surprises.reindex(macro_data.index, fill_value=0.0)

    # Add to macro data
    result = macro_data.copy()
    result[surprise_col_name] = aligned

    return result


def compute_surprise_statistics(surprises: pd.DataFrame) -> dict:
    """
    Compute summary statistics for HF surprises.

    Reports key moments and tests for surprise series:
    - Mean (should be close to 0 for efficiency)
    - Standard deviation
    - Skewness and kurtosis (fat tails typical)
    - Fraction of non-zero months (sparsity)

    Args:
        surprises: DataFrame from load_hf_surprises()

    Returns:
        Dictionary with statistics
    """
    s = surprises["surprise"]

    stats = {
        "n_meetings": len(s),
        "mean_bp": s.mean(),
        "std_bp": s.std(),
        "min_bp": s.min(),
        "max_bp": s.max(),
        "skewness": s.skew(),
        "kurtosis": s.kurtosis(),
        "n_positive": (s > 0).sum(),
        "n_negative": (s < 0).sum(),
        "n_zero": (s == 0).sum(),
        "pct_large": ((s.abs() > 10).sum() / len(s)) * 100,
    }

    return stats


def print_surprise_summary(surprises: pd.DataFrame) -> None:
    """Print formatted summary of surprise series."""
    stats = compute_surprise_statistics(surprises)

    # Get date range from index or 'date' column
    if isinstance(surprises.index, pd.DatetimeIndex):
        date_min, date_max = surprises.index.min(), surprises.index.max()
    else:
        date_min, date_max = surprises['date'].min(), surprises['date'].max()

    print("\n" + "=" * 50)
    print("High-Frequency Monetary Policy Surprises")
    print("=" * 50)
    print(f"Number of meetings: {stats['n_meetings']}")
    print(f"Date range: {date_min:%Y-%m-%d} to {date_max:%Y-%m-%d}")
    print("-" * 50)
    print(f"Mean:     {stats['mean_bp']:+.2f} bp")
    print(f"Std Dev:  {stats['std_bp']:.2f} bp")
    print(f"Min:      {stats['min_bp']:+.2f} bp")
    print(f"Max:      {stats['max_bp']:+.2f} bp")
    print("-" * 50)
    print(f"Skewness: {stats['skewness']:.2f}")
    print(f"Kurtosis: {stats['kurtosis']:.2f}")
    print(f"Large shocks (>10bp): {stats['pct_large']:.1f}%")
    print("=" * 50)
