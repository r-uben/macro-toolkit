"""
Narrative Monetary Policy Shocks

Provides functions to load and process narrative-identified monetary policy shocks.
Unlike high-frequency surprises (which use market reactions), narrative shocks
are identified by reading FOMC transcripts and isolating policy changes that
were not systematic responses to economic conditions.

Key sources:
    - Romer & Romer (2004): "A New Measure of Monetary Policy Shocks" AER
    - Wieland & Yang (2020): Extension of Romer-Romer through 2007
    - Coibion (2012): "Are the Effects of Monetary Policy Shocks Big or Small?" AEJ

Example:
    >>> from macro_toolkit.data import load_narrative_shocks
    >>> shocks = load_narrative_shocks(source='romer-romer')
    >>> monthly = aggregate_narrative_monthly(shocks)
"""

from typing import Optional, Literal, Union
from pathlib import Path
import pandas as pd
import numpy as np

# Package data directory
_DATA_DIR = Path(__file__).parent.parent.parent.parent / "data" / "shocks"


def load_narrative_shocks(
    source: Literal["romer-romer", "wieland-yang", "coibion", "auto"] = "auto",
    data_path: Optional[str] = None,
    start: Optional[str] = None,
    end: Optional[str] = None,
) -> pd.DataFrame:
    """
    Load narrative-identified monetary policy shocks.

    Narrative shocks differ from high-frequency surprises in two key ways:
    1. Identified from FOMC transcripts/minutes rather than market prices
    2. Measure "exogenous" policy changes not explained by Fed's reaction function

    Args:
        source: Data source
            - 'romer-romer': Romer & Romer (2004), covers 1969-1996
            - 'wieland-yang': Wieland-Yang (2020) extension through 2007
            - 'coibion': Coibion (2012) replication/extension
            - 'auto': Try sources in order of coverage
        data_path: Override path to data file
        start: Start date (YYYY-MM-DD)
        end: End date (YYYY-MM-DD)

    Returns:
        pd.DataFrame with columns:
            - date: FOMC meeting date
            - shock: Narrative shock (percentage points)
            - Additional source-specific columns

    Example:
        >>> shocks = load_narrative_shocks(source='romer-romer')
        >>> shocks.head()
                 date     shock
        0  1969-01-14  0.00
        1  1969-02-04  0.17
        ...
    """
    if source == "auto":
        # Try sources in order of preference
        for src in ["romer-romer", "wieland-yang", "coibion"]:
            try:
                return load_narrative_shocks(
                    source=src, data_path=data_path, start=start, end=end
                )
            except FileNotFoundError:
                continue
        raise FileNotFoundError(
            "No narrative shock data found. "
            "Provide data_path or download from original sources."
        )

    elif source == "romer-romer":
        return _load_romer_romer(data_path, start, end)

    elif source == "wieland-yang":
        return _load_wieland_yang(data_path, start, end)

    elif source == "coibion":
        return _load_coibion(data_path, start, end)

    else:
        raise ValueError(
            f"Unknown source: {source}. "
            "Use 'romer-romer', 'wieland-yang', 'coibion', or 'auto'"
        )


def _load_romer_romer(
    data_path: Optional[str],
    start: Optional[str],
    end: Optional[str],
) -> pd.DataFrame:
    """
    Load Romer & Romer (2004) narrative monetary policy shocks.

    The Romer-Romer shocks are residuals from a regression of intended FFR
    changes on the Fed's internal forecasts (Greenbook) of output and inflation.
    This isolates policy changes not explained by the Fed's reaction function.

    Data source: AER 2004 appendix or NBER website
    Coverage: 1969m1 - 1996m12 (FOMC meeting level)

    Reference:
        Romer, C. D., & Romer, D. H. (2004). A new measure of monetary policy
        shocks: Derivation and implications. American Economic Review, 94(4).
    """
    # If no custom path provided, try the new unified shocks loader first
    if data_path is None:
        try:
            from macro_toolkit.data.shocks import RomerRomerLoader
            loader = RomerRomerLoader()
            result = loader.load(start=start, end=end)
            # Convert from shocks format to narrative format
            return result.reset_index().rename(columns={"index": "date"})[["date", "shock"]]
        except (ImportError, FileNotFoundError):
            pass

    # Fall back to legacy path search for custom paths or if loader failed
    if data_path is None:
        possible_paths = [
            _DATA_DIR / "romer_romer" / "RomerandRomerDataAppendix.xls",
            _DATA_DIR / "romer_romer_2004.csv",
            Path("data/shocks/romer_romer_2004.csv"),
            Path("data/romer_romer_2004.csv"),
            Path.home() / "data" / "romer_romer_2004.csv",
        ]
        for path in possible_paths:
            if path.exists():
                data_path = str(path)
                break
        else:
            raise FileNotFoundError(
                "Romer-Romer (2004) data not found. "
                "Download from AER appendix or provide data_path."
            )

    df = pd.read_csv(data_path)

    # Handle different column name conventions
    date_col = _find_column(df, ["date", "DATE", "fomc_date", "meeting_date"])
    shock_col = _find_column(df, ["shock", "SHOCK", "rr_shock", "resid", "residual"])

    df["date"] = pd.to_datetime(df[date_col])
    df["shock"] = df[shock_col].astype(float)

    # Select and sort
    result = df[["date", "shock"]].copy()

    # Add original columns if present
    for col in ["intended_change", "ffr_target", "fomc_id"]:
        if col in df.columns:
            result[col] = df[col]

    result = result.sort_values("date").reset_index(drop=True)

    # Filter by date range
    if start:
        result = result[result["date"] >= start]
    if end:
        result = result[result["date"] <= end]

    return result.reset_index(drop=True)


def _load_wieland_yang(
    data_path: Optional[str],
    start: Optional[str],
    end: Optional[str],
) -> pd.DataFrame:
    """
    Load Wieland & Yang (2020) extended narrative shocks.

    Extension of Romer-Romer methodology through 2007.

    Reference:
        Wieland, J. F., & Yang, M. J. (2020). Financial dampening.
        Journal of Money, Credit and Banking, 52(1).
    """
    if data_path is None:
        possible_paths = [
            _DATA_DIR / "wieland_yang_2020.csv",
            Path("data/shocks/wieland_yang_2020.csv"),
            Path("data/wieland_yang_2020.csv"),
        ]
        for path in possible_paths:
            if path.exists():
                data_path = str(path)
                break
        else:
            raise FileNotFoundError(
                "Wieland-Yang (2020) data not found. "
                "Download from journal appendix or provide data_path."
            )

    df = pd.read_csv(data_path)
    date_col = _find_column(df, ["date", "DATE", "fomc_date"])
    shock_col = _find_column(df, ["shock", "SHOCK", "wy_shock"])

    df["date"] = pd.to_datetime(df[date_col])
    df["shock"] = df[shock_col].astype(float)

    result = df[["date", "shock"]].copy()
    result = result.sort_values("date").reset_index(drop=True)

    if start:
        result = result[result["date"] >= start]
    if end:
        result = result[result["date"] <= end]

    return result.reset_index(drop=True)


def _load_coibion(
    data_path: Optional[str],
    start: Optional[str],
    end: Optional[str],
) -> pd.DataFrame:
    """
    Load Coibion (2012) monetary policy shocks.

    Reference:
        Coibion, O. (2012). Are the effects of monetary policy shocks big or
        small? American Economic Journal: Macroeconomics, 4(2).
    """
    if data_path is None:
        possible_paths = [
            _DATA_DIR / "coibion_2012.csv",
            Path("data/shocks/coibion_2012.csv"),
            Path("data/coibion_2012.csv"),
        ]
        for path in possible_paths:
            if path.exists():
                data_path = str(path)
                break
        else:
            raise FileNotFoundError(
                "Coibion (2012) data not found. "
                "Download from AEJ appendix or provide data_path."
            )

    df = pd.read_csv(data_path)
    date_col = _find_column(df, ["date", "DATE", "fomc_date"])
    shock_col = _find_column(df, ["shock", "SHOCK", "coibion_shock"])

    df["date"] = pd.to_datetime(df[date_col])
    df["shock"] = df[shock_col].astype(float)

    result = df[["date", "shock"]].copy()
    result = result.sort_values("date").reset_index(drop=True)

    if start:
        result = result[result["date"] >= start]
    if end:
        result = result[result["date"] <= end]

    return result.reset_index(drop=True)


def _find_column(df: pd.DataFrame, candidates: list) -> str:
    """Find first matching column name from candidates."""
    for col in candidates:
        if col in df.columns:
            return col
    raise ValueError(f"Could not find column. Tried: {candidates}. Found: {list(df.columns)}")


def aggregate_narrative_monthly(
    shocks: pd.DataFrame,
    method: Literal["sum", "last", "mean"] = "sum",
    fill_value: float = 0.0,
    date_col: str = "date",
    shock_col: str = "shock",
) -> pd.Series:
    """
    Aggregate FOMC-level narrative shocks to monthly frequency.

    Since macro data is typically monthly, we need to aggregate meeting-level
    shocks to match. The standard approach is to sum within-month shocks.

    Args:
        shocks: DataFrame from load_narrative_shocks()
        method: Aggregation method
            - 'sum': Sum of shocks within month (default, standard in literature)
            - 'last': Last shock of the month
            - 'mean': Average shock in month
        fill_value: Value for months without meetings (default: 0)
        date_col: Name of date column
        shock_col: Name of shock column

    Returns:
        pd.Series with monthly datetime index (end of month)

    Example:
        >>> shocks = load_narrative_shocks(source='romer-romer')
        >>> monthly = aggregate_narrative_monthly(shocks)
        >>> monthly.head()
        1969-01-31    0.00
        1969-02-28    0.17
        ...
    """
    df = shocks.copy()

    if not pd.api.types.is_datetime64_any_dtype(df[date_col]):
        df[date_col] = pd.to_datetime(df[date_col])

    # Group by month
    df["month"] = df[date_col].dt.to_period("M")

    if method == "sum":
        monthly = df.groupby("month")[shock_col].sum()
    elif method == "last":
        monthly = df.groupby("month")[shock_col].last()
    elif method == "mean":
        monthly = df.groupby("month")[shock_col].mean()
    else:
        raise ValueError(f"Unknown method: {method}")

    # Convert period to timestamp (end of month)
    monthly.index = monthly.index.to_timestamp("M")

    # Fill missing months within range
    full_range = pd.date_range(
        start=df[date_col].min().replace(day=1),
        end=df[date_col].max(),
        freq="ME"
    )
    monthly = monthly.reindex(full_range, fill_value=fill_value)
    monthly.name = "narrative_shock"

    return monthly


def cumulate_shocks(
    shocks: Union[pd.Series, pd.DataFrame],
    windows: list = [3, 6, 12, 24],
    shock_col: str = "shock",
) -> pd.DataFrame:
    """
    Compute cumulative shock measures over various windows.

    Cumulated shocks are useful for capturing persistent policy changes.
    Romer & Romer (2004) find that cumulated shocks have stronger effects.

    Args:
        shocks: Monthly shock series or DataFrame from aggregate_narrative_monthly
        windows: List of window sizes (months) for cumulation
        shock_col: Column name if DataFrame

    Returns:
        pd.DataFrame with cumulated shock columns

    Example:
        >>> monthly = aggregate_narrative_monthly(shocks)
        >>> cumulated = cumulate_shocks(monthly, windows=[3, 12, 24])
        >>> cumulated.columns
        Index(['shock_cum3', 'shock_cum12', 'shock_cum24'])
    """
    if isinstance(shocks, pd.DataFrame):
        s = shocks[shock_col]
    else:
        s = shocks

    result = pd.DataFrame(index=s.index)

    for w in windows:
        result[f"shock_cum{w}"] = s.rolling(window=w, min_periods=1).sum()

    return result


def merge_narrative_with_macro(
    shocks: pd.DataFrame,
    macro_data: pd.DataFrame,
    method: Literal["sum", "last", "mean"] = "sum",
    shock_col_name: str = "narrative_shock",
) -> pd.DataFrame:
    """
    Merge monthly narrative shocks with macro data panel.

    Convenience function that:
    1. Aggregates meeting-level shocks to monthly
    2. Aligns with macro data index
    3. Fills non-meeting months with zeros

    Args:
        shocks: DataFrame from load_narrative_shocks()
        macro_data: Macro panel with datetime index
        method: Aggregation method (see aggregate_narrative_monthly)
        shock_col_name: Name for shock column in output

    Returns:
        pd.DataFrame with macro data + shock column

    Example:
        >>> from macro_toolkit.data import FREDLoader, load_narrative_shocks
        >>> fred = FREDLoader()
        >>> macro = fred.get_macro_panel(start="1970-01-01", end="1996-12-31")
        >>> shocks = load_narrative_shocks(source='romer-romer')
        >>> data = merge_narrative_with_macro(shocks, macro)
    """
    monthly_shocks = aggregate_narrative_monthly(shocks, method=method)

    if not isinstance(macro_data.index, pd.DatetimeIndex):
        macro_data = macro_data.copy()
        macro_data.index = pd.to_datetime(macro_data.index)

    # Align with macro index
    aligned = monthly_shocks.reindex(macro_data.index, fill_value=0.0)

    result = macro_data.copy()
    result[shock_col_name] = aligned

    return result


def compute_shock_statistics(shocks: pd.DataFrame) -> dict:
    """
    Compute summary statistics for narrative shocks.

    Args:
        shocks: DataFrame from load_narrative_shocks()

    Returns:
        Dictionary with statistics
    """
    s = shocks["shock"]

    stats = {
        "n_meetings": len(s),
        "date_start": shocks["date"].min(),
        "date_end": shocks["date"].max(),
        "mean_pp": s.mean(),
        "std_pp": s.std(),
        "min_pp": s.min(),
        "max_pp": s.max(),
        "skewness": s.skew(),
        "kurtosis": s.kurtosis(),
        "n_positive": (s > 0).sum(),
        "n_negative": (s < 0).sum(),
        "n_zero": (s == 0).sum(),
        "frac_nonzero": (s != 0).mean(),
        "pct_large": ((s.abs() > 0.5).sum() / len(s)) * 100,
    }

    return stats


def print_shock_summary(shocks: pd.DataFrame) -> None:
    """Print formatted summary of narrative shock series."""
    stats = compute_shock_statistics(shocks)

    print("\n" + "=" * 55)
    print("Narrative Monetary Policy Shocks")
    print("=" * 55)
    print(f"Number of meetings: {stats['n_meetings']}")
    print(f"Date range: {stats['date_start']:%Y-%m-%d} to {stats['date_end']:%Y-%m-%d}")
    print("-" * 55)
    print(f"Mean:      {stats['mean_pp']:+.3f} pp")
    print(f"Std Dev:   {stats['std_pp']:.3f} pp")
    print(f"Min:       {stats['min_pp']:+.3f} pp")
    print(f"Max:       {stats['max_pp']:+.3f} pp")
    print("-" * 55)
    print(f"Positive shocks:   {stats['n_positive']:4d} ({stats['n_positive']/stats['n_meetings']*100:.1f}%)")
    print(f"Negative shocks:   {stats['n_negative']:4d} ({stats['n_negative']/stats['n_meetings']*100:.1f}%)")
    print(f"Zero shocks:       {stats['n_zero']:4d} ({stats['n_zero']/stats['n_meetings']*100:.1f}%)")
    print(f"Large (>0.5pp):    {stats['pct_large']:.1f}%")
    print("=" * 55)
