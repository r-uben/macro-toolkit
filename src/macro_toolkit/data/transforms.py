"""
Data Transformations for Macroeconomic Time Series

Standard transformations used in macro empirical work:
- Log transformations (with scaling for percentage interpretation)
- HP filtering for trend/cycle decomposition
- Differencing and cumulative sums
"""

from typing import Optional, Tuple
import pandas as pd
import numpy as np


def log_transform(
    series: pd.Series,
    scale: float = 100.0,
    handle_zeros: bool = True,
) -> pd.Series:
    """
    Apply log transformation with optional scaling.

    log_transform(x, scale=100) gives log(x) * 100, where 1 unit = 1% change.
    This is the standard convention for macro variables like GDP, IP, prices.

    Args:
        series: Input series (must be positive)
        scale: Multiplier for log values (default: 100 for percentage interpretation)
        handle_zeros: If True, replace zeros/negatives with NaN (default: True)

    Returns:
        Transformed series
    """
    if handle_zeros:
        series = series.where(series > 0, np.nan)
    return np.log(series) * scale


def hp_filter(
    series: pd.Series,
    lamb: float = 1600,
) -> Tuple[pd.Series, pd.Series]:
    """
    Apply Hodrick-Prescott filter to decompose trend and cycle.

    Args:
        series: Input time series
        lamb: Smoothing parameter (1600 for quarterly, 129600 for monthly)

    Returns:
        Tuple of (cycle, trend) series
    """
    try:
        from statsmodels.tsa.filters.hp_filter import hpfilter
    except ImportError:
        raise ImportError("statsmodels required for HP filter")

    # Drop NaN for filtering, then reindex
    clean = series.dropna()
    cycle, trend = hpfilter(clean, lamb=lamb)

    # Reindex to original index
    cycle = cycle.reindex(series.index)
    trend = trend.reindex(series.index)

    return cycle, trend


def diff(
    series: pd.Series,
    periods: int = 1,
    scale: float = 1.0,
) -> pd.Series:
    """
    Compute first difference.

    Args:
        series: Input series
        periods: Number of periods for differencing (default: 1)
        scale: Multiplier for output (default: 1.0)

    Returns:
        Differenced series
    """
    return series.diff(periods=periods) * scale


def cumsum(
    series: pd.Series,
    start_value: float = 0.0,
) -> pd.Series:
    """
    Compute cumulative sum.

    Args:
        series: Input series
        start_value: Starting value for cumsum (default: 0.0)

    Returns:
        Cumulative sum series
    """
    return series.cumsum() + start_value


def pct_change(
    series: pd.Series,
    periods: int = 1,
    scale: float = 100.0,
) -> pd.Series:
    """
    Compute percentage change.

    Args:
        series: Input series
        periods: Number of periods for change calculation
        scale: Multiplier (default: 100 for percentage points)

    Returns:
        Percentage change series
    """
    return series.pct_change(periods=periods) * scale


def annualize(
    series: pd.Series,
    frequency: str = "M",
) -> pd.Series:
    """
    Annualize a growth rate series.

    Args:
        series: Growth rate series (assumed to be in percentage points)
        frequency: 'M' for monthly, 'Q' for quarterly

    Returns:
        Annualized series
    """
    if frequency == "M":
        factor = 12
    elif frequency == "Q":
        factor = 4
    else:
        raise ValueError(f"Unknown frequency: {frequency}")

    return series * factor


def standardize(
    series: pd.Series,
    method: str = "zscore",
) -> pd.Series:
    """
    Standardize a series.

    Args:
        series: Input series
        method: 'zscore' (mean=0, std=1) or 'minmax' (0-1 range)

    Returns:
        Standardized series
    """
    if method == "zscore":
        return (series - series.mean()) / series.std()
    elif method == "minmax":
        return (series - series.min()) / (series.max() - series.min())
    else:
        raise ValueError(f"Unknown method: {method}")


def normalize_to_target(
    series: pd.Series,
    target_var: pd.Series,
    target_impact: float = 0.25,
) -> pd.Series:
    """
    Normalize a shock series to achieve a target impact on another variable.

    This is used in IRF analysis to normalize shocks so they produce,
    e.g., a 25bp impact on the Federal Funds Rate.

    Args:
        series: Shock series to normalize
        target_var: Variable the shock should impact
        target_impact: Desired impact in units of target_var (e.g., 0.25 for 25bp)

    Returns:
        Normalized shock series

    Note:
        This requires running a regression first to get the coefficient.
        Use with LocalProjections.normalize_shock() for proper implementation.
    """
    # Simple scaling based on standard deviation
    # For proper normalization, use LP estimation to get coefficient
    current_std = series.std()
    if current_std == 0:
        raise ValueError("Cannot normalize series with zero variance")

    # This is a rough approximation - proper normalization uses regression
    return series * (target_impact / current_std)


def interpolate_quarterly_to_monthly(
    series: pd.Series,
    method: str = "linear",
) -> pd.Series:
    """
    Interpolate quarterly data to monthly frequency.

    Args:
        series: Quarterly series with datetime index
        method: Interpolation method ('linear', 'cubic', 'spline')

    Returns:
        Monthly series
    """
    # Resample to monthly and interpolate
    monthly = series.resample("ME").asfreq()
    return monthly.interpolate(method=method)


def align_to_end_of_month(series: pd.Series) -> pd.Series:
    """
    Align series index to end of month.

    Useful for ensuring consistent monthly alignment across series.

    Args:
        series: Series with datetime index

    Returns:
        Series with end-of-month dates
    """
    series = series.copy()
    series.index = series.index + pd.offsets.MonthEnd(0)
    return series
