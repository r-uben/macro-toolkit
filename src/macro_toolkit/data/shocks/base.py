"""
Base Shock Loader

Abstract base class for all shock loaders in the macro-toolkit.
Provides a consistent interface for loading and processing monetary policy shocks.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, List, Dict, Any, Literal
import pandas as pd


def get_data_dir() -> Path:
    """
    Get the path to the package data directory.

    Returns:
        Path to data/shocks/ directory within the package
    """
    # Navigate from this file: src/macro_toolkit/data/shocks/base.py
    # to: data/shocks/
    package_root = Path(__file__).parent.parent.parent.parent.parent
    return package_root / "data" / "shocks"


def find_data_file(subdir: str, filename: str) -> Optional[Path]:
    """
    Find a data file in the package data directory.

    Args:
        subdir: Subdirectory name (e.g., 'romer_romer')
        filename: File name to look for

    Returns:
        Path to file if found, None otherwise
    """
    data_dir = get_data_dir()
    file_path = data_dir / subdir / filename
    return file_path if file_path.exists() else None


@dataclass
class ShockMetadata:
    """Metadata about a shock series."""

    name: str
    short_name: str
    description: str
    source: str
    url: str
    paper_citation: str
    frequency: Literal["event", "monthly", "quarterly"]
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    variables: Optional[List[str]] = None
    notes: Optional[str] = None


class BaseShockLoader(ABC):
    """
    Abstract base class for shock loaders.

    All shock loaders must implement:
        - load(): Load shock data from source
        - get_metadata(): Return metadata about the shock series

    Optional implementations:
        - aggregate_monthly(): Aggregate event-level shocks to monthly
        - get_shock_types(): List available shock types (e.g., 'monetary', 'information')
    """

    @abstractmethod
    def load(
        self,
        start: Optional[str] = None,
        end: Optional[str] = None,
        shock_type: Optional[str] = None,
        **kwargs,
    ) -> pd.DataFrame:
        """
        Load shock data.

        Args:
            start: Start date (YYYY-MM-DD)
            end: End date (YYYY-MM-DD)
            shock_type: Type of shock to load (loader-specific)
            **kwargs: Additional loader-specific arguments

        Returns:
            pd.DataFrame with DatetimeIndex and shock columns
        """
        pass

    @abstractmethod
    def get_metadata(self) -> ShockMetadata:
        """Return metadata about this shock series."""
        pass

    def get_shock_types(self) -> List[str]:
        """
        Return list of available shock types.

        Default implementation returns ['default'].
        Override in subclasses for shocks with multiple variants.
        """
        return ["default"]

    def aggregate_monthly(
        self,
        shocks: pd.DataFrame,
        method: Literal["sum", "last", "mean"] = "sum",
        shock_col: str = "shock",
    ) -> pd.Series:
        """
        Aggregate event-level shocks to monthly frequency.

        Args:
            shocks: DataFrame with shock data (DatetimeIndex or 'date' column)
            method: Aggregation method
            shock_col: Column name for shock values

        Returns:
            Monthly series of aggregated shocks
        """
        df = shocks.copy()

        # Handle index vs column
        if isinstance(df.index, pd.DatetimeIndex):
            df = df.reset_index()
            date_col = df.columns[0]
        else:
            date_col = "date"
            if date_col not in df.columns:
                raise ValueError(f"No date column found. Columns: {df.columns.tolist()}")

        # Ensure datetime
        df[date_col] = pd.to_datetime(df[date_col])
        df["month"] = df[date_col].dt.to_period("M")

        # Aggregate
        if method == "sum":
            monthly = df.groupby("month")[shock_col].sum()
        elif method == "last":
            monthly = df.groupby("month")[shock_col].last()
        elif method == "mean":
            monthly = df.groupby("month")[shock_col].mean()
        else:
            raise ValueError(f"Unknown method: {method}")

        # Convert to timestamp
        monthly.index = monthly.index.to_timestamp("M")
        monthly.name = shock_col

        return monthly

    def compute_statistics(self, shocks: pd.DataFrame, shock_col: str = "shock") -> Dict[str, Any]:
        """
        Compute summary statistics for shock series.

        Args:
            shocks: DataFrame with shock data
            shock_col: Column name for shock values

        Returns:
            Dictionary with statistics
        """
        s = shocks[shock_col]

        return {
            "n_observations": len(s),
            "mean": s.mean(),
            "std": s.std(),
            "min": s.min(),
            "max": s.max(),
            "skewness": s.skew(),
            "kurtosis": s.kurtosis(),
            "n_positive": (s > 0).sum(),
            "n_negative": (s < 0).sum(),
            "pct_large": ((s.abs() > s.std() * 2).sum() / len(s)) * 100,
        }

    def print_summary(self, shocks: pd.DataFrame, shock_col: str = "shock") -> None:
        """Print formatted summary of shock series."""
        meta = self.get_metadata()
        stats = self.compute_statistics(shocks, shock_col)

        # Get date range
        if isinstance(shocks.index, pd.DatetimeIndex):
            date_min, date_max = shocks.index.min(), shocks.index.max()
        elif "date" in shocks.columns:
            date_min, date_max = shocks["date"].min(), shocks["date"].max()
        else:
            date_min, date_max = "N/A", "N/A"

        print("\n" + "=" * 60)
        print(f"{meta.name}")
        print(f"Source: {meta.source}")
        print("=" * 60)
        print(f"Observations: {stats['n_observations']}")
        print(f"Date range: {date_min} to {date_max}")
        print("-" * 60)
        print(f"Mean:     {stats['mean']:+.4f}")
        print(f"Std Dev:  {stats['std']:.4f}")
        print(f"Min:      {stats['min']:+.4f}")
        print(f"Max:      {stats['max']:+.4f}")
        print("-" * 60)
        print(f"Skewness: {stats['skewness']:.2f}")
        print(f"Kurtosis: {stats['kurtosis']:.2f}")
        print(f"Large shocks (>2σ): {stats['pct_large']:.1f}%")
        print("=" * 60)
