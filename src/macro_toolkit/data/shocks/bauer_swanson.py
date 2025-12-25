"""
Bauer & Swanson (2023) Monetary Policy Surprises

Updated high-frequency surprise series with orthogonalization to address
predictability concerns raised in recent literature.

Key contribution: HF surprises may be predictable from past macro data.
BS orthogonalize surprises on past data to create cleaner instruments.

Data source: https://www.frbsf.org/research-and-insights/data-and-indicators/monetary-policy-surprises/
Paper: Bauer & Swanson (2023), "A Reassessment of Monetary Policy Surprises and High-Frequency Identification"
"""

from typing import Optional, List
from pathlib import Path
import pandas as pd
import numpy as np

from .base import BaseShockLoader, ShockMetadata, find_data_file
from .registry import register_shock


# SF Fed data URL (fallback)
BS_DATA_URL = "https://www.frbsf.org/wp-content/uploads/MPS-updated.xlsx"

# Default file name in data/shocks/bauer_swanson/
DEFAULT_BS_FILE = "FOMC_Bauer_Swanson.xlsx"


@register_shock("bauer_swanson")
class BauerSwansonLoader(BaseShockLoader):
    """
    Load Bauer & Swanson (2023) monetary policy surprises.

    The BS series addresses concerns about HF surprise predictability:
    - Raw HF surprises may be forecastable from past data
    - BS orthogonalize on lagged macro variables
    - Provides cleaner exogenous variation

    Available variables:
        - mps: Raw monetary policy surprise
        - mps_orth: Orthogonalized MPS (recommended)
        - ff1, ff2: Federal funds futures surprises

    Data location:
        Default: data/shocks/bauer_swanson/FOMC_Bauer_Swanson.xlsx
        Fallback: Auto-download from SF Fed website

    Example:
        >>> loader = BauerSwansonLoader()  # Uses default path or SF Fed
        >>> surprises = loader.load(shock_type="mps_orth")
    """

    def __init__(self, data_path: Optional[str] = None):
        """
        Initialize loader.

        Args:
            data_path: Optional local path. If None, fetches from SF Fed.
        """
        self.data_path = data_path

    def get_metadata(self) -> ShockMetadata:
        return ShockMetadata(
            name="Bauer-Swanson Monetary Policy Surprises",
            short_name="BS",
            description="HF surprises orthogonalized on past data to address predictability",
            source="Bauer & Swanson (2023)",
            url="https://www.frbsf.org/research-and-insights/data-and-indicators/monetary-policy-surprises/",
            paper_citation=(
                "Bauer, M. D., & Swanson, E. T. (2023). A reassessment of monetary policy surprises "
                "and high-frequency identification. NBER Macroeconomics Annual, 37(1), 87-155."
            ),
            frequency="event",
            start_date="1988-01-01",
            end_date="2023-12-01",
            variables=["ff1_raw", "ff1_orth", "ff4_raw", "ff4_orth"],
            notes="FF1 is current month surprise, FF4 is path surprise. _orth variants are orthogonalized.",
        )

    def get_shock_types(self) -> List[str]:
        return ["mps", "mps_orth", "ff1", "ff2"]

    def load(
        self,
        start: Optional[str] = None,
        end: Optional[str] = None,
        shock_type: Optional[str] = "mps_orth",
        **kwargs,
    ) -> pd.DataFrame:
        """
        Load Bauer-Swanson surprises.

        Args:
            start: Start date (YYYY-MM-DD)
            end: End date (YYYY-MM-DD)
            shock_type: Variable to use as shock:
                - 'mps': Raw monetary policy surprise (MPS)
                - 'mps_orth': Orthogonalized MPS (default, recommended)
                - 'ff1': Federal funds 1-month surprise
                - 'ff2': Federal funds 2-month surprise

        Returns:
            DataFrame with shock data
        """
        # Resolve data path: explicit > default location > SF Fed download
        if self.data_path is not None:
            path = Path(self.data_path)
            if not path.exists():
                raise FileNotFoundError(f"Data file not found: {path}")
            try:
                df = pd.read_excel(path, sheet_name="High-Freq FOMC Announcemt Surp")
            except Exception:
                df = pd.read_excel(path)
        else:
            # Try default location first
            default_path = find_data_file("bauer_swanson", DEFAULT_BS_FILE)
            if default_path is not None:
                try:
                    df = pd.read_excel(default_path, sheet_name="High-Freq FOMC Announcemt Surp")
                except Exception:
                    df = pd.read_excel(default_path)
            else:
                # Fall back to SF Fed download
                try:
                    df = pd.read_excel(BS_DATA_URL)
                    print(f"Loaded BS surprises from SF Fed ({len(df)} observations)")
                except Exception as e:
                    raise FileNotFoundError(
                        f"Bauer-Swanson data not found.\n\n"
                        f"Option 1: Place data file at:\n"
                        f"  data/shocks/bauer_swanson/{DEFAULT_BS_FILE}\n\n"
                        f"Option 2: Download will be attempted from SF Fed but failed: {e}\n"
                        f"  URL: {BS_DATA_URL}"
                    )

        # Parse dates - typically has 'date' or 'Date' column
        date_cols = ["date", "Date", "DATE", "fomc_date"]
        date_col = None
        for col in date_cols:
            if col in df.columns:
                date_col = col
                break

        if date_col is None:
            # Try first column if it looks like dates
            first_col = df.columns[0]
            try:
                pd.to_datetime(df[first_col].iloc[0])
                date_col = first_col
            except Exception:
                raise ValueError(f"Could not find date column. Columns: {df.columns.tolist()}")

        df["date"] = pd.to_datetime(df[date_col])

        # Default shock_type if not specified
        if shock_type is None:
            shock_type = "mps_orth"

        # Map shock types to columns based on actual FOMC_Bauer_Swanson.xlsx structure
        # Columns: Date, Time, Unscheduled, FF1, FF2, ED1-4, SP500, MPS, MPS_ORTH, etc.
        col_mapping = {
            "mps": ["MPS", "mps"],
            "mps_orth": ["MPS_ORTH", "mps_orth", "MPS_orth"],
            "ff1": ["FF1", "ff1"],
            "ff2": ["FF2", "ff2"],
        }

        # Find the shock column
        shock_col = None
        if shock_type in col_mapping:
            for possible_col in col_mapping[shock_type]:
                if possible_col in df.columns:
                    shock_col = possible_col
                    break
        else:
            # Try using shock_type directly as column name
            if shock_type in df.columns:
                shock_col = shock_type

        if shock_col is None:
            raise ValueError(
                f"Could not find column for shock_type='{shock_type}'. "
                f"Available columns: {df.columns.tolist()}"
            )

        # Build output
        result = pd.DataFrame({
            "date": df["date"],
            "shock": df[shock_col],
            "surprise": df[shock_col],  # Legacy compatibility
        })

        # Add other variables if available
        for var_name, possible_cols in col_mapping.items():
            for col in possible_cols:
                if col in df.columns:
                    result[var_name] = df[col]
                    break

        # Add SP500 if available
        if "SP500" in df.columns:
            result["sp500"] = df["SP500"]

        result = result.set_index("date").sort_index()

        # Filter by date range
        if start:
            result = result[result.index >= start]
        if end:
            result = result[result.index <= end]

        return result
