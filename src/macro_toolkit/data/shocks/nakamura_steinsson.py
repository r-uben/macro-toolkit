"""
Nakamura & Steinsson (2018) Policy News Shocks

High-frequency identification using narrow windows around FOMC announcements.
The "policy news" shock captures information about the entire expected path
of monetary policy, not just the current rate decision.

Data source: https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/HZOXKN
Paper: Nakamura & Steinsson (2018), "High-Frequency Identification of Monetary Non-Neutrality"
"""

from typing import Optional, List
from pathlib import Path
import pandas as pd
import numpy as np

from .base import BaseShockLoader, ShockMetadata, find_data_file
from .registry import register_shock


# Default file name in data/shocks/nakamura_steinsson/
DEFAULT_NS_FILE = "dataForMatlabTick.csv"


@register_shock("nakamura_steinsson")
class NakamuraSteinssonLoader(BaseShockLoader):
    """
    Load Nakamura & Steinsson (2018) policy news shocks.

    Key features:
    - 30-minute window around FOMC announcements
    - Uses first principal component of interest rate futures
    - Captures news about entire expected policy path

    The "policy news" interpretation: when Fed raises rates, it signals
    that rates will be higher in the future too, affecting longer-term
    investment decisions.

    Data location:
        Default: data/shocks/nakamura_steinsson/dataForMatlabTick.csv
        Source: https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/HZOXKN

    Example:
        >>> loader = NakamuraSteinssonLoader()  # Uses default path
        >>> shocks = loader.load()
    """

    DATAVERSE_URL = "https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/HZOXKN"

    def __init__(self, data_path: Optional[str] = None):
        """
        Initialize loader.

        Args:
            data_path: Path to data file (Stata .dta or CSV).
                      Data must be downloaded from Harvard Dataverse.
        """
        self.data_path = data_path

    def get_metadata(self) -> ShockMetadata:
        return ShockMetadata(
            name="Nakamura-Steinsson Policy News Shocks",
            short_name="NS",
            description="HF policy news shocks from 30-min windows around FOMC",
            source="Nakamura & Steinsson (2018)",
            url=self.DATAVERSE_URL,
            paper_citation=(
                "Nakamura, E., & Steinsson, J. (2018). High-frequency identification of monetary "
                "non-neutrality: the information effect. The Quarterly Journal of Economics, 133(3), 1283-1330."
            ),
            frequency="event",
            start_date="1995-01-01",
            end_date="2014-12-01",
            variables=["policy_news_shock", "ff_shock", "path_factor"],
            notes="Uses narrow 30-min windows. Data from Harvard Dataverse (requires download).",
        )

    def get_shock_types(self) -> List[str]:
        return ["policy_news", "target", "path"]

    def load(
        self,
        start: Optional[str] = None,
        end: Optional[str] = None,
        shock_type: Optional[str] = "policy_news",
        fomc_only: bool = True,
        **kwargs,
    ) -> pd.DataFrame:
        """
        Load Nakamura-Steinsson shocks.

        Args:
            start: Start date (YYYY-MM-DD)
            end: End date (YYYY-MM-DD)
            shock_type: Type of shock:
                - 'policy_news': First PC of futures changes (default)
                - 'target': Current meeting target rate surprise
                - 'path': Path factor (forward guidance)
            fomc_only: If True (default), only include FOMC announcement dates.
                      Set False to include all observations.

        Returns:
            DataFrame with shock data
        """
        # Resolve data path: explicit > default location > error
        if self.data_path is not None:
            path = Path(self.data_path)
        else:
            default_path = find_data_file("nakamura_steinsson", DEFAULT_NS_FILE)
            if default_path is not None:
                path = default_path
            else:
                raise FileNotFoundError(
                    f"Nakamura-Steinsson data not found.\n\n"
                    f"Option 1: Place data file at:\n"
                    f"  data/shocks/nakamura_steinsson/{DEFAULT_NS_FILE}\n\n"
                    f"Option 2: Download from Harvard Dataverse and specify path:\n"
                    f"  {self.DATAVERSE_URL}\n"
                    f"  loader = NakamuraSteinssonLoader(data_path='path/to/file.csv')"
                )

        if not path.exists():
            raise FileNotFoundError(f"Data file not found: {path}")

        # Load data (handle Stata, Excel, or CSV)
        if path.suffix == ".dta":
            df = pd.read_stata(path)
        elif path.suffix in [".xlsx", ".xls"]:
            df = pd.read_excel(path)
        else:
            df = pd.read_csv(path)

        # Parse dates - NS data has separate year, month, day columns
        if "year" in df.columns and "month" in df.columns and "day" in df.columns:
            df["date"] = pd.to_datetime(df[["year", "month", "day"]])
        else:
            # Fall back to single date column
            date_cols = ["date", "Date", "DATE", "fomc_date"]
            date_col = None
            for col in date_cols:
                if col in df.columns:
                    date_col = col
                    break

            if date_col is None:
                raise ValueError(f"Could not find date columns. Columns: {df.columns.tolist()}")

            df["date"] = pd.to_datetime(df[date_col])

        # Filter to FOMC announcements only if requested
        if fomc_only and "FOMCused" in df.columns:
            df = df[df["FOMCused"] == 1].copy()

        # Map shock types to columns based on actual NS data structure
        # Columns include: DNY3M, DNY6M, ED1-4, etc.
        # The "policy news" shock is typically the first PC of changes
        col_mapping = {
            "policy_news": ["policy_news_shock", "ns_shock", "pc1", "factor1", "DNY3M"],
            "target": ["target_shock", "ff_shock", "mp1", "DNY3M"],
            "path": ["path_shock", "path_factor", "mp2", "DNY6M"],
        }

        shock_col = None
        if shock_type in col_mapping:
            for possible_col in col_mapping[shock_type]:
                if possible_col in df.columns:
                    shock_col = possible_col
                    break

        if shock_col is None:
            # Fall back to first numeric column that's not a date part
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            non_date_numeric = [c for c in numeric_cols if c not in ["year", "month", "day", "FOMCused"]]
            if non_date_numeric:
                shock_col = non_date_numeric[0]
            else:
                raise ValueError(
                    f"Could not find shock column for type='{shock_type}'. "
                    f"Available columns: {df.columns.tolist()}"
                )

        # Build output
        result = pd.DataFrame({
            "date": df["date"],
            "shock": df[shock_col],
            "surprise": df[shock_col],  # Legacy compatibility
        })

        # Add other available futures if present
        futures_cols = ["DNY3M", "DNY6M", "ED1", "ED2", "ED3", "ED4"]
        for col in futures_cols:
            if col in df.columns:
                result[col.lower()] = df[col]

        result = result.set_index("date").sort_index()

        # Filter by date range
        if start:
            result = result[result.index >= start]
        if end:
            result = result[result.index <= end]

        return result
