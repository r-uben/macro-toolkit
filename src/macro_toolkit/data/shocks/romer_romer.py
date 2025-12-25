"""
Romer & Romer (2004) Narrative Monetary Policy Shocks

Narrative identification using FOMC meeting records to construct intended
Fed funds rate changes, then regressing on Greenbook forecasts to remove
endogenous policy response.

The residual captures exogenous monetary policy shocks.

Data source: https://www.openicpsr.org/openicpsr/project/116025/version/V1/view
Paper: Romer & Romer (2004), "A New Measure of Monetary Shocks"
"""

from typing import Optional, List
from pathlib import Path
import pandas as pd
import numpy as np

from .base import BaseShockLoader, ShockMetadata, find_data_file
from .registry import register_shock


# Default file name in data/shocks/romer_romer/
DEFAULT_RR_FILE = "RomerandRomerDataAppendix.xls"


@register_shock("romer_romer")
class RomerRomerLoader(BaseShockLoader):
    """
    Load Romer & Romer (2004) narrative monetary policy shocks.

    The RR shock is constructed by:
    1. Reading FOMC records to identify intended FFR changes
    2. Regressing on Greenbook forecasts (output, inflation, unemployment)
    3. Taking residuals as exogenous policy shocks

    Data columns:
        - MTGDATE: Meeting date (MMDDYY format)
        - DTARG: Change in target FFR
        - RESID: Residual shock (main shock series)
        - RESIDF: Alternative residual (using actual FFR)

    Data location:
        Default: data/shocks/romer_romer/RomerandRomerDataAppendix.xls
        Source: https://www.openicpsr.org/openicpsr/project/116025/version/V1/view

    Example:
        >>> loader = RomerRomerLoader()  # Uses default path
        >>> shocks = loader.load()
    """

    ICPSR_URL = "https://www.openicpsr.org/openicpsr/project/116025/version/V1/view"

    def __init__(self, data_path: Optional[str] = None):
        """
        Initialize loader.

        Args:
            data_path: Path to RomerandRomerDataAppendix.xls (or extracted CSV).
        """
        self.data_path = data_path

    def get_metadata(self) -> ShockMetadata:
        return ShockMetadata(
            name="Romer-Romer Narrative Monetary Policy Shocks",
            short_name="RR",
            description="Narrative shocks purged of Fed's response to Greenbook forecasts",
            source="Romer & Romer (2004)",
            url=self.ICPSR_URL,
            paper_citation=(
                "Romer, C. D., & Romer, D. H. (2004). A new measure of monetary shocks: "
                "Derivation and implications. American Economic Review, 94(4), 1055-1084."
            ),
            frequency="event",
            start_date="1969-03-01",
            end_date="1996-12-01",
            variables=["RESID", "RESIDF", "DTARG"],
            notes=(
                "Original series 1969-1996. RESID is the main shock series. "
                "Data requires download from ICPSR."
            ),
        )

    def get_shock_types(self) -> List[str]:
        return ["default", "residf"]

    def load(
        self,
        start: Optional[str] = None,
        end: Optional[str] = None,
        shock_type: Optional[str] = "default",
        **kwargs,
    ) -> pd.DataFrame:
        """
        Load Romer-Romer shocks.

        Args:
            start: Start date (YYYY-MM-DD)
            end: End date (YYYY-MM-DD)
            shock_type: 'default' uses RESID, 'residf' uses RESIDF

        Returns:
            DataFrame with shock data
        """
        # Resolve data path: explicit > default location > error
        if self.data_path is not None:
            path = Path(self.data_path)
        else:
            default_path = find_data_file("romer_romer", DEFAULT_RR_FILE)
            if default_path is not None:
                path = default_path
            else:
                raise FileNotFoundError(
                    f"Romer-Romer data not found.\n\n"
                    f"Option 1: Place data file at:\n"
                    f"  data/shocks/romer_romer/{DEFAULT_RR_FILE}\n\n"
                    f"Option 2: Download from ICPSR and specify path:\n"
                    f"  {self.ICPSR_URL}\n"
                    f"  loader = RomerRomerLoader(data_path='path/to/file.xls')"
                )
        if not path.exists():
            raise FileNotFoundError(f"Data file not found: {self.data_path}")

        # Load data
        if path.suffix in [".xlsx", ".xls"]:
            df = pd.read_excel(path)
        else:
            df = pd.read_csv(path)

        # Parse MTGDATE (format: MMDDYY as integer, e.g., 30469 = March 4, 1969)
        def parse_mtgdate(x):
            s = str(int(x)).zfill(6)  # Ensure 6 digits
            month = int(s[:2]) if len(s) >= 5 else int(s[0])
            if len(s) == 5:
                day = int(s[1:3])
                year = int(s[3:5])
            else:
                day = int(s[2:4])
                year = int(s[4:6])
            # Handle Y2K (69-96 → 1969-1996)
            year = 1900 + year if year >= 69 else 2000 + year
            return pd.Timestamp(year=year, month=month, day=day)

        df["date"] = df["MTGDATE"].apply(parse_mtgdate)

        # Select shock column
        shock_col = "RESIDF" if shock_type == "residf" else "RESID"

        # Build output
        result = pd.DataFrame({
            "date": df["date"],
            "shock": df[shock_col],
            "surprise": df[shock_col],  # Legacy compatibility
            "target_change": df.get("DTARG", np.nan),
            "resid": df.get("RESID", np.nan),
            "residf": df.get("RESIDF", np.nan),
        })

        # Drop rows with NaN shocks
        result = result.dropna(subset=["shock"])
        result = result.set_index("date").sort_index()

        # Filter by date range
        if start:
            result = result[result.index >= start]
        if end:
            result = result[result.index <= end]

        return result
