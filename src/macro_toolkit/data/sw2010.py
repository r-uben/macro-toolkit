"""
Stock-Watson (2010) Monthly GDP Data

Provides access to monthly GDP series interpolated using the Stock-Watson (2010)
temporal disaggregation methodology with Kalman filtering.

The interpolation uses monthly indicators (industrial production, retail sales, etc.)
to disaggregate quarterly GDP to monthly frequency while preserving the quarterly totals.

Key reference:
    Stock, J. H., & Watson, M. W. (2010). Indicators for dating business cycles:
    Cross-history selection and comparisons. American Economic Review, 100(2), 16-19.

Data source: Interpolation using BEA quarterly GDP and FRED monthly indicators.
"""

from typing import Optional, Literal, List
from pathlib import Path
import pandas as pd
import numpy as np

# Try to find the interpolation package data
_INTERPOLATION_DATA_PATHS = [
    # Sibling directory in Toolkits
    Path(__file__).parent.parent.parent.parent.parent / "interpolation-sw-2010" / "data" / "gdp.csv",
    # Absolute path fallback
    Path.home() / "Library" / "CloudStorage" / "GoogleDrive-fernandezfuertesruben@gmail.com" /
    "My Drive" / "Toolkits" / "interpolation-sw-2010" / "data" / "gdp.csv",
    # Local data directory
    Path(__file__).parent.parent.parent.parent / "data" / "sw2010" / "gdp.csv",
]


def _find_sw2010_data() -> Optional[Path]:
    """Find the SW2010 GDP data file."""
    for path in _INTERPOLATION_DATA_PATHS:
        if path.exists():
            return path
    return None


def load_monthly_gdp(
    start: Optional[str] = None,
    end: Optional[str] = None,
    real: bool = True,
    log: bool = True,
    components: bool = False,
    data_path: Optional[str] = None,
) -> pd.DataFrame:
    """
    Load Stock-Watson (2010) interpolated monthly GDP.

    The SW2010 methodology uses a state-space model with Kalman filtering
    to optimally interpolate quarterly GDP to monthly frequency using
    related monthly indicators.

    Args:
        start: Start date (YYYY-MM-DD or YYYY-MM)
        end: End date (YYYY-MM-DD or YYYY-MM)
        real: If True (default), return real GDP. If False, return nominal.
        log: If True (default), return log of GDP. If False, return levels.
        components: If True, also return GDP components (PCE, Investment, etc.)
        data_path: Override path to data file

    Returns:
        pd.DataFrame with DatetimeIndex and columns:
            - gdp: Monthly GDP (real or nominal, log or level)
            - If components=True: PCE, I_NS, I_ES, I_RS, I_chPI, X, IM, G

    Example:
        >>> from macro_toolkit.data import load_monthly_gdp
        >>> gdp = load_monthly_gdp(start="1990-01-01", end="2019-12-31")
        >>> gdp.head()
                         gdp
        1990-01-31  9.123456
        1990-02-28  9.125678
        ...
    """
    # Find data file
    if data_path is not None:
        path = Path(data_path)
        if not path.exists():
            raise FileNotFoundError(f"Data file not found: {path}")
    else:
        path = _find_sw2010_data()
        if path is None:
            raise FileNotFoundError(
                "Stock-Watson (2010) monthly GDP data not found.\n\n"
                "Option 1: Clone the interpolation repo:\n"
                "  git clone git@github.com:r-uben/interpolation-sw-2010.git\n\n"
                "Option 2: Specify data_path directly:\n"
                "  load_monthly_gdp(data_path='path/to/gdp.csv')"
            )

    # Load data
    df = pd.read_csv(path)

    # Create date index
    df["date"] = pd.to_datetime(
        df["Year"].astype(str) + "-" + df["Month"].astype(str).str.zfill(2) + "-01"
    )
    df = df.set_index("date")

    # Select GDP column
    gdp_col = "GDP_real" if real else "GDP_nominal"

    # Build result DataFrame
    if components:
        cols = ["PCE", "I_NS", "I_ES", "I_RS", "I_chPI", "X", "IM", "G", gdp_col]
        result = df[cols].copy()
        result = result.rename(columns={gdp_col: "gdp"})
    else:
        result = df[[gdp_col]].copy()
        result.columns = ["gdp"]

    # Apply log transformation if requested
    if log:
        result = np.log(result)

    # Convert to end-of-month timestamps for consistency
    result.index = result.index + pd.offsets.MonthEnd(0)

    # Filter by date range
    if start:
        result = result[result.index >= start]
    if end:
        result = result[result.index <= end]

    return result


def load_monthly_gdp_growth(
    start: Optional[str] = None,
    end: Optional[str] = None,
    annualized: bool = True,
    data_path: Optional[str] = None,
) -> pd.Series:
    """
    Load monthly GDP growth rates.

    Args:
        start: Start date
        end: End date
        annualized: If True (default), return annualized growth rate.
                   If False, return month-over-month growth.
        data_path: Override path to data file

    Returns:
        pd.Series with monthly GDP growth rates

    Example:
        >>> growth = load_monthly_gdp_growth(start="1990-01-01")
        >>> growth.mean() * 100  # Average annualized growth
        2.34
    """
    gdp = load_monthly_gdp(start=start, end=end, real=True, log=True, data_path=data_path)

    # Calculate growth
    growth = gdp["gdp"].diff()

    if annualized:
        growth = growth * 12  # Annualize monthly log changes

    growth.name = "gdp_growth"
    return growth.dropna()


class SW2010Loader:
    """
    Loader class for Stock-Watson (2010) monthly GDP.

    Provides a class-based interface consistent with other loaders.

    Example:
        >>> loader = SW2010Loader()
        >>> gdp = loader.load(start="1990-01-01", end="2019-12-31")
        >>> loader.print_summary(gdp)
    """

    def __init__(self, data_path: Optional[str] = None):
        """
        Initialize loader.

        Args:
            data_path: Optional path to GDP data file.
        """
        self.data_path = data_path

    def load(
        self,
        start: Optional[str] = None,
        end: Optional[str] = None,
        real: bool = True,
        log: bool = True,
        components: bool = False,
    ) -> pd.DataFrame:
        """Load monthly GDP data."""
        return load_monthly_gdp(
            start=start,
            end=end,
            real=real,
            log=log,
            components=components,
            data_path=self.data_path,
        )

    def load_growth(
        self,
        start: Optional[str] = None,
        end: Optional[str] = None,
        annualized: bool = True,
    ) -> pd.Series:
        """Load monthly GDP growth rates."""
        return load_monthly_gdp_growth(
            start=start,
            end=end,
            annualized=annualized,
            data_path=self.data_path,
        )

    def get_metadata(self) -> dict:
        """Return metadata about the series."""
        return {
            "name": "Stock-Watson (2010) Monthly GDP",
            "description": "Monthly GDP interpolated from quarterly using Kalman filtering",
            "source": "Stock & Watson (2010) methodology applied to BEA/FRED data",
            "frequency": "monthly",
            "start_date": "1939-01-01",
            "end_date": "2024-12-31",
            "variables": ["GDP_real", "GDP_nominal", "PCE", "I_NS", "I_ES", "I_RS", "I_chPI", "X", "IM", "G"],
        }

    def print_summary(self, data: pd.DataFrame) -> None:
        """Print summary statistics."""
        print("\n" + "=" * 55)
        print("Stock-Watson (2010) Monthly GDP")
        print("=" * 55)
        print(f"Observations: {len(data)}")
        print(f"Date range: {data.index.min():%Y-%m} to {data.index.max():%Y-%m}")
        print("-" * 55)

        if "gdp" in data.columns:
            gdp = data["gdp"]
            print(f"Mean:      {gdp.mean():.4f}")
            print(f"Std Dev:   {gdp.std():.4f}")
            print(f"Min:       {gdp.min():.4f}")
            print(f"Max:       {gdp.max():.4f}")
        print("=" * 55)
