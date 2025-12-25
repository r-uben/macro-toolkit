"""
Kilian (2009) Oil Supply Shocks

Structural VAR identification of oil market shocks using sign restrictions.
Decomposes oil price changes into:
- Oil supply shocks (production disruptions)
- Aggregate demand shocks (global economic activity)
- Oil-specific demand shocks (precautionary demand)

Data source: https://sites.google.com/site/lkilian2019/research/data-sets
Paper: Kilian (2009), "Not All Oil Price Shocks Are Alike"
"""

from typing import Optional, List
from pathlib import Path
import pandas as pd
import numpy as np

from .base import BaseShockLoader, ShockMetadata
from .registry import register_shock


@register_shock("kilian_oil")
class KilianOilLoader(BaseShockLoader):
    """
    Load Kilian (2009) oil supply shocks.

    The Kilian decomposition identifies three structural shocks:
    1. Oil supply shock: Exogenous disruptions to oil production
    2. Aggregate demand shock: Global economic activity driving oil demand
    3. Oil-specific demand shock: Precautionary/speculative demand

    Key insight: Not all oil price increases are alike. Supply disruptions
    have different macro effects than demand-driven price increases.

    Note: Data must be downloaded from Kilian's website.

    Example:
        >>> loader = KilianOilLoader(data_path="path/to/oil_shocks.xlsx")
        >>> supply_shocks = loader.load(shock_type="supply")
    """

    KILIAN_URL = "https://sites.google.com/site/lkilian2019/research/data-sets"

    def __init__(self, data_path: Optional[str] = None):
        """
        Initialize loader.

        Args:
            data_path: Path to data file. Must be downloaded from Kilian's website.
        """
        self.data_path = data_path

    def get_metadata(self) -> ShockMetadata:
        return ShockMetadata(
            name="Kilian Oil Supply Shocks",
            short_name="Kilian",
            description="SVAR-identified oil market shocks (supply, demand, speculative)",
            source="Kilian (2009)",
            url=self.KILIAN_URL,
            paper_citation=(
                "Kilian, L. (2009). Not all oil price shocks are alike: Disentangling demand "
                "and supply shocks in the crude oil market. American Economic Review, 99(3), 1053-1069."
            ),
            frequency="monthly",
            start_date="1973-01-01",
            end_date="2023-12-01",
            variables=["supply_shock", "demand_shock", "speculative_shock"],
            notes="Sign-restricted SVAR. Updated series available from Kilian's website.",
        )

    def get_shock_types(self) -> List[str]:
        return ["supply", "demand", "speculative"]

    def load(
        self,
        start: Optional[str] = None,
        end: Optional[str] = None,
        shock_type: Optional[str] = "supply",
        **kwargs,
    ) -> pd.DataFrame:
        """
        Load Kilian oil shocks.

        Args:
            start: Start date (YYYY-MM-DD)
            end: End date (YYYY-MM-DD)
            shock_type: Type of shock:
                - 'supply': Oil supply disruption (default)
                - 'demand': Aggregate demand shock
                - 'speculative': Oil-specific demand shock

        Returns:
            DataFrame with shock data
        """
        if self.data_path is None:
            raise FileNotFoundError(
                f"Kilian oil shocks require download from:\n"
                f"{self.KILIAN_URL}\n\n"
                f"After downloading, initialize with:\n"
                f"  loader = KilianOilLoader(data_path='path/to/data.xlsx')"
            )

        path = Path(self.data_path)
        if not path.exists():
            raise FileNotFoundError(f"Data file not found: {self.data_path}")

        # Load data
        if path.suffix in [".xlsx", ".xls"]:
            df = pd.read_excel(path)
        else:
            df = pd.read_csv(path)

        # Parse dates
        date_cols = ["date", "Date", "DATE", "month", "period"]
        date_col = None
        for col in date_cols:
            if col in df.columns:
                date_col = col
                break

        if date_col is None:
            # Try to construct from year/month columns
            if "year" in df.columns and "month" in df.columns:
                df["date"] = pd.to_datetime(df[["year", "month"]].assign(day=1))
            else:
                raise ValueError(f"Could not find date column. Columns: {df.columns.tolist()}")
        else:
            df["date"] = pd.to_datetime(df[date_col])

        # Map shock types to likely column names
        col_mapping = {
            "supply": ["supply_shock", "oil_supply", "eps_s", "shock1"],
            "demand": ["demand_shock", "agg_demand", "eps_d", "shock2"],
            "speculative": ["speculative_shock", "oil_demand", "eps_osd", "shock3"],
        }

        shock_col = None
        if shock_type in col_mapping:
            for possible_col in col_mapping[shock_type]:
                if possible_col in df.columns:
                    shock_col = possible_col
                    break

        if shock_col is None:
            raise ValueError(
                f"Could not find column for shock_type='{shock_type}'. "
                f"Available columns: {df.columns.tolist()}"
            )

        # Build output
        result = pd.DataFrame({
            "date": df["date"],
            "shock": df[shock_col],
        })

        # Add all shock types if available
        for stype, possible_cols in col_mapping.items():
            for col in possible_cols:
                if col in df.columns:
                    result[f"{stype}_shock"] = df[col]
                    break

        result = result.set_index("date").sort_index()

        # Filter by date range
        if start:
            result = result[result.index >= start]
        if end:
            result = result[result.index <= end]

        return result
