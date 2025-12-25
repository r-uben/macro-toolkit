"""
Jarociński-Karadi (2020) Monetary Policy Shocks

High-frequency identification with sign restrictions to decompose Fed announcements
into pure monetary policy shocks and central bank information shocks.

Key insight: When Fed raises rates AND stocks rise, it's revealing good news about
the economy (information shock), not tightening policy. Sign restrictions separate these.

Data source: https://github.com/marekjarocinski/jkshocks_update_fed_202401
Paper: Jarociński & Karadi (2020), "Deconstructing Monetary Policy Surprises"
"""

from typing import Optional, Literal, List
from pathlib import Path
import pandas as pd
import numpy as np

from .base import BaseShockLoader, ShockMetadata
from .registry import register_shock


# GitHub URLs for data
JK_GITHUB_BASE = "https://raw.githubusercontent.com/marekjarocinski/jkshocks_update_fed_202401/main"
JK_EVENT_URL = f"{JK_GITHUB_BASE}/shocks_fed_jk_t.csv"
JK_MONTHLY_URL = f"{JK_GITHUB_BASE}/shocks_fed_jk_m.csv"


@register_shock("jarocinski_karadi")
class JarocinskiKaradiLoader(BaseShockLoader):
    """
    Load Jarociński-Karadi (2020) monetary policy shocks.

    The JK decomposition uses sign restrictions on HF stock and interest rate
    movements to separate:
    - Monetary policy shocks: Rates ↑ and stocks ↓ (or vice versa)
    - Information shocks: Rates and stocks move together

    Available shock types:
        - 'monetary' (default): Pure monetary policy shock (MP_median)
        - 'information': Central bank information shock (CBI_median)
        - 'total': Raw first principal component (pc1)
        - 'monetary_pm': Poor man's MP shock (alternative identification)
        - 'information_pm': Poor man's CBI shock (alternative identification)

    Example:
        >>> loader = JarocinskiKaradiLoader()
        >>> mp_shocks = loader.load(shock_type="monetary")
        >>> info_shocks = loader.load(shock_type="information")
    """

    def __init__(self, data_path: Optional[str] = None):
        """
        Initialize loader.

        Args:
            data_path: Optional local path to data file. If None, fetches from GitHub.
        """
        self.data_path = data_path

    def get_metadata(self) -> ShockMetadata:
        return ShockMetadata(
            name="Jarociński-Karadi Monetary Policy Shocks",
            short_name="JK",
            description="Sign-restricted HF shocks decomposed into monetary and information components",
            source="Jarociński & Karadi (2020)",
            url="https://github.com/marekjarocinski/jkshocks_update_fed_202401",
            paper_citation=(
                "Jarociński, M., & Karadi, P. (2020). Deconstructing monetary policy surprises—"
                "the role of information shocks. American Economic Journal: Macroeconomics, 12(2), 1-43."
            ),
            frequency="event",
            start_date="1990-01-01",
            end_date="2024-01-01",
            variables=["MP_median", "CBI_median", "pc1", "MP_pm", "CBI_pm", "SP500"],
            notes="Updated data through Jan 2024. Monthly aggregates also available.",
        )

    def get_shock_types(self) -> List[str]:
        return ["monetary", "information", "total", "monetary_pm", "information_pm"]

    def load(
        self,
        start: Optional[str] = None,
        end: Optional[str] = None,
        shock_type: Optional[str] = "monetary",
        frequency: Literal["event", "monthly"] = "event",
        **kwargs,
    ) -> pd.DataFrame:
        """
        Load JK shocks.

        Args:
            start: Start date (YYYY-MM-DD)
            end: End date (YYYY-MM-DD)
            shock_type: Type of shock to load:
                - 'monetary': MP_median (default)
                - 'information': CBI_median
                - 'total': pc1 (raw first PC)
                - 'monetary_pm': Poor man's MP
                - 'information_pm': Poor man's CBI
            frequency: 'event' for FOMC-level, 'monthly' for pre-aggregated

        Returns:
            DataFrame with shock data
        """
        # Fetch data
        if self.data_path is not None and Path(self.data_path).exists():
            df = pd.read_csv(self.data_path)
        else:
            url = JK_MONTHLY_URL if frequency == "monthly" else JK_EVENT_URL
            try:
                df = pd.read_csv(url)
                print(f"Loaded JK shocks from GitHub ({len(df)} observations)")
            except Exception as e:
                raise FileNotFoundError(
                    f"Could not fetch JK data from GitHub: {e}\n"
                    f"URL: {url}"
                )

        # Parse dates
        if frequency == "monthly":
            df["date"] = pd.to_datetime(df[["year", "month"]].assign(day=1))
            df["date"] = df["date"] + pd.offsets.MonthEnd(0)
        else:
            df["date"] = pd.to_datetime(df["start"]).dt.date
            df["date"] = pd.to_datetime(df["date"])

        # Map shock type to column
        col_mapping = {
            "monetary": "MP_median",
            "information": "CBI_median",
            "total": "pc1",
            "monetary_pm": "MP_pm",
            "information_pm": "CBI_pm",
        }

        shock_col = col_mapping.get(shock_type)
        if shock_col is None or shock_col not in df.columns:
            available = [c for c in df.columns if c not in ["year", "month", "start", "date"]]
            raise ValueError(
                f"Unknown shock_type: {shock_type}. "
                f"Available columns: {available}"
            )

        # Build output DataFrame
        # Include both 'shock' (new convention) and 'surprise' (legacy) for compatibility
        result = pd.DataFrame({
            "date": df["date"],
            "shock": df[shock_col],
            "surprise": df[shock_col],  # Legacy column name for backwards compatibility
            "mp_shock": df.get("MP_median", np.nan),
            "info_shock": df.get("CBI_median", np.nan),
            "pc1": df.get("pc1", np.nan),
            "sp500": df.get("SP500", df.get("SP500_hf", np.nan)),
        })

        result = result.set_index("date").sort_index()

        # Filter by date range
        if start:
            result = result[result.index >= start]
        if end:
            result = result[result.index <= end]

        return result
