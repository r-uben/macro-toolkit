"""
Miranda-Agrippino & Ricco (2021) Information-Robust Monetary Policy Shocks

Proxy SVAR identification that accounts for Fed information effects.
Uses HF surprises as external instruments while controlling for the
information channel through which Fed announcements reveal economic outlook.

Data source: https://github.com/riccardo-degasperi/info-policy-surprises
Paper: Miranda-Agrippino & Ricco (2021), "The Transmission of Monetary Policy Shocks"
"""

from typing import Optional, List
from pathlib import Path
import pandas as pd
import numpy as np

from .base import BaseShockLoader, ShockMetadata
from .registry import register_shock


# GitHub URL for data - direct link to Excel file
MAR_GITHUB_URL = "https://raw.githubusercontent.com/riccardo-degasperi/info-policy-surprises/master/ff4_instruments_shared.xlsx"


@register_shock("miranda_agrippino_ricco")
class MirandaAgrippinoRiccoLoader(BaseShockLoader):
    """
    Load Miranda-Agrippino & Ricco (2021) information-robust shocks.

    The MAR approach uses proxy SVAR with HF surprises as instruments,
    controlling for the Fed's information advantage. This addresses
    the "Fed information effect" where rate hikes may signal good news.

    Key features:
    - External instruments approach
    - Controls for information effects
    - Provides cleaner structural interpretation

    Available shock types:
        - 'monetary' (default): Pure monetary policy shock (MPS)
        - 'information': Central bank information shock (INFO)

    Data is auto-downloaded from GitHub.

    Example:
        >>> loader = MirandaAgrippinoRiccoLoader()
        >>> mp_shock = loader.load(shock_type="monetary")
        >>> info_shock = loader.load(shock_type="information")
    """

    def __init__(self, data_path: Optional[str] = None):
        """
        Initialize loader.

        Args:
            data_path: Optional local path. If None, attempts GitHub fetch.
        """
        self.data_path = data_path

    def get_metadata(self) -> ShockMetadata:
        return ShockMetadata(
            name="Miranda-Agrippino & Ricco Information-Robust Shocks",
            short_name="MAR",
            description="Proxy SVAR shocks controlling for Fed information effects",
            source="Miranda-Agrippino & Ricco (2021)",
            url="https://github.com/riccardo-degasperi/info-policy-surprises",
            paper_citation=(
                "Miranda-Agrippino, S., & Ricco, G. (2021). The transmission of monetary policy shocks. "
                "American Economic Journal: Macroeconomics, 13(3), 74-107."
            ),
            frequency="event",
            start_date="1990-01-01",
            end_date="2019-12-01",
            variables=["MPS", "INFO"],
            notes="Uses external instruments approach with information controls. Data auto-downloaded from GitHub.",
        )

    def get_shock_types(self) -> List[str]:
        return ["monetary", "information"]

    def load(
        self,
        start: Optional[str] = None,
        end: Optional[str] = None,
        shock_type: Optional[str] = "monetary",
        **kwargs,
    ) -> pd.DataFrame:
        """
        Load Miranda-Agrippino & Ricco shocks.

        Args:
            start: Start date (YYYY-MM-DD)
            end: End date (YYYY-MM-DD)
            shock_type: Type of shock:
                - 'monetary' (default): Pure monetary policy shock (MPS)
                - 'information': Central bank information shock (INFO)

        Returns:
            DataFrame with shock data
        """
        if self.data_path is not None and Path(self.data_path).exists():
            # Load local file
            path = Path(self.data_path)
            if path.suffix == ".csv":
                df = pd.read_csv(path)
            elif path.suffix in [".xlsx", ".xls"]:
                df = pd.read_excel(path)
            else:
                df = pd.read_csv(path)
        else:
            # Fetch directly from GitHub (Excel file)
            try:
                df = pd.read_excel(MAR_GITHUB_URL)
                print(f"Loaded MAR shocks from GitHub ({len(df)} observations)")
            except Exception as e:
                raise FileNotFoundError(
                    f"Could not fetch MAR data from GitHub: {e}\n"
                    f"URL: {MAR_GITHUB_URL}\n"
                    f"Please download from: https://github.com/riccardo-degasperi/info-policy-surprises\n"
                    f"Then provide data_path to the loader."
                )

        # Parse dates - the file has 'Time' column
        date_cols = ["Time", "date", "Date", "DATE", "month", "period"]
        date_col = None
        for col in date_cols:
            if col in df.columns:
                date_col = col
                break

        if date_col is None:
            raise ValueError(f"Could not find date column. Columns: {df.columns.tolist()}")

        df["date"] = pd.to_datetime(df[date_col])

        # Map shock types to columns
        # Columns in ff4_instruments_shared.xlsx: Time, MPS, INFO
        col_mapping = {
            "monetary": ["MPS", "mps", "mp_shock"],
            "information": ["INFO", "info", "cbi_shock"],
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
            "surprise": df[shock_col],  # Legacy compatibility
        })

        # Add both shock types if available
        if "MPS" in df.columns:
            result["mp_shock"] = df["MPS"]
        if "INFO" in df.columns:
            result["info_shock"] = df["INFO"]

        result = result.set_index("date").sort_index()

        # Filter by date range
        if start:
            result = result[result.index >= start]
        if end:
            result = result[result.index <= end]

        return result
