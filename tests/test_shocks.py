"""Tests for the shocks module (unified shock library)."""

import numpy as np
import pandas as pd
import pytest
from unittest.mock import patch, MagicMock

from macro_toolkit.data.shocks import (
    BaseShockLoader,
    ShockMetadata,
    load_shock,
    get_loader,
    list_available,
    get_all_metadata,
    print_available_shocks,
    register_shock,
    JarocinskiKaradiLoader,
    BauerSwansonLoader,
    RomerRomerLoader,
    NakamuraSteinssonLoader,
    MirandaAgrippinoRiccoLoader,
    KilianOilLoader,
)


class TestShockRegistry:
    """Tests for shock registry functions."""

    def test_list_available(self):
        """Test listing available shocks."""
        available = list_available()

        assert isinstance(available, list)
        assert len(available) >= 6
        assert "jarocinski_karadi" in available
        assert "bauer_swanson" in available
        assert "romer_romer" in available
        assert "nakamura_steinsson" in available
        assert "miranda_agrippino_ricco" in available
        assert "kilian_oil" in available

    def test_get_loader(self):
        """Test getting loader by name."""
        loader = get_loader("jarocinski_karadi")

        assert isinstance(loader, JarocinskiKaradiLoader)

    def test_get_loader_invalid_raises(self):
        """Test that invalid loader name raises ValueError."""
        with pytest.raises(ValueError, match="Unknown shock loader"):
            get_loader("invalid_loader")

    def test_get_all_metadata(self):
        """Test getting all metadata."""
        metadata = get_all_metadata()

        assert isinstance(metadata, dict)
        assert len(metadata) >= 1
        # Check that metadata values are ShockMetadata instances
        for name, meta in metadata.items():
            assert isinstance(meta, ShockMetadata)

    def test_print_available_shocks(self, capsys):
        """Test printing available shocks."""
        print_available_shocks()

        captured = capsys.readouterr()
        assert "Available Shock Series" in captured.out
        assert "jarocinski_karadi" in captured.out


class TestJarocinskiKaradiLoader:
    """Tests for Jarociński-Karadi loader."""

    def test_get_metadata(self):
        """Test metadata retrieval."""
        loader = JarocinskiKaradiLoader()
        meta = loader.get_metadata()

        assert meta.name == "Jarociński-Karadi Monetary Policy Shocks"
        assert meta.short_name == "JK"
        assert meta.frequency == "event"
        assert "MP_median" in meta.variables

    def test_get_shock_types(self):
        """Test available shock types."""
        loader = JarocinskiKaradiLoader()
        types = loader.get_shock_types()

        assert "monetary" in types
        assert "information" in types
        assert "total" in types

    def test_load_from_github(self):
        """Test loading from GitHub (integration test)."""
        loader = JarocinskiKaradiLoader()
        result = loader.load(start="2020-01-01", end="2020-12-31", shock_type="monetary")

        assert isinstance(result, pd.DataFrame)
        assert "shock" in result.columns
        assert len(result) > 0

    def test_load_monthly_frequency(self):
        """Test loading monthly aggregated data."""
        loader = JarocinskiKaradiLoader()
        result = loader.load(
            start="2020-01-01",
            end="2020-12-31",
            shock_type="monetary",
            frequency="monthly",
        )

        assert isinstance(result, pd.DataFrame)
        assert len(result) >= 10  # Should have ~12 months

    def test_load_with_custom_path(self, tmp_path):
        """Test loading from custom path."""
        # Create mock data file
        df = pd.DataFrame({
            "start": ["2020-01-29 14:00:00", "2020-03-03 14:00:00"],
            "pc1": [-0.05, -0.50],
            "MP_median": [-0.03, -0.30],
            "CBI_median": [-0.02, -0.20],
            "SP500": [0.01, -0.02],
        })
        csv_path = tmp_path / "jk_shocks.csv"
        df.to_csv(csv_path, index=False)

        loader = JarocinskiKaradiLoader(data_path=str(csv_path))
        result = loader.load(shock_type="monetary")

        assert len(result) == 2
        assert result["shock"].iloc[0] == pytest.approx(-0.03, abs=0.001)

    def test_print_summary(self, capsys):
        """Test printing summary."""
        loader = JarocinskiKaradiLoader()
        result = loader.load(start="2020-01-01", end="2020-12-31", shock_type="monetary")
        loader.print_summary(result)

        captured = capsys.readouterr()
        assert "Jarociński-Karadi" in captured.out
        assert "Mean:" in captured.out


class TestRomerRomerLoader:
    """Tests for Romer-Romer loader."""

    def test_get_metadata(self):
        """Test metadata retrieval."""
        loader = RomerRomerLoader()
        meta = loader.get_metadata()

        assert meta.name == "Romer-Romer Narrative Monetary Policy Shocks"
        assert meta.short_name == "RR"
        assert meta.frequency == "event"  # FOMC meeting-level, not monthly

    def test_load_with_default_path(self):
        """Test loading with default data path (data/shocks/romer_romer/)."""
        loader = RomerRomerLoader()
        # Should work if default data file exists, otherwise skip
        try:
            result = loader.load()
            assert len(result) > 0
            assert "shock" in result.columns
        except FileNotFoundError:
            pytest.skip("Default RR data not available")

    def test_load_with_csv_path(self, tmp_path):
        """Test loading from CSV file."""
        # Create mock data matching actual RR data structure
        # MTGDATE format: MMDDYY (e.g., 30469 = March 4, 1969)
        df = pd.DataFrame({
            "MTGDATE": [30469, 40169, 50169, 62569, 72969, 81969, 93069, 102869, 121669,
                        12070, 21070, 31870],  # 1969-1970 meeting dates
            "DTARG": np.random.randn(12) * 0.25,
            "RESID": np.random.randn(12) * 0.5,
            "RESIDF": np.random.randn(12) * 0.5,
        })
        csv_path = tmp_path / "rr_shocks.csv"
        df.to_csv(csv_path, index=False)

        loader = RomerRomerLoader(data_path=str(csv_path))
        result = loader.load()

        assert len(result) == 12
        assert "shock" in result.columns
        assert "resid" in result.columns


class TestNakamuraSteinssonLoader:
    """Tests for Nakamura-Steinsson loader."""

    def test_get_metadata(self):
        """Test metadata retrieval."""
        loader = NakamuraSteinssonLoader()
        meta = loader.get_metadata()

        assert meta.name == "Nakamura-Steinsson Policy News Shocks"
        assert meta.short_name == "NS"

    def test_get_shock_types(self):
        """Test available shock types."""
        loader = NakamuraSteinssonLoader()
        types = loader.get_shock_types()

        assert "policy_news" in types
        assert "target" in types
        assert "path" in types

    def test_load_with_default_path(self):
        """Test loading with default data path (data/shocks/nakamura_steinsson/)."""
        loader = NakamuraSteinssonLoader()
        # Should work if default data file exists, otherwise skip
        try:
            result = loader.load()
            assert len(result) > 0
            assert "shock" in result.columns
        except FileNotFoundError:
            pytest.skip("Default NS data not available")


class TestKilianOilLoader:
    """Tests for Kilian oil shocks loader."""

    def test_get_metadata(self):
        """Test metadata retrieval."""
        loader = KilianOilLoader()
        meta = loader.get_metadata()

        assert meta.name == "Kilian Oil Supply Shocks"
        assert meta.short_name == "Kilian"
        assert meta.frequency == "monthly"

    def test_get_shock_types(self):
        """Test available shock types."""
        loader = KilianOilLoader()
        types = loader.get_shock_types()

        assert "supply" in types
        assert "demand" in types
        assert "speculative" in types

    def test_load_without_path_raises(self):
        """Test that loading without path raises FileNotFoundError."""
        loader = KilianOilLoader()

        with pytest.raises(FileNotFoundError, match="Kilian"):
            loader.load()


class TestBaseShockLoader:
    """Tests for base loader functionality."""

    def test_aggregate_monthly_sum(self):
        """Test monthly aggregation with sum method."""
        # Create event-level data
        df = pd.DataFrame({
            "date": pd.to_datetime(["2020-01-15", "2020-01-29", "2020-02-15", "2020-03-15"]),
            "shock": [0.1, -0.2, 0.3, -0.1],
        })

        loader = JarocinskiKaradiLoader()
        result = loader.aggregate_monthly(df, method="sum")

        assert isinstance(result, pd.Series)
        # January should sum to 0.1 + (-0.2) = -0.1
        jan_value = result[result.index.month == 1].values[0]
        assert jan_value == pytest.approx(-0.1, abs=0.01)

    def test_aggregate_monthly_mean(self):
        """Test monthly aggregation with mean method."""
        df = pd.DataFrame({
            "date": pd.to_datetime(["2020-01-15", "2020-01-29"]),
            "shock": [0.2, 0.4],
        })

        loader = JarocinskiKaradiLoader()
        result = loader.aggregate_monthly(df, method="mean")

        # January mean should be 0.3
        jan_value = result[result.index.month == 1].values[0]
        assert jan_value == pytest.approx(0.3, abs=0.01)

    def test_compute_statistics(self):
        """Test statistics computation."""
        df = pd.DataFrame({
            "shock": np.random.randn(100) * 0.1,
        })

        loader = JarocinskiKaradiLoader()
        stats = loader.compute_statistics(df)

        assert "n_observations" in stats
        assert "mean" in stats
        assert "std" in stats
        assert "skewness" in stats
        assert "kurtosis" in stats
        assert stats["n_observations"] == 100


class TestLoadShockConvenienceFunction:
    """Tests for load_shock convenience function."""

    def test_load_shock_jk(self):
        """Test loading JK shocks via convenience function."""
        result = load_shock(
            "jarocinski_karadi",
            start="2020-01-01",
            end="2020-12-31",
            shock_type="monetary",
        )

        assert isinstance(result, pd.DataFrame)
        assert "shock" in result.columns

    def test_load_shock_invalid_raises(self):
        """Test that invalid name raises ValueError."""
        with pytest.raises(ValueError, match="Unknown shock loader"):
            load_shock("invalid_name")
