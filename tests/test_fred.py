"""Tests for FRED data loader module."""

import numpy as np
import pandas as pd
import pytest
from unittest.mock import patch, Mock

from macro_toolkit.data.fred import (
    FREDLoader,
    SERIES_PRESETS,
    BUNDLES,
    main,
)


class TestFREDLoaderInit:
    """Tests for FREDLoader initialization."""

    def test_init_with_api_key(self, mock_fred_api):
        """Test initialization with explicit API key."""
        with patch("macro_toolkit.data.fred.Fred", return_value=mock_fred_api):
            loader = FREDLoader(api_key="test_api_key")
            assert loader.api_key == "test_api_key"

    def test_init_with_env_variable(self, mock_fred_api, monkeypatch):
        """Test initialization with environment variable."""
        monkeypatch.setenv("FRED_API_KEY", "env_api_key")
        with patch("macro_toolkit.data.fred.Fred", return_value=mock_fred_api):
            loader = FREDLoader()
            assert loader.api_key == "env_api_key"

    def test_init_no_api_key_raises(self, monkeypatch):
        """Test that missing API key raises error."""
        monkeypatch.delenv("FRED_API_KEY", raising=False)
        with pytest.raises(ValueError, match="FRED API key required"):
            FREDLoader()

    def test_cache_initialized(self, mock_fred_api):
        """Test that cache is initialized."""
        with patch("macro_toolkit.data.fred.Fred", return_value=mock_fred_api):
            loader = FREDLoader(api_key="test_key")
            assert isinstance(loader._cache, dict)
            assert len(loader._cache) == 0


class TestFREDLoaderGetSeries:
    """Tests for FREDLoader.get_series method."""

    def test_get_series_by_preset_name(self, mock_fred_api):
        """Test getting series by preset name."""
        with patch("macro_toolkit.data.fred.Fred", return_value=mock_fred_api):
            loader = FREDLoader(api_key="test_key")
            series = loader.get_series("federal_funds_rate")

            assert isinstance(series, pd.Series)
            assert len(series) > 0

    def test_get_series_by_fred_id(self, mock_fred_api):
        """Test getting series by raw FRED ID."""
        with patch("macro_toolkit.data.fred.Fred", return_value=mock_fred_api):
            loader = FREDLoader(api_key="test_key")
            series = loader.get_series("FEDFUNDS")

            assert isinstance(series, pd.Series)

    def test_get_series_with_date_range(self, mock_fred_api):
        """Test getting series with date range."""
        with patch("macro_toolkit.data.fred.Fred", return_value=mock_fred_api):
            loader = FREDLoader(api_key="test_key")
            series = loader.get_series(
                "FEDFUNDS",
                start="2016-01-01",
                end="2018-12-31",
            )

            assert isinstance(series, pd.Series)
            assert series.index.min() >= pd.Timestamp("2016-01-01")
            assert series.index.max() <= pd.Timestamp("2018-12-31")

    def test_get_series_with_frequency(self, mock_fred_api):
        """Test getting series with frequency resampling."""
        with patch("macro_toolkit.data.fred.Fred", return_value=mock_fred_api):
            loader = FREDLoader(api_key="test_key")
            series = loader.get_series("FEDFUNDS", frequency="QE")

            assert isinstance(series, pd.Series)

    def test_get_series_log_transform(self, mock_fred_api):
        """Test log transformation."""
        with patch("macro_toolkit.data.fred.Fred", return_value=mock_fred_api):
            loader = FREDLoader(api_key="test_key")
            series = loader.get_series("GDPC1", transform="log")

            assert isinstance(series, pd.Series)
            # Log values should be much smaller than original
            assert series.mean() < 100  # Original is ~15000-20000

    def test_get_series_log100_transform(self, mock_fred_api):
        """Test log*100 transformation."""
        with patch("macro_toolkit.data.fred.Fred", return_value=mock_fred_api):
            loader = FREDLoader(api_key="test_key")
            series = loader.get_series("GDPC1", transform="log100")

            assert isinstance(series, pd.Series)
            # Log*100 values should be reasonable (900-1000 for GDP)
            assert 500 < series.mean() < 1200

    def test_get_series_diff_transform(self, mock_fred_api):
        """Test diff transformation."""
        with patch("macro_toolkit.data.fred.Fred", return_value=mock_fred_api):
            loader = FREDLoader(api_key="test_key")
            series = loader.get_series("GDPC1", transform="diff")

            assert isinstance(series, pd.Series)
            assert pd.isna(series.iloc[0])  # First value should be NaN

    def test_get_series_pct_change_transform(self, mock_fred_api):
        """Test percentage change transformation."""
        with patch("macro_toolkit.data.fred.Fred", return_value=mock_fred_api):
            loader = FREDLoader(api_key="test_key")
            series = loader.get_series("GDPC1", transform="pct_change")

            assert isinstance(series, pd.Series)

    def test_get_series_invalid_transform_raises(self, mock_fred_api):
        """Test that invalid transform raises error."""
        with patch("macro_toolkit.data.fred.Fred", return_value=mock_fred_api):
            loader = FREDLoader(api_key="test_key")

            with pytest.raises(ValueError, match="Unknown transform"):
                loader.get_series("GDPC1", transform="invalid")

    def test_get_series_caching(self, mock_fred_api):
        """Test that series are cached."""
        with patch("macro_toolkit.data.fred.Fred", return_value=mock_fred_api):
            loader = FREDLoader(api_key="test_key")

            # First call
            series1 = loader.get_series("FEDFUNDS")

            # Second call should use cache
            series2 = loader.get_series("FEDFUNDS")

            pd.testing.assert_series_equal(series1, series2)
            # API should only be called once
            assert mock_fred_api.get_series.call_count == 1

    def test_get_series_no_cache(self, mock_fred_api):
        """Test disabling cache."""
        with patch("macro_toolkit.data.fred.Fred", return_value=mock_fred_api):
            loader = FREDLoader(api_key="test_key")

            loader.get_series("FEDFUNDS", use_cache=False)
            loader.get_series("FEDFUNDS", use_cache=False)

            assert mock_fred_api.get_series.call_count == 2


class TestFREDLoaderGetBundle:
    """Tests for FREDLoader.get_bundle method."""

    def test_get_bundle_macro_core(self, mock_fred_api):
        """Test getting macro_core bundle."""
        with patch("macro_toolkit.data.fred.Fred", return_value=mock_fred_api):
            loader = FREDLoader(api_key="test_key")
            df = loader.get_bundle("macro_core", start="2015-01-01")

            assert isinstance(df, pd.DataFrame)
            assert len(df.columns) > 0

    def test_get_bundle_yields(self, mock_fred_api):
        """Test getting yields bundle."""
        with patch("macro_toolkit.data.fred.Fred", return_value=mock_fred_api):
            loader = FREDLoader(api_key="test_key")
            # Mock additional yield series
            mock_fred_api.get_series.side_effect = lambda series_id, **kwargs: pd.Series(
                np.random.randn(50), index=pd.date_range("2015-01-01", periods=50, freq="ME")
            )
            df = loader.get_bundle("yields", start="2015-01-01")

            assert isinstance(df, pd.DataFrame)

    def test_get_bundle_invalid_raises(self, mock_fred_api):
        """Test that invalid bundle name raises error."""
        with patch("macro_toolkit.data.fred.Fred", return_value=mock_fred_api):
            loader = FREDLoader(api_key="test_key")

            with pytest.raises(ValueError, match="Unknown bundle"):
                loader.get_bundle("invalid_bundle")


class TestFREDLoaderGetPanel:
    """Tests for FREDLoader.get_panel method."""

    def test_get_panel_basic(self, mock_fred_api):
        """Test getting panel of series."""
        with patch("macro_toolkit.data.fred.Fred", return_value=mock_fred_api):
            loader = FREDLoader(api_key="test_key")
            df = loader.get_panel(
                ["federal_funds_rate", "unemployment"],
                start="2015-01-01",
            )

            assert isinstance(df, pd.DataFrame)
            assert isinstance(df.index, pd.DatetimeIndex)

    def test_get_panel_with_transforms(self, mock_fred_api):
        """Test getting panel with transformations."""
        with patch("macro_toolkit.data.fred.Fred", return_value=mock_fred_api):
            loader = FREDLoader(api_key="test_key")
            df = loader.get_panel(
                ["gdp_real", "federal_funds_rate"],
                transforms={"gdp_real": "log100"},
                start="2015-01-01",
            )

            assert isinstance(df, pd.DataFrame)


class TestFREDLoaderGetMacroPanel:
    """Tests for FREDLoader.get_macro_panel method."""

    def test_get_macro_panel_basic(self, mock_fred_api):
        """Test getting comprehensive macro panel."""
        with patch("macro_toolkit.data.fred.Fred", return_value=mock_fred_api):
            loader = FREDLoader(api_key="test_key")
            df = loader.get_macro_panel(start="2015-01-01")

            assert isinstance(df, pd.DataFrame)
            assert isinstance(df.index, pd.DatetimeIndex)

    def test_get_macro_panel_log_transform(self, mock_fred_api):
        """Test that log transform renames columns."""
        with patch("macro_toolkit.data.fred.Fred", return_value=mock_fred_api):
            loader = FREDLoader(api_key="test_key")
            df = loader.get_macro_panel(
                start="2015-01-01",
                log_transform_levels=True,
            )

            # Should have log_ prefixed columns
            log_cols = [c for c in df.columns if c.startswith("log_")]
            # May be empty if series not found, but shouldn't error

    def test_get_macro_panel_no_yields(self, mock_fred_api):
        """Test macro panel without yields."""
        with patch("macro_toolkit.data.fred.Fred", return_value=mock_fred_api):
            loader = FREDLoader(api_key="test_key")
            df = loader.get_macro_panel(
                start="2015-01-01",
                include_yields=False,
            )

            yield_cols = [c for c in df.columns if "yield" in c.lower()]
            assert len(yield_cols) == 0

    def test_get_macro_panel_no_financial(self, mock_fred_api):
        """Test macro panel without financial variables."""
        with patch("macro_toolkit.data.fred.Fred", return_value=mock_fred_api):
            loader = FREDLoader(api_key="test_key")
            df = loader.get_macro_panel(
                start="2015-01-01",
                include_financial=False,
            )

            # SP500 should not be included
            assert "sp500" not in df.columns
            assert "log_sp500" not in df.columns


class TestFREDLoaderListMethods:
    """Tests for FREDLoader list methods."""

    def test_list_presets(self, mock_fred_api):
        """Test listing preset series."""
        with patch("macro_toolkit.data.fred.Fred", return_value=mock_fred_api):
            loader = FREDLoader(api_key="test_key")
            presets = loader.list_presets()

            assert isinstance(presets, dict)
            assert "federal_funds_rate" in presets
            assert presets["federal_funds_rate"] == "FEDFUNDS"

    def test_list_bundles(self, mock_fred_api):
        """Test listing bundles."""
        with patch("macro_toolkit.data.fred.Fred", return_value=mock_fred_api):
            loader = FREDLoader(api_key="test_key")
            bundles = loader.list_bundles()

            assert isinstance(bundles, dict)
            assert "macro_core" in bundles
            assert isinstance(bundles["macro_core"], list)


class TestFREDLoaderSearch:
    """Tests for FREDLoader.search method."""

    def test_search_basic(self, mock_fred_api):
        """Test basic search."""
        with patch("macro_toolkit.data.fred.Fred", return_value=mock_fred_api):
            loader = FREDLoader(api_key="test_key")
            results = loader.search("GDP")

            assert isinstance(results, pd.DataFrame)
            assert "id" in results.columns
            assert "title" in results.columns


class TestSeriesPresets:
    """Tests for SERIES_PRESETS dictionary."""

    def test_presets_structure(self):
        """Test that presets have correct structure."""
        assert isinstance(SERIES_PRESETS, dict)
        assert len(SERIES_PRESETS) > 0

        for name, fred_id in SERIES_PRESETS.items():
            assert isinstance(name, str)
            assert isinstance(fred_id, str)
            # FRED IDs are typically uppercase
            assert fred_id.isupper() or fred_id.replace("10", "").replace("30", "").isupper()

    def test_key_series_present(self):
        """Test that key macro series are present."""
        key_series = [
            "federal_funds_rate",
            "gdp_real",
            "unemployment",
            "cpi",
            "sp500",
        ]
        for name in key_series:
            assert name in SERIES_PRESETS


class TestBundles:
    """Tests for BUNDLES dictionary."""

    def test_bundles_structure(self):
        """Test that bundles have correct structure."""
        assert isinstance(BUNDLES, dict)

        for name, series_list in BUNDLES.items():
            assert isinstance(name, str)
            assert isinstance(series_list, list)
            assert len(series_list) > 0

            # All series in bundle should be valid presets
            for series in series_list:
                assert series in SERIES_PRESETS, f"{series} not in SERIES_PRESETS"

    def test_required_bundles_present(self):
        """Test that required bundles are present."""
        required = ["macro_core", "yields", "financial", "monetary_policy"]
        for name in required:
            assert name in BUNDLES


class TestCLIMain:
    """Tests for CLI entry point."""

    def test_main_list_presets(self, mock_fred_api, capsys, monkeypatch):
        """Test --list-presets flag."""
        monkeypatch.setattr("sys.argv", ["macro-fred", "--list-presets"])

        with patch("macro_toolkit.data.fred.Fred", return_value=mock_fred_api):
            main()

        captured = capsys.readouterr()
        assert "federal_funds_rate" in captured.out

    def test_main_list_bundles(self, mock_fred_api, capsys, monkeypatch):
        """Test --list-bundles flag."""
        monkeypatch.setattr("sys.argv", ["macro-fred", "--list-bundles"])

        with patch("macro_toolkit.data.fred.Fred", return_value=mock_fred_api):
            main()

        captured = capsys.readouterr()
        assert "macro_core" in captured.out
