"""Tests for high-frequency monetary policy surprises module."""

import numpy as np
import pandas as pd
import pytest
from unittest.mock import patch
from pathlib import Path

from macro_toolkit.data.surprises import (
    load_hf_surprises,
    aggregate_surprises_monthly,
    merge_surprises_with_macro,
    compute_surprise_statistics,
    print_surprise_summary,
    _generate_synthetic_surprises,
)


@pytest.fixture
def sample_surprises():
    """Create sample surprise data."""
    return load_hf_surprises(source="synthetic")


@pytest.fixture
def sample_macro_data():
    """Create sample macro data for merging."""
    np.random.seed(42)
    dates = pd.date_range("2015-01-01", periods=60, freq="ME")
    return pd.DataFrame({
        "gdp": np.cumsum(np.random.randn(60) * 0.5),
        "inflation": np.random.randn(60) * 0.2 + 2,
    }, index=dates)


class TestLoadHFSurprises:
    """Tests for load_hf_surprises function."""

    def test_load_synthetic(self):
        """Test loading synthetic surprises."""
        result = load_hf_surprises(source="synthetic")

        assert isinstance(result, pd.DataFrame)
        assert "date" in result.columns
        assert "surprise" in result.columns
        assert len(result) > 0

    def test_load_synthetic_with_dates(self):
        """Test loading synthetic with date range."""
        result = load_hf_surprises(
            source="synthetic",
            start="2016-01-01",
            end="2017-12-31",
        )

        assert len(result) > 0
        assert result["date"].min() >= pd.Timestamp("2016-01-01")
        assert result["date"].max() <= pd.Timestamp("2017-12-31")

    def test_load_auto_falls_back_to_synthetic(self):
        """Test auto source falls back to synthetic."""
        # JK data doesn't exist, should fall back to synthetic
        result = load_hf_surprises(source="auto")

        assert isinstance(result, pd.DataFrame)
        assert "surprise" in result.columns

    def test_invalid_source_raises(self):
        """Test that invalid source raises ValueError."""
        with pytest.raises(ValueError, match="Unknown source"):
            load_hf_surprises(source="invalid")

    def test_jarocinski_karadi_loads_from_github(self):
        """Test JK loads successfully from GitHub."""
        # This should work as it fetches from GitHub
        result = load_hf_surprises(source="jarocinski_karadi", start="2020-01-01", end="2020-12-31")

        assert isinstance(result, pd.DataFrame)
        assert "surprise" in result.columns
        assert len(result) > 0

    def test_load_jk_with_custom_path(self, tmp_path):
        """Test loading JK with custom path (mock event data format)."""
        # Use actual JK column format: start, pc1, MP_median, CBI_median
        df = pd.DataFrame({
            "start": ["2020-01-29 14:00:00", "2020-03-03 14:00:00", "2020-03-15 14:00:00"],
            "pc1": [-0.05, -0.50, -1.00],
            "MP_median": [-0.03, -0.30, -0.80],
            "CBI_median": [-0.02, -0.20, -0.20],
            "SP500": [0.01, -0.02, -0.03],
        })
        csv_path = tmp_path / "jk_shocks.csv"
        df.to_csv(csv_path, index=False)

        result = load_hf_surprises(
            source="jarocinski_karadi",
            data_path=str(csv_path),
        )

        assert len(result) == 3
        assert "surprise" in result.columns

    def test_load_jk_different_types(self, tmp_path):
        """Test loading different surprise types."""
        # Use actual JK column format
        df = pd.DataFrame({
            "start": ["2020-01-29 14:00:00", "2020-03-03 14:00:00"],
            "pc1": [-0.05, -0.50],
            "MP_median": [-0.03, -0.30],
            "CBI_median": [-0.02, -0.20],
            "SP500": [0.01, -0.02],
        })
        csv_path = tmp_path / "jk_shocks.csv"
        df.to_csv(csv_path, index=False)

        # Test monetary type (MP_median)
        result_mp = load_hf_surprises(
            source="jarocinski_karadi",
            data_path=str(csv_path),
            surprise_type="monetary",
        )
        assert result_mp["surprise"].iloc[0] == pytest.approx(-0.03, abs=0.001)

        # Test information type (CBI_median)
        result_info = load_hf_surprises(
            source="jarocinski_karadi",
            data_path=str(csv_path),
            surprise_type="information",
        )
        assert result_info["surprise"].iloc[0] == pytest.approx(-0.02, abs=0.001)


class TestGenerateSyntheticSurprises:
    """Tests for _generate_synthetic_surprises function."""

    def test_generate_basic(self):
        """Test basic synthetic generation."""
        result = _generate_synthetic_surprises()

        assert isinstance(result, pd.DataFrame)
        assert "date" in result.columns
        assert "surprise" in result.columns

    def test_generate_with_date_range(self):
        """Test with specific date range."""
        result = _generate_synthetic_surprises(
            start="2018-01-01",
            end="2019-12-31",
        )

        assert len(result) > 0

    def test_generate_reproducible(self):
        """Test reproducibility with seed."""
        result1 = _generate_synthetic_surprises(seed=123)
        result2 = _generate_synthetic_surprises(seed=123)

        pd.testing.assert_frame_equal(result1, result2)

    def test_generate_mean_near_zero(self):
        """Test that mean is approximately zero."""
        result = _generate_synthetic_surprises()

        # Mean should be close to zero (efficiency property)
        assert abs(result["surprise"].mean()) < 1.0


class TestAggregateSurprisesMonthly:
    """Tests for aggregate_surprises_monthly function."""

    def test_aggregate_sum(self, sample_surprises):
        """Test sum aggregation."""
        result = aggregate_surprises_monthly(sample_surprises, method="sum")

        assert isinstance(result, pd.Series)
        assert result.name == "hf_surprise"
        assert isinstance(result.index, pd.DatetimeIndex)

    def test_aggregate_last(self, sample_surprises):
        """Test last aggregation."""
        result = aggregate_surprises_monthly(sample_surprises, method="last")

        assert isinstance(result, pd.Series)

    def test_aggregate_mean(self, sample_surprises):
        """Test mean aggregation."""
        result = aggregate_surprises_monthly(sample_surprises, method="mean")

        assert isinstance(result, pd.Series)

    def test_invalid_method_raises(self, sample_surprises):
        """Test that invalid method raises ValueError."""
        with pytest.raises(ValueError, match="Unknown method"):
            aggregate_surprises_monthly(sample_surprises, method="invalid")

    def test_fill_value(self, sample_surprises):
        """Test that missing months are filled."""
        result = aggregate_surprises_monthly(sample_surprises, fill_value=0.0)

        # Some months should have fill value
        assert 0.0 in result.values

    def test_custom_columns(self):
        """Test with custom column names."""
        df = pd.DataFrame({
            "announcement_date": pd.date_range("2020-01-01", periods=5, freq="2ME"),
            "mp_surprise": [5.0, -5.0, 10.0, -10.0, 5.0],
        })

        result = aggregate_surprises_monthly(
            df, date_col="announcement_date", surprise_col="mp_surprise"
        )

        assert isinstance(result, pd.Series)


class TestMergeSurprisesWithMacro:
    """Tests for merge_surprises_with_macro function."""

    def test_merge_basic(self, sample_surprises, sample_macro_data):
        """Test basic merge."""
        result = merge_surprises_with_macro(sample_surprises, sample_macro_data)

        assert "hf_surprise" in result.columns
        assert len(result) == len(sample_macro_data)

    def test_merge_custom_name(self, sample_surprises, sample_macro_data):
        """Test merge with custom column name."""
        result = merge_surprises_with_macro(
            sample_surprises,
            sample_macro_data,
            surprise_col_name="ff_surprise",
        )

        assert "ff_surprise" in result.columns

    def test_merge_fills_missing(self, sample_surprises, sample_macro_data):
        """Test that missing months are filled with zeros."""
        result = merge_surprises_with_macro(sample_surprises, sample_macro_data)

        # Non-FOMC months should have 0
        assert (result["hf_surprise"] == 0).any()

    def test_merge_preserves_macro_data(self, sample_surprises, sample_macro_data):
        """Test that original macro data is preserved."""
        result = merge_surprises_with_macro(sample_surprises, sample_macro_data)

        assert "gdp" in result.columns
        assert "inflation" in result.columns
        pd.testing.assert_series_equal(result["gdp"], sample_macro_data["gdp"])


class TestComputeSurpriseStatistics:
    """Tests for compute_surprise_statistics function."""

    def test_statistics_basic(self, sample_surprises):
        """Test basic statistics computation."""
        stats = compute_surprise_statistics(sample_surprises)

        assert isinstance(stats, dict)
        assert "n_meetings" in stats
        assert "mean_bp" in stats
        assert "std_bp" in stats
        assert "min_bp" in stats
        assert "max_bp" in stats
        assert "skewness" in stats
        assert "kurtosis" in stats
        assert "n_positive" in stats
        assert "n_negative" in stats

    def test_statistics_values(self, sample_surprises):
        """Test statistics values are reasonable."""
        stats = compute_surprise_statistics(sample_surprises)

        assert stats["n_meetings"] == len(sample_surprises)
        assert stats["n_positive"] + stats["n_negative"] + stats["n_zero"] == stats["n_meetings"]


class TestPrintSurpriseSummary:
    """Tests for print_surprise_summary function."""

    def test_print_summary(self, sample_surprises, capsys):
        """Test summary printing."""
        print_surprise_summary(sample_surprises)

        captured = capsys.readouterr()
        assert "High-Frequency Monetary Policy Surprises" in captured.out
        assert "Mean:" in captured.out
        assert "Std Dev:" in captured.out
        assert "bp" in captured.out
