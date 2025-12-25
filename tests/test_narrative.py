"""Tests for narrative monetary policy shocks module."""

import numpy as np
import pandas as pd
import pytest
from unittest.mock import patch, MagicMock
from pathlib import Path
import tempfile
import os

from macro_toolkit.data.narrative import (
    load_narrative_shocks,
    aggregate_narrative_monthly,
    cumulate_shocks,
    merge_narrative_with_macro,
    compute_shock_statistics,
    print_shock_summary,
    _find_column,
)


@pytest.fixture
def sample_narrative_shocks():
    """Create sample narrative shock data."""
    np.random.seed(42)
    n = 50
    dates = pd.date_range("1990-01-01", periods=n, freq="6W")

    return pd.DataFrame({
        "date": dates,
        "shock": np.random.randn(n) * 0.25,
        "intended_change": np.random.randn(n) * 0.5,
    })


@pytest.fixture
def sample_macro_data():
    """Create sample macro data for merging."""
    np.random.seed(42)
    dates = pd.date_range("1990-01-01", periods=100, freq="ME")
    return pd.DataFrame({
        "gdp": np.cumsum(np.random.randn(100) * 0.5),
        "inflation": np.random.randn(100) * 0.2 + 2,
    }, index=dates)


class TestLoadNarrativeShocks:
    """Tests for load_narrative_shocks function."""

    def test_invalid_source_raises(self):
        """Test that invalid source raises ValueError."""
        with pytest.raises(ValueError, match="Unknown source"):
            load_narrative_shocks(source="invalid_source")

    def test_auto_source_loads_data(self):
        """Test auto source loads data when available."""
        # If data exists, auto source should load it successfully
        result = load_narrative_shocks(source="auto")
        assert isinstance(result, pd.DataFrame)
        assert "date" in result.columns
        assert "shock" in result.columns

    def test_romer_romer_loads_data(self):
        """Test Romer-Romer loads data when available."""
        # If data exists, should load successfully
        result = load_narrative_shocks(source="romer-romer")
        assert isinstance(result, pd.DataFrame)
        assert len(result) > 0

    def test_wieland_yang_not_found(self):
        """Test Wieland-Yang raises FileNotFoundError when not found."""
        with pytest.raises(FileNotFoundError, match="Wieland-Yang"):
            load_narrative_shocks(source="wieland-yang")

    def test_coibion_not_found(self):
        """Test Coibion raises FileNotFoundError when not found."""
        with pytest.raises(FileNotFoundError, match="Coibion"):
            load_narrative_shocks(source="coibion")

    def test_load_with_custom_path(self, tmp_path):
        """Test loading with custom data path."""
        # Create temp CSV file
        df = pd.DataFrame({
            "date": ["1990-01-15", "1990-02-15", "1990-03-15"],
            "shock": [0.1, -0.2, 0.3],
        })
        csv_path = tmp_path / "test_shocks.csv"
        df.to_csv(csv_path, index=False)

        result = load_narrative_shocks(source="romer-romer", data_path=str(csv_path))

        assert len(result) == 3
        assert "date" in result.columns
        assert "shock" in result.columns

    def test_load_with_date_filter(self, tmp_path):
        """Test loading with date filter."""
        df = pd.DataFrame({
            "date": ["1990-01-15", "1990-06-15", "1991-01-15"],
            "shock": [0.1, -0.2, 0.3],
        })
        csv_path = tmp_path / "test_shocks.csv"
        df.to_csv(csv_path, index=False)

        result = load_narrative_shocks(
            source="romer-romer",
            data_path=str(csv_path),
            start="1990-01-01",
            end="1990-12-31",
        )

        assert len(result) == 2

    def test_load_with_alternative_column_names(self, tmp_path):
        """Test loading with alternative column names."""
        df = pd.DataFrame({
            "DATE": ["1990-01-15", "1990-02-15"],
            "SHOCK": [0.1, -0.2],
        })
        csv_path = tmp_path / "test_shocks.csv"
        df.to_csv(csv_path, index=False)

        result = load_narrative_shocks(source="romer-romer", data_path=str(csv_path))

        assert len(result) == 2
        assert "date" in result.columns
        assert "shock" in result.columns


class TestFindColumn:
    """Tests for _find_column helper function."""

    def test_find_first_match(self):
        """Test finding first matching column."""
        df = pd.DataFrame({"date": [1], "DATE": [2]})
        result = _find_column(df, ["date", "DATE"])
        assert result == "date"

    def test_find_second_match(self):
        """Test finding second candidate when first not present."""
        df = pd.DataFrame({"DATE": [1], "other": [2]})
        result = _find_column(df, ["date", "DATE"])
        assert result == "DATE"

    def test_no_match_raises(self):
        """Test that no match raises ValueError."""
        df = pd.DataFrame({"col1": [1], "col2": [2]})
        with pytest.raises(ValueError, match="Could not find column"):
            _find_column(df, ["date", "DATE"])


class TestAggregateNarrativeMonthly:
    """Tests for aggregate_narrative_monthly function."""

    def test_aggregate_sum(self, sample_narrative_shocks):
        """Test sum aggregation."""
        result = aggregate_narrative_monthly(sample_narrative_shocks, method="sum")

        assert isinstance(result, pd.Series)
        assert result.name == "narrative_shock"
        assert isinstance(result.index, pd.DatetimeIndex)

    def test_aggregate_last(self, sample_narrative_shocks):
        """Test last aggregation."""
        result = aggregate_narrative_monthly(sample_narrative_shocks, method="last")

        assert isinstance(result, pd.Series)
        assert len(result) > 0

    def test_aggregate_mean(self, sample_narrative_shocks):
        """Test mean aggregation."""
        result = aggregate_narrative_monthly(sample_narrative_shocks, method="mean")

        assert isinstance(result, pd.Series)

    def test_invalid_method_raises(self, sample_narrative_shocks):
        """Test that invalid method raises ValueError."""
        with pytest.raises(ValueError, match="Unknown method"):
            aggregate_narrative_monthly(sample_narrative_shocks, method="invalid")

    def test_fill_value(self, sample_narrative_shocks):
        """Test that missing months are filled."""
        result = aggregate_narrative_monthly(
            sample_narrative_shocks, fill_value=0.0
        )

        # Some months should have fill value (no meetings)
        assert (result == 0.0).any()

    def test_custom_columns(self):
        """Test with custom column names."""
        df = pd.DataFrame({
            "meeting_date": pd.date_range("2020-01-01", periods=5, freq="2ME"),
            "mp_shock": [0.1, -0.1, 0.2, -0.2, 0.1],
        })

        result = aggregate_narrative_monthly(
            df, date_col="meeting_date", shock_col="mp_shock"
        )

        assert isinstance(result, pd.Series)


class TestCumulateShocks:
    """Tests for cumulate_shocks function."""

    def test_cumulate_basic(self, sample_narrative_shocks):
        """Test basic shock cumulation."""
        monthly = aggregate_narrative_monthly(sample_narrative_shocks)
        result = cumulate_shocks(monthly, windows=[3, 6, 12])

        assert isinstance(result, pd.DataFrame)
        assert "shock_cum3" in result.columns
        assert "shock_cum6" in result.columns
        assert "shock_cum12" in result.columns

    def test_cumulate_from_dataframe(self, sample_narrative_shocks):
        """Test cumulation from DataFrame."""
        result = cumulate_shocks(sample_narrative_shocks, shock_col="shock")

        assert isinstance(result, pd.DataFrame)

    def test_cumulate_preserves_index(self, sample_narrative_shocks):
        """Test that index is preserved."""
        monthly = aggregate_narrative_monthly(sample_narrative_shocks)
        result = cumulate_shocks(monthly)

        pd.testing.assert_index_equal(result.index, monthly.index)


class TestMergeNarrativeWithMacro:
    """Tests for merge_narrative_with_macro function."""

    def test_merge_basic(self, sample_narrative_shocks, sample_macro_data):
        """Test basic merge."""
        result = merge_narrative_with_macro(
            sample_narrative_shocks, sample_macro_data
        )

        assert "narrative_shock" in result.columns
        assert len(result) == len(sample_macro_data)

    def test_merge_custom_name(self, sample_narrative_shocks, sample_macro_data):
        """Test merge with custom column name."""
        result = merge_narrative_with_macro(
            sample_narrative_shocks,
            sample_macro_data,
            shock_col_name="rr_shock",
        )

        assert "rr_shock" in result.columns

    def test_merge_fills_missing(self, sample_narrative_shocks, sample_macro_data):
        """Test that missing months are filled with zeros."""
        result = merge_narrative_with_macro(
            sample_narrative_shocks, sample_macro_data
        )

        # Non-meeting months should have 0
        assert (result["narrative_shock"] == 0).any()


class TestComputeShockStatistics:
    """Tests for compute_shock_statistics function."""

    def test_statistics_basic(self, sample_narrative_shocks):
        """Test basic statistics computation."""
        stats = compute_shock_statistics(sample_narrative_shocks)

        assert isinstance(stats, dict)
        assert "n_meetings" in stats
        assert "mean_pp" in stats
        assert "std_pp" in stats
        assert "min_pp" in stats
        assert "max_pp" in stats
        assert "skewness" in stats
        assert "kurtosis" in stats
        assert "n_positive" in stats
        assert "n_negative" in stats
        assert "n_zero" in stats

    def test_statistics_values(self, sample_narrative_shocks):
        """Test statistics values are reasonable."""
        stats = compute_shock_statistics(sample_narrative_shocks)

        assert stats["n_meetings"] == len(sample_narrative_shocks)
        assert stats["n_positive"] + stats["n_negative"] + stats["n_zero"] == stats["n_meetings"]


class TestPrintShockSummary:
    """Tests for print_shock_summary function."""

    def test_print_summary(self, sample_narrative_shocks, capsys):
        """Test summary printing."""
        print_shock_summary(sample_narrative_shocks)

        captured = capsys.readouterr()
        assert "Narrative Monetary Policy Shocks" in captured.out
        assert "Mean:" in captured.out
        assert "Std Dev:" in captured.out
