"""Tests for data transformation functions."""

import numpy as np
import pandas as pd
import pytest

from macro_toolkit.data.transforms import (
    log_transform,
    hp_filter,
    diff,
    cumsum,
    pct_change,
    annualize,
    standardize,
    normalize_to_target,
    interpolate_quarterly_to_monthly,
    align_to_end_of_month,
)


@pytest.fixture
def sample_series():
    """Create sample time series for testing."""
    np.random.seed(42)
    n = 100
    dates = pd.date_range("2000-01-01", periods=n, freq="ME")
    values = np.cumsum(np.random.randn(n)) + 100
    return pd.Series(values, index=dates, name="test_series")


@pytest.fixture
def quarterly_series():
    """Create quarterly time series for testing."""
    np.random.seed(42)
    n = 40
    dates = pd.date_range("2010-01-01", periods=n, freq="QE")
    values = np.cumsum(np.random.randn(n)) + 100
    return pd.Series(values, index=dates, name="quarterly_series")


class TestLogTransform:
    """Tests for log_transform function."""

    def test_log_transform_basic(self, sample_series):
        """Test basic log transformation."""
        result = log_transform(sample_series, scale=1.0)

        assert isinstance(result, pd.Series)
        assert len(result) == len(sample_series)
        # Log should compress the range
        assert result.std() < sample_series.std()

    def test_log_transform_scale_100(self, sample_series):
        """Test log*100 transformation (standard macro convention)."""
        result = log_transform(sample_series, scale=100.0)

        # Values should be around 400-500 for input around 100
        assert 400 < result.mean() < 600

    def test_log_transform_preserves_index(self, sample_series):
        """Test that index is preserved."""
        result = log_transform(sample_series)
        pd.testing.assert_index_equal(result.index, sample_series.index)

    def test_log_transform_handles_zeros(self):
        """Test handling of zeros with handle_zeros=True."""
        series = pd.Series([1, 0, 2, -1, 3])
        result = log_transform(series, handle_zeros=True)

        assert pd.isna(result.iloc[1])  # Zero should become NaN
        assert pd.isna(result.iloc[3])  # Negative should become NaN
        assert not pd.isna(result.iloc[0])

    def test_log_transform_no_handle_zeros(self):
        """Test that zeros raise warning when not handled."""
        series = pd.Series([1, 0, 2])
        # When not handling zeros, should produce -inf
        with np.errstate(divide='ignore'):
            result = log_transform(series, handle_zeros=False)
            assert np.isinf(result.iloc[1])


class TestHPFilter:
    """Tests for HP filter function."""

    def test_hp_filter_basic(self, sample_series):
        """Test basic HP filter decomposition."""
        cycle, trend = hp_filter(sample_series)

        assert isinstance(cycle, pd.Series)
        assert isinstance(trend, pd.Series)
        assert len(cycle) == len(sample_series)
        assert len(trend) == len(sample_series)

    def test_hp_filter_decomposition(self, sample_series):
        """Test that cycle + trend approximately equals original."""
        cycle, trend = hp_filter(sample_series)

        # Where both are non-NaN, sum should equal original
        reconstructed = cycle + trend
        valid_mask = ~(cycle.isna() | trend.isna())

        np.testing.assert_allclose(
            reconstructed[valid_mask].values,
            sample_series[valid_mask].values,
            rtol=1e-10,
        )

    def test_hp_filter_with_lambda(self, sample_series):
        """Test HP filter with different lambda values."""
        # Monthly lambda
        cycle_m, trend_m = hp_filter(sample_series, lamb=129600)

        # Quarterly lambda (smoother trend)
        cycle_q, trend_q = hp_filter(sample_series, lamb=1600)

        # Higher lambda should give smoother trend
        assert trend_m.diff().std() < trend_q.diff().std()

    def test_hp_filter_handles_nan(self):
        """Test HP filter with missing values."""
        series = pd.Series([1, 2, np.nan, 4, 5, 6])
        cycle, trend = hp_filter(series)

        # NaN positions should remain NaN
        assert pd.isna(cycle.iloc[2])
        assert pd.isna(trend.iloc[2])


class TestDiff:
    """Tests for diff function."""

    def test_diff_basic(self, sample_series):
        """Test basic differencing."""
        result = diff(sample_series)

        assert isinstance(result, pd.Series)
        assert len(result) == len(sample_series)
        assert pd.isna(result.iloc[0])  # First value should be NaN

    def test_diff_periods(self, sample_series):
        """Test differencing with multiple periods."""
        result = diff(sample_series, periods=3)

        # First 3 values should be NaN
        assert pd.isna(result.iloc[0])
        assert pd.isna(result.iloc[1])
        assert pd.isna(result.iloc[2])
        assert not pd.isna(result.iloc[3])

    def test_diff_scale(self, sample_series):
        """Test scaling in differencing."""
        result_unscaled = diff(sample_series, scale=1.0)
        result_scaled = diff(sample_series, scale=100.0)

        # Scaled version should be 100x larger
        np.testing.assert_allclose(
            result_scaled.dropna().values,
            result_unscaled.dropna().values * 100,
        )


class TestCumsum:
    """Tests for cumsum function."""

    def test_cumsum_basic(self, sample_series):
        """Test basic cumulative sum."""
        # First take diff to get stationary series
        stationary = sample_series.diff().dropna()
        result = cumsum(stationary)

        assert isinstance(result, pd.Series)
        assert len(result) == len(stationary)

    def test_cumsum_start_value(self):
        """Test cumsum with starting value."""
        series = pd.Series([1, 2, 3, 4, 5])
        result = cumsum(series, start_value=100)

        expected = pd.Series([101, 103, 106, 110, 115])
        pd.testing.assert_series_equal(result, expected)

    def test_cumsum_inverse_of_diff(self, sample_series):
        """Test that cumsum is inverse of diff (up to constant)."""
        diff_series = sample_series.diff().dropna()
        reconstructed = cumsum(diff_series, start_value=sample_series.iloc[0])

        # Should match original series (offset by one due to diff losing first obs)
        np.testing.assert_allclose(
            reconstructed.values,
            sample_series.iloc[1:].values,
        )


class TestPctChange:
    """Tests for pct_change function."""

    def test_pct_change_basic(self, sample_series):
        """Test basic percentage change."""
        result = pct_change(sample_series)

        assert isinstance(result, pd.Series)
        assert len(result) == len(sample_series)
        assert pd.isna(result.iloc[0])

    def test_pct_change_scale(self, sample_series):
        """Test percentage change scaling."""
        result_100 = pct_change(sample_series, scale=100.0)
        result_1 = pct_change(sample_series, scale=1.0)

        np.testing.assert_allclose(
            result_100.dropna().values,
            result_1.dropna().values * 100,
        )

    def test_pct_change_periods(self, sample_series):
        """Test percentage change with multiple periods."""
        result = pct_change(sample_series, periods=3)

        # First 3 values should be NaN
        assert sum(pd.isna(result.iloc[:3])) == 3


class TestAnnualize:
    """Tests for annualize function."""

    def test_annualize_monthly(self):
        """Test annualizing monthly growth rates."""
        monthly_growth = pd.Series([0.5, 0.3, 0.4])  # 0.5% per month
        result = annualize(monthly_growth, frequency="M")

        expected = monthly_growth * 12
        pd.testing.assert_series_equal(result, expected)

    def test_annualize_quarterly(self):
        """Test annualizing quarterly growth rates."""
        quarterly_growth = pd.Series([1.0, 1.2, 0.8])
        result = annualize(quarterly_growth, frequency="Q")

        expected = quarterly_growth * 4
        pd.testing.assert_series_equal(result, expected)

    def test_annualize_invalid_frequency(self):
        """Test that invalid frequency raises error."""
        series = pd.Series([1, 2, 3])

        with pytest.raises(ValueError, match="Unknown frequency"):
            annualize(series, frequency="W")


class TestStandardize:
    """Tests for standardize function."""

    def test_standardize_zscore(self, sample_series):
        """Test z-score standardization."""
        result = standardize(sample_series, method="zscore")

        assert isinstance(result, pd.Series)
        np.testing.assert_almost_equal(result.mean(), 0, decimal=10)
        np.testing.assert_almost_equal(result.std(), 1, decimal=10)

    def test_standardize_minmax(self, sample_series):
        """Test min-max standardization."""
        result = standardize(sample_series, method="minmax")

        assert isinstance(result, pd.Series)
        np.testing.assert_almost_equal(result.min(), 0, decimal=10)
        np.testing.assert_almost_equal(result.max(), 1, decimal=10)

    def test_standardize_invalid_method(self, sample_series):
        """Test that invalid method raises error."""
        with pytest.raises(ValueError, match="Unknown method"):
            standardize(sample_series, method="invalid")


class TestNormalizeToTarget:
    """Tests for normalize_to_target function."""

    def test_normalize_to_target_basic(self):
        """Test basic normalization."""
        shock = pd.Series(np.random.randn(100))
        target = pd.Series(np.random.randn(100))

        result = normalize_to_target(shock, target, target_impact=0.25)

        assert isinstance(result, pd.Series)
        # Result should have different scale than input
        assert abs(result.std() - shock.std()) > 0.01

    def test_normalize_to_target_zero_variance_raises(self):
        """Test that zero variance series raises error."""
        shock = pd.Series([1, 1, 1, 1])  # Zero variance
        target = pd.Series([1, 2, 3, 4])

        with pytest.raises(ValueError, match="zero variance"):
            normalize_to_target(shock, target)


class TestInterpolateQuarterlyToMonthly:
    """Tests for interpolate_quarterly_to_monthly function."""

    def test_interpolate_basic(self, quarterly_series):
        """Test basic interpolation."""
        result = interpolate_quarterly_to_monthly(quarterly_series)

        assert isinstance(result, pd.Series)
        # Monthly should have more observations
        assert len(result) >= len(quarterly_series)

    def test_interpolate_linear(self, quarterly_series):
        """Test linear interpolation."""
        result = interpolate_quarterly_to_monthly(quarterly_series, method="linear")

        # Should not have NaN after interpolation (except possibly edges)
        interior_nan_count = result.iloc[1:-1].isna().sum()
        assert interior_nan_count < len(result) // 2


class TestAlignToEndOfMonth:
    """Tests for align_to_end_of_month function."""

    def test_align_basic(self):
        """Test basic alignment."""
        # Create series with mid-month dates
        dates = pd.date_range("2020-01-15", periods=5, freq="ME")
        series = pd.Series([1, 2, 3, 4, 5], index=dates)

        result = align_to_end_of_month(series)

        # All dates should be end of month
        for date in result.index:
            assert date == date + pd.offsets.MonthEnd(0)

    def test_align_preserves_values(self):
        """Test that values are preserved."""
        dates = pd.date_range("2020-01-01", periods=5, freq="ME")
        series = pd.Series([1, 2, 3, 4, 5], index=dates)

        result = align_to_end_of_month(series)

        np.testing.assert_array_equal(result.values, series.values)

    def test_align_does_not_modify_original(self):
        """Test that original series is not modified."""
        dates = pd.date_range("2020-01-01", periods=5, freq="ME")
        series = pd.Series([1, 2, 3, 4, 5], index=dates)
        original_index = series.index.copy()

        _ = align_to_end_of_month(series)

        pd.testing.assert_index_equal(series.index, original_index)


class TestTransformChaining:
    """Tests for chaining multiple transformations."""

    def test_log_then_diff(self, sample_series):
        """Test log followed by diff (log returns)."""
        log_series = log_transform(sample_series, scale=100)
        result = diff(log_series)

        assert isinstance(result, pd.Series)
        # Log returns should be roughly normally distributed
        assert result.dropna().std() < 50  # Reasonable for log returns

    def test_standardize_then_cumsum(self, sample_series):
        """Test standardize followed by cumsum."""
        std_series = standardize(sample_series.diff().dropna())
        result = cumsum(std_series)

        assert isinstance(result, pd.Series)
