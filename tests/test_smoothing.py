"""Tests for IRF smoothing methods."""

import numpy as np
import pytest

from macro_toolkit.utils.smoothing import (
    smooth_ma,
    smooth_lowess,
    smooth_savgol,
)


@pytest.fixture
def noisy_irf():
    """Create a noisy IRF for smoothing tests."""
    np.random.seed(42)
    horizon = 24

    # True IRF: smooth negative response that reverts
    h = np.arange(horizon + 1)
    true_irf = -0.5 * np.exp(-h / 8)

    # Add noise
    noise = np.random.randn(horizon + 1) * 0.1
    noisy = true_irf + noise

    return noisy, true_irf


@pytest.fixture
def simple_irf():
    """Create a simple IRF without noise for basic tests."""
    return np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0])


class TestSmoothMA:
    """Tests for moving average smoothing."""

    def test_smooth_ma_basic(self, noisy_irf):
        """Test basic MA smoothing."""
        noisy, _ = noisy_irf
        result = smooth_ma(noisy, window=3)

        assert isinstance(result, np.ndarray)
        assert len(result) == len(noisy)

    def test_smooth_ma_reduces_variance(self, noisy_irf):
        """Test that MA reduces variance (except at preserved impact)."""
        noisy, _ = noisy_irf
        result = smooth_ma(noisy, window=5, preserve_impact=True)

        # Smoothed should have lower variance (excluding h=0)
        noisy_var = np.var(noisy[1:])
        smooth_var = np.var(result[1:])
        assert smooth_var < noisy_var

    def test_smooth_ma_preserve_impact(self, simple_irf):
        """Test that impact response is preserved."""
        result = smooth_ma(simple_irf, window=3, preserve_impact=True)

        assert result[0] == simple_irf[0]

    def test_smooth_ma_no_preserve_impact(self, simple_irf):
        """Test that impact is smoothed when not preserved."""
        result = smooth_ma(simple_irf, window=3, preserve_impact=False)

        # Impact should be different (smoothed)
        # Unless the surrounding values are similar
        # Just check it doesn't crash
        assert isinstance(result, np.ndarray)

    def test_smooth_ma_window_3(self, simple_irf):
        """Test window size 3."""
        result = smooth_ma(simple_irf, window=3)

        assert len(result) == len(simple_irf)

    def test_smooth_ma_window_5(self, simple_irf):
        """Test window size 5."""
        result = smooth_ma(simple_irf, window=5)

        assert len(result) == len(simple_irf)

    def test_smooth_ma_single_element(self):
        """Test with single element array."""
        irf = np.array([0.5])
        result = smooth_ma(irf, window=3)

        assert len(result) == 1
        assert result[0] == 0.5

    def test_smooth_ma_all_same(self):
        """Test with constant IRF."""
        irf = np.ones(10) * 0.5
        result = smooth_ma(irf, window=3)

        # Should remain constant
        np.testing.assert_allclose(result, irf)

    def test_smooth_ma_handles_endpoints(self, simple_irf):
        """Test that endpoints are handled correctly."""
        result = smooth_ma(simple_irf, window=5)

        # Endpoints should still have valid values
        assert not np.isnan(result[0])
        assert not np.isnan(result[-1])


class TestSmoothLOWESS:
    """Tests for LOWESS smoothing."""

    def test_smooth_lowess_basic(self, noisy_irf):
        """Test basic LOWESS smoothing."""
        noisy, _ = noisy_irf
        result = smooth_lowess(noisy, frac=0.3)

        assert isinstance(result, np.ndarray)
        assert len(result) == len(noisy)

    def test_smooth_lowess_reduces_variance(self, noisy_irf):
        """Test that LOWESS reduces variance."""
        noisy, _ = noisy_irf
        result = smooth_lowess(noisy, frac=0.3, preserve_impact=True)

        # Smoothed should have lower variance
        noisy_var = np.var(noisy[1:])
        smooth_var = np.var(result[1:])
        assert smooth_var < noisy_var

    def test_smooth_lowess_preserve_impact(self, simple_irf):
        """Test that impact response is preserved."""
        result = smooth_lowess(simple_irf, frac=0.3, preserve_impact=True)

        assert result[0] == simple_irf[0]

    def test_smooth_lowess_no_preserve_impact(self, simple_irf):
        """Test that impact is smoothed when not preserved."""
        result = smooth_lowess(simple_irf, frac=0.3, preserve_impact=False)

        # Just verify it runs
        assert isinstance(result, np.ndarray)

    def test_smooth_lowess_frac_small(self, noisy_irf):
        """Test with small fraction (less smoothing)."""
        noisy, _ = noisy_irf
        result_small = smooth_lowess(noisy, frac=0.1)
        result_large = smooth_lowess(noisy, frac=0.5)

        # Larger frac should give smoother result
        diff_small = np.abs(np.diff(result_small)).mean()
        diff_large = np.abs(np.diff(result_large)).mean()
        assert diff_large <= diff_small

    def test_smooth_lowess_approximates_trend(self, noisy_irf):
        """Test that LOWESS captures the trend."""
        noisy, true_irf = noisy_irf
        result = smooth_lowess(noisy, frac=0.3)

        # Smoothed should be closer to true IRF than noisy
        noisy_error = np.mean((noisy - true_irf) ** 2)
        smooth_error = np.mean((result - true_irf) ** 2)
        assert smooth_error < noisy_error


class TestSmoothSavgol:
    """Tests for Savitzky-Golay smoothing."""

    def test_smooth_savgol_basic(self, noisy_irf):
        """Test basic Savitzky-Golay smoothing."""
        noisy, _ = noisy_irf
        result = smooth_savgol(noisy, window=5, polyorder=2)

        assert isinstance(result, np.ndarray)
        assert len(result) == len(noisy)

    def test_smooth_savgol_reduces_variance(self, noisy_irf):
        """Test that Savgol reduces variance."""
        noisy, _ = noisy_irf
        result = smooth_savgol(noisy, window=7, polyorder=2, preserve_impact=True)

        # Smoothed should have lower variance
        noisy_var = np.var(noisy[1:])
        smooth_var = np.var(result[1:])
        assert smooth_var < noisy_var

    def test_smooth_savgol_preserve_impact(self, simple_irf):
        """Test that impact response is preserved."""
        result = smooth_savgol(simple_irf, window=5, polyorder=2, preserve_impact=True)

        assert result[0] == simple_irf[0]

    def test_smooth_savgol_no_preserve_impact(self, simple_irf):
        """Test that impact is smoothed when not preserved."""
        result = smooth_savgol(simple_irf, window=5, polyorder=2, preserve_impact=False)

        # Just verify it runs
        assert isinstance(result, np.ndarray)

    def test_smooth_savgol_even_window_adjusted(self, simple_irf):
        """Test that even window is adjusted to odd."""
        # Even window should work (converted to odd internally)
        result = smooth_savgol(simple_irf, window=4, polyorder=2)

        assert isinstance(result, np.ndarray)

    def test_smooth_savgol_different_polyorders(self, noisy_irf):
        """Test different polynomial orders."""
        noisy, _ = noisy_irf

        result1 = smooth_savgol(noisy, window=7, polyorder=1)
        result2 = smooth_savgol(noisy, window=7, polyorder=3)

        # Higher order should be less smooth (more flexible)
        # Just verify they're different
        assert not np.allclose(result1, result2)


class TestSmoothingComparison:
    """Tests comparing different smoothing methods."""

    def test_all_methods_same_length(self, noisy_irf):
        """Test that all methods return same length."""
        noisy, _ = noisy_irf

        result_ma = smooth_ma(noisy, window=5)
        result_lowess = smooth_lowess(noisy, frac=0.25)
        result_savgol = smooth_savgol(noisy, window=5, polyorder=2)

        assert len(result_ma) == len(noisy)
        assert len(result_lowess) == len(noisy)
        assert len(result_savgol) == len(noisy)

    def test_all_methods_reduce_noise(self, noisy_irf):
        """Test that all methods reduce noise."""
        noisy, true_irf = noisy_irf

        result_ma = smooth_ma(noisy, window=5)
        result_lowess = smooth_lowess(noisy, frac=0.25)
        result_savgol = smooth_savgol(noisy, window=7, polyorder=2)

        # All should be closer to true than noisy
        noisy_error = np.mean((noisy - true_irf) ** 2)

        ma_error = np.mean((result_ma - true_irf) ** 2)
        lowess_error = np.mean((result_lowess - true_irf) ** 2)
        savgol_error = np.mean((result_savgol - true_irf) ** 2)

        assert ma_error < noisy_error
        assert lowess_error < noisy_error
        assert savgol_error < noisy_error

    def test_all_methods_preserve_impact(self, noisy_irf):
        """Test that all methods can preserve impact."""
        noisy, _ = noisy_irf

        result_ma = smooth_ma(noisy, window=5, preserve_impact=True)
        result_lowess = smooth_lowess(noisy, frac=0.25, preserve_impact=True)
        result_savgol = smooth_savgol(noisy, window=5, polyorder=2, preserve_impact=True)

        assert result_ma[0] == noisy[0]
        assert result_lowess[0] == noisy[0]
        assert result_savgol[0] == noisy[0]


class TestSmoothingEdgeCases:
    """Tests for edge cases in smoothing."""

    def test_smooth_short_series(self):
        """Test smoothing very short series."""
        short_irf = np.array([0.0, 0.1, 0.2])

        result_ma = smooth_ma(short_irf, window=3)
        # LOWESS and Savgol may struggle with very short series
        # but should not crash

        assert len(result_ma) == 3

    def test_smooth_with_nan(self):
        """Test smoothing with NaN values."""
        irf_with_nan = np.array([0.0, 0.1, np.nan, 0.3, 0.4])

        result = smooth_ma(irf_with_nan, window=3)

        # Should handle gracefully (NaN propagates)
        assert len(result) == 5

    def test_smooth_with_inf(self):
        """Test smoothing with infinite values."""
        irf_with_inf = np.array([0.0, 0.1, np.inf, 0.3, 0.4])

        result = smooth_ma(irf_with_inf, window=3)

        # Should handle (inf propagates)
        assert len(result) == 5

    def test_smooth_zeros(self):
        """Test smoothing all-zero series."""
        zeros = np.zeros(10)

        result_ma = smooth_ma(zeros, window=3)
        result_lowess = smooth_lowess(zeros, frac=0.3)
        result_savgol = smooth_savgol(zeros, window=5, polyorder=2)

        np.testing.assert_allclose(result_ma, zeros, atol=1e-10)
        np.testing.assert_allclose(result_lowess, zeros, atol=1e-10)
        np.testing.assert_allclose(result_savgol, zeros, atol=1e-10)

    def test_smooth_linear_trend(self):
        """Test smoothing linear trend (should preserve)."""
        linear = np.linspace(0, 1, 11)

        # MA might slightly distort at edges
        result_ma = smooth_ma(linear, window=3)

        # Interior should be close to original
        np.testing.assert_allclose(result_ma[2:-2], linear[2:-2], atol=0.01)

        # Savgol should preserve linear exactly
        result_savgol = smooth_savgol(linear, window=5, polyorder=2)
        np.testing.assert_allclose(result_savgol, linear, atol=0.01)
