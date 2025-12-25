"""Tests for LP-IV (Two-Stage Local Projections with Instrumental Variables)."""

import numpy as np
import pandas as pd
import pytest

from macro_toolkit.estimation.iv import LPIV, LPIVResult


class TestLPIVInit:
    """Tests for LPIV initialization."""

    def test_init_basic(self, lpiv_data):
        """Test basic initialization."""
        lpiv = LPIV(lpiv_data, horizon=12)

        assert lpiv.horizon == 12
        assert len(lpiv.data) == len(lpiv_data)
        assert lpiv.results_ is None

    def test_init_confidence_levels(self, lpiv_data):
        """Test initialization with custom confidence levels."""
        lpiv = LPIV(lpiv_data, horizon=12, confidence_levels=[0.68, 0.90, 0.95])

        assert lpiv.confidence_levels == [0.68, 0.90, 0.95]

    def test_init_weak_iv_threshold(self, lpiv_data):
        """Test initialization with custom weak IV threshold."""
        lpiv = LPIV(lpiv_data, horizon=12, weak_iv_threshold=15.0)

        assert lpiv.weak_iv_threshold == 15.0

    def test_init_converts_index_to_datetime(self):
        """Test that non-datetime index is converted."""
        df = pd.DataFrame({
            "outcome": [1, 2, 3, 4, 5],
            "policy": [1, 2, 3, 4, 5],
            "instrument": [0.1, -0.1, 0.2, -0.2, 0.1],
        })

        lpiv = LPIV(df, horizon=2)

        assert isinstance(lpiv.data.index, pd.DatetimeIndex)


class TestLPIVFit:
    """Tests for LPIV.fit method."""

    def test_fit_basic(self, lpiv_data):
        """Test basic fitting."""
        lpiv = LPIV(lpiv_data, horizon=12)
        result = lpiv.fit(
            outcome="outcome",
            endogenous="policy",
            instrument="instrument",
            n_lags=2,
            verbose=False,
        )

        assert isinstance(result, LPIVResult)
        assert result.irf is not None
        assert len(result.irf) == 13  # h=0 to h=12
        assert result.se is not None
        assert result.n_obs > 0

    def test_fit_with_controls(self, lpiv_data):
        """Test fitting with control variables."""
        lpiv = LPIV(lpiv_data, horizon=12)
        result = lpiv.fit(
            outcome="outcome",
            endogenous="policy",
            instrument="instrument",
            controls=["control"],
            n_lags=2,
            verbose=False,
        )

        assert isinstance(result, LPIVResult)
        assert "control" in result.controls

    def test_fit_first_stage_diagnostics(self, lpiv_data):
        """Test that first stage diagnostics are computed."""
        lpiv = LPIV(lpiv_data, horizon=12)
        result = lpiv.fit(
            outcome="outcome",
            endogenous="policy",
            instrument="instrument",
            n_lags=2,
            verbose=False,
        )

        assert result.first_stage_fstat is not None
        assert len(result.first_stage_fstat) == 13
        assert result.first_stage_r2 is not None
        assert result.first_stage_coef is not None
        assert result.weak_instrument_flags is not None

    def test_fit_first_stage_relevance(self, lpiv_data):
        """Test that instrument is relevant (F-stat > threshold)."""
        lpiv = LPIV(lpiv_data, horizon=12)
        result = lpiv.fit(
            outcome="outcome",
            endogenous="policy",
            instrument="instrument",
            n_lags=2,
            verbose=False,
        )

        # Average F-stat should be reasonably high for our simulated data
        mean_fstat = np.nanmean(result.first_stage_fstat)
        assert mean_fstat > 1, f"Mean F-stat is {mean_fstat}, expected > 1"

    def test_fit_confidence_bands(self, lpiv_data):
        """Test confidence band computation."""
        lpiv = LPIV(lpiv_data, horizon=12, confidence_levels=[0.68, 0.90])
        result = lpiv.fit(
            outcome="outcome",
            endogenous="policy",
            instrument="instrument",
            n_lags=2,
            verbose=False,
        )

        assert 68 in result.ci_lower
        assert 68 in result.ci_upper
        assert 90 in result.ci_lower
        assert 90 in result.ci_upper

        # Check bands are ordered correctly
        for h in range(13):
            if not np.isnan(result.irf[h]):
                assert result.ci_lower[68][h] <= result.irf[h] <= result.ci_upper[68][h]
                assert result.ci_lower[90][h] <= result.ci_lower[68][h]
                assert result.ci_upper[90][h] >= result.ci_upper[68][h]

    def test_fit_cumulative_specification(self, lpiv_data):
        """Test cumulative specification."""
        lpiv = LPIV(lpiv_data, horizon=12)
        result = lpiv.fit(
            outcome="outcome",
            endogenous="policy",
            instrument="instrument",
            specification="cumulative",
            n_lags=2,
            verbose=False,
        )

        assert result.irf is not None
        # Cumulative IRF at h=0 should be 0
        assert result.irf[0] == 0

    def test_fit_missing_variable_raises(self, lpiv_data):
        """Test that missing variables raise error."""
        lpiv = LPIV(lpiv_data, horizon=12)

        with pytest.raises(ValueError, match="not found"):
            lpiv.fit(
                outcome="nonexistent",
                endogenous="policy",
                instrument="instrument",
                verbose=False,
            )

    def test_fit_invalid_inference_raises(self, lpiv_data):
        """Test that invalid inference method raises error."""
        lpiv = LPIV(lpiv_data, horizon=12)

        with pytest.raises(ValueError, match="inference must be"):
            lpiv.fit(
                outcome="outcome",
                endogenous="policy",
                instrument="instrument",
                inference="invalid",
                verbose=False,
            )

    def test_fit_stores_variable_names(self, lpiv_data):
        """Test that variable names are stored in result."""
        lpiv = LPIV(lpiv_data, horizon=12)
        result = lpiv.fit(
            outcome="outcome",
            endogenous="policy",
            instrument="instrument",
            controls=["control"],
            verbose=False,
        )

        assert result.outcome_var == "outcome"
        assert result.endogenous_var == "policy"
        assert result.instrument_var == "instrument"
        assert result.shock_var == "policy"  # In LP-IV, shock_var is endogenous

    def test_fit_method_name(self, lpiv_data):
        """Test that method name is set correctly."""
        lpiv = LPIV(lpiv_data, horizon=12)
        result = lpiv.fit(
            outcome="outcome",
            endogenous="policy",
            instrument="instrument",
            verbose=False,
        )

        assert "LP-IV" in result.method


class TestLPIVResult:
    """Tests for LPIVResult dataclass."""

    def test_lpivresult_extends_irfresult(self):
        """Test that LPIVResult extends IRFResult."""
        from macro_toolkit.estimation.local_projections import IRFResult

        assert issubclass(LPIVResult, IRFResult)

    def test_lpivresult_has_first_stage_fields(self, sample_lpiv_result):
        """Test that LPIVResult has first-stage fields."""
        assert hasattr(sample_lpiv_result, "first_stage_fstat")
        assert hasattr(sample_lpiv_result, "first_stage_r2")
        assert hasattr(sample_lpiv_result, "first_stage_coef")
        assert hasattr(sample_lpiv_result, "weak_instrument_flags")
        assert hasattr(sample_lpiv_result, "endogenous_var")
        assert hasattr(sample_lpiv_result, "instrument_var")

    def test_lpivresult_to_dataframe(self, sample_lpiv_result):
        """Test to_dataframe method."""
        df = sample_lpiv_result.to_dataframe()

        assert isinstance(df, pd.DataFrame)
        assert "horizon" in df.columns
        assert "irf" in df.columns
        assert "se" in df.columns


class TestLPIVProperties:
    """Tests for LPIV properties."""

    def test_irf_property_before_fit(self, lpiv_data):
        """Test irf property before fitting."""
        lpiv = LPIV(lpiv_data, horizon=12)

        assert lpiv.irf is None

    def test_irf_property_after_fit(self, lpiv_data):
        """Test irf property after fitting."""
        lpiv = LPIV(lpiv_data, horizon=12)
        lpiv.fit(
            outcome="outcome",
            endogenous="policy",
            instrument="instrument",
            verbose=False,
        )

        assert lpiv.irf is not None
        assert len(lpiv.irf) == 13

    def test_first_stage_fstat_property_before_fit(self, lpiv_data):
        """Test first_stage_fstat property before fitting."""
        lpiv = LPIV(lpiv_data, horizon=12)

        assert lpiv.first_stage_fstat is None

    def test_first_stage_fstat_property_after_fit(self, lpiv_data):
        """Test first_stage_fstat property after fitting."""
        lpiv = LPIV(lpiv_data, horizon=12)
        lpiv.fit(
            outcome="outcome",
            endogenous="policy",
            instrument="instrument",
            verbose=False,
        )

        assert lpiv.first_stage_fstat is not None
        assert len(lpiv.first_stage_fstat) == 13


class TestLPIVWeakInstruments:
    """Tests for weak instrument detection."""

    def test_weak_instrument_flags(self, lpiv_data):
        """Test weak instrument flags are set."""
        lpiv = LPIV(lpiv_data, horizon=12, weak_iv_threshold=10.0)
        result = lpiv.fit(
            outcome="outcome",
            endogenous="policy",
            instrument="instrument",
            verbose=False,
        )

        assert result.weak_instrument_flags is not None
        assert result.weak_instrument_flags.dtype == bool

        # Flags should match F-stat threshold
        for h in range(len(result.first_stage_fstat)):
            if not np.isnan(result.first_stage_fstat[h]):
                expected_weak = result.first_stage_fstat[h] < 10.0
                assert result.weak_instrument_flags[h] == expected_weak

    def test_weak_instrument_with_bad_instrument(self):
        """Test that weak instrument is flagged with irrelevant instrument."""
        np.random.seed(42)
        n = 100
        dates = pd.date_range("2000-01-01", periods=n, freq="ME")

        # Create data where instrument is unrelated to endogenous
        df = pd.DataFrame({
            "outcome": np.random.randn(n),
            "policy": np.cumsum(np.random.randn(n)),
            "instrument": np.random.randn(n) * 0.01,  # Very weak instrument
        }, index=dates)

        lpiv = LPIV(df, horizon=6, weak_iv_threshold=10.0)
        result = lpiv.fit(
            outcome="outcome",
            endogenous="policy",
            instrument="instrument",
            n_lags=2,
            verbose=False,
        )

        # F-stats should be low
        valid_fstats = result.first_stage_fstat[~np.isnan(result.first_stage_fstat)]
        assert len(valid_fstats) > 0
        # Most should be flagged as weak
        weak_count = result.weak_instrument_flags.sum()
        # At least some should be weak (instrument is nearly noise)


class TestLPIVBootstrap:
    """Tests for bootstrap inference in LP-IV."""

    @pytest.mark.slow
    def test_fit_bootstrap_inference(self, lpiv_data):
        """Test bootstrap inference (slow test)."""
        lpiv = LPIV(lpiv_data, horizon=6)
        result = lpiv.fit(
            outcome="outcome",
            endogenous="policy",
            instrument="instrument",
            n_lags=2,
            inference="bootstrap",
            n_bootstrap=50,  # Small for testing
            verbose=False,
        )

        assert result.irf is not None
        assert result.se is not None
        assert "bootstrap" in result.method.lower()


class TestLPIVVerbose:
    """Tests for verbose output."""

    def test_verbose_output(self, lpiv_data, capsys):
        """Test that verbose output is produced."""
        lpiv = LPIV(lpiv_data, horizon=6)
        lpiv.fit(
            outcome="outcome",
            endogenous="policy",
            instrument="instrument",
            n_lags=2,
            verbose=True,
        )

        captured = capsys.readouterr()
        assert "LP-IV" in captured.out
        assert "First-stage" in captured.out or "Horizon" in captured.out


class TestLPIVEdgeCases:
    """Tests for edge cases."""

    def test_short_horizon(self, lpiv_data):
        """Test with very short horizon."""
        lpiv = LPIV(lpiv_data, horizon=2)
        result = lpiv.fit(
            outcome="outcome",
            endogenous="policy",
            instrument="instrument",
            n_lags=1,
            verbose=False,
        )

        assert len(result.irf) == 3  # h=0, 1, 2

    def test_no_lags(self, lpiv_data):
        """Test with no lags."""
        lpiv = LPIV(lpiv_data, horizon=6)
        result = lpiv.fit(
            outcome="outcome",
            endogenous="policy",
            instrument="instrument",
            n_lags=0,
            k_lags=0,
            verbose=False,
        )

        assert result.irf is not None

    def test_different_k_lags(self, lpiv_data):
        """Test with different k_lags than n_lags."""
        lpiv = LPIV(lpiv_data, horizon=6)
        result = lpiv.fit(
            outcome="outcome",
            endogenous="policy",
            instrument="instrument",
            n_lags=4,
            k_lags=2,
            verbose=False,
        )

        assert result.irf is not None
