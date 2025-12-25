"""Tests for LocalProjections estimator."""

import numpy as np
import pandas as pd
import pytest

from macro_toolkit.estimation import LocalProjections


@pytest.fixture
def sample_data():
    """Create sample data for testing."""
    np.random.seed(42)
    n = 200

    dates = pd.date_range("2000-01-01", periods=n, freq="ME")

    # Generate shock with some persistence
    shock = np.random.randn(n) * 0.25
    for t in range(1, n):
        shock[t] += 0.2 * shock[t-1]

    # Generate outcome that responds to shock
    y = np.cumsum(np.random.randn(n) * 0.5 + 0.1)
    for t in range(3, n):
        y[t] -= 0.8 * shock[t-3]

    # Control variable
    control = np.cumsum(np.random.randn(n) * 0.3)

    return pd.DataFrame({
        "outcome": y,
        "shock": shock,
        "control": control,
    }, index=dates)


class TestLocalProjections:
    """Test suite for LocalProjections."""

    def test_init(self, sample_data):
        """Test initialization."""
        lp = LocalProjections(sample_data, horizon=12)
        assert lp.horizon == 12
        assert len(lp.data) == len(sample_data)

    def test_fit_basic(self, sample_data):
        """Test basic fitting."""
        lp = LocalProjections(sample_data, horizon=12)
        result = lp.fit(
            outcome="outcome",
            shock="shock",
            n_lags=2,
            verbose=False,
        )

        assert result.irf is not None
        assert len(result.irf) == 13  # h=0 to h=12
        assert result.se is not None
        assert len(result.se) == 13
        assert result.n_obs > 0

    def test_fit_with_controls(self, sample_data):
        """Test fitting with control variables."""
        lp = LocalProjections(sample_data, horizon=12)
        result = lp.fit(
            outcome="outcome",
            shock="shock",
            controls=["control"],
            n_lags=2,
            verbose=False,
        )

        assert result.irf is not None
        assert "control" in result.controls

    def test_confidence_bands(self, sample_data):
        """Test confidence band computation."""
        lp = LocalProjections(sample_data, horizon=12, confidence_levels=[0.68, 0.90])
        result = lp.fit(
            outcome="outcome",
            shock="shock",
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

    def test_to_dataframe(self, sample_data):
        """Test DataFrame export."""
        lp = LocalProjections(sample_data, horizon=12)
        result = lp.fit(
            outcome="outcome",
            shock="shock",
            n_lags=2,
            verbose=False,
        )

        df = result.to_dataframe()
        assert isinstance(df, pd.DataFrame)
        assert "horizon" in df.columns
        assert "irf" in df.columns
        assert "se" in df.columns

    def test_cumulative_specification(self, sample_data):
        """Test cumulative IRF specification."""
        lp = LocalProjections(sample_data, horizon=12)
        result = lp.fit(
            outcome="outcome",
            shock="shock",
            n_lags=2,
            specification="cumulative",
            verbose=False,
        )

        assert result.irf is not None
        # Cumulative IRF at h=0 should be 0
        assert result.irf[0] == 0

    def test_missing_variable_raises(self, sample_data):
        """Test that missing variables raise ValueError."""
        lp = LocalProjections(sample_data, horizon=12)

        with pytest.raises(ValueError, match="not found"):
            lp.fit(
                outcome="nonexistent",
                shock="shock",
                verbose=False,
            )


class TestLocalProjectionsSpecifications:
    """Tests for different LP specifications."""

    def test_different_n_lags(self, sample_data):
        """Test different numbers of outcome lags."""
        lp = LocalProjections(sample_data, horizon=6)

        result_1 = lp.fit(outcome="outcome", shock="shock", n_lags=1, verbose=False)
        result_4 = lp.fit(outcome="outcome", shock="shock", n_lags=4, verbose=False)

        # Both should produce valid results
        assert len(result_1.irf) == 7
        assert len(result_4.irf) == 7
        assert result_4.n_obs < result_1.n_obs  # More lags = fewer obs

    def test_different_k_lags(self, sample_data):
        """Test different control lags with k_lags."""
        lp = LocalProjections(sample_data, horizon=6)

        result = lp.fit(
            outcome="outcome",
            shock="shock",
            controls=["control"],
            n_lags=2,
            k_lags=4,
            verbose=False,
        )

        assert result.irf is not None

    def test_shock_lags(self, sample_data):
        """Test including shock lags."""
        lp = LocalProjections(sample_data, horizon=6)

        result = lp.fit(
            outcome="outcome",
            shock="shock",
            n_lags=2,
            shock_lags=2,
            verbose=False,
        )

        assert result.irf is not None
        assert len(result.irf) == 7

    def test_no_constant(self, sample_data):
        """Test estimation without constant."""
        lp = LocalProjections(sample_data, horizon=6)

        result = lp.fit(
            outcome="outcome",
            shock="shock",
            n_lags=2,
            include_constant=False,
            verbose=False,
        )

        assert result.irf is not None

    def test_hac_covariance(self, sample_data):
        """Test HAC covariance estimation."""
        lp = LocalProjections(sample_data, horizon=6)

        result = lp.fit(
            outcome="outcome",
            shock="shock",
            n_lags=2,
            cov_type="hac",
            verbose=False,
        )

        assert result.se is not None
        assert "HAC" in result.method or "OLS" in result.method

    def test_custom_hac_bandwidth(self, sample_data):
        """Test custom HAC bandwidth."""
        lp = LocalProjections(sample_data, horizon=6)

        result = lp.fit(
            outcome="outcome",
            shock="shock",
            n_lags=2,
            cov_type="hac",
            hac_bandwidth=10,
            verbose=False,
        )

        assert result.se is not None


class TestLocalProjectionsPanel:
    """Tests for panel LP estimation."""

    def test_panel_fit_basic(self, panel_data):
        """Test basic panel LP fitting."""
        lp = LocalProjections(panel_data, horizon=6)

        result = lp.fit(
            outcome="outcome",
            shock="shock",
            entity="entity",
            n_lags=2,
            verbose=False,
        )

        assert result.irf is not None
        assert len(result.irf) == 7

    def test_panel_with_entity_effects(self, panel_data):
        """Test panel with entity fixed effects."""
        lp = LocalProjections(panel_data, horizon=6)

        result = lp.fit(
            outcome="outcome",
            shock="shock",
            entity="entity",
            n_lags=2,
            entity_effects=True,
            verbose=False,
        )

        assert result.irf is not None

    def test_panel_driscoll_kraay(self, panel_data):
        """Test Driscoll-Kraay standard errors for panel."""
        lp = LocalProjections(panel_data, horizon=6)

        result = lp.fit(
            outcome="outcome",
            shock="shock",
            entity="entity",
            n_lags=2,
            cov_type="driscoll-kraay",
            verbose=False,
        )

        assert result.se is not None

    def test_unbalanced_panel(self, unbalanced_panel_data):
        """Test with unbalanced panel."""
        lp = LocalProjections(unbalanced_panel_data, horizon=4)

        result = lp.fit(
            outcome="outcome",
            shock="shock",
            entity="entity",
            n_lags=1,
            verbose=False,
        )

        assert result.irf is not None


class TestLocalProjectionsBootstrap:
    """Tests for bootstrap inference."""

    @pytest.mark.slow
    def test_bootstrap_inference(self, sample_data):
        """Test bootstrap inference (slow test)."""
        lp = LocalProjections(sample_data, horizon=4)

        result = lp.fit(
            outcome="outcome",
            shock="shock",
            n_lags=2,
            inference="bootstrap",
            n_bootstrap=50,  # Small for testing
            verbose=False,
        )

        assert result.irf is not None
        assert result.se is not None
        assert "bootstrap" in result.method.lower()

    @pytest.mark.slow
    def test_bootstrap_with_custom_block_size(self, sample_data):
        """Test bootstrap with custom block size."""
        lp = LocalProjections(sample_data, horizon=4)

        result = lp.fit(
            outcome="outcome",
            shock="shock",
            n_lags=2,
            inference="bootstrap",
            n_bootstrap=30,
            block_size=12,
            verbose=False,
        )

        assert result.irf is not None


class TestLocalProjectionsNormalization:
    """Tests for IRF normalization."""

    def test_normalize_to_impact(self, sample_data):
        """Test normalizing IRF to target impact."""
        lp = LocalProjections(sample_data, horizon=6)

        result = lp.fit(
            outcome="outcome",
            shock="shock",
            n_lags=2,
            verbose=False,
        )

        # Skip if impact is zero or NaN
        if np.isnan(result.irf[0]) or result.irf[0] == 0:
            pytest.skip("Cannot normalize with zero or NaN impact")

        normalized = lp.normalize_to_impact(target=0.25)

        # Normalized impact at h=0 should be 0.25
        np.testing.assert_almost_equal(normalized.irf[0], 0.25, decimal=10)

        # Scale factor should be applied consistently
        scale = 0.25 / result.irf[0]
        for h in range(len(result.irf)):
            if not np.isnan(result.irf[h]):
                np.testing.assert_almost_equal(
                    normalized.irf[h],
                    result.irf[h] * scale,
                    decimal=10,
                )

    def test_normalize_before_fit_raises(self, sample_data):
        """Test that normalizing before fit raises error."""
        lp = LocalProjections(sample_data, horizon=6)

        with pytest.raises(ValueError, match="Must call fit"):
            lp.normalize_to_impact(target=0.25)


class TestLocalProjectionsValidation:
    """Tests for input validation."""

    def test_missing_shock_raises(self, sample_data):
        """Test that missing shock variable raises error."""
        lp = LocalProjections(sample_data, horizon=12)

        with pytest.raises(ValueError, match="not found"):
            lp.fit(outcome="outcome", shock="nonexistent", verbose=False)

    def test_missing_control_raises(self, sample_data):
        """Test that missing control variable raises error."""
        lp = LocalProjections(sample_data, horizon=12)

        with pytest.raises(ValueError, match="not found"):
            lp.fit(
                outcome="outcome",
                shock="shock",
                controls=["nonexistent"],
                verbose=False,
            )

    def test_invalid_specification_raises(self, sample_data):
        """Test that invalid specification raises error."""
        lp = LocalProjections(sample_data, horizon=12)

        with pytest.raises(ValueError, match="Unknown specification"):
            lp.fit(
                outcome="outcome",
                shock="shock",
                specification="invalid",
                verbose=False,
            )

    def test_invalid_inference_raises(self, sample_data):
        """Test that invalid inference method raises error."""
        lp = LocalProjections(sample_data, horizon=12)

        with pytest.raises(ValueError, match="inference must be"):
            lp.fit(
                outcome="outcome",
                shock="shock",
                inference="invalid",
                verbose=False,
            )


class TestLocalProjectionsProperties:
    """Tests for LP properties and getters."""

    def test_irf_property_before_fit(self, sample_data):
        """Test irf property before fitting."""
        lp = LocalProjections(sample_data, horizon=12)
        assert lp.irf is None

    def test_irf_property_after_fit(self, sample_data):
        """Test irf property after fitting."""
        lp = LocalProjections(sample_data, horizon=12)
        lp.fit(outcome="outcome", shock="shock", n_lags=2, verbose=False)

        assert lp.irf is not None
        assert len(lp.irf) == 13

    def test_se_property(self, sample_data):
        """Test se property."""
        lp = LocalProjections(sample_data, horizon=12)
        lp.fit(outcome="outcome", shock="shock", n_lags=2, verbose=False)

        assert lp.se is not None
        assert len(lp.se) == 13


class TestLocalProjectionsVerbose:
    """Tests for verbose output."""

    def test_verbose_output(self, sample_data, capsys):
        """Test that verbose output is produced."""
        lp = LocalProjections(sample_data, horizon=4)
        lp.fit(outcome="outcome", shock="shock", n_lags=2, verbose=True)

        captured = capsys.readouterr()
        assert "Horizon" in captured.out or "LP" in captured.out or "h=" in captured.out


class TestIRFResult:
    """Test IRFResult dataclass."""

    def test_dataframe_export(self, sample_data):
        """Test to_dataframe method."""
        lp = LocalProjections(sample_data, horizon=6)
        result = lp.fit(outcome="outcome", shock="shock", n_lags=2, verbose=False)

        df = result.to_dataframe()
        assert len(df) == 7  # h=0 to h=6
        assert list(df.columns)[:3] == ["horizon", "irf", "se"]

    def test_dataframe_includes_confidence_bands(self, sample_data):
        """Test that DataFrame includes confidence bands."""
        lp = LocalProjections(sample_data, horizon=6, confidence_levels=[0.68, 0.90])
        result = lp.fit(outcome="outcome", shock="shock", n_lags=2, verbose=False)

        df = result.to_dataframe()
        assert "ci68_lower" in df.columns
        assert "ci68_upper" in df.columns
        assert "ci90_lower" in df.columns
        assert "ci90_upper" in df.columns

    def test_result_stores_metadata(self, sample_data):
        """Test that result stores metadata."""
        lp = LocalProjections(sample_data, horizon=6)
        result = lp.fit(
            outcome="outcome",
            shock="shock",
            controls=["control"],
            n_lags=2,
            verbose=False,
        )

        assert result.outcome_var == "outcome"
        assert result.shock_var == "shock"
        assert result.controls == ["control"]
        assert result.n_obs > 0

    def test_result_horizons_correct(self, sample_data):
        """Test that horizons are correctly stored."""
        lp = LocalProjections(sample_data, horizon=12)
        result = lp.fit(outcome="outcome", shock="shock", n_lags=2, verbose=False)

        expected_horizons = np.arange(13)
        np.testing.assert_array_equal(result.horizons, expected_horizons)


class TestLocalProjectionsEdgeCases:
    """Tests for edge cases."""

    def test_short_horizon(self, sample_data):
        """Test with very short horizon."""
        lp = LocalProjections(sample_data, horizon=1)
        result = lp.fit(outcome="outcome", shock="shock", n_lags=1, verbose=False)

        assert len(result.irf) == 2  # h=0, h=1

    def test_long_horizon(self, sample_data):
        """Test with long horizon."""
        lp = LocalProjections(sample_data, horizon=36)
        result = lp.fit(outcome="outcome", shock="shock", n_lags=2, verbose=False)

        assert len(result.irf) == 37
        # Some later horizons may have NaN due to lost observations
        valid_count = np.sum(~np.isnan(result.irf))
        assert valid_count >= 20

    def test_many_controls(self, sample_data):
        """Test with multiple control variables."""
        # Add more controls
        sample_data = sample_data.copy()
        sample_data["control2"] = np.random.randn(len(sample_data))
        sample_data["control3"] = np.random.randn(len(sample_data))

        lp = LocalProjections(sample_data, horizon=6)
        result = lp.fit(
            outcome="outcome",
            shock="shock",
            controls=["control", "control2", "control3"],
            n_lags=2,
            verbose=False,
        )

        assert result.irf is not None

    def test_no_lags(self, sample_data):
        """Test with no lags."""
        lp = LocalProjections(sample_data, horizon=6)
        result = lp.fit(
            outcome="outcome",
            shock="shock",
            n_lags=0,
            verbose=False,
        )

        assert result.irf is not None
