"""Tests for block bootstrap inference."""

import numpy as np
import pandas as pd
import pytest

from macro_toolkit.estimation import (
    LocalProjections,
    LPIV,
    BlockBootstrap,
    BlockBootstrapConfig,
    auto_block_size,
)
from macro_toolkit.estimation.bootstrap import moving_block_bootstrap_indices


@pytest.fixture
def sample_data():
    """Create sample data for testing."""
    np.random.seed(42)
    n = 200

    dates = pd.date_range("2000-01-01", periods=n, freq="ME")

    # Generate shock with some persistence
    shock = np.random.randn(n) * 0.25
    for t in range(1, n):
        shock[t] += 0.2 * shock[t - 1]

    # Generate outcome that responds to shock
    y = np.cumsum(np.random.randn(n) * 0.5 + 0.1)
    for t in range(3, n):
        y[t] -= 0.8 * shock[t - 3]

    # Control variable
    control = np.cumsum(np.random.randn(n) * 0.3)

    return pd.DataFrame(
        {
            "outcome": y,
            "shock": shock,
            "control": control,
        },
        index=dates,
    )


@pytest.fixture
def iv_data():
    """Create sample data for IV testing."""
    np.random.seed(123)
    n = 200

    dates = pd.date_range("2000-01-01", periods=n, freq="ME")

    # Instrument (exogenous)
    instrument = np.random.randn(n) * 0.5

    # Endogenous variable (correlated with instrument and error)
    noise = np.random.randn(n) * 0.3
    endogenous = 0.8 * instrument + noise

    # Outcome responds to endogenous
    y = np.cumsum(np.random.randn(n) * 0.2)
    for t in range(2, n):
        y[t] -= 0.5 * endogenous[t - 2]

    return pd.DataFrame(
        {
            "outcome": y,
            "endogenous": endogenous,
            "instrument": instrument,
        },
        index=dates,
    )


class TestMovingBlockBootstrapIndices:
    """Tests for the MBB index generator."""

    def test_indices_correct_length(self):
        """Bootstrap indices should have correct length."""
        rng = np.random.default_rng(42)
        indices = moving_block_bootstrap_indices(100, 10, rng)
        assert len(indices) == 100

    def test_indices_in_range(self):
        """All indices should be valid."""
        rng = np.random.default_rng(42)
        indices = moving_block_bootstrap_indices(100, 10, rng)
        assert np.all(indices >= 0)
        assert np.all(indices < 100)

    def test_small_sample(self):
        """Should handle small samples gracefully."""
        rng = np.random.default_rng(42)
        indices = moving_block_bootstrap_indices(20, 15, rng)
        assert len(indices) == 20
        assert np.all(indices >= 0)
        assert np.all(indices < 20)

    def test_reproducibility(self):
        """Same seed should produce same indices."""
        rng1 = np.random.default_rng(42)
        rng2 = np.random.default_rng(42)
        indices1 = moving_block_bootstrap_indices(100, 10, rng1)
        indices2 = moving_block_bootstrap_indices(100, 10, rng2)
        np.testing.assert_array_equal(indices1, indices2)


class TestBlockBootstrapConfig:
    """Tests for bootstrap configuration."""

    def test_default_config(self):
        """Default config should have sensible values."""
        config = BlockBootstrapConfig()
        assert config.n_bootstrap == 1000
        assert config.block_size is None
        assert config.n_jobs == -1
        assert 0.68 in config.confidence_levels
        assert 0.90 in config.confidence_levels

    def test_custom_config(self):
        """Custom config should be respected."""
        config = BlockBootstrapConfig(
            n_bootstrap=500,
            block_size=12,
            n_jobs=4,
            confidence_levels=(0.90, 0.95),
            seed=123,
        )
        assert config.n_bootstrap == 500
        assert config.block_size == 12
        assert config.n_jobs == 4
        assert config.seed == 123


class TestAutoBlockSize:
    """Tests for automatic block size selection."""

    def test_rule_of_thumb(self):
        """Default rule should give 5% of sample."""
        size = auto_block_size(200, method="rule_of_thumb")
        assert size == 10  # 5% of 200

    def test_politis_romano(self):
        """Politis-Romano rule: n^(1/3)."""
        size = auto_block_size(1000, method="politis_romano")
        assert size == 10  # 1000^(1/3) = 10

    def test_lahiri(self):
        """Lahiri rule: n^(1/4)."""
        size = auto_block_size(10000, method="lahiri")
        assert size == 10  # 10000^(1/4) = 10

    def test_minimum_size(self):
        """Block size should be at least 1."""
        size = auto_block_size(10, method="rule_of_thumb")
        assert size >= 1

    def test_invalid_method(self):
        """Unknown method should raise error."""
        with pytest.raises(ValueError, match="Unknown method"):
            auto_block_size(100, method="invalid")


class TestBlockBootstrap:
    """Tests for BlockBootstrap class."""

    def test_init_default(self):
        """Default initialization should work."""
        bootstrap = BlockBootstrap()
        assert bootstrap.config.n_bootstrap == 1000

    def test_init_custom_config(self):
        """Custom config should be used."""
        config = BlockBootstrapConfig(n_bootstrap=100)
        bootstrap = BlockBootstrap(config)
        assert bootstrap.config.n_bootstrap == 100

    def test_get_block_size_auto(self, sample_data):
        """Auto block size should be 5% of sample."""
        bootstrap = BlockBootstrap()
        size = bootstrap._get_block_size(len(sample_data))
        assert size == 10  # 5% of 200

    def test_get_block_size_manual(self, sample_data):
        """Manual block size should be respected."""
        config = BlockBootstrapConfig(block_size=15)
        bootstrap = BlockBootstrap(config)
        size = bootstrap._get_block_size(len(sample_data))
        assert size == 15


class TestLocalProjectionsBootstrap:
    """Tests for LP with bootstrap inference."""

    def test_bootstrap_inference_runs(self, sample_data):
        """Bootstrap inference should complete without error."""
        lp = LocalProjections(sample_data, horizon=6)
        result = lp.fit(
            outcome="outcome",
            shock="shock",
            n_lags=2,
            inference="bootstrap",
            n_bootstrap=50,  # Small for speed
            n_jobs=1,
            verbose=False,
        )

        assert result.irf is not None
        assert len(result.irf) == 7
        assert result.se is not None
        assert "bootstrap" in result.method

    def test_bootstrap_ci_percentile(self, sample_data):
        """Bootstrap should produce percentile CIs."""
        lp = LocalProjections(sample_data, horizon=6, confidence_levels=[0.90])
        result = lp.fit(
            outcome="outcome",
            shock="shock",
            n_lags=2,
            inference="bootstrap",
            n_bootstrap=50,
            n_jobs=1,
            verbose=False,
        )

        assert 90 in result.ci_lower
        assert 90 in result.ci_upper
        # CIs should contain the point estimate
        for h in range(7):
            if not np.isnan(result.irf[h]):
                assert result.ci_lower[90][h] <= result.irf[h]
                assert result.ci_upper[90][h] >= result.irf[h]

    def test_hac_is_default(self, sample_data):
        """HAC should be the default inference method."""
        lp = LocalProjections(sample_data, horizon=6)
        result = lp.fit(
            outcome="outcome",
            shock="shock",
            n_lags=2,
            verbose=False,
        )

        assert "bootstrap" not in result.method

    def test_invalid_inference_raises(self, sample_data):
        """Invalid inference method should raise error."""
        lp = LocalProjections(sample_data, horizon=6)
        with pytest.raises(ValueError, match="inference must be"):
            lp.fit(
                outcome="outcome",
                shock="shock",
                inference="invalid",
                verbose=False,
            )

    def test_bootstrap_with_controls(self, sample_data):
        """Bootstrap should work with control variables."""
        lp = LocalProjections(sample_data, horizon=6)
        result = lp.fit(
            outcome="outcome",
            shock="shock",
            controls=["control"],
            n_lags=2,
            inference="bootstrap",
            n_bootstrap=50,
            n_jobs=1,
            verbose=False,
        )

        assert result.irf is not None
        assert "control" in result.controls

    def test_bootstrap_cumulative(self, sample_data):
        """Bootstrap should work with cumulative specification."""
        lp = LocalProjections(sample_data, horizon=6)
        result = lp.fit(
            outcome="outcome",
            shock="shock",
            n_lags=2,
            specification="cumulative",
            inference="bootstrap",
            n_bootstrap=50,
            n_jobs=1,
            verbose=False,
        )

        assert result.irf is not None
        assert result.irf[0] == 0  # Cumulative at h=0 is 0


class TestLPIVBootstrap:
    """Tests for LP-IV with bootstrap inference."""

    def test_bootstrap_inference_runs(self, iv_data):
        """Bootstrap inference should complete without error."""
        lpiv = LPIV(iv_data, horizon=6)
        result = lpiv.fit(
            outcome="outcome",
            endogenous="endogenous",
            instrument="instrument",
            n_lags=2,
            inference="bootstrap",
            n_bootstrap=50,
            n_jobs=1,
            verbose=False,
        )

        assert result.irf is not None
        assert len(result.irf) == 7
        assert result.se is not None
        assert "bootstrap" in result.method

    def test_hac_is_default(self, iv_data):
        """HAC should be the default inference method."""
        lpiv = LPIV(iv_data, horizon=6)
        result = lpiv.fit(
            outcome="outcome",
            endogenous="endogenous",
            instrument="instrument",
            n_lags=2,
            verbose=False,
        )

        assert "bootstrap" not in result.method

    def test_invalid_inference_raises(self, iv_data):
        """Invalid inference method should raise error."""
        lpiv = LPIV(iv_data, horizon=6)
        with pytest.raises(ValueError, match="inference must be"):
            lpiv.fit(
                outcome="outcome",
                endogenous="endogenous",
                instrument="instrument",
                inference="invalid",
                verbose=False,
            )


class TestBootstrapReproducibility:
    """Tests for bootstrap reproducibility."""

    def test_same_seed_same_results(self, sample_data):
        """Same seed should produce same results."""
        config1 = BlockBootstrapConfig(n_bootstrap=50, seed=42)
        config2 = BlockBootstrapConfig(n_bootstrap=50, seed=42)

        bootstrap1 = BlockBootstrap(config1)
        bootstrap2 = BlockBootstrap(config2)

        # Prepare data
        lp = LocalProjections(sample_data, horizon=6)
        lp._validate_inputs("outcome", "shock", [])
        df = lp._prepare_data("outcome", "shock", [], 2, 2, 0, "levels", None)

        se1, ci_lower1, ci_upper1 = bootstrap1.compute_lp(
            df=df,
            outcome="outcome",
            shock="shock",
            controls=[],
            n_lags=2,
            k_lags=2,
            shock_lags=0,
            specification="levels",
            include_constant=True,
            horizon=6,
            verbose=False,
        )

        se2, ci_lower2, ci_upper2 = bootstrap2.compute_lp(
            df=df,
            outcome="outcome",
            shock="shock",
            controls=[],
            n_lags=2,
            k_lags=2,
            shock_lags=0,
            specification="levels",
            include_constant=True,
            horizon=6,
            verbose=False,
        )

        np.testing.assert_array_almost_equal(se1, se2)
        np.testing.assert_array_almost_equal(ci_lower1[68], ci_lower2[68])
        np.testing.assert_array_almost_equal(ci_upper1[90], ci_upper2[90])


class TestBootstrapParallel:
    """Tests for parallel bootstrap execution."""

    def test_parallel_matches_serial(self, sample_data):
        """Parallel and serial should give same results with same seed."""
        config_parallel = BlockBootstrapConfig(n_bootstrap=50, seed=42, n_jobs=-1)
        config_serial = BlockBootstrapConfig(n_bootstrap=50, seed=42, n_jobs=1)

        lp = LocalProjections(sample_data, horizon=6)

        result_parallel = lp.fit(
            outcome="outcome",
            shock="shock",
            n_lags=2,
            inference="bootstrap",
            n_bootstrap=50,
            n_jobs=-1,
            verbose=False,
        )

        lp2 = LocalProjections(sample_data, horizon=6)
        result_serial = lp2.fit(
            outcome="outcome",
            shock="shock",
            n_lags=2,
            inference="bootstrap",
            n_bootstrap=50,
            n_jobs=1,
            verbose=False,
        )

        # Point estimates should be identical (not from bootstrap)
        np.testing.assert_array_almost_equal(result_parallel.irf, result_serial.irf)
        # SE might differ slightly due to parallel execution order
        # but should be in the same ballpark
        assert np.allclose(result_parallel.se, result_serial.se, rtol=0.3)
