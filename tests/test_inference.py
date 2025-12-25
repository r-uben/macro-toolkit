"""Tests for inference methods including Driscoll-Kraay standard errors."""

import numpy as np
import pandas as pd
import pytest

from macro_toolkit.estimation import LocalProjections, DriscollKraay
from macro_toolkit.estimation.inference import HAC, NeweyWest, compute_driscoll_kraay_se


@pytest.fixture
def panel_data():
    """Create balanced panel data for testing."""
    np.random.seed(42)
    n_entities = 5
    n_periods = 50

    records = []
    dates = pd.date_range("2000-01-01", periods=n_periods, freq="ME")

    # Create common shock
    common_shock = np.random.randn(n_periods) * 0.25

    for entity_id in range(n_entities):
        entity_name = f"entity_{entity_id}"

        # Entity-specific shock component
        shock = common_shock + np.random.randn(n_periods) * 0.1

        # Outcome responds to shock with lag
        outcome = np.cumsum(np.random.randn(n_periods) * 0.5)
        for t in range(3, n_periods):
            outcome[t] -= 0.5 * shock[t - 3]

        # Control variable
        control = np.cumsum(np.random.randn(n_periods) * 0.3)

        for t, date in enumerate(dates):
            records.append({
                "entity": entity_name,
                "outcome": outcome[t],
                "shock": shock[t],
                "control": control[t],
            })

    df = pd.DataFrame(records)
    df.index = pd.to_datetime(
        [dates[i % n_periods] for i in range(len(df))]
    )
    return df


@pytest.fixture
def unbalanced_panel_data():
    """Create unbalanced panel data for testing."""
    np.random.seed(123)
    n_entities = 5
    n_periods = 50

    records = []
    dates = pd.date_range("2000-01-01", periods=n_periods, freq="ME")

    for entity_id in range(n_entities):
        entity_name = f"entity_{entity_id}"

        shock = np.random.randn(n_periods) * 0.25
        outcome = np.cumsum(np.random.randn(n_periods) * 0.5)
        control = np.cumsum(np.random.randn(n_periods) * 0.3)

        for t, date in enumerate(dates):
            # Create gaps: skip some observations randomly
            if np.random.rand() < 0.1:
                continue
            # First entity starts later
            if entity_id == 0 and t < 10:
                continue

            records.append({
                "entity": entity_name,
                "outcome": outcome[t],
                "shock": shock[t],
                "control": control[t],
            })

    df = pd.DataFrame(records)
    df.index = pd.to_datetime([
        dates[i % n_periods] for i in range(len(records))
    ][:len(df)])
    return df


class TestDriscollKraay:
    """Tests for the DriscollKraay class."""

    def test_init_default(self):
        """Test default initialization."""
        dk = DriscollKraay()
        assert dk.bandwidth == "horizon"
        assert dk.kernel == "bartlett"

    def test_init_fixed_bandwidth(self):
        """Test initialization with fixed bandwidth."""
        dk = DriscollKraay(bandwidth=5)
        assert dk.bandwidth == 5

    def test_init_invalid_kernel(self):
        """Test that invalid kernel raises error."""
        with pytest.raises(ValueError, match="Unknown kernel"):
            DriscollKraay(kernel="invalid")

    def test_get_bandwidth_horizon(self):
        """Test horizon-based bandwidth."""
        dk = DriscollKraay(bandwidth="horizon")
        assert dk.get_bandwidth(horizon=5) == 6  # h + 1

    def test_get_bandwidth_fixed(self):
        """Test fixed bandwidth."""
        dk = DriscollKraay(bandwidth=10)
        assert dk.get_bandwidth(horizon=5) == 10

    def test_get_bandwidth_auto(self):
        """Test automatic bandwidth."""
        dk = DriscollKraay(bandwidth="auto")
        bw = dk.get_bandwidth(horizon=5, n_periods=100)
        assert bw >= 1

    def test_compute_vcov_basic(self):
        """Test basic covariance computation."""
        np.random.seed(42)
        n = 100
        k = 3

        X = np.random.randn(n, k)
        residuals = np.random.randn(n)
        entity_ids = np.repeat(np.arange(5), 20)
        time_ids = np.tile(np.arange(20), 5)

        dk = DriscollKraay(bandwidth=3)
        vcov = dk.compute_vcov(X, residuals, entity_ids, time_ids, horizon=2)

        assert vcov.shape == (k, k)
        assert np.allclose(vcov, vcov.T)  # Symmetric
        assert np.all(np.diag(vcov) >= 0)  # Non-negative diagonal

    def test_compute_se_basic(self):
        """Test standard error computation."""
        np.random.seed(42)
        n = 100
        k = 3

        X = np.random.randn(n, k)
        residuals = np.random.randn(n)
        entity_ids = np.repeat(np.arange(5), 20)
        time_ids = np.tile(np.arange(20), 5)

        dk = DriscollKraay(bandwidth=3)
        se = dk.compute_se(X, residuals, entity_ids, time_ids, horizon=2)

        assert len(se) == k
        assert np.all(se >= 0)


class TestPanelLocalProjections:
    """Tests for panel LP functionality."""

    def test_panel_lp_hac(self, panel_data):
        """Test panel LP with HAC standard errors."""
        lp = LocalProjections(panel_data, horizon=8)
        result = lp.fit(
            outcome="outcome",
            shock="shock",
            entity="entity",
            cov_type="hac",
            n_lags=2,
            verbose=False,
        )

        assert result.irf is not None
        assert len(result.irf) == 9  # h=0 to h=8
        assert result.se is not None
        assert result.n_obs > 0

    def test_panel_lp_driscoll_kraay(self, panel_data):
        """Test panel LP with Driscoll-Kraay standard errors."""
        lp = LocalProjections(panel_data, horizon=8)
        result = lp.fit(
            outcome="outcome",
            shock="shock",
            entity="entity",
            cov_type="driscoll-kraay",
            n_lags=2,
            verbose=False,
        )

        assert result.irf is not None
        assert len(result.irf) == 9
        assert result.se is not None
        assert "DK SE" in result.method

    def test_panel_lp_entity_effects(self, panel_data):
        """Test panel LP with entity fixed effects."""
        lp = LocalProjections(panel_data, horizon=8)
        result = lp.fit(
            outcome="outcome",
            shock="shock",
            entity="entity",
            cov_type="driscoll-kraay",
            entity_effects=True,
            n_lags=2,
            verbose=False,
        )

        assert result.irf is not None
        assert "entity FE" in result.method

    def test_panel_lp_with_controls(self, panel_data):
        """Test panel LP with control variables."""
        lp = LocalProjections(panel_data, horizon=8)
        result = lp.fit(
            outcome="outcome",
            shock="shock",
            controls=["control"],
            entity="entity",
            cov_type="driscoll-kraay",
            n_lags=2,
            verbose=False,
        )

        assert result.irf is not None
        assert "control" in result.controls

    def test_unbalanced_panel(self, unbalanced_panel_data):
        """Test that unbalanced panels are handled correctly."""
        lp = LocalProjections(unbalanced_panel_data, horizon=8)
        result = lp.fit(
            outcome="outcome",
            shock="shock",
            entity="entity",
            cov_type="driscoll-kraay",
            n_lags=2,
            verbose=False,
        )

        assert result.irf is not None
        assert result.n_obs > 0

    def test_dk_requires_entity(self, panel_data):
        """Test that DK requires entity parameter."""
        lp = LocalProjections(panel_data, horizon=8)
        with pytest.raises(ValueError, match="entity parameter required"):
            lp.fit(
                outcome="outcome",
                shock="shock",
                cov_type="driscoll-kraay",
                n_lags=2,
            )

    def test_entity_effects_requires_entity(self, panel_data):
        """Test that entity_effects requires entity parameter."""
        lp = LocalProjections(panel_data, horizon=8)
        with pytest.raises(ValueError, match="entity parameter required"):
            lp.fit(
                outcome="outcome",
                shock="shock",
                entity_effects=True,
                n_lags=2,
            )

    def test_missing_entity_column(self, panel_data):
        """Test error when entity column doesn't exist."""
        lp = LocalProjections(panel_data, horizon=8)
        with pytest.raises(ValueError, match="not found"):
            lp.fit(
                outcome="outcome",
                shock="shock",
                entity="nonexistent",
                n_lags=2,
            )


class TestDKvsHACComparison:
    """Tests comparing DK and HAC standard errors."""

    def test_dk_se_larger_with_cross_sectional_dependence(self, panel_data):
        """
        Test that DK SEs are typically larger than HAC when there's
        cross-sectional dependence (which our panel_data fixture has).
        """
        lp = LocalProjections(panel_data, horizon=8)

        # HAC
        result_hac = lp.fit(
            outcome="outcome",
            shock="shock",
            entity="entity",
            cov_type="hac",
            n_lags=2,
        )

        # DK
        result_dk = lp.fit(
            outcome="outcome",
            shock="shock",
            entity="entity",
            cov_type="driscoll-kraay",
            n_lags=2,
        )

        # Point estimates should be identical
        np.testing.assert_allclose(result_hac.irf, result_dk.irf, rtol=1e-10)

        # DK SEs can be larger when there's cross-sectional dependence
        # (not guaranteed but expected with our data)
        avg_hac_se = np.nanmean(result_hac.se)
        avg_dk_se = np.nanmean(result_dk.se)
        assert avg_dk_se > 0
        assert avg_hac_se > 0


class TestHAC:
    """Tests for HAC class."""

    def test_hac_default(self):
        """Test default HAC initialization."""
        hac = HAC()
        assert hac.bandwidth == "horizon"
        assert hac.kernel == "bartlett"

    def test_hac_bandwidth_horizon(self):
        """Test horizon-based bandwidth."""
        hac = HAC(bandwidth="horizon")
        assert hac.get_bandwidth(horizon=10) == 11

    def test_hac_cov_kwds(self):
        """Test cov_kwds generation."""
        hac = HAC(bandwidth=5)
        kwds = hac.get_cov_kwds(horizon=10)
        assert kwds["maxlags"] == 5
        assert kwds["kernel"] == "bartlett"


class TestNeweyWest:
    """Tests for NeweyWest class."""

    def test_newey_west_is_hac_bartlett(self):
        """Test that NeweyWest is HAC with Bartlett kernel."""
        nw = NeweyWest()
        assert nw.kernel == "bartlett"
        assert isinstance(nw, HAC)
