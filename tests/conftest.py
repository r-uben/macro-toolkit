"""
Shared pytest fixtures for macro_toolkit test suite.

Provides:
- Synthetic macro panel data
- Synthetic shock series
- Mock FRED API
- Panel data fixtures
"""

import numpy as np
import pandas as pd
import pytest
from unittest.mock import Mock, patch, MagicMock
from dataclasses import dataclass


# =============================================================================
# Synthetic Data Fixtures
# =============================================================================

@pytest.fixture
def sample_data():
    """
    Create synthetic macro time series data for testing.

    Features:
    - Monthly frequency
    - 200 observations (about 16 years)
    - Shock with some persistence
    - Outcome that responds to shock with lag
    - Control variable
    """
    np.random.seed(42)
    n = 200

    dates = pd.date_range("2000-01-01", periods=n, freq="ME")

    # Generate shock with some persistence
    shock = np.random.randn(n) * 0.25
    for t in range(1, n):
        shock[t] += 0.2 * shock[t - 1]

    # Generate outcome that responds to shock with lag
    y = np.cumsum(np.random.randn(n) * 0.5 + 0.1)
    for t in range(3, n):
        y[t] -= 0.8 * shock[t - 3]

    # Control variable
    control = np.cumsum(np.random.randn(n) * 0.3)

    return pd.DataFrame({
        "outcome": y,
        "shock": shock,
        "control": control,
    }, index=dates)


@pytest.fixture
def sample_shock():
    """
    Create synthetic monetary policy shock series.

    Mimics high-frequency monetary surprise data with:
    - Mostly zeros (no surprise)
    - Occasional non-zero values around FOMC-like events
    - Realistic magnitude (25bp scale)
    """
    np.random.seed(123)
    n = 200

    dates = pd.date_range("2000-01-01", periods=n, freq="ME")

    # Create sparse shock series
    shock = np.zeros(n)

    # Add shocks roughly every 6 weeks (like FOMC)
    shock_indices = np.arange(0, n, 6)
    for idx in shock_indices:
        if idx < n:
            shock[idx] = np.random.randn() * 0.10  # 10bp std dev

    return pd.Series(shock, index=dates, name="monetary_shock")


@pytest.fixture
def macro_panel():
    """
    Create synthetic macro panel ready for LP estimation.

    Includes:
    - Log GDP (scaled by 100)
    - Federal funds rate
    - Unemployment
    - CPI (log scaled)
    - Monetary shock
    """
    np.random.seed(42)
    n = 200

    dates = pd.date_range("1990-01-01", periods=n, freq="ME")

    # Simulate macro variables
    ffr = np.cumsum(np.random.randn(n) * 0.1) + 5  # Mean around 5%
    ffr = np.clip(ffr, 0, 20)

    unemployment = np.cumsum(np.random.randn(n) * 0.05) + 5
    unemployment = np.clip(unemployment, 3, 12)

    log_gdp = np.cumsum(np.random.randn(n) * 0.3) + 950  # Log GDP * 100
    log_cpi = np.cumsum(np.random.randn(n) * 0.2 + 0.1) + 450

    # Monetary shock
    shock = np.zeros(n)
    for i in range(0, n, 8):
        if i < n:
            shock[i] = np.random.randn() * 0.08

    return pd.DataFrame({
        "federal_funds_rate": ffr,
        "unemployment": unemployment,
        "log_gdp_real": log_gdp,
        "log_cpi": log_cpi,
        "monetary_shock": shock,
    }, index=dates)


@pytest.fixture
def panel_data():
    """
    Create balanced panel data for testing.

    Features:
    - 5 entities
    - 50 time periods
    - Common shock across entities
    - Entity-specific variation
    """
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
    df.index = pd.to_datetime([dates[i % n_periods] for i in range(len(df))])
    return df


@pytest.fixture
def unbalanced_panel_data():
    """
    Create unbalanced panel data for testing.

    Includes:
    - Random gaps in observations
    - Different start dates for entities
    """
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
    df.index = pd.to_datetime([dates[i % n_periods] for i in range(len(records))][:len(df)])
    return df


# =============================================================================
# Mock FRED API Fixtures
# =============================================================================

@pytest.fixture
def mock_fred_series():
    """Create mock FRED series data."""
    np.random.seed(42)
    n = 100
    dates = pd.date_range("2015-01-01", periods=n, freq="ME")

    return {
        "FEDFUNDS": pd.Series(np.random.uniform(0, 2, n), index=dates, name="FEDFUNDS"),
        "GDPC1": pd.Series(np.random.uniform(15000, 20000, n), index=dates, name="GDPC1"),
        "UNRATE": pd.Series(np.random.uniform(3, 10, n), index=dates, name="UNRATE"),
        "CPIAUCSL": pd.Series(np.random.uniform(250, 300, n), index=dates, name="CPIAUCSL"),
        "GS10": pd.Series(np.random.uniform(1, 4, n), index=dates, name="GS10"),
        "SP500": pd.Series(np.random.uniform(2000, 4000, n), index=dates, name="SP500"),
        "INDPRO": pd.Series(np.random.uniform(100, 110, n), index=dates, name="INDPRO"),
    }


@pytest.fixture
def mock_fred_api(mock_fred_series):
    """
    Create mock FRED API for testing FREDLoader without network calls.

    Usage:
        def test_fred(mock_fred_api):
            with patch('macro_toolkit.data.fred.Fred', return_value=mock_fred_api):
                loader = FREDLoader(api_key="test_key")
                data = loader.get_series("FEDFUNDS")
    """
    mock_fred = Mock()

    def get_series_side_effect(series_id, **kwargs):
        if series_id in mock_fred_series:
            series = mock_fred_series[series_id].copy()
            start = kwargs.get("observation_start")
            end = kwargs.get("observation_end")
            if start:
                series = series[series.index >= start]
            if end:
                series = series[series.index <= end]
            return series
        raise ValueError(f"Unknown series: {series_id}")

    mock_fred.get_series = Mock(side_effect=get_series_side_effect)

    # Mock search results
    mock_search_df = pd.DataFrame({
        "id": ["GDPC1", "GDP"],
        "title": ["Real GDP", "Nominal GDP"],
        "frequency": ["Quarterly", "Quarterly"],
        "units": ["Billions", "Billions"],
        "seasonal_adjustment": ["Seasonally Adjusted", "Seasonally Adjusted"],
    })
    mock_fred.search = Mock(return_value=mock_search_df)

    return mock_fred


# =============================================================================
# IRF Result Fixtures
# =============================================================================

@pytest.fixture
def sample_irf_result():
    """Create sample IRFResult for testing plotting."""
    from macro_toolkit.estimation.local_projections import IRFResult

    np.random.seed(42)
    horizon = 24

    # Create realistic-looking IRF (negative response that mean-reverts)
    h = np.arange(horizon + 1)
    irf = -0.5 * np.exp(-h / 8) * np.sin(h / 6)
    se = 0.1 + 0.05 * np.sqrt(h)

    return IRFResult(
        irf=irf,
        se=se,
        ci_lower={
            68: irf - se,
            90: irf - 1.645 * se,
        },
        ci_upper={
            68: irf + se,
            90: irf + 1.645 * se,
        },
        horizons=h,
        n_obs=150,
        method="OLS",
        outcome_var="log_gdp_real",
        shock_var="monetary_shock",
        controls=["unemployment", "log_cpi"],
    )


@pytest.fixture
def sample_lpiv_result():
    """Create sample LPIVResult for testing."""
    from macro_toolkit.estimation.iv import LPIVResult

    np.random.seed(42)
    horizon = 24

    h = np.arange(horizon + 1)
    irf = -0.3 * np.exp(-h / 10)
    se = 0.15 + 0.03 * np.sqrt(h)
    fstat = np.random.uniform(15, 40, horizon + 1)

    return LPIVResult(
        irf=irf,
        se=se,
        ci_lower={68: irf - se, 90: irf - 1.645 * se},
        ci_upper={68: irf + se, 90: irf + 1.645 * se},
        horizons=h,
        n_obs=150,
        method="LP-IV",
        outcome_var="log_gdp_real",
        shock_var="federal_funds_rate",
        controls=["unemployment"],
        first_stage_fstat=fstat,
        first_stage_r2=np.random.uniform(0.1, 0.3, horizon + 1),
        first_stage_coef=np.random.uniform(0.5, 1.5, horizon + 1),
        weak_instrument_flags=fstat < 10,
        endogenous_var="federal_funds_rate",
        instrument_var="monetary_shock",
    )


# =============================================================================
# LP-IV Data Fixtures
# =============================================================================

@pytest.fixture
def lpiv_data():
    """
    Create data suitable for LP-IV estimation.

    Features:
    - Endogenous policy variable (correlated with outcome)
    - External instrument (correlated with policy, not outcome)
    """
    np.random.seed(42)
    n = 200

    dates = pd.date_range("2000-01-01", periods=n, freq="ME")

    # Instrument (high-frequency surprise) - exogenous
    instrument = np.random.randn(n) * 0.10

    # Add some persistence to mimic real surprises
    for t in range(1, n):
        instrument[t] += 0.1 * instrument[t - 1]

    # Endogenous policy variable (FFR)
    # Responds to instrument plus endogenous component
    policy = np.zeros(n)
    policy[0] = 5.0
    for t in range(1, n):
        # Fed responds to instrument
        policy[t] = policy[t - 1] + 0.8 * instrument[t] + np.random.randn() * 0.1
    policy = np.clip(policy, 0, 15)

    # Outcome (GDP)
    # Responds to true policy shocks (through instrument)
    outcome = np.zeros(n)
    outcome[0] = 950
    for t in range(1, n):
        # Outcome responds to policy with lag, but we observe it with noise
        if t >= 4:
            outcome[t] = outcome[t - 1] - 0.3 * instrument[t - 4] + np.random.randn() * 0.5
        else:
            outcome[t] = outcome[t - 1] + np.random.randn() * 0.5

    # Control
    control = np.cumsum(np.random.randn(n) * 0.2)

    return pd.DataFrame({
        "outcome": outcome,
        "policy": policy,
        "instrument": instrument,
        "control": control,
    }, index=dates)


# =============================================================================
# Utility Fixtures
# =============================================================================

@pytest.fixture
def tmp_output_dir(tmp_path):
    """Create temporary directory for test outputs."""
    output_dir = tmp_path / "test_output"
    output_dir.mkdir()
    return output_dir


# =============================================================================
# Sample Series Fixtures (for transforms testing)
# =============================================================================

@pytest.fixture
def sample_series():
    """Create a simple time series for testing transforms."""
    np.random.seed(42)
    dates = pd.date_range("2000-01-01", periods=100, freq="ME")
    values = 100 * np.exp(np.cumsum(np.random.randn(100) * 0.01))
    return pd.Series(values, index=dates, name="test_series")


@pytest.fixture
def sample_series_with_issues():
    """Create a series with zeros, negatives, and NaN for edge case testing."""
    np.random.seed(42)
    dates = pd.date_range("2000-01-01", periods=50, freq="ME")
    values = np.random.randn(50) * 10 + 100
    values[5] = 0
    values[10] = -5
    values[15] = np.nan
    return pd.Series(values, index=dates, name="problematic_series")


@pytest.fixture
def quarterly_series():
    """Create a quarterly time series for frequency conversion testing."""
    np.random.seed(42)
    dates = pd.date_range("2000-01-01", periods=40, freq="Q")
    values = np.cumsum(np.random.randn(40) * 0.5) + 100
    return pd.Series(values, index=dates, name="quarterly_data")


# =============================================================================
# FOMC Calendar Fixtures
# =============================================================================

@pytest.fixture
def fomc_test_dates():
    """Known FOMC meeting dates and non-meeting dates for testing."""
    return {
        # Meeting dates (True)
        "2020-03-15": True,  # Emergency COVID meeting
        "2020-03-03": True,  # Emergency COVID meeting
        "2023-12-13": True,  # Regular December 2023
        "2015-12-16": True,  # Liftoff meeting
        "2008-12-16": True,  # ZLB meeting
        # Non-meeting dates (False)
        "2020-04-01": False,
        "2023-01-15": False,
        "2010-06-01": False,
    }


@pytest.fixture
def sample_df_with_dates():
    """Create a DataFrame spanning various regime periods for testing."""
    np.random.seed(42)
    dates = pd.date_range("2005-01-01", periods=200, freq="ME")
    values = np.random.randn(200)
    return pd.DataFrame({"value": values}, index=dates)


# =============================================================================
# Regime Filter Fixtures
# =============================================================================

@pytest.fixture
def regime_test_periods():
    """Test data for regime filtering."""
    return {
        "zlb_1_middle": ("2012-06-15", "zlb_1", True),
        "zlb_1_before": ("2008-01-15", "zlb_1", False),
        "covid_middle": ("2020-06-15", "covid", True),
        "covid_after": ("2022-06-15", "covid", False),
        "gfc_middle": ("2008-06-15", "gfc", True),
        "great_moderation": ("2000-01-15", "great_moderation", True),
    }
