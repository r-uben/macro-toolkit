"""
Integration tests for macro_toolkit.

Tests complete workflows from data loading through estimation and visualization.
"""

import numpy as np
import pandas as pd
import pytest
from unittest.mock import patch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


class TestLocalProjectionsWorkflow:
    """Integration tests for LP estimation workflow."""

    def test_basic_lp_workflow(self, macro_panel):
        """Test complete LP workflow: data -> estimation -> results."""
        from macro_toolkit.estimation import LocalProjections

        # 1. Prepare data
        data = macro_panel.copy()
        assert len(data) > 50

        # 2. Initialize estimator
        lp = LocalProjections(data, horizon=12)

        # 3. Fit model
        result = lp.fit(
            outcome="log_gdp_real",
            shock="monetary_shock",
            controls=["unemployment", "log_cpi"],
            n_lags=4,
            verbose=False,
        )

        # 4. Verify results
        assert result.irf is not None
        assert len(result.irf) == 13
        assert result.se is not None
        assert result.n_obs > 0
        assert 68 in result.ci_lower
        assert 90 in result.ci_lower

        # 5. Convert to DataFrame
        df = result.to_dataframe()
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 13

    def test_lp_with_regime_filtering(self, macro_panel):
        """Test LP with regime filtering."""
        from macro_toolkit.estimation import LocalProjections
        from macro_toolkit.data.calendar import RegimeFilter

        # 1. Filter out COVID period
        rf = RegimeFilter()
        rf.add_custom_regime("test_exclusion", "2010-01-01", "2010-12-31")
        filtered_data = rf.exclude(macro_panel, "test_exclusion")

        # 2. Estimate LP
        lp = LocalProjections(filtered_data, horizon=12)
        result = lp.fit(
            outcome="log_gdp_real",
            shock="monetary_shock",
            n_lags=4,
            verbose=False,
        )

        # 3. Verify
        assert result.irf is not None
        assert result.n_obs < len(macro_panel)

    def test_lp_with_normalization(self, macro_panel):
        """Test LP with shock normalization."""
        from macro_toolkit.estimation import LocalProjections

        # 1. Estimate LP
        lp = LocalProjections(macro_panel, horizon=12)
        result = lp.fit(
            outcome="log_gdp_real",
            shock="monetary_shock",
            n_lags=4,
            verbose=False,
        )

        # 2. Normalize to 25bp impact
        if not np.isnan(result.irf[0]) and result.irf[0] != 0:
            normalized = lp.normalize_to_impact(target=0.25)
            assert normalized.irf[0] == pytest.approx(0.25)
            assert "normalized" in normalized.method.lower()

    def test_lp_with_plotting(self, macro_panel, tmp_output_dir):
        """Test LP with IRF plotting."""
        from macro_toolkit.estimation import LocalProjections
        from macro_toolkit.plotting import IRFPlotter

        # 1. Estimate LP
        lp = LocalProjections(macro_panel, horizon=12)
        result = lp.fit(
            outcome="log_gdp_real",
            shock="monetary_shock",
            n_lags=4,
            verbose=False,
        )

        # 2. Plot results
        plotter = IRFPlotter()
        fig = plotter.plot(
            result,
            title="GDP Response to Monetary Shock",
            ylabel="Percent",
        )

        assert fig is not None

        # 3. Save figure
        output_path = tmp_output_dir / "irf_test.png"
        plotter.save(output_path)
        assert output_path.exists()

        plt.close('all')


class TestPanelLPWorkflow:
    """Integration tests for panel LP workflow."""

    def test_panel_lp_workflow(self, panel_data):
        """Test complete panel LP workflow."""
        from macro_toolkit.estimation import LocalProjections

        # 1. Estimate panel LP
        lp = LocalProjections(panel_data, horizon=8)
        result = lp.fit(
            outcome="outcome",
            shock="shock",
            controls=["control"],
            entity="entity",
            cov_type="driscoll-kraay",
            entity_effects=True,
            n_lags=2,
            verbose=False,
        )

        # 2. Verify results
        assert result.irf is not None
        assert "entity FE" in result.method
        assert "DK SE" in result.method
        assert result.n_obs > 0

    def test_panel_vs_timeseries_comparison(self, panel_data):
        """Compare panel and time-series LP estimates."""
        from macro_toolkit.estimation import LocalProjections

        # 1. Panel LP
        lp_panel = LocalProjections(panel_data, horizon=8)
        result_panel = lp_panel.fit(
            outcome="outcome",
            shock="shock",
            entity="entity",
            n_lags=2,
            verbose=False,
        )

        # 2. Time-series LP (using first entity only)
        first_entity = panel_data[panel_data["entity"] == "entity_0"].copy()
        lp_ts = LocalProjections(first_entity, horizon=8)
        result_ts = lp_ts.fit(
            outcome="outcome",
            shock="shock",
            n_lags=2,
            verbose=False,
        )

        # 3. Both should produce results
        assert result_panel.irf is not None
        assert result_ts.irf is not None

        # Panel should use more observations
        assert result_panel.n_obs > result_ts.n_obs


class TestLPIVWorkflow:
    """Integration tests for LP-IV workflow."""

    def test_lpiv_workflow(self, lpiv_data):
        """Test complete LP-IV workflow."""
        from macro_toolkit.estimation import LPIV
        from macro_toolkit.plotting import IRFPlotter

        # 1. Estimate LP-IV
        lpiv = LPIV(lpiv_data, horizon=12)
        result = lpiv.fit(
            outcome="outcome",
            endogenous="policy",
            instrument="instrument",
            controls=["control"],
            n_lags=4,
            verbose=False,
        )

        # 2. Verify results
        assert result.irf is not None
        assert result.first_stage_fstat is not None
        assert result.first_stage_r2 is not None
        assert result.weak_instrument_flags is not None

        # 3. Plot results
        plotter = IRFPlotter()
        fig = plotter.plot(result, title="LP-IV Response")
        assert fig is not None

        plt.close('all')

    def test_lpiv_first_stage_diagnostics(self, lpiv_data):
        """Test LP-IV first stage diagnostics."""
        from macro_toolkit.estimation import LPIV

        # 1. Estimate LP-IV
        lpiv = LPIV(lpiv_data, horizon=12, weak_iv_threshold=10.0)
        result = lpiv.fit(
            outcome="outcome",
            endogenous="policy",
            instrument="instrument",
            n_lags=4,
            verbose=False,
        )

        # 2. Check diagnostics
        assert len(result.first_stage_fstat) == 13
        assert len(result.first_stage_r2) == 13
        assert len(result.weak_instrument_flags) == 13

        # 3. Verify flags match threshold
        for h in range(len(result.first_stage_fstat)):
            if not np.isnan(result.first_stage_fstat[h]):
                expected_weak = result.first_stage_fstat[h] < 10.0
                assert result.weak_instrument_flags[h] == expected_weak


class TestDataTransformWorkflow:
    """Integration tests for data transformation workflow."""

    def test_transform_workflow(self, sample_data):
        """Test data transformation workflow."""
        from macro_toolkit.data.transforms import (
            log_transform,
            diff,
            standardize,
        )

        # 1. Get a positive series (add constant to make positive)
        series = sample_data["outcome"] + 200

        # 2. Apply log transform
        log_series = log_transform(series, scale=100)
        assert not log_series.isna().all()

        # 3. Take first difference
        diff_series = diff(log_series)
        assert len(diff_series) == len(log_series)

        # 4. Standardize
        std_series = standardize(diff_series.dropna())
        assert abs(std_series.mean()) < 0.01
        assert abs(std_series.std() - 1.0) < 0.01


class TestCalendarIntegrationWorkflow:
    """Integration tests for calendar utilities workflow."""

    def test_fomc_calendar_workflow(self):
        """Test FOMC calendar workflow."""
        from macro_toolkit.data.calendar import FOMCCalendar, RegimeFilter

        # 1. Create calendar
        cal = FOMCCalendar()

        # 2. Get meetings in range
        meetings = cal.get_meetings_in_range("2020-01-01", "2020-12-31")
        assert len(meetings) > 0

        # 3. Check known emergency meetings
        assert pd.Timestamp("2020-03-03") in meetings  # Emergency cut
        assert pd.Timestamp("2020-03-15") in meetings  # Emergency QE

        # 4. Create regime filter
        rf = RegimeFilter()

        # 5. Verify COVID period is defined
        assert "covid" in rf.list_regimes()


class TestSmoothingWorkflow:
    """Integration tests for IRF smoothing workflow."""

    def test_smoothing_workflow(self, macro_panel):
        """Test IRF smoothing workflow."""
        from macro_toolkit.estimation import LocalProjections
        from macro_toolkit.utils.smoothing import smooth_ma, smooth_lowess

        # 1. Estimate LP
        lp = LocalProjections(macro_panel, horizon=24)
        result = lp.fit(
            outcome="log_gdp_real",
            shock="monetary_shock",
            n_lags=4,
            verbose=False,
        )

        # 2. Get raw IRF
        raw_irf = result.irf

        # 3. Apply smoothing
        smooth_irf_ma = smooth_ma(raw_irf, window=3)
        smooth_irf_lowess = smooth_lowess(raw_irf, frac=0.25)

        # 4. Verify
        assert len(smooth_irf_ma) == len(raw_irf)
        assert len(smooth_irf_lowess) == len(raw_irf)

        # Impact should be preserved
        assert smooth_irf_ma[0] == raw_irf[0]
        assert smooth_irf_lowess[0] == raw_irf[0]


class TestMultiPanelPlotWorkflow:
    """Integration tests for multi-panel plotting."""

    def test_multi_outcome_plot(self, macro_panel, tmp_output_dir):
        """Test plotting multiple outcomes."""
        from macro_toolkit.estimation import LocalProjections
        from macro_toolkit.plotting import IRFPlotter

        # 1. Estimate LP for multiple outcomes
        results = {}
        for outcome in ["log_gdp_real", "unemployment", "log_cpi"]:
            lp = LocalProjections(macro_panel, horizon=12)
            results[outcome] = lp.fit(
                outcome=outcome,
                shock="monetary_shock",
                n_lags=4,
                verbose=False,
            )

        # 2. Create panel plot
        plotter = IRFPlotter()
        fig = plotter.plot_panel(results, layout=(2, 2))

        assert fig is not None
        assert len(fig.axes) >= 3

        # 3. Save
        output_path = tmp_output_dir / "multi_irf.png"
        plotter.save(output_path)
        assert output_path.exists()

        plt.close('all')


class TestErrorHandlingWorkflow:
    """Integration tests for error handling."""

    def test_missing_data_handling(self):
        """Test handling of missing data."""
        from macro_toolkit.estimation import LocalProjections

        # Create data with some NaN
        np.random.seed(42)
        dates = pd.date_range("2000-01-01", periods=100, freq="ME")
        data = pd.DataFrame({
            "outcome": np.random.randn(100),
            "shock": np.random.randn(100),
        }, index=dates)

        # Add some NaN
        data.loc[data.index[10:15], "outcome"] = np.nan

        # Should still work (NaN rows dropped during estimation)
        lp = LocalProjections(data, horizon=8)
        result = lp.fit(
            outcome="outcome",
            shock="shock",
            n_lags=2,
            verbose=False,
        )

        assert result.irf is not None
        assert result.n_obs < len(data)


class TestCompleteAnalysisWorkflow:
    """Full end-to-end analysis workflow test."""

    def test_monetary_policy_analysis(self, macro_panel, tmp_output_dir):
        """Simulate a complete monetary policy analysis."""
        from macro_toolkit.estimation import LocalProjections
        from macro_toolkit.data.calendar import RegimeFilter
        from macro_toolkit.plotting import IRFPlotter
        from macro_toolkit.utils.smoothing import smooth_ma

        # 1. Data preparation
        rf = RegimeFilter()
        # Don't exclude any real period - our data is synthetic

        # 2. Estimate baseline LP
        lp = LocalProjections(macro_panel, horizon=24)
        result = lp.fit(
            outcome="log_gdp_real",
            shock="monetary_shock",
            controls=["unemployment", "log_cpi"],
            n_lags=4,
            verbose=False,
        )

        # 3. Smooth the IRF
        smoothed_irf = smooth_ma(result.irf, window=3)

        # 4. Verify reasonable results
        assert not np.isnan(result.irf).all()
        assert result.n_obs > 50

        # 5. Create visualization
        plotter = IRFPlotter(style="publication")

        # Main result plot
        fig = plotter.plot(
            result,
            title="GDP Response to Monetary Shock",
            ylabel="Log Points",
        )
        plotter.save(tmp_output_dir / "gdp_response.png")

        plt.close('all')

        # 6. Verify outputs
        assert (tmp_output_dir / "gdp_response.png").exists()
        assert (tmp_output_dir / "gdp_response.pdf").exists()


class TestBootstrapWorkflow:
    """Integration tests for bootstrap inference workflow."""

    @pytest.mark.slow
    def test_bootstrap_comparison(self, sample_data):
        """Compare HAC and bootstrap inference."""
        from macro_toolkit.estimation import LocalProjections

        # HAC inference
        lp = LocalProjections(sample_data, horizon=8)
        result_hac = lp.fit(
            outcome="outcome",
            shock="shock",
            n_lags=2,
            inference="hac",
            verbose=False,
        )

        # Bootstrap inference
        result_boot = lp.fit(
            outcome="outcome",
            shock="shock",
            n_lags=2,
            inference="bootstrap",
            n_bootstrap=100,
            verbose=False,
        )

        # Point estimates should match
        np.testing.assert_allclose(result_hac.irf, result_boot.irf)

        # Both should have valid SEs
        assert not np.isnan(result_hac.se).all()
        assert not np.isnan(result_boot.se).all()
