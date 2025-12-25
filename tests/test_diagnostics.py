"""Tests for LP-IV diagnostics plotting module."""

import numpy as np
import pandas as pd
import pytest
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from macro_toolkit.plotting.diagnostics import (
    DiagnosticsPlotter,
    plot_first_stage_fstat,
    plot_first_stage_coef,
    plot_diagnostics,
    plot_instrument_comparison,
    STOCK_YOGO_CRITICAL,
)


@pytest.fixture(autouse=True)
def cleanup_plots():
    """Close all plots after each test."""
    yield
    plt.close('all')


class TestDiagnosticsPlotterInit:
    """Tests for DiagnosticsPlotter initialization."""

    def test_init_default(self):
        """Test default initialization."""
        plotter = DiagnosticsPlotter()

        assert plotter.style == "publication"
        assert "main" in plotter.colors
        assert "threshold" in plotter.colors
        assert plotter.fig is None
        assert plotter.axes is None

    def test_init_publication_style(self):
        """Test publication style."""
        plotter = DiagnosticsPlotter(style="publication")

        assert plotter.style == "publication"

    def test_init_presentation_style(self):
        """Test presentation style."""
        plotter = DiagnosticsPlotter(style="presentation")

        assert plotter.style == "presentation"

    def test_init_custom_colors(self):
        """Test custom color palette."""
        custom_colors = {"main": "#FF0000", "threshold": "#00FF00"}
        plotter = DiagnosticsPlotter(colors=custom_colors)

        assert plotter.colors["main"] == "#FF0000"
        assert plotter.colors["threshold"] == "#00FF00"


class TestPlotFirstStageFstat:
    """Tests for plot_first_stage_fstat method."""

    def test_plot_fstat_basic(self, sample_lpiv_result):
        """Test basic F-stat plotting."""
        plotter = DiagnosticsPlotter()
        fig = plotter.plot_first_stage_fstat(sample_lpiv_result)

        assert fig is not None
        assert isinstance(fig, plt.Figure)
        assert plotter.fig is fig

    def test_plot_fstat_with_title(self, sample_lpiv_result):
        """Test F-stat plot with title."""
        plotter = DiagnosticsPlotter()
        fig = plotter.plot_first_stage_fstat(
            sample_lpiv_result,
            title="Custom Title",
        )

        ax = fig.axes[0]
        assert ax.get_title() == "Custom Title"

    def test_plot_fstat_with_labels(self, sample_lpiv_result):
        """Test F-stat plot with custom labels."""
        plotter = DiagnosticsPlotter()
        fig = plotter.plot_first_stage_fstat(
            sample_lpiv_result,
            xlabel="Custom X",
            ylabel="Custom Y",
        )

        ax = fig.axes[0]
        assert ax.get_xlabel() == "Custom X"
        assert ax.get_ylabel() == "Custom Y"

    def test_plot_fstat_custom_threshold(self, sample_lpiv_result):
        """Test F-stat plot with custom threshold."""
        plotter = DiagnosticsPlotter()
        fig = plotter.plot_first_stage_fstat(
            sample_lpiv_result,
            threshold=15.0,
            threshold_label="Custom Threshold",
        )

        ax = fig.axes[0]
        # Check that threshold line exists
        lines = ax.get_lines()
        assert len(lines) >= 2  # F-stat line + threshold line

    def test_plot_fstat_no_threshold(self, sample_lpiv_result):
        """Test F-stat plot without threshold line."""
        plotter = DiagnosticsPlotter()
        fig = plotter.plot_first_stage_fstat(
            sample_lpiv_result,
            show_threshold=False,
        )

        ax = fig.axes[0]
        lines = ax.get_lines()
        # Should have fewer lines without threshold
        assert len(lines) == 1  # Just F-stat line

    def test_plot_fstat_no_shade(self, sample_lpiv_result):
        """Test F-stat plot without weak region shading."""
        plotter = DiagnosticsPlotter()
        fig = plotter.plot_first_stage_fstat(
            sample_lpiv_result,
            shade_weak=False,
        )

        assert fig is not None

    def test_plot_fstat_custom_figsize(self, sample_lpiv_result):
        """Test F-stat plot with custom figure size."""
        plotter = DiagnosticsPlotter()
        fig = plotter.plot_first_stage_fstat(
            sample_lpiv_result,
            figsize=(12, 8),
        )

        size = fig.get_size_inches()
        assert abs(size[0] - 12) < 0.1
        assert abs(size[1] - 8) < 0.1

    def test_plot_fstat_on_existing_axes(self, sample_lpiv_result):
        """Test F-stat plotting on existing axes."""
        fig, ax = plt.subplots()
        plotter = DiagnosticsPlotter()

        result_fig = plotter.plot_first_stage_fstat(sample_lpiv_result, ax=ax)

        assert result_fig is fig


class TestPlotFirstStageCoef:
    """Tests for plot_first_stage_coef method."""

    def test_plot_coef_basic(self, sample_lpiv_result):
        """Test basic coefficient plotting."""
        plotter = DiagnosticsPlotter()
        fig = plotter.plot_first_stage_coef(sample_lpiv_result)

        assert fig is not None
        assert isinstance(fig, plt.Figure)

    def test_plot_coef_with_title(self, sample_lpiv_result):
        """Test coefficient plot with title."""
        plotter = DiagnosticsPlotter()
        fig = plotter.plot_first_stage_coef(
            sample_lpiv_result,
            title="Coefficient Plot",
        )

        ax = fig.axes[0]
        assert ax.get_title() == "Coefficient Plot"

    def test_plot_coef_with_labels(self, sample_lpiv_result):
        """Test coefficient plot with custom labels."""
        plotter = DiagnosticsPlotter()
        fig = plotter.plot_first_stage_coef(
            sample_lpiv_result,
            xlabel="Horizon",
            ylabel="Coefficient",
        )

        ax = fig.axes[0]
        assert ax.get_xlabel() == "Horizon"
        assert ax.get_ylabel() == "Coefficient"

    def test_plot_coef_no_zero_line(self, sample_lpiv_result):
        """Test coefficient plot without zero line."""
        plotter = DiagnosticsPlotter()
        fig = plotter.plot_first_stage_coef(
            sample_lpiv_result,
            show_zero=False,
        )

        assert fig is not None

    def test_plot_coef_on_existing_axes(self, sample_lpiv_result):
        """Test coefficient plotting on existing axes."""
        fig, ax = plt.subplots()
        plotter = DiagnosticsPlotter()

        result_fig = plotter.plot_first_stage_coef(sample_lpiv_result, ax=ax)

        assert result_fig is fig


class TestPlotDiagnostics:
    """Tests for plot_diagnostics method."""

    def test_plot_diagnostics_basic(self, sample_lpiv_result):
        """Test basic diagnostics panel."""
        plotter = DiagnosticsPlotter()
        fig = plotter.plot_diagnostics(sample_lpiv_result)

        assert fig is not None
        assert len(fig.axes) == 3

    def test_plot_diagnostics_with_title(self, sample_lpiv_result):
        """Test diagnostics panel with title."""
        plotter = DiagnosticsPlotter()
        fig = plotter.plot_diagnostics(
            sample_lpiv_result,
            title="LP-IV Diagnostics",
        )

        assert fig is not None

    def test_plot_diagnostics_custom_figsize(self, sample_lpiv_result):
        """Test diagnostics panel with custom figure size."""
        plotter = DiagnosticsPlotter()
        fig = plotter.plot_diagnostics(
            sample_lpiv_result,
            figsize=(18, 6),
        )

        size = fig.get_size_inches()
        assert abs(size[0] - 18) < 0.1
        assert abs(size[1] - 6) < 0.1


class TestPlotInstrumentComparison:
    """Tests for plot_instrument_comparison method."""

    def test_plot_comparison_fstat(self, sample_lpiv_result):
        """Test instrument comparison for F-stat."""
        plotter = DiagnosticsPlotter()
        fig = plotter.plot_instrument_comparison(
            [sample_lpiv_result, sample_lpiv_result],
            labels=["Instrument 1", "Instrument 2"],
            metric="fstat",
        )

        assert fig is not None
        ax = fig.axes[0]
        legend = ax.get_legend()
        assert legend is not None

    def test_plot_comparison_coef(self, sample_lpiv_result):
        """Test instrument comparison for coefficients."""
        plotter = DiagnosticsPlotter()
        fig = plotter.plot_instrument_comparison(
            [sample_lpiv_result, sample_lpiv_result],
            labels=["A", "B"],
            metric="coef",
        )

        assert fig is not None

    def test_plot_comparison_r2(self, sample_lpiv_result):
        """Test instrument comparison for R²."""
        plotter = DiagnosticsPlotter()
        fig = plotter.plot_instrument_comparison(
            [sample_lpiv_result, sample_lpiv_result],
            labels=["X", "Y"],
            metric="r2",
        )

        assert fig is not None

    def test_plot_comparison_invalid_metric(self, sample_lpiv_result):
        """Test that invalid metric raises error."""
        plotter = DiagnosticsPlotter()

        with pytest.raises(ValueError, match="Unknown metric"):
            plotter.plot_instrument_comparison(
                [sample_lpiv_result],
                labels=["Test"],
                metric="invalid",
            )

    def test_plot_comparison_custom_colors(self, sample_lpiv_result):
        """Test comparison with custom colors."""
        plotter = DiagnosticsPlotter()
        fig = plotter.plot_instrument_comparison(
            [sample_lpiv_result, sample_lpiv_result],
            labels=["A", "B"],
            colors=["#FF0000", "#0000FF"],
        )

        assert fig is not None

    def test_plot_comparison_with_title(self, sample_lpiv_result):
        """Test comparison with custom title."""
        plotter = DiagnosticsPlotter()
        fig = plotter.plot_instrument_comparison(
            [sample_lpiv_result, sample_lpiv_result],
            labels=["A", "B"],
            title="Custom Title",
        )

        ax = fig.axes[0]
        assert ax.get_title() == "Custom Title"


class TestDiagnosticsPlotterSave:
    """Tests for DiagnosticsPlotter.save method."""

    def test_save_png(self, sample_lpiv_result, tmp_output_dir):
        """Test saving as PNG."""
        plotter = DiagnosticsPlotter()
        plotter.plot_first_stage_fstat(sample_lpiv_result)

        output_path = tmp_output_dir / "test_fstat.png"
        plotter.save(output_path)

        assert output_path.exists()
        assert output_path.stat().st_size > 0

    def test_save_pdf(self, sample_lpiv_result, tmp_output_dir):
        """Test saving as PDF."""
        plotter = DiagnosticsPlotter()
        plotter.plot_diagnostics(sample_lpiv_result)

        output_path = tmp_output_dir / "test_diagnostics.pdf"
        plotter.save(output_path)

        assert output_path.exists()
        assert output_path.stat().st_size > 0

    def test_save_creates_parent_directory(self, sample_lpiv_result, tmp_output_dir):
        """Test that parent directory is created."""
        plotter = DiagnosticsPlotter()
        plotter.plot_first_stage_fstat(sample_lpiv_result)

        output_path = tmp_output_dir / "subdir" / "test.png"
        plotter.save(output_path)

        assert output_path.parent.exists()
        assert output_path.exists()

    def test_save_without_plot_raises(self, tmp_output_dir):
        """Test that saving without plot raises error."""
        plotter = DiagnosticsPlotter()

        with pytest.raises(ValueError, match="No figure"):
            plotter.save(tmp_output_dir / "test.png")


class TestConvenienceFunctions:
    """Tests for convenience functions."""

    def test_plot_first_stage_fstat_func(self, sample_lpiv_result):
        """Test plot_first_stage_fstat convenience function."""
        fig = plot_first_stage_fstat(sample_lpiv_result)

        assert fig is not None
        assert isinstance(fig, plt.Figure)

    def test_plot_first_stage_fstat_with_save(self, sample_lpiv_result, tmp_output_dir):
        """Test plot_first_stage_fstat with save."""
        output_path = tmp_output_dir / "fstat.png"
        fig = plot_first_stage_fstat(sample_lpiv_result, save_path=str(output_path))

        assert fig is not None
        assert output_path.exists()

    def test_plot_first_stage_coef_func(self, sample_lpiv_result):
        """Test plot_first_stage_coef convenience function."""
        fig = plot_first_stage_coef(sample_lpiv_result)

        assert fig is not None
        assert isinstance(fig, plt.Figure)

    def test_plot_first_stage_coef_with_save(self, sample_lpiv_result, tmp_output_dir):
        """Test plot_first_stage_coef with save."""
        output_path = tmp_output_dir / "coef.png"
        fig = plot_first_stage_coef(sample_lpiv_result, save_path=str(output_path))

        assert fig is not None
        assert output_path.exists()

    def test_plot_diagnostics_func(self, sample_lpiv_result):
        """Test plot_diagnostics convenience function."""
        fig = plot_diagnostics(sample_lpiv_result)

        assert fig is not None
        assert len(fig.axes) == 3

    def test_plot_diagnostics_with_save(self, sample_lpiv_result, tmp_output_dir):
        """Test plot_diagnostics with save."""
        output_path = tmp_output_dir / "diagnostics.png"
        fig = plot_diagnostics(sample_lpiv_result, save_path=str(output_path))

        assert fig is not None
        assert output_path.exists()

    def test_plot_instrument_comparison_func(self, sample_lpiv_result):
        """Test plot_instrument_comparison convenience function."""
        fig = plot_instrument_comparison(
            [sample_lpiv_result, sample_lpiv_result],
            labels=["A", "B"],
        )

        assert fig is not None

    def test_plot_instrument_comparison_with_save(self, sample_lpiv_result, tmp_output_dir):
        """Test plot_instrument_comparison with save."""
        output_path = tmp_output_dir / "comparison.png"
        fig = plot_instrument_comparison(
            [sample_lpiv_result],
            labels=["Test"],
            save_path=str(output_path),
        )

        assert fig is not None
        assert output_path.exists()


class TestStockYogoCritical:
    """Tests for Stock-Yogo critical values constant."""

    def test_critical_values_structure(self):
        """Test that critical values dictionary has correct structure."""
        assert isinstance(STOCK_YOGO_CRITICAL, dict)
        assert "2sls_10pct_bias" in STOCK_YOGO_CRITICAL
        assert "rule_of_thumb" in STOCK_YOGO_CRITICAL

    def test_critical_values_reasonable(self):
        """Test that critical values are reasonable."""
        assert STOCK_YOGO_CRITICAL["rule_of_thumb"] == 10.0
        assert STOCK_YOGO_CRITICAL["2sls_10pct_bias"] == 10.0
        assert STOCK_YOGO_CRITICAL["2sls_5pct_bias"] > STOCK_YOGO_CRITICAL["2sls_10pct_bias"]
