"""Tests for IRF plotting module."""

import numpy as np
import pandas as pd
import pytest
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for testing
import matplotlib.pyplot as plt

from macro_toolkit.plotting.irf import (
    IRFPlotter,
    plot_irf,
    plot_irf_panel,
    STYLE_DEFAULTS,
)


@pytest.fixture(autouse=True)
def cleanup_plots():
    """Close all plots after each test."""
    yield
    plt.close('all')


class TestIRFPlotterInit:
    """Tests for IRFPlotter initialization."""

    def test_init_default(self):
        """Test default initialization."""
        plotter = IRFPlotter()

        assert plotter.style == "publication"
        assert "main" in plotter.colors
        assert plotter.fig is None
        assert plotter.axes is None

    def test_init_publication_style(self):
        """Test publication style."""
        plotter = IRFPlotter(style="publication")

        assert plotter.style == "publication"

    def test_init_presentation_style(self):
        """Test presentation style."""
        plotter = IRFPlotter(style="presentation")

        assert plotter.style == "presentation"

    def test_init_custom_colors(self):
        """Test custom color palette."""
        custom_colors = {"main": "#FF0000", "comparison": "#00FF00"}
        plotter = IRFPlotter(colors=custom_colors)

        assert plotter.colors["main"] == "#FF0000"
        assert plotter.colors["comparison"] == "#00FF00"


class TestIRFPlotterPlot:
    """Tests for IRFPlotter.plot method."""

    def test_plot_basic(self, sample_irf_result):
        """Test basic IRF plot."""
        plotter = IRFPlotter()
        fig = plotter.plot(sample_irf_result)

        assert fig is not None
        assert isinstance(fig, plt.Figure)
        assert plotter.fig is fig

    def test_plot_with_title(self, sample_irf_result):
        """Test plot with title."""
        plotter = IRFPlotter()
        fig = plotter.plot(sample_irf_result, title="Test Title")

        ax = fig.axes[0]
        assert ax.get_title() == "Test Title"

    def test_plot_with_labels(self, sample_irf_result):
        """Test plot with axis labels."""
        plotter = IRFPlotter()
        fig = plotter.plot(
            sample_irf_result,
            xlabel="Custom X",
            ylabel="Custom Y",
        )

        ax = fig.axes[0]
        assert ax.get_xlabel() == "Custom X"
        assert ax.get_ylabel() == "Custom Y"

    def test_plot_with_legend(self, sample_irf_result):
        """Test plot with legend label."""
        plotter = IRFPlotter()
        fig = plotter.plot(sample_irf_result, label="GDP Response")

        ax = fig.axes[0]
        legend = ax.get_legend()
        assert legend is not None

    def test_plot_confidence_bands(self, sample_irf_result):
        """Test that confidence bands are plotted."""
        plotter = IRFPlotter()
        fig = plotter.plot(
            sample_irf_result,
            confidence_levels=[68, 90],
        )

        ax = fig.axes[0]
        # Should have line + fills for bands
        # Check that there are multiple collections (fill_between creates PolyCollections)
        assert len(ax.collections) >= 2  # At least 2 confidence bands

    def test_plot_zero_line(self, sample_irf_result):
        """Test that zero line is shown by default."""
        plotter = IRFPlotter()
        fig = plotter.plot(sample_irf_result, show_zero=True)

        ax = fig.axes[0]
        # Check for horizontal line at y=0
        lines = ax.get_lines()
        # At least one line should cross y=0
        assert len(lines) >= 1

    def test_plot_no_zero_line(self, sample_irf_result):
        """Test hiding zero line."""
        plotter = IRFPlotter()
        fig = plotter.plot(sample_irf_result, show_zero=False)

        ax = fig.axes[0]
        # Should have only the IRF line
        lines = ax.get_lines()
        assert len(lines) == 1  # Just the IRF line

    def test_plot_custom_color(self, sample_irf_result):
        """Test custom color."""
        plotter = IRFPlotter()
        fig = plotter.plot(sample_irf_result, color="#FF0000")

        ax = fig.axes[0]
        line = ax.get_lines()[0]
        # Color should be red
        color = line.get_color()
        assert color == "#FF0000" or color.lower() == "red"

    def test_plot_custom_linewidth(self, sample_irf_result):
        """Test custom line width."""
        plotter = IRFPlotter()
        fig = plotter.plot(sample_irf_result, linewidth=5.0)

        ax = fig.axes[0]
        line = ax.get_lines()[0]
        assert line.get_linewidth() == 5.0

    def test_plot_custom_figsize(self, sample_irf_result):
        """Test custom figure size."""
        plotter = IRFPlotter()
        fig = plotter.plot(sample_irf_result, figsize=(12, 8))

        # Figure size should be approximately as specified
        size = fig.get_size_inches()
        assert abs(size[0] - 12) < 0.1
        assert abs(size[1] - 8) < 0.1

    def test_plot_on_existing_axes(self, sample_irf_result):
        """Test plotting on existing axes."""
        fig, ax = plt.subplots()
        plotter = IRFPlotter()

        result_fig = plotter.plot(sample_irf_result, ax=ax)

        assert result_fig is fig


class TestIRFPlotterPlotPanel:
    """Tests for IRFPlotter.plot_panel method."""

    def test_plot_panel_basic(self, sample_irf_result):
        """Test basic panel plot."""
        plotter = IRFPlotter()

        results = {
            "gdp": sample_irf_result,
            "inflation": sample_irf_result,
        }

        fig = plotter.plot_panel(results)

        assert fig is not None
        assert len(fig.axes) >= 2

    def test_plot_panel_layout(self, sample_irf_result):
        """Test panel layout specification."""
        plotter = IRFPlotter()

        results = {f"var{i}": sample_irf_result for i in range(4)}

        fig = plotter.plot_panel(results, layout=(2, 2))

        # Should have 2x2 grid
        assert len(fig.axes) == 4

    def test_plot_panel_custom_titles(self, sample_irf_result):
        """Test custom titles for panels."""
        plotter = IRFPlotter()

        results = {"gdp": sample_irf_result, "cpi": sample_irf_result}
        titles = {"gdp": "GDP Response", "cpi": "CPI Response"}

        fig = plotter.plot_panel(results, titles=titles)

        axes = fig.axes
        assert axes[0].get_title() == "GDP Response"
        assert axes[1].get_title() == "CPI Response"

    def test_plot_panel_auto_layout(self, sample_irf_result):
        """Test automatic layout computation."""
        plotter = IRFPlotter()

        # 3 plots should create 2x2 grid with one empty
        results = {f"var{i}": sample_irf_result for i in range(3)}

        fig = plotter.plot_panel(results)

        # Should have 4 subplot positions (2x2)
        assert len(fig.axes) == 4


class TestIRFPlotterPlotComparison:
    """Tests for IRFPlotter.plot_comparison method."""

    def test_plot_comparison_basic(self, sample_irf_result):
        """Test basic comparison plot."""
        plotter = IRFPlotter()

        results = [sample_irf_result, sample_irf_result]
        labels = ["Model 1", "Model 2"]

        fig = plotter.plot_comparison(results, labels)

        assert fig is not None
        ax = fig.axes[0]
        legend = ax.get_legend()
        assert legend is not None

    def test_plot_comparison_custom_colors(self, sample_irf_result):
        """Test comparison with custom colors."""
        plotter = IRFPlotter()

        results = [sample_irf_result, sample_irf_result]
        labels = ["A", "B"]
        colors = ["#FF0000", "#0000FF"]

        fig = plotter.plot_comparison(results, labels, colors=colors)

        ax = fig.axes[0]
        lines = [l for l in ax.get_lines() if l.get_label() in labels]
        assert len(lines) == 2

    def test_plot_comparison_with_title(self, sample_irf_result):
        """Test comparison with title."""
        plotter = IRFPlotter()

        results = [sample_irf_result, sample_irf_result]
        labels = ["A", "B"]

        fig = plotter.plot_comparison(
            results, labels,
            title="Model Comparison",
        )

        ax = fig.axes[0]
        assert ax.get_title() == "Model Comparison"


class TestIRFPlotterSave:
    """Tests for IRFPlotter.save method."""

    def test_save_png(self, sample_irf_result, tmp_output_dir):
        """Test saving as PNG."""
        plotter = IRFPlotter()
        plotter.plot(sample_irf_result)

        output_path = tmp_output_dir / "test_irf.png"
        plotter.save(output_path)

        assert output_path.exists()
        assert output_path.stat().st_size > 0

    def test_save_pdf(self, sample_irf_result, tmp_output_dir):
        """Test saving as PDF."""
        plotter = IRFPlotter()
        plotter.plot(sample_irf_result)

        output_path = tmp_output_dir / "test_irf.pdf"
        plotter.save(output_path)

        assert output_path.exists()
        assert output_path.stat().st_size > 0

    def test_save_creates_pdf_from_png(self, sample_irf_result, tmp_output_dir):
        """Test that PNG save also creates PDF."""
        plotter = IRFPlotter()
        plotter.plot(sample_irf_result)

        output_path = tmp_output_dir / "test_irf.png"
        plotter.save(output_path)

        # Should also create PDF
        pdf_path = tmp_output_dir / "test_irf.pdf"
        assert pdf_path.exists()

    def test_save_creates_parent_directory(self, sample_irf_result, tmp_output_dir):
        """Test that parent directory is created."""
        plotter = IRFPlotter()
        plotter.plot(sample_irf_result)

        output_path = tmp_output_dir / "subdir" / "test_irf.png"
        plotter.save(output_path)

        assert output_path.parent.exists()
        assert output_path.exists()

    def test_save_without_plot_raises(self, tmp_output_dir):
        """Test that saving without plot raises error."""
        plotter = IRFPlotter()

        with pytest.raises(ValueError, match="No figure"):
            plotter.save(tmp_output_dir / "test.png")


class TestPlotIRFFunction:
    """Tests for plot_irf convenience function."""

    def test_plot_irf_basic(self, sample_irf_result):
        """Test basic plot_irf call."""
        fig = plot_irf(sample_irf_result)

        assert fig is not None
        assert isinstance(fig, plt.Figure)

    def test_plot_irf_with_save(self, sample_irf_result, tmp_output_dir):
        """Test plot_irf with save path."""
        output_path = tmp_output_dir / "test_irf.png"

        fig = plot_irf(sample_irf_result, save_path=str(output_path))

        assert fig is not None
        assert output_path.exists()

    def test_plot_irf_with_title(self, sample_irf_result):
        """Test plot_irf with title."""
        fig = plot_irf(sample_irf_result, title="GDP Response")

        ax = fig.axes[0]
        assert ax.get_title() == "GDP Response"


class TestPlotIRFPanelFunction:
    """Tests for plot_irf_panel convenience function."""

    def test_plot_irf_panel_basic(self, sample_irf_result):
        """Test basic plot_irf_panel call."""
        results = {"gdp": sample_irf_result, "cpi": sample_irf_result}

        fig = plot_irf_panel(results)

        assert fig is not None
        assert isinstance(fig, plt.Figure)

    def test_plot_irf_panel_with_save(self, sample_irf_result, tmp_output_dir):
        """Test plot_irf_panel with save path."""
        results = {"gdp": sample_irf_result, "cpi": sample_irf_result}
        output_path = tmp_output_dir / "test_panel.png"

        fig = plot_irf_panel(results, save_path=str(output_path))

        assert fig is not None
        assert output_path.exists()


class TestStyleDefaults:
    """Tests for STYLE_DEFAULTS constant."""

    def test_style_defaults_structure(self):
        """Test that style defaults have correct structure."""
        assert isinstance(STYLE_DEFAULTS, dict)

        # Key settings should be present
        assert "font.family" in STYLE_DEFAULTS
        assert "axes.labelsize" in STYLE_DEFAULTS
        assert "figure.dpi" in STYLE_DEFAULTS

    def test_style_defaults_valid(self):
        """Test that style defaults can be applied."""
        # Should not raise
        plt.rcParams.update(STYLE_DEFAULTS)


class TestLPIVResultPlotting:
    """Tests for plotting LPIVResult."""

    def test_plot_lpiv_result(self, sample_lpiv_result):
        """Test plotting LPIVResult."""
        plotter = IRFPlotter()
        fig = plotter.plot(sample_lpiv_result)

        assert fig is not None
        assert isinstance(fig, plt.Figure)

    def test_plot_lpiv_result_with_weak_iv_note(self, sample_lpiv_result):
        """Test that LPIVResult can be plotted (weak IV info in result)."""
        plotter = IRFPlotter()
        fig = plotter.plot(
            sample_lpiv_result,
            title="LP-IV Response",
        )

        # Just verify it plots successfully
        assert fig is not None


class TestPlottingEdgeCases:
    """Tests for edge cases in plotting."""

    def test_plot_with_nan_values(self):
        """Test plotting IRF with NaN values."""
        from macro_toolkit.estimation.local_projections import IRFResult

        irf = np.array([0.0, 0.1, np.nan, 0.3, 0.4])
        se = np.array([0.05, 0.06, np.nan, 0.08, 0.09])

        result = IRFResult(
            irf=irf,
            se=se,
            ci_lower={68: irf - se},
            ci_upper={68: irf + se},
            horizons=np.arange(5),
            n_obs=100,
        )

        plotter = IRFPlotter()
        # Should not raise
        fig = plotter.plot(result)
        assert fig is not None

    def test_plot_single_horizon(self):
        """Test plotting with single horizon."""
        from macro_toolkit.estimation.local_projections import IRFResult

        result = IRFResult(
            irf=np.array([0.5]),
            se=np.array([0.1]),
            ci_lower={68: np.array([0.4])},
            ci_upper={68: np.array([0.6])},
            horizons=np.array([0]),
            n_obs=100,
        )

        plotter = IRFPlotter()
        fig = plotter.plot(result)
        assert fig is not None

    def test_plot_negative_irf(self):
        """Test plotting with all negative IRF values."""
        from macro_toolkit.estimation.local_projections import IRFResult

        irf = np.array([-0.5, -0.4, -0.3, -0.2, -0.1])
        se = np.ones(5) * 0.1

        result = IRFResult(
            irf=irf,
            se=se,
            ci_lower={68: irf - se},
            ci_upper={68: irf + se},
            horizons=np.arange(5),
            n_obs=100,
        )

        plotter = IRFPlotter()
        fig = plotter.plot(result)
        assert fig is not None
