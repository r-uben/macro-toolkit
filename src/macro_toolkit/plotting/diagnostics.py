"""
LP-IV First-Stage Diagnostic Plots

Visualization tools for assessing instrument strength in LP-IV estimation:
- F-statistic plots with Stock-Yogo critical values
- First-stage coefficient plots with confidence bands
- Combined diagnostic panels
- Multi-instrument comparison plots

References:
    - Stock & Yogo (2005): Testing for Weak Instruments
    - Stock, Wright & Yogo (2002): A Survey of Weak Instruments
"""

from typing import List, Dict, Optional, Tuple, Union
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

from macro_toolkit.plotting.irf import STYLE_DEFAULTS


# Stock-Yogo critical values for weak instrument test
STOCK_YOGO_CRITICAL = {
    "2sls_10pct_bias": 10.0,   # 10% maximal bias relative to OLS
    "2sls_5pct_bias": 16.38,   # 5% maximal bias
    "2sls_10pct_size": 16.38,  # 10% Wald test size distortion
    "2sls_15pct_size": 8.96,   # 15% Wald test size distortion
    "rule_of_thumb": 10.0,     # Common threshold
}


class DiagnosticsPlotter:
    """
    Publication-quality LP-IV diagnostics plotter.

    Example:
        >>> from macro_toolkit.plotting.diagnostics import DiagnosticsPlotter
        >>> plotter = DiagnosticsPlotter()
        >>> fig = plotter.plot_fstat(result, title="First-Stage F-Statistics")
        >>> plotter.save("diagnostics_fstat.pdf")

        >>> # Combined diagnostics panel
        >>> fig = plotter.plot_diagnostics(result)
        >>> plotter.save("diagnostics_panel.pdf")
    """

    def __init__(
        self,
        style: str = "publication",
        colors: Optional[Dict[str, str]] = None,
    ):
        """
        Initialize diagnostics plotter.

        Args:
            style: 'publication' (serif fonts) or 'presentation' (sans-serif, larger)
            colors: Custom color palette {name: hex_color}
        """
        self.style = style
        self.colors = colors or {
            "main": "#1f77b4",       # Blue
            "threshold": "#d62728",   # Red for critical value
            "weak": "#ff7f0e",        # Orange for weak regions
            "ci_band": "#1f77b4",     # Same as main
            "zero": "black",
        }

        if style == "publication":
            plt.rcParams.update(STYLE_DEFAULTS)
        elif style == "presentation":
            plt.rcParams.update({
                **STYLE_DEFAULTS,
                "font.family": "sans-serif",
                "axes.labelsize": 18,
                "axes.titlesize": 18,
                "xtick.labelsize": 14,
                "ytick.labelsize": 14,
                "legend.fontsize": 14,
            })

        self.fig = None
        self.axes = None

    def plot_first_stage_fstat(
        self,
        result,  # LPIVResult
        ax: Optional[plt.Axes] = None,
        title: Optional[str] = None,
        xlabel: str = "Horizon (months)",
        ylabel: str = "First-Stage F-statistic",
        threshold: float = 10.0,
        show_threshold: bool = True,
        threshold_label: str = "Stock-Yogo (F=10)",
        shade_weak: bool = True,
        figsize: Tuple[float, float] = (8, 5),
        marker: str = "o",
        markersize: float = 6,
        linewidth: float = 2.0,
    ) -> plt.Figure:
        """
        Plot first-stage F-statistics across horizons.

        Shows instrument strength at each horizon with Stock-Yogo critical value
        reference line. Weak instrument regions (F < threshold) are shaded.

        Args:
            result: LPIVResult object with first_stage_fstat attribute
            ax: Matplotlib axes (creates new figure if None)
            title: Plot title (default: "First-Stage F-Statistics")
            xlabel: X-axis label
            ylabel: Y-axis label
            threshold: F-stat threshold for weak instruments (default: 10)
            show_threshold: Draw horizontal threshold line
            threshold_label: Label for threshold line in legend
            shade_weak: Shade region below threshold
            figsize: Figure size if creating new figure
            marker: Marker style for F-stat points
            markersize: Size of markers
            linewidth: Line width

        Returns:
            matplotlib Figure

        Example:
            >>> result = lpiv.fit(outcome="gdp", endogenous="ffr", instrument="surprise")
            >>> fig = plot_first_stage_fstat(result)
            >>> plt.show()
        """
        if ax is None:
            self.fig, ax = plt.subplots(1, 1, figsize=figsize)
        else:
            self.fig = ax.get_figure()

        self.axes = ax
        horizons = result.horizons
        fstats = result.first_stage_fstat

        # Plot F-statistics
        ax.plot(
            horizons,
            fstats,
            color=self.colors["main"],
            linewidth=linewidth,
            marker=marker,
            markersize=markersize,
            zorder=3,
            label="F-statistic",
        )

        # Threshold line
        if show_threshold:
            ax.axhline(
                threshold,
                color=self.colors["threshold"],
                linestyle="--",
                linewidth=1.5,
                zorder=2,
                label=threshold_label,
            )

        # Shade weak instrument region
        if shade_weak:
            ax.axhspan(
                0,
                threshold,
                color=self.colors["weak"],
                alpha=0.1,
                zorder=1,
            )

        # Labels and styling
        if title is None:
            title = "First-Stage F-Statistics"
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)

        # Set y-axis to start at 0
        ymax = max(np.nanmax(fstats) * 1.1, threshold * 1.5)
        ax.set_ylim(0, ymax)

        ax.legend(loc="best")

        return self.fig

    def plot_first_stage_coef(
        self,
        result,  # LPIVResult
        ax: Optional[plt.Axes] = None,
        title: Optional[str] = None,
        xlabel: str = "Horizon (months)",
        ylabel: Optional[str] = None,
        confidence_level: float = 0.95,
        show_zero: bool = True,
        figsize: Tuple[float, float] = (8, 5),
        linewidth: float = 2.0,
    ) -> plt.Figure:
        """
        Plot first-stage coefficients with confidence bands.

        Shows the relationship between instrument and endogenous variable
        across horizons, with confidence bands based on asymptotic standard errors.

        Args:
            result: LPIVResult object with first_stage_coef attribute
            ax: Matplotlib axes (creates new figure if None)
            title: Plot title
            xlabel: X-axis label
            ylabel: Y-axis label (default: "Coefficient on {instrument}")
            confidence_level: Confidence level for bands (default: 0.95)
            show_zero: Show horizontal zero line
            figsize: Figure size if creating new figure
            linewidth: Line width

        Returns:
            matplotlib Figure

        Example:
            >>> result = lpiv.fit(outcome="gdp", endogenous="ffr", instrument="surprise")
            >>> fig = plot_first_stage_coef(result)
            >>> plt.show()
        """
        if ax is None:
            self.fig, ax = plt.subplots(1, 1, figsize=figsize)
        else:
            self.fig = ax.get_figure()

        self.axes = ax
        horizons = result.horizons
        coefs = result.first_stage_coef

        # Approximate SE from F-stat: F = (coef/SE)^2, so SE = coef/sqrt(F)
        # This is a rough approximation for visualization
        fstats = result.first_stage_fstat
        with np.errstate(divide="ignore", invalid="ignore"):
            approx_se = np.abs(coefs) / np.sqrt(fstats)
            approx_se = np.where(np.isfinite(approx_se), approx_se, 0)

        z = stats.norm.ppf(1 - (1 - confidence_level) / 2)
        ci_lower = coefs - z * approx_se
        ci_upper = coefs + z * approx_se

        # Plot coefficient line
        ax.plot(
            horizons,
            coefs,
            color=self.colors["main"],
            linewidth=linewidth,
            zorder=3,
            label="First-stage coefficient",
        )

        # Plot confidence band
        ax.fill_between(
            horizons,
            ci_lower,
            ci_upper,
            color=self.colors["ci_band"],
            alpha=0.2,
            zorder=1,
        )

        # Zero line
        if show_zero:
            ax.axhline(
                0,
                color=self.colors["zero"],
                linestyle="--",
                linewidth=0.8,
                alpha=0.5,
                zorder=2,
            )

        # Labels
        if title is None:
            title = "First-Stage Coefficient"
        if ylabel is None:
            instrument = getattr(result, "instrument_var", "Instrument")
            ylabel = f"Coefficient on {instrument}"

        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)

        return self.fig

    def plot_diagnostics(
        self,
        result,  # LPIVResult
        figsize: Tuple[float, float] = (14, 4),
        title: Optional[str] = None,
    ) -> plt.Figure:
        """
        Combined 3-panel diagnostic figure.

        Panel 1: First-stage F-statistics with Stock-Yogo threshold
        Panel 2: First-stage coefficients with confidence bands
        Panel 3: First-stage R-squared

        Args:
            result: LPIVResult object
            figsize: Figure size
            title: Overall figure title (suptitle)

        Returns:
            matplotlib Figure

        Example:
            >>> result = lpiv.fit(outcome="gdp", endogenous="ffr", instrument="surprise")
            >>> fig = plot_diagnostics(result)
            >>> plt.savefig("lpiv_diagnostics.pdf")
        """
        self.fig, axes = plt.subplots(1, 3, figsize=figsize)
        self.axes = axes

        # Panel 1: F-statistics
        self.plot_first_stage_fstat(result, ax=axes[0])

        # Panel 2: First-stage coefficients
        self.plot_first_stage_coef(result, ax=axes[1])

        # Panel 3: First-stage R-squared
        horizons = result.horizons
        r2 = result.first_stage_r2

        axes[2].plot(
            horizons,
            r2,
            color=self.colors["main"],
            linewidth=2.0,
            marker="o",
            markersize=6,
            zorder=3,
        )
        axes[2].set_title("First-Stage R²")
        axes[2].set_xlabel("Horizon (months)")
        axes[2].set_ylabel("R²")
        axes[2].set_ylim(0, min(1.0, np.nanmax(r2) * 1.1 + 0.05))

        # Overall title
        if title:
            self.fig.suptitle(title, fontsize=14, y=1.02)

        plt.tight_layout()
        return self.fig

    def plot_instrument_comparison(
        self,
        results: List,  # List of LPIVResult
        labels: List[str],
        colors: Optional[List[str]] = None,
        metric: str = "fstat",
        threshold: float = 10.0,
        figsize: Tuple[float, float] = (8, 5),
        title: Optional[str] = None,
    ) -> plt.Figure:
        """
        Overlay multiple instruments for comparison.

        Compare instrument strength across different specifications or
        instrument choices.

        Args:
            results: List of LPIVResult objects
            labels: Labels for each result (e.g., ["HF Surprise", "Narrative"])
            colors: Colors for each result (uses color cycle if None)
            metric: What to plot: 'fstat', 'coef', or 'r2'
            threshold: F-stat threshold line (only shown for metric='fstat')
            figsize: Figure size
            title: Plot title

        Returns:
            matplotlib Figure

        Example:
            >>> result_hf = lpiv.fit(..., instrument="hf_surprise")
            >>> result_narrative = lpiv.fit(..., instrument="narrative_shock")
            >>> fig = plot_instrument_comparison(
            ...     [result_hf, result_narrative],
            ...     labels=["High-Frequency", "Narrative"],
            ... )
        """
        self.fig, ax = plt.subplots(1, 1, figsize=figsize)
        self.axes = ax

        if colors is None:
            color_cycle = plt.cm.tab10.colors
            colors = [color_cycle[i % len(color_cycle)] for i in range(len(results))]

        # Extract metric data
        metric_labels = {
            "fstat": "First-Stage F-statistic",
            "coef": "First-Stage Coefficient",
            "r2": "First-Stage R²",
        }

        for result, label, color in zip(results, labels, colors):
            horizons = result.horizons

            if metric == "fstat":
                values = result.first_stage_fstat
            elif metric == "coef":
                values = result.first_stage_coef
            elif metric == "r2":
                values = result.first_stage_r2
            else:
                raise ValueError(f"Unknown metric: {metric}. Use 'fstat', 'coef', or 'r2'.")

            ax.plot(
                horizons,
                values,
                color=color,
                linewidth=2.0,
                marker="o",
                markersize=5,
                label=label,
                zorder=3,
            )

        # Threshold line for F-stat
        if metric == "fstat":
            ax.axhline(
                threshold,
                color=self.colors["threshold"],
                linestyle="--",
                linewidth=1.5,
                zorder=2,
                label=f"Stock-Yogo (F={threshold:.0f})",
            )
            ax.set_ylim(0, None)

        # Labels
        if title is None:
            title = f"Instrument Comparison: {metric_labels.get(metric, metric)}"
        ax.set_title(title)
        ax.set_xlabel("Horizon (months)")
        ax.set_ylabel(metric_labels.get(metric, metric))

        ax.legend(loc="best")

        return self.fig

    def save(
        self,
        path: Union[str, Path],
        dpi: int = 300,
        bbox_inches: str = "tight",
        **kwargs,
    ) -> None:
        """
        Save figure to file.

        Args:
            path: Output file path (supports .pdf, .png, .svg)
            dpi: Resolution for raster formats
            bbox_inches: Bounding box setting
            **kwargs: Passed to plt.savefig()
        """
        if self.fig is None:
            raise ValueError("No figure to save. Call a plot method first.")

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        self.fig.savefig(path, dpi=dpi, bbox_inches=bbox_inches, **kwargs)


# Convenience functions

def plot_first_stage_fstat(
    result,
    save_path: Optional[str] = None,
    **kwargs,
) -> plt.Figure:
    """
    Quick function to plot first-stage F-statistics.

    Args:
        result: LPIVResult object
        save_path: If provided, save figure to this path
        **kwargs: Passed to DiagnosticsPlotter.plot_first_stage_fstat()

    Returns:
        matplotlib Figure
    """
    plotter = DiagnosticsPlotter()
    fig = plotter.plot_first_stage_fstat(result, **kwargs)

    if save_path:
        plotter.save(save_path)

    return fig


def plot_first_stage_coef(
    result,
    save_path: Optional[str] = None,
    **kwargs,
) -> plt.Figure:
    """
    Quick function to plot first-stage coefficients.

    Args:
        result: LPIVResult object
        save_path: If provided, save figure to this path
        **kwargs: Passed to DiagnosticsPlotter.plot_first_stage_coef()

    Returns:
        matplotlib Figure
    """
    plotter = DiagnosticsPlotter()
    fig = plotter.plot_first_stage_coef(result, **kwargs)

    if save_path:
        plotter.save(save_path)

    return fig


def plot_diagnostics(
    result,
    save_path: Optional[str] = None,
    **kwargs,
) -> plt.Figure:
    """
    Quick function to create combined diagnostic panel.

    Args:
        result: LPIVResult object
        save_path: If provided, save figure to this path
        **kwargs: Passed to DiagnosticsPlotter.plot_diagnostics()

    Returns:
        matplotlib Figure
    """
    plotter = DiagnosticsPlotter()
    fig = plotter.plot_diagnostics(result, **kwargs)

    if save_path:
        plotter.save(save_path)

    return fig


def plot_instrument_comparison(
    results: List,
    labels: List[str],
    save_path: Optional[str] = None,
    **kwargs,
) -> plt.Figure:
    """
    Quick function to compare multiple instruments.

    Args:
        results: List of LPIVResult objects
        labels: Labels for each result
        save_path: If provided, save figure to this path
        **kwargs: Passed to DiagnosticsPlotter.plot_instrument_comparison()

    Returns:
        matplotlib Figure
    """
    plotter = DiagnosticsPlotter()
    fig = plotter.plot_instrument_comparison(results, labels, **kwargs)

    if save_path:
        plotter.save(save_path)

    return fig
