"""
Impulse Response Function Plotting

Publication-quality IRF visualization with support for:
- Single IRF plots with confidence bands
- Multi-panel layouts for comparing outcomes
- Comparison plots for different shocks
- Customizable styling for papers and presentations
"""

from typing import List, Dict, Optional, Union, Tuple
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


# Default style settings for publication-quality figures
STYLE_DEFAULTS = {
    "font.family": "serif",
    "font.serif": ["Latin Modern Roman", "Computer Modern Roman", "Times New Roman"],
    "mathtext.fontset": "cm",
    "axes.labelsize": 14,
    "axes.titlesize": 14,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "legend.fontsize": 11,
    "figure.dpi": 100,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
}


class IRFPlotter:
    """
    Publication-quality IRF plotter.

    Example:
        >>> from macro_toolkit.plotting import IRFPlotter
        >>> plotter = IRFPlotter()
        >>> fig = plotter.plot(result, title="GDP Response to Monetary Shock")
        >>> plotter.save("irf_gdp.pdf")
    """

    def __init__(
        self,
        style: str = "publication",
        colors: Optional[Dict[str, str]] = None,
    ):
        """
        Initialize IRF plotter.

        Args:
            style: 'publication' (serif fonts) or 'presentation' (sans-serif, larger)
            colors: Custom color palette {name: hex_color}
        """
        self.style = style
        self.colors = colors or {
            "main": "#1f77b4",      # Blue
            "comparison": "#ff7f0e", # Orange
            "zero": "black",
        }

        # Apply matplotlib style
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

    def plot(
        self,
        result,  # IRFResult or LPIVResult
        ax: Optional[plt.Axes] = None,
        title: Optional[str] = None,
        ylabel: Optional[str] = None,
        xlabel: str = "Horizon (months)",
        confidence_levels: List[int] = [68, 90],
        show_zero: bool = True,
        color: Optional[str] = None,
        label: Optional[str] = None,
        linewidth: float = 2.5,
        figsize: Tuple[float, float] = (8, 5),
    ) -> plt.Figure:
        """
        Plot a single IRF with confidence bands.

        Args:
            result: IRFResult or LPIVResult object
            ax: Matplotlib axes (creates new figure if None)
            title: Plot title
            ylabel: Y-axis label
            xlabel: X-axis label
            confidence_levels: Which confidence bands to show (e.g., [68, 90])
            show_zero: Show horizontal zero line
            color: Line color (uses default if None)
            label: Legend label
            linewidth: Line width for IRF
            figsize: Figure size if creating new figure

        Returns:
            matplotlib Figure
        """
        if ax is None:
            self.fig, ax = plt.subplots(1, 1, figsize=figsize)
        else:
            self.fig = ax.get_figure()

        self.axes = ax
        color = color or self.colors["main"]

        horizons = result.horizons
        irf = result.irf

        # Plot IRF line
        ax.plot(
            horizons, irf,
            color=color,
            linewidth=linewidth,
            label=label,
            zorder=3,
        )

        # Plot confidence bands (outer first, inner on top)
        alphas = {90: 0.15, 68: 0.30, 95: 0.10}

        for level in sorted(confidence_levels, reverse=True):
            if level in result.ci_lower and level in result.ci_upper:
                alpha = alphas.get(level, 0.2)
                ax.fill_between(
                    horizons,
                    result.ci_lower[level],
                    result.ci_upper[level],
                    color=color,
                    alpha=alpha,
                    zorder=1,
                )

        # Zero line
        if show_zero:
            ax.axhline(0, color=self.colors["zero"], linestyle="--",
                      linewidth=0.8, alpha=0.5, zorder=2)

        # Labels
        if title:
            ax.set_title(title)
        if ylabel:
            ax.set_ylabel(ylabel)
        ax.set_xlabel(xlabel)

        # Legend if label provided
        if label:
            ax.legend(loc="best")

        return self.fig

    def plot_panel(
        self,
        results: Dict[str, "IRFResult"],
        layout: Optional[Tuple[int, int]] = None,
        titles: Optional[Dict[str, str]] = None,
        ylabels: Optional[Dict[str, str]] = None,
        share_y: bool = False,
        figsize: Optional[Tuple[float, float]] = None,
        **kwargs,
    ) -> plt.Figure:
        """
        Plot multiple IRFs in a panel layout.

        Args:
            results: Dict mapping outcome names to IRFResult objects
            layout: (rows, cols) tuple. Auto-computed if None.
            titles: Dict mapping outcome names to titles
            ylabels: Dict mapping outcome names to y-axis labels
            share_y: Whether to share y-axis limits within rows
            figsize: Figure size
            **kwargs: Passed to plot()

        Returns:
            matplotlib Figure
        """
        n_plots = len(results)
        if layout is None:
            ncols = min(2, n_plots)
            nrows = (n_plots + ncols - 1) // ncols
            layout = (nrows, ncols)

        nrows, ncols = layout
        if figsize is None:
            figsize = (7 * ncols, 5 * nrows)

        self.fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False)
        self.axes = axes

        titles = titles or {}
        ylabels = ylabels or {}

        for idx, (name, result) in enumerate(results.items()):
            row, col = idx // ncols, idx % ncols
            ax = axes[row, col]

            title = titles.get(name, name.replace("_", " ").title())
            ylabel = ylabels.get(name)

            self.plot(result, ax=ax, title=title, ylabel=ylabel, **kwargs)

        # Hide unused subplots
        for idx in range(n_plots, nrows * ncols):
            row, col = idx // ncols, idx % ncols
            axes[row, col].set_visible(False)

        plt.tight_layout()
        return self.fig

    def plot_comparison(
        self,
        results: List,  # List of IRFResult
        labels: List[str],
        colors: Optional[List[str]] = None,
        ax: Optional[plt.Axes] = None,
        title: Optional[str] = None,
        ylabel: Optional[str] = None,
        figsize: Tuple[float, float] = (8, 5),
        **kwargs,
    ) -> plt.Figure:
        """
        Compare multiple IRFs on the same plot.

        Args:
            results: List of IRFResult objects
            labels: Labels for each IRF
            colors: Colors for each IRF
            ax: Matplotlib axes
            title: Plot title
            ylabel: Y-axis label
            figsize: Figure size
            **kwargs: Passed to individual plot calls

        Returns:
            matplotlib Figure
        """
        if ax is None:
            self.fig, ax = plt.subplots(1, 1, figsize=figsize)
        else:
            self.fig = ax.get_figure()

        self.axes = ax

        # Default colors
        if colors is None:
            color_cycle = plt.cm.tab10.colors
            colors = [color_cycle[i % len(color_cycle)] for i in range(len(results))]

        for result, label, color in zip(results, labels, colors):
            self.plot(result, ax=ax, label=label, color=color, **kwargs)

        if title:
            ax.set_title(title)
        if ylabel:
            ax.set_ylabel(ylabel)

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
            raise ValueError("No figure to save. Call plot() first.")

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        self.fig.savefig(path, dpi=dpi, bbox_inches=bbox_inches, **kwargs)

        # Also save PDF if PNG requested
        if path.suffix == ".png":
            pdf_path = path.with_suffix(".pdf")
            self.fig.savefig(pdf_path, bbox_inches=bbox_inches, **kwargs)


# Convenience functions for quick plotting

def plot_irf(
    result,
    title: Optional[str] = None,
    ylabel: Optional[str] = None,
    save_path: Optional[str] = None,
    **kwargs,
) -> plt.Figure:
    """
    Quick function to plot a single IRF.

    Args:
        result: IRFResult object
        title: Plot title
        ylabel: Y-axis label
        save_path: If provided, save figure to this path
        **kwargs: Passed to IRFPlotter.plot()

    Returns:
        matplotlib Figure
    """
    plotter = IRFPlotter()
    fig = plotter.plot(result, title=title, ylabel=ylabel, **kwargs)

    if save_path:
        plotter.save(save_path)

    return fig


def plot_irf_panel(
    results: Dict[str, "IRFResult"],
    save_path: Optional[str] = None,
    **kwargs,
) -> plt.Figure:
    """
    Quick function to plot multiple IRFs in a panel.

    Args:
        results: Dict of {name: IRFResult}
        save_path: If provided, save figure to this path
        **kwargs: Passed to IRFPlotter.plot_panel()

    Returns:
        matplotlib Figure
    """
    plotter = IRFPlotter()
    fig = plotter.plot_panel(results, **kwargs)

    if save_path:
        plotter.save(save_path)

    return fig
