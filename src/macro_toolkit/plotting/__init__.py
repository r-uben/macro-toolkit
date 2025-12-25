"""IRF plotting and visualization."""

from macro_toolkit.plotting.irf import IRFPlotter, plot_irf, plot_irf_panel
from macro_toolkit.plotting.diagnostics import (
    DiagnosticsPlotter,
    plot_first_stage_fstat,
    plot_first_stage_coef,
    plot_diagnostics,
    plot_instrument_comparison,
)

__all__ = [
    # IRF plotting
    "IRFPlotter",
    "plot_irf",
    "plot_irf_panel",
    # LP-IV diagnostics
    "DiagnosticsPlotter",
    "plot_first_stage_fstat",
    "plot_first_stage_coef",
    "plot_diagnostics",
    "plot_instrument_comparison",
]
