"""
Macro Toolkit: Empirical tools for macroeconomic research.

Modules:
    data: FRED data retrieval, transformations, calendar utilities
    estimation: Local Projections, LP-IV estimation
    plotting: IRF visualization, diagnostics
    utils: Smoothing, regime filtering
"""

from macro_toolkit.estimation.local_projections import LocalProjections
from macro_toolkit.estimation.iv import LPIV
from macro_toolkit.data.fred import FREDLoader
from macro_toolkit.plotting.irf import IRFPlotter

__version__ = "0.1.0"
__all__ = ["LocalProjections", "LPIV", "FREDLoader", "IRFPlotter"]
