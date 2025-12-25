"""
IRF Smoothing Methods

Provides smoothing for Local Projection IRFs to reduce noise
while preserving interpretability.

Methods:
- Moving average (MA): Simple, transparent, no tuning
- LOWESS: Flexible local regression, good for asymmetric responses
"""

from typing import Optional
import numpy as np


def smooth_ma(
    irf: np.ndarray,
    window: int = 3,
    preserve_impact: bool = True,
) -> np.ndarray:
    """
    Smooth IRF using centered moving average.

    This is the simplest and most transparent smoothing method.
    Equivalent to Stata's `tssmooth ma`.

    Args:
        irf: Raw IRF coefficients [H+1]
        window: Window size for averaging (default: 3)
        preserve_impact: Keep h=0 unchanged to preserve normalization (default: True)

    Returns:
        Smoothed IRF

    Example:
        >>> raw_irf = lp.fit(...).irf
        >>> smooth = smooth_ma(raw_irf, window=3)
    """
    H = len(irf)
    smoothed = np.copy(irf)

    start_h = 1 if preserve_impact else 0
    half_window = window // 2

    for h in range(start_h, H):
        if h < half_window:
            # Forward MA at start
            smoothed[h] = np.mean(irf[start_h:start_h + window])
        elif h > H - half_window - 1:
            # Backward MA at end
            smoothed[h] = np.mean(irf[-window:])
        else:
            # Centered MA for interior
            smoothed[h] = np.mean(irf[h - half_window:h + half_window + 1])

    return smoothed


def smooth_lowess(
    irf: np.ndarray,
    frac: float = 0.25,
    preserve_impact: bool = True,
) -> np.ndarray:
    """
    Smooth IRF using LOWESS (Locally Weighted Scatterplot Smoothing).

    More flexible than MA, can capture asymmetric responses and
    delayed effects without imposing functional form.

    Args:
        irf: Raw IRF coefficients [H+1]
        frac: Fraction of data used for local regression (default: 0.25)
        preserve_impact: Keep h=0 unchanged (default: True)

    Returns:
        Smoothed IRF

    Example:
        >>> raw_irf = lp.fit(...).irf
        >>> smooth = smooth_lowess(raw_irf, frac=0.3)
    """
    try:
        from statsmodels.nonparametric.smoothers_lowess import lowess
    except ImportError:
        raise ImportError("statsmodels required for LOWESS smoothing")

    H = len(irf)
    horizons = np.arange(H)

    # Apply LOWESS
    smoothed = lowess(irf, horizons, frac=frac, return_sorted=False)

    # Preserve impact response if requested
    if preserve_impact:
        smoothed[0] = irf[0]

    return smoothed


def smooth_savgol(
    irf: np.ndarray,
    window: int = 5,
    polyorder: int = 2,
    preserve_impact: bool = True,
) -> np.ndarray:
    """
    Smooth IRF using Savitzky-Golay filter.

    Fits local polynomials, preserves signal features better than
    simple moving average while reducing noise.

    Args:
        irf: Raw IRF coefficients [H+1]
        window: Window size (must be odd, default: 5)
        polyorder: Polynomial order (default: 2)
        preserve_impact: Keep h=0 unchanged (default: True)

    Returns:
        Smoothed IRF
    """
    try:
        from scipy.signal import savgol_filter
    except ImportError:
        raise ImportError("scipy required for Savitzky-Golay smoothing")

    # Ensure window is odd
    if window % 2 == 0:
        window += 1

    smoothed = savgol_filter(irf, window, polyorder)

    if preserve_impact:
        smoothed[0] = irf[0]

    return smoothed
