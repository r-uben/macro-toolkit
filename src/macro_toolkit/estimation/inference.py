"""
Inference Methods for Local Projections

Provides standard error estimators:
- HAC (Heteroskedasticity and Autocorrelation Consistent)
- Newey-West with automatic or manual bandwidth selection
- Driscoll-Kraay for panel data (cross-sectional + temporal dependence)

References:
    - Newey & West (1987): HAC estimation
    - Driscoll & Kraay (1998): Panel data with cross-sectional dependence
    - Hoechle (2007): Implementation guidance for Driscoll-Kraay
"""

from typing import Optional, Union, Dict, Tuple
import numpy as np
import pandas as pd
from collections import defaultdict


class HAC:
    """
    HAC (Newey-West) standard error configuration.

    In Local Projections, the standard bandwidth choice is h + 1
    (horizon plus one) to account for the overlapping nature of
    LP residuals at longer horizons.

    References:
        - Newey & West (1987): "A Simple, Positive Semi-definite,
          Heteroskedasticity and Autocorrelation Consistent Covariance Matrix"
        - Jordà (2005): Uses h+1 bandwidth for LP
        - Aruoba & Drechsel (2024): Uses h+1 bandwidth

    Example:
        >>> hac = HAC(bandwidth="horizon")  # h+1 bandwidth (default)
        >>> hac = HAC(bandwidth=12)  # Fixed bandwidth
        >>> hac = HAC(bandwidth="auto")  # Andrews (1991) automatic selection
    """

    def __init__(
        self,
        bandwidth: Union[str, int] = "horizon",
        kernel: str = "bartlett",
    ):
        """
        Initialize HAC configuration.

        Args:
            bandwidth: Bandwidth selection method:
                - "horizon": h + 1 (standard for LP, default)
                - "auto": Andrews (1991) automatic selection
                - int: Fixed bandwidth value
            kernel: Kernel type ('bartlett', 'parzen', 'quadratic_spectral')
        """
        self.bandwidth = bandwidth
        self.kernel = kernel

        if kernel not in ["bartlett", "parzen", "quadratic_spectral"]:
            raise ValueError(f"Unknown kernel: {kernel}")

    def get_bandwidth(self, horizon: int, n_obs: Optional[int] = None) -> int:
        """
        Get bandwidth for a specific horizon.

        Args:
            horizon: Current LP horizon
            n_obs: Number of observations (used for 'auto' method)

        Returns:
            Bandwidth value
        """
        if isinstance(self.bandwidth, int):
            return self.bandwidth
        elif self.bandwidth == "horizon":
            return horizon + 1
        elif self.bandwidth == "auto":
            if n_obs is None:
                raise ValueError("n_obs required for automatic bandwidth")
            # Andrews (1991) rule: 1.1447 * (n * ρ²)^(1/3)
            # Simplified: use Newey-West rule of thumb: floor(4 * (n/100)^(2/9))
            return max(1, int(4 * (n_obs / 100) ** (2 / 9)))
        else:
            raise ValueError(f"Unknown bandwidth method: {self.bandwidth}")

    def get_cov_kwds(self, horizon: int, n_obs: Optional[int] = None) -> dict:
        """
        Get statsmodels cov_kwds for HAC estimation.

        Args:
            horizon: Current LP horizon
            n_obs: Number of observations

        Returns:
            Dictionary for statsmodels fit(cov_type='HAC', cov_kwds=...)
        """
        bw = self.get_bandwidth(horizon, n_obs)
        return {"maxlags": bw, "kernel": self.kernel}


class NeweyWest(HAC):
    """
    Alias for HAC with Bartlett kernel (Newey-West estimator).

    This is the most common HAC estimator used in LP estimation.
    """

    def __init__(self, bandwidth: Union[str, int] = "horizon"):
        super().__init__(bandwidth=bandwidth, kernel="bartlett")


def compute_hac_se(
    residuals: np.ndarray,
    X: np.ndarray,
    bandwidth: int,
    kernel: str = "bartlett",
) -> np.ndarray:
    """
    Compute HAC standard errors manually.

    This is a reference implementation; in practice, use statsmodels
    which provides optimized HAC estimation.

    Args:
        residuals: Regression residuals (n,)
        X: Design matrix (n, k)
        bandwidth: Bandwidth for kernel
        kernel: Kernel type

    Returns:
        HAC standard errors (k,)
    """
    n, k = X.shape

    # Compute kernel weights
    if kernel == "bartlett":
        weights = np.array([1 - j / (bandwidth + 1) for j in range(bandwidth + 1)])
    elif kernel == "parzen":
        weights = np.zeros(bandwidth + 1)
        for j in range(bandwidth + 1):
            z = j / (bandwidth + 1)
            if z <= 0.5:
                weights[j] = 1 - 6 * z**2 + 6 * z**3
            else:
                weights[j] = 2 * (1 - z)**3
    else:
        raise ValueError(f"Unknown kernel: {kernel}")

    # Compute meat matrix: Σ_j w_j * Σ_t (e_t * e_{t-j} * x_t * x_{t-j}')
    meat = np.zeros((k, k))

    for j in range(bandwidth + 1):
        for t in range(j, n):
            outer = np.outer(X[t] * residuals[t], X[t - j] * residuals[t - j])
            if j == 0:
                meat += weights[j] * outer
            else:
                meat += weights[j] * (outer + outer.T)

    # Compute bread: (X'X)^{-1}
    bread = np.linalg.inv(X.T @ X)

    # Sandwich estimator: bread @ meat @ bread
    vcov = n * bread @ meat @ bread

    return np.sqrt(np.diag(vcov))


class DriscollKraay:
    """
    Driscoll-Kraay standard error estimator for panel data.

    Produces standard errors robust to:
    - Cross-sectional dependence (correlation across entities)
    - Temporal dependence (autocorrelation)
    - Heteroskedasticity

    The estimator works by:
    1. Averaging moment conditions across entities for each time period
    2. Applying HAC (Newey-West) to the time-aggregated series

    This is appropriate when:
    - N (entities) is fixed or small relative to T (time periods)
    - Cross-sectional dependence is present (e.g., common shocks)
    - Standard clustered SEs would understate uncertainty

    References:
        - Driscoll & Kraay (1998): "Consistent Covariance Matrix Estimation
          with Spatially Dependent Panel Data"
        - Hoechle (2007): "Robust Standard Errors for Panel Regressions
          with Cross-Sectional Dependence"

    Example:
        >>> dk = DriscollKraay(bandwidth="horizon")
        >>> vcov = dk.compute_vcov(X, residuals, entity_ids, time_ids, horizon=6)
        >>> se = np.sqrt(np.diag(vcov))
    """

    def __init__(
        self,
        bandwidth: Union[str, int] = "horizon",
        kernel: str = "bartlett",
    ):
        """
        Initialize Driscoll-Kraay configuration.

        Args:
            bandwidth: Bandwidth selection method:
                - "horizon": h + 1 (standard for LP)
                - "auto": Andrews (1991) automatic selection
                - int: Fixed bandwidth value
            kernel: Kernel type ('bartlett', 'parzen', 'quadratic_spectral')
        """
        self.bandwidth = bandwidth
        self.kernel = kernel

        if kernel not in ["bartlett", "parzen", "quadratic_spectral"]:
            raise ValueError(f"Unknown kernel: {kernel}")

    def get_bandwidth(self, horizon: int, n_periods: Optional[int] = None) -> int:
        """
        Get bandwidth for a specific horizon.

        Args:
            horizon: Current LP horizon
            n_periods: Number of unique time periods (used for 'auto' method)

        Returns:
            Bandwidth value
        """
        if isinstance(self.bandwidth, int):
            return self.bandwidth
        elif self.bandwidth == "horizon":
            return horizon + 1
        elif self.bandwidth == "auto":
            if n_periods is None:
                raise ValueError("n_periods required for automatic bandwidth")
            return max(1, int(4 * (n_periods / 100) ** (2 / 9)))
        else:
            raise ValueError(f"Unknown bandwidth method: {self.bandwidth}")

    def _get_kernel_weights(self, bandwidth: int) -> np.ndarray:
        """Compute kernel weights for given bandwidth."""
        if self.kernel == "bartlett":
            return np.array([1 - j / (bandwidth + 1) for j in range(bandwidth + 1)])
        elif self.kernel == "parzen":
            weights = np.zeros(bandwidth + 1)
            for j in range(bandwidth + 1):
                z = j / (bandwidth + 1)
                if z <= 0.5:
                    weights[j] = 1 - 6 * z**2 + 6 * z**3
                else:
                    weights[j] = 2 * (1 - z) ** 3
            return weights
        elif self.kernel == "quadratic_spectral":
            weights = np.zeros(bandwidth + 1)
            for j in range(bandwidth + 1):
                if j == 0:
                    weights[j] = 1.0
                else:
                    x = 6 * np.pi * j / (5 * (bandwidth + 1))
                    weights[j] = 3 / x**2 * (np.sin(x) / x - np.cos(x))
            return weights
        else:
            raise ValueError(f"Unknown kernel: {self.kernel}")

    def compute_vcov(
        self,
        X: np.ndarray,
        residuals: np.ndarray,
        entity_ids: np.ndarray,
        time_ids: np.ndarray,
        horizon: int,
        bandwidth: Optional[int] = None,
    ) -> np.ndarray:
        """
        Compute Driscoll-Kraay covariance matrix.

        Args:
            X: Design matrix (n_obs, k)
            residuals: Regression residuals (n_obs,)
            entity_ids: Entity identifiers (n_obs,)
            time_ids: Time period identifiers (n_obs,)
            horizon: Current LP horizon (for bandwidth selection)
            bandwidth: Override bandwidth (optional)

        Returns:
            Covariance matrix (k, k)
        """
        n_obs, k = X.shape
        unique_times = np.unique(time_ids)
        T = len(unique_times)

        # Determine bandwidth
        bw = bandwidth if bandwidth is not None else self.get_bandwidth(horizon, T)
        weights = self._get_kernel_weights(bw)

        # Create time index mapping
        time_to_idx = {t: i for i, t in enumerate(sorted(unique_times))}

        # Compute time-averaged scores: h_t = sum_i(x_{it} * e_{it})
        # Note: We sum (not average) to get proper scaling
        H = np.zeros((T, k))
        n_per_period = np.zeros(T)

        for i in range(n_obs):
            t_idx = time_to_idx[time_ids[i]]
            H[t_idx] += X[i] * residuals[i]
            n_per_period[t_idx] += 1

        # Compute meat matrix using HAC on time-aggregated scores
        # S = sum_{j=0}^{L} w_j * (Gamma_j + Gamma_j') for j > 0
        # where Gamma_j = sum_t h_t * h_{t-j}'
        meat = np.zeros((k, k))

        for j in range(min(bw + 1, T)):
            Gamma_j = np.zeros((k, k))
            for t in range(j, T):
                Gamma_j += np.outer(H[t], H[t - j])

            if j == 0:
                meat += weights[j] * Gamma_j
            else:
                meat += weights[j] * (Gamma_j + Gamma_j.T)

        # Compute bread: (X'X)^{-1}
        XtX = X.T @ X
        try:
            bread = np.linalg.inv(XtX)
        except np.linalg.LinAlgError:
            bread = np.linalg.pinv(XtX)

        # Sandwich estimator: bread @ meat @ bread
        # Scale by T/(T-k) for small-sample adjustment
        df_correction = T / max(T - k, 1)
        vcov = df_correction * bread @ meat @ bread

        return vcov

    def compute_se(
        self,
        X: np.ndarray,
        residuals: np.ndarray,
        entity_ids: np.ndarray,
        time_ids: np.ndarray,
        horizon: int,
        bandwidth: Optional[int] = None,
    ) -> np.ndarray:
        """
        Compute Driscoll-Kraay standard errors.

        Args:
            X: Design matrix (n_obs, k)
            residuals: Regression residuals (n_obs,)
            entity_ids: Entity identifiers (n_obs,)
            time_ids: Time period identifiers (n_obs,)
            horizon: Current LP horizon
            bandwidth: Override bandwidth (optional)

        Returns:
            Standard errors (k,)
        """
        vcov = self.compute_vcov(X, residuals, entity_ids, time_ids, horizon, bandwidth)
        return np.sqrt(np.diag(vcov))


def compute_driscoll_kraay_se(
    residuals: np.ndarray,
    X: np.ndarray,
    entity_ids: np.ndarray,
    time_ids: np.ndarray,
    bandwidth: int,
    kernel: str = "bartlett",
) -> np.ndarray:
    """
    Compute Driscoll-Kraay standard errors (functional interface).

    This is a convenience wrapper around the DriscollKraay class.

    Args:
        residuals: Regression residuals (n_obs,)
        X: Design matrix (n_obs, k)
        entity_ids: Entity identifiers (n_obs,)
        time_ids: Time period identifiers (n_obs,)
        bandwidth: Bandwidth for kernel
        kernel: Kernel type

    Returns:
        Driscoll-Kraay standard errors (k,)
    """
    dk = DriscollKraay(bandwidth=bandwidth, kernel=kernel)
    return dk.compute_se(X, residuals, entity_ids, time_ids, horizon=0, bandwidth=bandwidth)
