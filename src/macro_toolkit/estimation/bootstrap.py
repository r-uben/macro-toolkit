"""
Block Bootstrap Inference for Local Projections

Implements Moving Block Bootstrap (MBB) for time series IRF estimation,
accounting for serial correlation and overlapping residuals inherent in LP.

References:
    - Künsch (1989): "The Jackknife and the Bootstrap for General Stationary Observations"
    - Politis & Romano (1994): "The Stationary Bootstrap"
    - Inoue & Kilian (2016): "Asymptotic Inference for Local Projections"
"""

from typing import Optional, Callable, Tuple, Dict
from dataclasses import dataclass
import numpy as np
import pandas as pd
from joblib import Parallel, delayed


@dataclass
class BlockBootstrapConfig:
    """Configuration for block bootstrap inference.

    Attributes:
        n_bootstrap: Number of bootstrap replications (default: 1000)
        block_size: Block size for MBB. If None, uses 5% of sample size.
        n_jobs: Number of parallel jobs (-1 for all cores, default: -1)
        confidence_levels: Confidence levels for percentile intervals
        seed: Random seed for reproducibility
    """
    n_bootstrap: int = 1000
    block_size: Optional[int] = None
    n_jobs: int = -1
    confidence_levels: Tuple[float, ...] = (0.68, 0.90)
    seed: Optional[int] = None


def moving_block_bootstrap_indices(
    n_obs: int,
    block_size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Generate bootstrap indices using Moving Block Bootstrap (MBB).

    MBB preserves temporal dependence by resampling overlapping blocks
    of consecutive observations.

    Args:
        n_obs: Total number of observations
        block_size: Size of each block
        rng: NumPy random generator

    Returns:
        Array of bootstrap indices (length n_obs)
    """
    # Number of blocks needed to cover n_obs
    n_blocks = int(np.ceil(n_obs / block_size))

    # Possible starting points for blocks (0 to n_obs - block_size)
    max_start = n_obs - block_size
    if max_start < 0:
        # Block size larger than sample: use smaller blocks
        block_size = max(1, n_obs // 2)
        max_start = n_obs - block_size
        n_blocks = int(np.ceil(n_obs / block_size))

    # Randomly sample block starting points
    block_starts = rng.integers(0, max_start + 1, size=n_blocks)

    # Build bootstrap indices by concatenating blocks
    indices = []
    for start in block_starts:
        indices.extend(range(start, start + block_size))

    # Trim to exactly n_obs
    return np.array(indices[:n_obs])


def _single_bootstrap_lp(
    df: pd.DataFrame,
    outcome: str,
    shock: str,
    controls: list,
    n_lags: int,
    k_lags: int,
    shock_lags: int,
    specification: str,
    include_constant: bool,
    horizon: int,
    block_size: int,
    seed: int,
) -> np.ndarray:
    """
    Single bootstrap replication for LP estimation.

    Resamples the prepared data using MBB and re-estimates LP coefficients.
    """
    import statsmodels.api as sm

    rng = np.random.default_rng(seed)
    n_obs = len(df)

    # Generate bootstrap indices
    boot_indices = moving_block_bootstrap_indices(n_obs, block_size, rng)

    # Resample data
    df_boot = df.iloc[boot_indices].reset_index(drop=True)

    # Estimate LP for each horizon
    irf_boot = np.full(horizon + 1, np.nan)

    for h in range(horizon + 1):
        y_col = f"{outcome}_h{h}"

        # Build regressor list
        X_cols = [shock]
        X_cols += [f"{outcome}_l{lag}" for lag in range(1, n_lags + 1)]
        for ctrl in controls:
            X_cols += [f"{ctrl}_l{lag}" for lag in range(1, k_lags + 1)]
        if shock_lags > 0:
            X_cols += [f"{shock}_l{lag}" for lag in range(1, shock_lags + 1)]

        # Filter columns that exist
        cols_needed = [y_col] + X_cols
        cols_needed = [c for c in cols_needed if c in df_boot.columns]

        try:
            valid_df = df_boot[cols_needed].dropna()
            if len(valid_df) < len(X_cols) + 5:
                continue

            y = valid_df[y_col]
            X = valid_df[[c for c in X_cols if c in valid_df.columns]]

            if include_constant:
                X = sm.add_constant(X, has_constant='add')

            if X[shock].std() < 1e-10:
                continue

            model = sm.OLS(y, X)
            result = model.fit()
            irf_boot[h] = result.params[shock]

        except Exception:
            continue

    return irf_boot


def _single_bootstrap_lpiv(
    df: pd.DataFrame,
    outcome: str,
    endogenous: str,
    instrument: str,
    controls: list,
    n_lags: int,
    k_lags: int,
    specification: str,
    include_constant: bool,
    horizon: int,
    block_size: int,
    seed: int,
) -> np.ndarray:
    """
    Single bootstrap replication for LP-IV estimation.
    """
    import statsmodels.api as sm

    rng = np.random.default_rng(seed)
    n_obs = len(df)

    boot_indices = moving_block_bootstrap_indices(n_obs, block_size, rng)
    df_boot = df.iloc[boot_indices].reset_index(drop=True)

    irf_boot = np.full(horizon + 1, np.nan)

    for h in range(horizon + 1):
        # First stage variables
        first_stage_vars = [instrument]
        first_stage_vars += [f"{endogenous}_l{lag}" for lag in range(1, k_lags + 1)]
        for ctrl in controls:
            if ctrl != endogenous:
                first_stage_vars += [f"{ctrl}_l{lag}" for lag in range(1, k_lags + 1)]
        first_stage_vars = [v for v in first_stage_vars if v in df_boot.columns]

        y_col = f"{outcome}_h{h}"
        outcome_lags = [f"{outcome}_l{lag}" for lag in range(1, n_lags + 1)]
        outcome_lags = [v for v in outcome_lags if v in df_boot.columns]

        all_cols = [y_col, endogenous] + first_stage_vars + outcome_lags
        all_cols = list(set([c for c in all_cols if c in df_boot.columns]))

        try:
            valid_df = df_boot[all_cols].dropna()
            if len(valid_df) < len(first_stage_vars) + 10:
                continue

            # First stage
            y_first = valid_df[endogenous]
            X_first = valid_df[first_stage_vars]
            if include_constant:
                X_first = sm.add_constant(X_first, has_constant='add')

            first_model = sm.OLS(y_first, X_first).fit()
            endogenous_fitted = first_model.fittedvalues

            # Second stage
            second_stage_vars = outcome_lags.copy()
            for ctrl in controls:
                if ctrl != endogenous:
                    ctrl_lags = [f"{ctrl}_l{lag}" for lag in range(1, k_lags + 1)]
                    second_stage_vars += [v for v in ctrl_lags if v in valid_df.columns]

            valid_df = valid_df.copy()
            valid_df["endogenous_fitted"] = endogenous_fitted

            y_second = valid_df[y_col]
            X_second_cols = ["endogenous_fitted"] + second_stage_vars
            X_second = valid_df[X_second_cols]
            if include_constant:
                X_second = sm.add_constant(X_second, has_constant='add')

            second_model = sm.OLS(y_second, X_second).fit()
            irf_boot[h] = second_model.params["endogenous_fitted"]

        except Exception:
            continue

    return irf_boot


class BlockBootstrap:
    """
    Moving Block Bootstrap for Local Projections inference.

    Computes bootstrap standard errors and percentile confidence intervals
    that account for serial correlation in LP residuals.

    Example:
        >>> config = BlockBootstrapConfig(n_bootstrap=1000, block_size=12)
        >>> bootstrap = BlockBootstrap(config)
        >>> se, ci_lower, ci_upper = bootstrap.compute_lp(
        ...     df=prepared_data,
        ...     outcome="gdp",
        ...     shock="monetary_shock",
        ...     horizon=24,
        ... )
    """

    def __init__(self, config: Optional[BlockBootstrapConfig] = None):
        """
        Initialize block bootstrap.

        Args:
            config: Bootstrap configuration. Uses defaults if None.
        """
        self.config = config or BlockBootstrapConfig()

    def _get_block_size(self, n_obs: int) -> int:
        """Determine block size (5% of sample if not specified)."""
        if self.config.block_size is not None:
            return self.config.block_size
        return max(1, int(np.ceil(0.05 * n_obs)))

    def compute_lp(
        self,
        df: pd.DataFrame,
        outcome: str,
        shock: str,
        controls: list,
        n_lags: int,
        k_lags: int,
        shock_lags: int,
        specification: str,
        include_constant: bool,
        horizon: int,
        verbose: bool = False,
    ) -> Tuple[np.ndarray, Dict[int, np.ndarray], Dict[int, np.ndarray]]:
        """
        Compute bootstrap standard errors and confidence intervals for LP.

        Args:
            df: Prepared DataFrame with leads/lags
            outcome: Outcome variable name
            shock: Shock variable name
            controls: Control variable names
            n_lags: Number of outcome lags
            k_lags: Number of control lags
            shock_lags: Number of shock lags
            specification: 'levels' or 'cumulative'
            include_constant: Include constant in regression
            horizon: Maximum horizon
            verbose: Print progress

        Returns:
            Tuple of (standard_errors, ci_lower_dict, ci_upper_dict)
        """
        n_obs = len(df)
        block_size = self._get_block_size(n_obs)

        if verbose:
            print(f"Running {self.config.n_bootstrap} bootstrap replications...")
            print(f"Block size: {block_size}, Sample size: {n_obs}")

        # Generate seeds for reproducibility
        base_seed = self.config.seed if self.config.seed is not None else 42
        rng = np.random.default_rng(base_seed)
        seeds = rng.integers(0, 2**31, size=self.config.n_bootstrap)

        # Run bootstrap replications in parallel
        results = Parallel(n_jobs=self.config.n_jobs, verbose=0)(
            delayed(_single_bootstrap_lp)(
                df=df,
                outcome=outcome,
                shock=shock,
                controls=controls,
                n_lags=n_lags,
                k_lags=k_lags,
                shock_lags=shock_lags,
                specification=specification,
                include_constant=include_constant,
                horizon=horizon,
                block_size=block_size,
                seed=int(seeds[b]),
            )
            for b in range(self.config.n_bootstrap)
        )

        # Stack results: (n_bootstrap, horizon+1)
        irf_boot = np.array(results)

        return self._compute_statistics(irf_boot, verbose)

    def compute_lpiv(
        self,
        df: pd.DataFrame,
        outcome: str,
        endogenous: str,
        instrument: str,
        controls: list,
        n_lags: int,
        k_lags: int,
        specification: str,
        include_constant: bool,
        horizon: int,
        verbose: bool = False,
    ) -> Tuple[np.ndarray, Dict[int, np.ndarray], Dict[int, np.ndarray]]:
        """
        Compute bootstrap standard errors and confidence intervals for LP-IV.

        Args:
            df: Prepared DataFrame with leads/lags
            outcome: Outcome variable name
            endogenous: Endogenous variable name
            instrument: Instrument variable name
            controls: Control variable names
            n_lags: Number of outcome lags
            k_lags: Number of control lags
            specification: 'levels' or 'cumulative'
            include_constant: Include constant in regression
            horizon: Maximum horizon
            verbose: Print progress

        Returns:
            Tuple of (standard_errors, ci_lower_dict, ci_upper_dict)
        """
        n_obs = len(df)
        block_size = self._get_block_size(n_obs)

        if verbose:
            print(f"Running {self.config.n_bootstrap} bootstrap replications (LP-IV)...")
            print(f"Block size: {block_size}, Sample size: {n_obs}")

        base_seed = self.config.seed if self.config.seed is not None else 42
        rng = np.random.default_rng(base_seed)
        seeds = rng.integers(0, 2**31, size=self.config.n_bootstrap)

        results = Parallel(n_jobs=self.config.n_jobs, verbose=0)(
            delayed(_single_bootstrap_lpiv)(
                df=df,
                outcome=outcome,
                endogenous=endogenous,
                instrument=instrument,
                controls=controls,
                n_lags=n_lags,
                k_lags=k_lags,
                specification=specification,
                include_constant=include_constant,
                horizon=horizon,
                block_size=block_size,
                seed=int(seeds[b]),
            )
            for b in range(self.config.n_bootstrap)
        )

        irf_boot = np.array(results)

        return self._compute_statistics(irf_boot, verbose)

    def _compute_statistics(
        self,
        irf_boot: np.ndarray,
        verbose: bool = False,
    ) -> Tuple[np.ndarray, Dict[int, np.ndarray], Dict[int, np.ndarray]]:
        """
        Compute bootstrap standard errors and percentile confidence intervals.

        Args:
            irf_boot: Bootstrap IRF array (n_bootstrap, horizon+1)
            verbose: Print diagnostics

        Returns:
            Tuple of (standard_errors, ci_lower_dict, ci_upper_dict)
        """
        horizon_plus_1 = irf_boot.shape[1]

        # Standard errors: std of bootstrap distribution
        se = np.nanstd(irf_boot, axis=0)

        # Percentile confidence intervals
        ci_lower = {}
        ci_upper = {}

        for level in self.config.confidence_levels:
            alpha = 1 - level
            lower_pct = 100 * (alpha / 2)
            upper_pct = 100 * (1 - alpha / 2)

            int_level = int(level * 100)
            ci_lower[int_level] = np.nanpercentile(irf_boot, lower_pct, axis=0)
            ci_upper[int_level] = np.nanpercentile(irf_boot, upper_pct, axis=0)

        if verbose:
            # Count valid bootstrap samples per horizon
            valid_counts = np.sum(~np.isnan(irf_boot), axis=0)
            min_valid = np.min(valid_counts)
            print(f"Min valid bootstrap samples: {min_valid}/{self.config.n_bootstrap}")

        return se, ci_lower, ci_upper


def auto_block_size(n_obs: int, method: str = "rule_of_thumb") -> int:
    """
    Automatically determine optimal block size.

    Args:
        n_obs: Number of observations
        method: Selection method:
            - "rule_of_thumb": 5% of sample size (default for LP)
            - "politis_romano": n^(1/3) (Politis & Romano, 1994)
            - "lahiri": n^(1/4) (Lahiri, 2003)

    Returns:
        Recommended block size
    """
    if method == "rule_of_thumb":
        return max(1, int(np.ceil(0.05 * n_obs)))
    elif method == "politis_romano":
        return max(1, int(np.ceil(n_obs ** (1/3))))
    elif method == "lahiri":
        return max(1, int(np.ceil(n_obs ** (1/4))))
    else:
        raise ValueError(f"Unknown method: {method}")
