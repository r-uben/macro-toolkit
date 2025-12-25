"""
Local Projections Estimation

Implements Jordà (2005) local projections for impulse response estimation.
Supports OLS and IV specifications with HAC standard errors.
Supports panel data with Driscoll-Kraay standard errors.

References:
    - Jordà (2005): "Estimation and Inference of Impulse Responses by Local Projections"
    - Stock & Watson (2018): "Identification and Estimation of Dynamic Causal Effects"
    - Ramey (2016): "Macroeconomic Shocks and Their Propagation"
    - Driscoll & Kraay (1998): Panel data with cross-sectional dependence
"""

from typing import List, Dict, Optional, Union, Tuple, Literal
from dataclasses import dataclass, field
import pandas as pd
import numpy as np
import statsmodels.api as sm
from scipy import stats

from .inference import DriscollKraay


@dataclass
class IRFResult:
    """Container for impulse response function results."""

    irf: np.ndarray  # Point estimates
    se: np.ndarray  # Standard errors
    ci_lower: Dict[int, np.ndarray] = field(default_factory=dict)  # {conf_level: lower_bound}
    ci_upper: Dict[int, np.ndarray] = field(default_factory=dict)  # {conf_level: upper_bound}
    horizons: np.ndarray = field(default_factory=lambda: np.array([]))
    n_obs: int = 0
    method: str = "OLS"
    outcome_var: str = ""
    shock_var: str = ""
    controls: List[str] = field(default_factory=list)

    def to_dataframe(self) -> pd.DataFrame:
        """Convert results to DataFrame."""
        df = pd.DataFrame({
            "horizon": self.horizons,
            "irf": self.irf,
            "se": self.se,
        })
        for level, lower in self.ci_lower.items():
            df[f"ci{level}_lower"] = lower
        for level, upper in self.ci_upper.items():
            df[f"ci{level}_upper"] = upper
        return df


class LocalProjections:
    """
    Local Projections estimator for impulse response functions.

    Implements the Jordà (2005) local projection methodology:

        y_{t+h} = α_h + β_h * shock_t + γ_h * controls_t + ε_{t+h}

    for each horizon h = 0, 1, ..., H.

    Features:
        - OLS estimation with HAC (Newey-West) standard errors
        - Panel data support with Driscoll-Kraay standard errors
        - Entity fixed effects for panel specifications
        - Configurable lag structure for outcomes, controls, and shocks
        - Support for levels and cumulative specifications
        - Automatic confidence band computation
        - Handles unbalanced panels gracefully

    Time Series Example:
        >>> lp = LocalProjections(data, horizon=24)
        >>> result = lp.fit(
        ...     outcome="log_gdp_real",
        ...     shock="monetary_shock",
        ...     controls=["federal_funds_rate", "unemployment", "log_cpi"],
        ...     n_lags=4,
        ... )

    Panel Data Example:
        >>> lp = LocalProjections(panel_data, horizon=24)
        >>> result = lp.fit(
        ...     outcome="log_gdp_real",
        ...     shock="monetary_shock",
        ...     controls=["inflation", "unemployment"],
        ...     entity="country",            # Cross-sectional identifier
        ...     cov_type="driscoll-kraay",   # Robust to cross-sectional dependence
        ...     entity_effects=True,         # Include entity fixed effects
        ...     n_lags=4,
        ... )
    """

    def __init__(
        self,
        data: pd.DataFrame,
        horizon: int = 24,
        confidence_levels: List[float] = [0.68, 0.90],
    ):
        """
        Initialize Local Projections estimator.

        Args:
            data: Time series or panel data. For panel data, can have:
                  - MultiIndex with (entity, time) levels
                  - Single datetime index with entity column
            horizon: Maximum IRF horizon (default: 24)
            confidence_levels: Confidence levels for bands (default: [0.68, 0.90])
        """
        self.data = data.copy()
        self.horizon = horizon
        self.confidence_levels = sorted(confidence_levels)
        self._is_panel = False
        self._entity_col = None

        # Results storage
        self.results_: Optional[IRFResult] = None

    def fit(
        self,
        outcome: str,
        shock: str,
        controls: Optional[List[str]] = None,
        n_lags: int = 4,
        k_lags: Optional[int] = None,
        shock_lags: int = 0,
        specification: str = "levels",
        include_constant: bool = True,
        hac_bandwidth: Optional[int] = None,
        entity: Optional[str] = None,
        cov_type: Literal["hac", "driscoll-kraay"] = "hac",
        entity_effects: bool = False,
        time_effects: bool = False,
        inference: str = "hac",
        n_bootstrap: int = 1000,
        block_size: Optional[int] = None,
        n_jobs: int = -1,
        verbose: bool = False,
    ) -> IRFResult:
        """
        Estimate local projection IRF.

        Args:
            outcome: Dependent variable name
            shock: Shock variable name
            controls: List of control variables (their lags will be included)
            n_lags: Number of lags for the outcome variable
            k_lags: Number of lags for control variables (default: same as n_lags)
            shock_lags: Number of lags for shock variable (default: 0).
                       Use 0 when shock is "clean" (no serial correlation).
                       Use >0 if Fed follows multi-period plans (forward guidance).
            specification: 'levels' or 'cumulative'
            include_constant: Whether to include constant (default: True)
            hac_bandwidth: HAC bandwidth (default: h+1, standard in LP literature)
            entity: Column name for cross-sectional identifier (panel data).
                   If provided, enables panel-aware estimation.
            cov_type: Covariance estimator type:
                - 'hac': Newey-West (default, appropriate for time series)
                - 'driscoll-kraay': Robust to cross-sectional + temporal dependence
            entity_effects: Include entity fixed effects (requires entity)
            time_effects: Include time fixed effects (requires entity)
            inference: Inference method: 'hac' (default) or 'bootstrap'
            n_bootstrap: Number of bootstrap replications (default: 1000)
            block_size: Block size for MBB (default: 5% of sample)
            n_jobs: Parallel jobs for bootstrap (-1 for all cores)
            verbose: Print estimation details

        Returns:
            IRFResult with point estimates and confidence bands
        """
        controls = controls or []
        k_lags = k_lags if k_lags is not None else n_lags

        # Configure panel mode
        self._is_panel = entity is not None
        self._entity_col = entity
        self._cov_type = cov_type
        self._entity_effects = entity_effects
        self._time_effects = time_effects

        # Validate inputs
        self._validate_inputs(outcome, shock, controls, entity)

        if inference not in ("hac", "bootstrap"):
            raise ValueError(f"inference must be 'hac' or 'bootstrap', got '{inference}'")

        if cov_type == "driscoll-kraay" and entity is None:
            raise ValueError("entity parameter required for driscoll-kraay covariance")

        if entity_effects and entity is None:
            raise ValueError("entity parameter required for entity fixed effects")

        if time_effects and entity is None:
            raise ValueError("entity parameter required for time fixed effects")

        # Prepare data with lags and leads
        df = self._prepare_data(
            outcome, shock, controls, n_lags, k_lags, shock_lags, specification, entity
        )

        # Estimate LP for each horizon (point estimates + HAC SE)
        irf = []
        se_hac = []
        n_obs_list = []
        horizon_results = {}

        for h in range(self.horizon + 1):
            result = self._estimate_horizon(
                df=df,
                outcome=outcome,
                shock=shock,
                controls=controls,
                h=h,
                n_lags=n_lags,
                k_lags=k_lags,
                shock_lags=shock_lags,
                specification=specification,
                include_constant=include_constant,
                hac_bandwidth=hac_bandwidth or (h + 1),
                entity=entity,
                cov_type=cov_type,
                entity_effects=entity_effects,
                time_effects=time_effects,
                verbose=verbose and h == 0 and inference != "bootstrap",
            )

            if result is not None:
                irf.append(result["coef"])
                se_hac.append(result["se"])
                n_obs_list.append(result["n_obs"])
                horizon_results[h] = result
            else:
                irf.append(np.nan)
                se_hac.append(np.nan)
                n_obs_list.append(0)

        irf = np.array(irf)
        se_hac = np.array(se_hac)

        # Compute standard errors and confidence bands
        if inference == "bootstrap":
            from macro_toolkit.estimation.bootstrap import (
                BlockBootstrap,
                BlockBootstrapConfig,
            )

            config = BlockBootstrapConfig(
                n_bootstrap=n_bootstrap,
                block_size=block_size,
                n_jobs=n_jobs,
                confidence_levels=tuple(self.confidence_levels),
            )
            bootstrap = BlockBootstrap(config)

            se, ci_lower, ci_upper = bootstrap.compute_lp(
                df=df,
                outcome=outcome,
                shock=shock,
                controls=controls,
                n_lags=n_lags,
                k_lags=k_lags,
                shock_lags=shock_lags,
                specification=specification,
                include_constant=include_constant,
                horizon=self.horizon,
                verbose=verbose,
            )
            method_suffix = " (bootstrap)"
        else:
            se = se_hac
            ci_lower, ci_upper = self._compute_confidence_bands(irf, se)
            method_suffix = ""

        # Determine method description
        method = "OLS"
        if self._is_panel:
            method = "Panel OLS"
            if entity_effects:
                method += " (entity FE)"
            if cov_type == "driscoll-kraay":
                method += " [DK SE]"
        method += method_suffix

        # Store results
        self.results_ = IRFResult(
            irf=irf,
            se=se,
            ci_lower=ci_lower,
            ci_upper=ci_upper,
            horizons=np.arange(self.horizon + 1),
            n_obs=int(np.median([n for n in n_obs_list if n > 0])),
            method=method,
            outcome_var=outcome,
            shock_var=shock,
            controls=controls,
        )

        return self.results_

    def _validate_inputs(
        self,
        outcome: str,
        shock: str,
        controls: List[str],
        entity: Optional[str] = None,
    ) -> None:
        """Validate that all variables exist in data."""
        missing = []
        for var in [outcome, shock] + controls:
            if var not in self.data.columns:
                missing.append(var)
        if entity is not None and entity not in self.data.columns:
            missing.append(entity)
        if missing:
            raise ValueError(f"Variables not found in data: {missing}")

    def _prepare_data(
        self,
        outcome: str,
        shock: str,
        controls: List[str],
        n_lags: int,
        k_lags: int,
        shock_lags: int,
        specification: str,
        entity: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Prepare data with leads and lags.

        Creates:
        - Future outcomes: y_{t+h} for h = 0, 1, ..., H
        - Outcome lags: y_{t-1}, ..., y_{t-n_lags}
        - Control lags: c_{t-1}, ..., c_{t-k_lags} for each control
        - Shock lags (if shock_lags > 0): shock_{t-1}, ..., shock_{t-shock_lags}

        For panel data, all transformations are done within-entity to prevent
        cross-entity contamination.
        """
        df = self.data.copy()

        # Ensure we have a time column for panel data
        if entity is not None:
            # Store the datetime index as a column for DK estimation
            if isinstance(df.index, pd.DatetimeIndex):
                df["_time"] = df.index
            elif "_time" not in df.columns:
                df["_time"] = np.arange(len(df))

        if entity is None:
            # Time series case: simple shift operations
            df = self._prepare_time_series_data(
                df, outcome, shock, controls, n_lags, k_lags, shock_lags, specification
            )
        else:
            # Panel case: groupby entity for shifts
            df = self._prepare_panel_data(
                df, outcome, shock, controls, n_lags, k_lags, shock_lags, specification, entity
            )

        return df

    def _prepare_time_series_data(
        self,
        df: pd.DataFrame,
        outcome: str,
        shock: str,
        controls: List[str],
        n_lags: int,
        k_lags: int,
        shock_lags: int,
        specification: str,
    ) -> pd.DataFrame:
        """Prepare time series data with leads and lags."""
        # Create future outcomes
        if specification == "levels":
            for h in range(self.horizon + 1):
                df[f"{outcome}_h{h}"] = df[outcome].shift(-h)
        elif specification == "cumulative":
            for h in range(self.horizon + 1):
                if h == 0:
                    df[f"{outcome}_h{h}"] = 0
                else:
                    df[f"{outcome}_h{h}"] = df[outcome].shift(-h) - df[outcome]
        else:
            raise ValueError(f"Unknown specification: {specification}")

        # Create outcome lags
        for lag in range(1, n_lags + 1):
            df[f"{outcome}_l{lag}"] = df[outcome].shift(lag)

        # Create control lags
        for ctrl in controls:
            for lag in range(1, k_lags + 1):
                df[f"{ctrl}_l{lag}"] = df[ctrl].shift(lag)

        # Create shock lags
        if shock_lags > 0:
            for lag in range(1, shock_lags + 1):
                df[f"{shock}_l{lag}"] = df[shock].shift(lag)

        return df

    def _prepare_panel_data(
        self,
        df: pd.DataFrame,
        outcome: str,
        shock: str,
        controls: List[str],
        n_lags: int,
        k_lags: int,
        shock_lags: int,
        specification: str,
        entity: str,
    ) -> pd.DataFrame:
        """
        Prepare panel data with leads and lags (within-entity).

        Handles unbalanced panels by using groupby operations that
        correctly manage gaps and different entity lengths.
        """
        # Sort by entity and time for correct shift operations
        if isinstance(df.index, pd.DatetimeIndex):
            df = df.sort_values([entity]).sort_index()
        else:
            df = df.sort_values(entity)

        grouped = df.groupby(entity)

        # Create future outcomes (within entity)
        if specification == "levels":
            for h in range(self.horizon + 1):
                df[f"{outcome}_h{h}"] = grouped[outcome].shift(-h)
        elif specification == "cumulative":
            for h in range(self.horizon + 1):
                if h == 0:
                    df[f"{outcome}_h{h}"] = 0
                else:
                    df[f"{outcome}_h{h}"] = grouped[outcome].shift(-h) - df[outcome]
        else:
            raise ValueError(f"Unknown specification: {specification}")

        # Create outcome lags (within entity)
        for lag in range(1, n_lags + 1):
            df[f"{outcome}_l{lag}"] = grouped[outcome].shift(lag)

        # Create control lags (within entity)
        for ctrl in controls:
            for lag in range(1, k_lags + 1):
                df[f"{ctrl}_l{lag}"] = grouped[ctrl].shift(lag)

        # Create shock lags (within entity)
        if shock_lags > 0:
            for lag in range(1, shock_lags + 1):
                df[f"{shock}_l{lag}"] = grouped[shock].shift(lag)

        return df

    def _estimate_horizon(
        self,
        df: pd.DataFrame,
        outcome: str,
        shock: str,
        controls: List[str],
        h: int,
        n_lags: int,
        k_lags: int,
        shock_lags: int,
        specification: str,
        include_constant: bool,
        hac_bandwidth: int,
        entity: Optional[str] = None,
        cov_type: str = "hac",
        entity_effects: bool = False,
        time_effects: bool = False,
        verbose: bool = False,
    ) -> Optional[Dict]:
        """Estimate LP regression for a single horizon."""
        # Dependent variable
        y_col = f"{outcome}_h{h}"

        # Build regressor list
        X_cols = [shock]  # Shock is always first regressor

        # Add outcome lags
        X_cols += [f"{outcome}_l{lag}" for lag in range(1, n_lags + 1)]

        # Add control lags
        for ctrl in controls:
            X_cols += [f"{ctrl}_l{lag}" for lag in range(1, k_lags + 1)]

        # Add shock lags (if any)
        if shock_lags > 0:
            X_cols += [f"{shock}_l{lag}" for lag in range(1, shock_lags + 1)]

        # Determine columns needed (include entity/time for panel)
        cols_needed = [y_col] + X_cols
        if entity is not None:
            cols_needed.append(entity)
        if entity is not None and "_time" in df.columns:
            cols_needed.append("_time")

        cols_needed = [c for c in cols_needed if c in df.columns]
        valid_df = df[cols_needed].dropna()

        if len(valid_df) < len(X_cols) + 10:
            return None

        y = valid_df[y_col].values
        X_data = valid_df[[c for c in X_cols if c in valid_df.columns]].copy()

        # Add entity fixed effects (demeaning approach for efficiency)
        if entity_effects and entity is not None:
            # Demean within entity (within transformation)
            entity_ids = valid_df[entity].values
            unique_entities = np.unique(entity_ids)

            # Demean y
            y_means = {}
            for e in unique_entities:
                mask = entity_ids == e
                y_means[e] = y[mask].mean()
            y_demeaned = y - np.array([y_means[entity_ids[i]] for i in range(len(y))])

            # Demean X
            X_demeaned = X_data.copy()
            for col in X_data.columns:
                col_means = {}
                for e in unique_entities:
                    mask = entity_ids == e
                    col_means[e] = X_data.loc[mask, col].mean() if mask.sum() > 0 else 0
                X_demeaned[col] = X_data[col] - np.array(
                    [col_means[entity_ids[i]] for i in range(len(entity_ids))]
                )

            y = y_demeaned
            X_data = X_demeaned

        # Add time fixed effects as dummies if requested
        if time_effects and entity is not None and "_time" in valid_df.columns:
            time_ids = valid_df["_time"].values
            unique_times = np.unique(time_ids)
            if len(unique_times) > 1:
                # Add time dummies (drop first for identification)
                for t in unique_times[1:]:
                    X_data[f"_time_{t}"] = (time_ids == t).astype(float)

        X = X_data.values

        if include_constant and not entity_effects:
            # Don't add constant if using entity FE (absorbed)
            X = sm.add_constant(X)
            col_names = ["const"] + list(X_data.columns)
        else:
            col_names = list(X_data.columns)

        # Find shock index in design matrix
        shock_idx = col_names.index(shock)

        # Check for zero variance in shock
        if X[:, shock_idx].std() < 1e-10:
            return None

        try:
            if cov_type == "driscoll-kraay" and entity is not None:
                # Manual OLS + Driscoll-Kraay SEs
                coef, se_dk, residuals = self._ols_with_dk_se(
                    X=X,
                    y=y,
                    entity_ids=valid_df[entity].values,
                    time_ids=valid_df["_time"].values if "_time" in valid_df.columns else np.arange(len(y)),
                    shock_idx=shock_idx,
                    h=h,
                    bandwidth=hac_bandwidth,
                )

                if verbose:
                    n_entities = valid_df[entity].nunique()
                    n_periods = valid_df["_time"].nunique() if "_time" in valid_df.columns else len(y)
                    print(f"\n{'='*60}")
                    print(f"Horizon h={h}: {outcome} ~ {shock} (Panel LP)")
                    print(f"{'='*60}")
                    print(f"Observations: {len(y)}")
                    print(f"Entities: {n_entities}")
                    print(f"Time periods: {n_periods}")
                    print(f"Regressors: {len(col_names)}")
                    print(f"DK bandwidth: {hac_bandwidth}")
                    print(f"Shock coefficient: {coef:.6f}")
                    print(f"DK standard error: {se_dk:.6f}")
                    print(f"t-statistic: {coef/se_dk:.3f}")

                return {
                    "coef": coef,
                    "se": se_dk,
                    "tstat": coef / se_dk if se_dk > 0 else np.nan,
                    "pvalue": 2 * (1 - stats.t.cdf(abs(coef / se_dk), len(y) - len(col_names))) if se_dk > 0 else np.nan,
                    "n_obs": len(y),
                    "r2": 1 - np.var(residuals) / np.var(y) if np.var(y) > 0 else np.nan,
                    "model": None,
                }

            else:
                # Standard OLS with HAC (Newey-West) standard errors
                model = sm.OLS(y, X)
                result = model.fit(cov_type="HAC", cov_kwds={"maxlags": hac_bandwidth})

                if verbose:
                    print(f"\n{'='*60}")
                    print(f"Horizon h={h}: {outcome} ~ {shock}")
                    print(f"{'='*60}")
                    print(f"Observations: {len(y)}")
                    print(f"Regressors: {len(col_names)}")
                    print(f"HAC bandwidth: {hac_bandwidth}")
                    print(result.summary())

                return {
                    "coef": result.params[shock_idx],
                    "se": result.bse[shock_idx],
                    "tstat": result.tvalues[shock_idx],
                    "pvalue": result.pvalues[shock_idx],
                    "n_obs": len(y),
                    "r2": result.rsquared,
                    "model": result,
                }

        except Exception as e:
            if verbose:
                print(f"Horizon {h} failed: {e}")
            return None

    def _ols_with_dk_se(
        self,
        X: np.ndarray,
        y: np.ndarray,
        entity_ids: np.ndarray,
        time_ids: np.ndarray,
        shock_idx: int,
        h: int,
        bandwidth: int,
    ) -> Tuple[float, float, np.ndarray]:
        """
        Compute OLS estimates with Driscoll-Kraay standard errors.

        Args:
            X: Design matrix (n, k)
            y: Dependent variable (n,)
            entity_ids: Entity identifiers (n,)
            time_ids: Time identifiers (n,)
            shock_idx: Index of shock variable in X
            h: Horizon (for bandwidth)
            bandwidth: HAC bandwidth

        Returns:
            Tuple of (shock_coefficient, dk_standard_error, residuals)
        """
        # OLS estimation
        XtX = X.T @ X
        try:
            XtX_inv = np.linalg.inv(XtX)
        except np.linalg.LinAlgError:
            XtX_inv = np.linalg.pinv(XtX)

        beta = XtX_inv @ X.T @ y
        residuals = y - X @ beta

        # Driscoll-Kraay covariance
        dk = DriscollKraay(bandwidth=bandwidth, kernel="bartlett")
        vcov = dk.compute_vcov(X, residuals, entity_ids, time_ids, horizon=h, bandwidth=bandwidth)

        shock_coef = beta[shock_idx]
        shock_se = np.sqrt(vcov[shock_idx, shock_idx])

        return shock_coef, shock_se, residuals

    def _compute_confidence_bands(
        self,
        irf: np.ndarray,
        se: np.ndarray,
    ) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray]]:
        """Compute confidence bands for each confidence level."""
        ci_lower = {}
        ci_upper = {}

        critical_values = {
            0.68: 1.00,   # ~68% = ±1 SE
            0.90: 1.645,  # 90%
            0.95: 1.96,   # 95%
        }

        for level in self.confidence_levels:
            if level in critical_values:
                z = critical_values[level]
            else:
                z = stats.norm.ppf(1 - (1 - level) / 2)

            int_level = int(level * 100)
            ci_lower[int_level] = irf - z * se
            ci_upper[int_level] = irf + z * se

        return ci_lower, ci_upper

    def normalize_to_impact(
        self,
        target: float = 0.25,
        policy_var: Optional[str] = None,
    ) -> IRFResult:
        """
        Normalize IRF to achieve a target impact on a policy variable.

        Common in monetary policy analysis: normalize shock so that
        FFR increases by 25bp on impact.

        Args:
            target: Target impact in units of outcome (e.g., 0.25 for 25bp)
            policy_var: Variable to normalize on. If None, uses outcome.

        Returns:
            New IRFResult with normalized IRF
        """
        if self.results_ is None:
            raise ValueError("Must call fit() before normalize_to_impact()")

        # Get impact coefficient (h=0)
        impact = self.results_.irf[0]
        if np.isnan(impact) or impact == 0:
            raise ValueError("Cannot normalize: impact coefficient is 0 or NaN")

        # Scale factor
        scale = target / impact

        # Create normalized result
        return IRFResult(
            irf=self.results_.irf * scale,
            se=self.results_.se * abs(scale),
            ci_lower={k: v * scale for k, v in self.results_.ci_lower.items()},
            ci_upper={k: v * scale for k, v in self.results_.ci_upper.items()},
            horizons=self.results_.horizons,
            n_obs=self.results_.n_obs,
            method=f"{self.results_.method} (normalized to {target})",
            outcome_var=self.results_.outcome_var,
            shock_var=self.results_.shock_var,
            controls=self.results_.controls,
        )

    @property
    def irf(self) -> Optional[np.ndarray]:
        """Return IRF point estimates."""
        return self.results_.irf if self.results_ else None

    @property
    def se(self) -> Optional[np.ndarray]:
        """Return standard errors."""
        return self.results_.se if self.results_ else None
