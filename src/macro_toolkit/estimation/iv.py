"""
Two-Stage Local Projections with Instrumental Variables (LP-IV)

Implements LP-IV for causal identification of structural shocks using
external instruments (proxy-VAR / LP-IV approach).

References:
    - Stock & Watson (2018): "Identification and Estimation of Dynamic Causal Effects"
    - Ramey (2016): "Macroeconomic Shocks and Their Propagation"
    - Gertler & Karadi (2015): "Monetary Policy Surprises, Credit Costs, and Economic Activity"
    - Aruoba & Drechsel (2024): "Identifying Monetary Policy Shocks"
"""

from typing import List, Dict, Optional, Tuple, TYPE_CHECKING
from dataclasses import dataclass, field
import pandas as pd
import numpy as np
import statsmodels.api as sm
from scipy import stats

from macro_toolkit.estimation.local_projections import IRFResult

if TYPE_CHECKING:
    import matplotlib.pyplot as plt


@dataclass
class LPIVResult(IRFResult):
    """Extended IRFResult with first-stage diagnostics."""

    first_stage_fstat: np.ndarray = field(default_factory=lambda: np.array([]))
    first_stage_r2: np.ndarray = field(default_factory=lambda: np.array([]))
    first_stage_coef: np.ndarray = field(default_factory=lambda: np.array([]))
    weak_instrument_flags: np.ndarray = field(default_factory=lambda: np.array([]))
    endogenous_var: str = ""
    instrument_var: str = ""

    def plot_diagnostics(
        self,
        save_path: Optional[str] = None,
        **kwargs,
    ) -> "plt.Figure":
        """
        Plot first-stage diagnostic panel.

        Creates a 3-panel figure showing:
        - First-stage F-statistics with Stock-Yogo threshold (F=10)
        - First-stage coefficients with confidence bands
        - First-stage R-squared

        Args:
            save_path: If provided, save figure to this path
            **kwargs: Passed to DiagnosticsPlotter.plot_diagnostics()

        Returns:
            matplotlib Figure

        Example:
            >>> result = lpiv.fit(
            ...     outcome="log_gdp",
            ...     endogenous="ffr",
            ...     instrument="monetary_surprise",
            ... )
            >>> fig = result.plot_diagnostics()
            >>> plt.show()
            >>> # Or save directly
            >>> result.plot_diagnostics(save_path="diagnostics.pdf")
        """
        from macro_toolkit.plotting.diagnostics import DiagnosticsPlotter

        plotter = DiagnosticsPlotter()
        fig = plotter.plot_diagnostics(self, **kwargs)

        if save_path:
            plotter.save(save_path)

        return fig


class LPIV:
    """
    Two-Stage Local Projections with Instrumental Variables.

    Estimates:
        First stage:  policy_t = α + β·instrument_t + γ·controls + ε_t
        Second stage: y_{t+h} = α_h + β_h·policy_fitted_t + δ·controls + η_{t+h}

    This identifies the causal effect of the policy variable on outcomes,
    using an external instrument (e.g., high-frequency surprise) to isolate
    exogenous variation in the policy variable.

    Key use case: Monetary policy analysis where FFR changes may be endogenous
    to the economic outlook, but high-frequency surprises around FOMC
    announcements provide exogenous variation.

    Example:
        >>> lpiv = LPIV(data, horizon=24)
        >>> result = lpiv.fit(
        ...     outcome="log_gdp_real",
        ...     endogenous="federal_funds_rate",
        ...     instrument="monetary_surprise",
        ...     controls=["unemployment", "log_cpi"],
        ... )
        >>> result.irf  # Causal effect of FFR on GDP
        >>> result.first_stage_fstat  # Instrument strength
    """

    def __init__(
        self,
        data: pd.DataFrame,
        horizon: int = 24,
        confidence_levels: List[float] = [0.68, 0.90],
        weak_iv_threshold: float = 10.0,
    ):
        """
        Initialize LP-IV estimator.

        Args:
            data: Panel data with datetime index
            horizon: Maximum IRF horizon (default: 24)
            confidence_levels: Confidence levels for bands
            weak_iv_threshold: F-stat threshold for weak instrument warning
                              (default: 10.0, Stock-Yogo critical value)
        """
        self.data = data.copy()
        self.horizon = horizon
        self.confidence_levels = sorted(confidence_levels)
        self.weak_iv_threshold = weak_iv_threshold

        if not isinstance(self.data.index, pd.DatetimeIndex):
            self.data.index = pd.to_datetime(self.data.index)

        self.results_: Optional[LPIVResult] = None

    def fit(
        self,
        outcome: str,
        endogenous: str,
        instrument: str,
        controls: Optional[List[str]] = None,
        n_lags: int = 4,
        k_lags: Optional[int] = None,
        specification: str = "levels",
        include_constant: bool = True,
        hac_bandwidth: Optional[int] = None,
        inference: str = "hac",
        n_bootstrap: int = 1000,
        block_size: Optional[int] = None,
        n_jobs: int = -1,
        verbose: bool = False,
    ) -> LPIVResult:
        """
        Estimate LP-IV impulse response function.

        Args:
            outcome: Dependent variable (e.g., 'log_gdp_real')
            endogenous: Endogenous policy variable to instrument (e.g., 'federal_funds_rate')
            instrument: External instrument (e.g., 'monetary_surprise')
            controls: Control variables (their lags included in both stages)
            n_lags: Number of lags for outcome variable
            k_lags: Number of lags for controls and endogenous (default: same as n_lags)
            specification: 'levels' or 'cumulative'
            include_constant: Include constant in regressions
            hac_bandwidth: HAC bandwidth (default: h+1)
            inference: Inference method: 'hac' (default) or 'bootstrap'
            n_bootstrap: Number of bootstrap replications (default: 1000)
            block_size: Block size for MBB (default: 5% of sample)
            n_jobs: Parallel jobs for bootstrap (-1 for all cores)
            verbose: Print estimation details

        Returns:
            LPIVResult with IRF, confidence bands, and first-stage diagnostics
        """
        controls = controls or []
        k_lags = k_lags if k_lags is not None else n_lags

        # Validate inputs
        self._validate_inputs(outcome, endogenous, instrument, controls)

        if inference not in ("hac", "bootstrap"):
            raise ValueError(f"inference must be 'hac' or 'bootstrap', got '{inference}'")

        # Prepare data
        df = self._prepare_data(
            outcome, endogenous, instrument, controls,
            n_lags, k_lags, specification
        )

        # Estimate 2SLP for each horizon (point estimates + HAC SE)
        irf = []
        se_hac = []
        first_stage_fstat = []
        first_stage_r2 = []
        first_stage_coef = []
        weak_flags = []
        n_obs_list = []

        for h in range(self.horizon + 1):
            result = self._estimate_horizon_iv(
                df=df,
                outcome=outcome,
                endogenous=endogenous,
                instrument=instrument,
                controls=controls,
                h=h,
                n_lags=n_lags,
                k_lags=k_lags,
                specification=specification,
                include_constant=include_constant,
                hac_bandwidth=hac_bandwidth or (h + 1),
                verbose=verbose and h == 0,
            )

            if result is not None:
                irf.append(result["coef"])
                se_hac.append(result["se"])
                first_stage_fstat.append(result["first_stage_fstat"])
                first_stage_r2.append(result["first_stage_r2"])
                first_stage_coef.append(result["first_stage_coef"])
                weak_flags.append(result["weak_instrument"])
                n_obs_list.append(result["n_obs"])
            else:
                irf.append(np.nan)
                se_hac.append(np.nan)
                first_stage_fstat.append(np.nan)
                first_stage_r2.append(0.0)
                first_stage_coef.append(np.nan)
                weak_flags.append(True)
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

            se, ci_lower, ci_upper = bootstrap.compute_lpiv(
                df=df,
                outcome=outcome,
                endogenous=endogenous,
                instrument=instrument,
                controls=controls,
                n_lags=n_lags,
                k_lags=k_lags,
                specification=specification,
                include_constant=include_constant,
                horizon=self.horizon,
                verbose=verbose,
            )
            method = "LP-IV (bootstrap)"
        else:
            se = se_hac
            ci_lower, ci_upper = self._compute_confidence_bands(irf, se)
            method = "LP-IV"

        # Store results
        self.results_ = LPIVResult(
            irf=irf,
            se=se,
            ci_lower=ci_lower,
            ci_upper=ci_upper,
            horizons=np.arange(self.horizon + 1),
            n_obs=int(np.median([n for n in n_obs_list if n > 0])),
            method=method,
            outcome_var=outcome,
            shock_var=endogenous,  # In LP-IV, we report effect of endogenous var
            controls=controls,
            first_stage_fstat=np.array(first_stage_fstat),
            first_stage_r2=np.array(first_stage_r2),
            first_stage_coef=np.array(first_stage_coef),
            weak_instrument_flags=np.array(weak_flags),
            endogenous_var=endogenous,
            instrument_var=instrument,
        )

        if verbose:
            self._print_diagnostics()

        return self.results_

    def _validate_inputs(
        self,
        outcome: str,
        endogenous: str,
        instrument: str,
        controls: List[str],
    ) -> None:
        """Validate that all variables exist."""
        missing = []
        for var in [outcome, endogenous, instrument] + controls:
            if var not in self.data.columns:
                missing.append(var)
        if missing:
            raise ValueError(f"Variables not found in data: {missing}")

    def _prepare_data(
        self,
        outcome: str,
        endogenous: str,
        instrument: str,
        controls: List[str],
        n_lags: int,
        k_lags: int,
        specification: str,
    ) -> pd.DataFrame:
        """Prepare data with all necessary leads and lags."""
        df = self.data.copy()

        # Future outcomes
        if specification == "levels":
            for h in range(self.horizon + 1):
                df[f"{outcome}_h{h}"] = df[outcome].shift(-h)
        elif specification == "cumulative":
            for h in range(self.horizon + 1):
                if h == 0:
                    df[f"{outcome}_h{h}"] = 0
                else:
                    df[f"{outcome}_h{h}"] = df[outcome].shift(-h) - df[outcome]

        # Outcome lags
        for lag in range(1, n_lags + 1):
            df[f"{outcome}_l{lag}"] = df[outcome].shift(lag)

        # Endogenous variable lags (for first stage)
        for lag in range(1, k_lags + 1):
            df[f"{endogenous}_l{lag}"] = df[endogenous].shift(lag)

        # Control lags
        for ctrl in controls:
            for lag in range(1, k_lags + 1):
                df[f"{ctrl}_l{lag}"] = df[ctrl].shift(lag)

        return df

    def _estimate_horizon_iv(
        self,
        df: pd.DataFrame,
        outcome: str,
        endogenous: str,
        instrument: str,
        controls: List[str],
        h: int,
        n_lags: int,
        k_lags: int,
        specification: str,
        include_constant: bool,
        hac_bandwidth: int,
        verbose: bool,
    ) -> Optional[Dict]:
        """Estimate 2SLP-IV for a single horizon."""

        # ========== FIRST STAGE ==========
        # endogenous_t = α + β·instrument_t + γ·lags(endogenous) + δ·control_lags + ε

        first_stage_vars = [instrument]

        # Add endogenous lags
        first_stage_vars += [f"{endogenous}_l{lag}" for lag in range(1, k_lags + 1)]

        # Add control lags
        for ctrl in controls:
            if ctrl != endogenous:
                first_stage_vars += [f"{ctrl}_l{lag}" for lag in range(1, k_lags + 1)]

        # Filter to existing columns
        first_stage_vars = [v for v in first_stage_vars if v in df.columns]

        # Get valid observations
        y_col = f"{outcome}_h{h}"
        outcome_lags = [f"{outcome}_l{lag}" for lag in range(1, n_lags + 1)]
        outcome_lags = [v for v in outcome_lags if v in df.columns]

        all_cols = [y_col, endogenous] + first_stage_vars + outcome_lags
        all_cols = list(set([c for c in all_cols if c in df.columns]))

        valid_df = df[all_cols].dropna()
        if len(valid_df) < len(first_stage_vars) + 10:
            return None

        # First stage regression
        y_first = valid_df[endogenous]
        X_first = valid_df[first_stage_vars]
        if include_constant:
            X_first = sm.add_constant(X_first)

        try:
            first_model = sm.OLS(y_first, X_first).fit(
                cov_type="HAC", cov_kwds={"maxlags": hac_bandwidth}
            )

            # First stage diagnostics: F-stat on instrument
            instrument_tstat = first_model.tvalues[instrument]
            fstat = instrument_tstat ** 2  # F-stat for single instrument
            r2 = first_model.rsquared
            first_coef = first_model.params[instrument]

            # Get fitted values
            endogenous_fitted = first_model.fittedvalues

        except Exception as e:
            if verbose:
                print(f"First stage failed at h={h}: {e}")
            return None

        # ========== SECOND STAGE ==========
        # y_{t+h} = α_h + β_h·endogenous_fitted + γ·outcome_lags + δ·control_lags + η

        second_stage_vars = []

        # Outcome lags
        second_stage_vars += outcome_lags

        # Control lags (but NOT endogenous lags - only instrumented current value)
        for ctrl in controls:
            if ctrl != endogenous:
                ctrl_lags = [f"{ctrl}_l{lag}" for lag in range(1, k_lags + 1)]
                second_stage_vars += [v for v in ctrl_lags if v in valid_df.columns]

        # Add fitted endogenous to dataframe
        valid_df = valid_df.copy()
        valid_df["endogenous_fitted"] = endogenous_fitted

        y_second = valid_df[y_col]
        X_second_cols = ["endogenous_fitted"] + second_stage_vars
        X_second = valid_df[X_second_cols]
        if include_constant:
            X_second = sm.add_constant(X_second)

        try:
            second_model = sm.OLS(y_second, X_second).fit(
                cov_type="HAC", cov_kwds={"maxlags": hac_bandwidth}
            )

            if verbose:
                print(f"\n{'='*60}")
                print(f"LP-IV Horizon h={h}: {outcome} ~ {endogenous} (instrumented by {instrument})")
                print(f"{'='*60}")
                print(f"Observations: {len(y_second)}")
                print(f"First-stage F-stat: {fstat:.2f}")
                print(f"First-stage R²: {r2:.3f}")
                print(f"First-stage coef on instrument: {first_coef:.4f}")
                print(second_model.summary())

            return {
                "coef": second_model.params["endogenous_fitted"],
                "se": second_model.bse["endogenous_fitted"],
                "tstat": second_model.tvalues["endogenous_fitted"],
                "pvalue": second_model.pvalues["endogenous_fitted"],
                "n_obs": len(y_second),
                "r2": second_model.rsquared,
                "first_stage_fstat": fstat,
                "first_stage_r2": r2,
                "first_stage_coef": first_coef,
                "weak_instrument": fstat < self.weak_iv_threshold,
                "first_stage_model": first_model,
                "second_stage_model": second_model,
            }

        except Exception as e:
            if verbose:
                print(f"Second stage failed at h={h}: {e}")
            return None

    def _compute_confidence_bands(
        self,
        irf: np.ndarray,
        se: np.ndarray,
    ) -> Tuple[Dict[int, np.ndarray], Dict[int, np.ndarray]]:
        """Compute confidence bands."""
        ci_lower = {}
        ci_upper = {}

        critical_values = {0.68: 1.00, 0.90: 1.645, 0.95: 1.96}

        for level in self.confidence_levels:
            z = critical_values.get(level, stats.norm.ppf(1 - (1 - level) / 2))
            int_level = int(level * 100)
            ci_lower[int_level] = irf - z * se
            ci_upper[int_level] = irf + z * se

        return ci_lower, ci_upper

    def _print_diagnostics(self) -> None:
        """Print first-stage diagnostic summary."""
        if self.results_ is None:
            return

        print("\n" + "=" * 60)
        print("LP-IV First-Stage Diagnostics")
        print("=" * 60)

        fstats = self.results_.first_stage_fstat
        weak = self.results_.weak_instrument_flags

        print(f"Mean F-stat: {np.nanmean(fstats):.2f}")
        print(f"Min F-stat:  {np.nanmin(fstats):.2f}")
        print(f"Max F-stat:  {np.nanmax(fstats):.2f}")

        n_weak = np.sum(weak & ~np.isnan(fstats))
        n_total = np.sum(~np.isnan(fstats))
        if n_weak > 0:
            print(f"⚠ Weak instruments: {n_weak}/{n_total} horizons (F < {self.weak_iv_threshold})")
        else:
            print(f"✓ All horizons pass weak IV threshold (F > {self.weak_iv_threshold})")

    @property
    def irf(self) -> Optional[np.ndarray]:
        """Return IRF point estimates."""
        return self.results_.irf if self.results_ else None

    @property
    def first_stage_fstat(self) -> Optional[np.ndarray]:
        """Return first-stage F-statistics."""
        return self.results_.first_stage_fstat if self.results_ else None
