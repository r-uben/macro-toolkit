#!/usr/bin/env python3
"""
Example: High-Frequency Instrumental Variables for Monetary Policy

This example demonstrates LP-IV estimation using high-frequency surprises
as instruments for monetary policy shocks. The key insight is that:

    Problem: FFR changes may be endogenous (Fed responds to economic outlook)
    Solution: Use HF surprises as instruments (exogenous by construction)

The HF surprise is the change in Fed funds futures in a 30-minute window
around FOMC announcements. This narrow window isolates the unexpected
component of policy, which is uncorrelated with other economic shocks.

Key comparisons:
    1. Reduced-form LP (FFR change → outcomes): Potentially biased
    2. LP-IV (HF surprise → FFR → outcomes): Causal identification

References:
    - Gertler & Karadi (2015): Monetary Policy Surprises, Credit Costs, and Activity
    - Stock & Watson (2018): Identification and Estimation of Dynamic Causal Effects
    - Nakamura & Steinsson (2018): High-Frequency Identification of Monetary Policy
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Check for FRED API key
if not os.environ.get("FRED_API_KEY"):
    print("=" * 60)
    print("FRED API key not found!")
    print("Set it with: export FRED_API_KEY='your_key'")
    print("Get a free key at: https://fred.stlouisfed.org/docs/api/api_key.html")
    print("=" * 60)
    print("\nRunning with synthetic data instead...\n")
    USE_SYNTHETIC = True
else:
    USE_SYNTHETIC = False

from macro_toolkit.estimation import LocalProjections, LPIV
from macro_toolkit.plotting import IRFPlotter

# New unified shocks interface (preferred)
from macro_toolkit.data.shocks import (
    load_shock,
    get_loader,
    print_available_shocks,
    JarocinskiKaradiLoader,
)

# Legacy interface (still works)
from macro_toolkit.data.surprises import (
    load_hf_surprises,
    merge_surprises_with_macro,
    print_surprise_summary,
)


def create_synthetic_data(n_obs: int = 200) -> pd.DataFrame:
    """
    Create synthetic macro data with realistic endogeneity.

    The synthetic DGP includes:
    - HF surprise: Exogenous instrument (unpredictable)
    - FFR change: Endogenous (responds to surprise + outlook)
    - Outcomes: Respond to true policy shock (not full FFR change)

    This setup creates bias in reduced-form LP that IV corrects.
    """
    np.random.seed(42)

    dates = pd.date_range("2000-01-01", periods=n_obs, freq="ME")

    # Exogenous HF surprise (the instrument)
    # Mean zero, scale similar to FFR changes (percentage points, not basis points)
    hf_surprise = np.random.randn(n_obs) * 0.10  # ~10 bp standard deviation
    large_shocks = np.random.choice([0, 1], size=n_obs, p=[0.85, 0.15])
    hf_surprise += large_shocks * np.random.randn(n_obs) * 0.25

    # Economic outlook (unobserved by econometrician, but Fed sees it)
    # This creates endogeneity: Fed reacts to outlook
    outlook = np.zeros(n_obs)
    for t in range(1, n_obs):
        outlook[t] = 0.7 * outlook[t - 1] + np.random.randn() * 0.3

    # FFR change: Responds to HF surprise AND outlook (endogenous)
    # The 0.3 * outlook term creates endogeneity bias
    ffr_change = 0.8 * hf_surprise + 0.3 * outlook + np.random.randn(n_obs) * 0.05

    # True policy shock (what HF surprise identifies)
    true_shock = 0.8 * hf_surprise

    # FFR level (for controls)
    ffr = np.cumsum(ffr_change) + 3
    ffr = np.clip(ffr, 0.25, 8)

    # Log GDP: Responds to TRUE shock (not full FFR change)
    # Negative response with 4-6 month lag
    log_gdp = 100 * np.log(np.cumsum(np.random.randn(n_obs) * 0.002 + 0.002) + 10)
    for t in range(6, n_obs):
        log_gdp[t] -= 0.8 * true_shock[t - 4]
        log_gdp[t] -= 0.6 * true_shock[t - 5]
        log_gdp[t] -= 0.4 * true_shock[t - 6]

    # Unemployment: Positive response to true shock with lag
    unemployment = 5 + np.cumsum(np.random.randn(n_obs) * 0.05)
    for t in range(8, n_obs):
        unemployment[t] += 0.3 * true_shock[t - 6]
        unemployment[t] += 0.4 * true_shock[t - 7]
        unemployment[t] += 0.3 * true_shock[t - 8]
    unemployment = np.clip(unemployment, 3, 12)

    # Log CPI
    log_cpi = 100 * np.log(np.cumsum(np.random.randn(n_obs) * 0.001 + 0.002) + 1)
    for t in range(12, n_obs):
        log_cpi[t] -= 0.2 * true_shock[t - 10]
        log_cpi[t] -= 0.3 * true_shock[t - 11]
        log_cpi[t] -= 0.2 * true_shock[t - 12]

    df = pd.DataFrame(
        {
            "hf_surprise": hf_surprise,
            "ffr_change": ffr_change,
            "federal_funds_rate": ffr,
            "log_gdp_real": log_gdp,
            "unemployment": unemployment,
            "log_cpi": log_cpi,
            "outlook": outlook,  # For diagnostics (not used in estimation)
        },
        index=dates,
    )

    return df


def main():
    """Run the high-frequency IV example."""
    print("=" * 70)
    print("Macro Toolkit: High-Frequency IV Example")
    print("Jarociński-Karadi (2020) Monetary Policy Shocks")
    print("=" * 70)

    # ========== 1. Load Data ==========
    print("\n[1] Loading data...")

    if USE_SYNTHETIC:
        # No FRED API key - use synthetic data
        data = create_synthetic_data()
        print(f"    Created synthetic data: {len(data)} observations")
        print("    Note: Synthetic DGP includes endogeneity to demonstrate IV correction")
    else:
        from macro_toolkit.data import FREDLoader

        # Load FRED macro data
        fred = FREDLoader()
        macro = fred.get_macro_panel(
            start="1990-01-01",
            end="2019-12-31",  # Pre-COVID
            include_yields=False,
            include_financial=False,
            log_transform_levels=True,
        )
        print(f"    FRED macro data: {len(macro)} observations")

        # ===== NEW: Using the unified shocks library =====
        # Option 1: Use load_shock() convenience function
        # surprises = load_shock("jarocinski_karadi", shock_type="monetary", frequency="monthly")

        # Option 2: Use loader directly for more control
        loader = JarocinskiKaradiLoader()
        surprises = loader.load(
            shock_type="monetary",  # Pure MP shock (not info shock)
            frequency="monthly",    # Pre-aggregated to monthly
        )
        loader.print_summary(surprises)
        # =================================================

        # Merge with macro data
        data = merge_surprises_with_macro(surprises, macro)

        # Create FFR change for reduced-form comparison
        data["ffr_change"] = data["federal_funds_rate"].diff()

        print(f"    Merged dataset: {len(data)} observations")

    print(f"    Variables: {list(data.columns)}")
    print(f"    Date range: {data.index[0]} to {data.index[-1]}")

    # ========== 2. Estimate Reduced-Form LP ==========
    print("\n[2] Estimating Reduced-Form LP (potentially biased)...")

    lp = LocalProjections(
        data=data,
        horizon=24,
        confidence_levels=[0.68, 0.90],
    )

    # Use industrial production (monthly) instead of GDP (quarterly) for FRED data
    if USE_SYNTHETIC:
        outcomes = {
            "log_gdp_real": "Real GDP (100 x log)",
            "unemployment": "Unemployment Rate (pp)",
        }
    else:
        outcomes = {
            "log_industrial_production": "Industrial Production (100 x log)",
            "unemployment": "Unemployment Rate (pp)",
        }

    lp_results = {}
    for outcome, label in outcomes.items():
        if outcome not in data.columns:
            print(f"    Skipping {outcome} (not in data)")
            continue
        result = lp.fit(
            outcome=outcome,
            shock="ffr_change",
            controls=["federal_funds_rate"],
            n_lags=4,
            verbose=False,
        )
        lp_results[outcome] = result
        print(f"    {outcome}: h=12 coef = {result.irf[12]:+.4f}")

    # ========== 3. Estimate LP-IV ==========
    print("\n[3] Estimating LP-IV (causal identification)...")

    lpiv = LPIV(
        data=data,
        horizon=24,
        confidence_levels=[0.68, 0.90],
        weak_iv_threshold=10.0,
    )

    iv_results = {}
    for outcome, label in outcomes.items():
        if outcome not in data.columns:
            print(f"    Skipping {outcome} (not in data)")
            continue
        result = lpiv.fit(
            outcome=outcome,
            endogenous="ffr_change",
            instrument="hf_surprise",
            controls=["federal_funds_rate"],
            n_lags=4,
            verbose=False,
        )
        iv_results[outcome] = result
        print(f"    {outcome}: h=12 coef = {result.irf[12]:+.4f}")

    # ========== 4. First-Stage Diagnostics ==========
    print("\n[4] First-Stage Diagnostics (Instrument Strength)")
    print("-" * 60)

    for outcome, result in iv_results.items():
        fstats = result.first_stage_fstat
        n_weak = np.sum(result.weak_instrument_flags)

        print(f"\n{outcome}:")
        print(f"  Mean F-stat: {np.nanmean(fstats):.1f}")
        print(f"  Min F-stat:  {np.nanmin(fstats):.1f} (h={np.nanargmin(fstats)})")
        print(f"  Max F-stat:  {np.nanmax(fstats):.1f} (h={np.nanargmax(fstats)})")

        if n_weak > 0:
            print(f"  WARNING: {n_weak}/{len(fstats)} horizons have F < 10 (weak IV)")
        else:
            print("  All horizons pass Stock-Yogo threshold (F > 10)")

    print("\n" + "-" * 60)
    print("Interpretation:")
    print("  - F > 10: Generally safe from weak IV bias (Stock-Yogo)")
    print("  - F in [5, 10]: Proceed with caution, consider weak-IV robust inference")
    print("  - F < 5: Serious weak IV concerns, consider alternative instruments")
    print("-" * 60)

    # ========== 5. Comparison Plot ==========
    print("\n[5] Creating comparison plots...")

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    for i, (outcome, label) in enumerate(outcomes.items()):
        row = i
        lp_res = lp_results[outcome]
        iv_res = iv_results[outcome]

        # Left column: IRF comparison
        ax = axes[row, 0]
        h = np.arange(25)

        # LP (reduced-form)
        ax.plot(h, lp_res.irf, "b-", linewidth=2, label="Reduced-Form LP")
        ax.fill_between(
            h,
            lp_res.ci_lower[68],
            lp_res.ci_upper[68],
            alpha=0.2,
            color="blue",
        )

        # LP-IV
        ax.plot(h, iv_res.irf, "r--", linewidth=2, label="LP-IV")
        ax.fill_between(
            h,
            iv_res.ci_lower[68],
            iv_res.ci_upper[68],
            alpha=0.2,
            color="red",
        )

        ax.axhline(0, color="black", linestyle="-", linewidth=0.5)
        ax.set_xlabel("Horizon (months)")
        ax.set_ylabel("Response")
        ax.set_title(f"{label}: LP vs LP-IV")
        ax.legend(loc="best")
        ax.grid(True, alpha=0.3)

        # Right column: First-stage F-stats
        ax = axes[row, 1]
        ax.bar(h, iv_res.first_stage_fstat, color="steelblue", alpha=0.7)
        ax.axhline(10, color="red", linestyle="--", linewidth=2, label="F = 10 threshold")
        ax.set_xlabel("Horizon (months)")
        ax.set_ylabel("First-Stage F-statistic")
        ax.set_title(f"{label}: Instrument Strength")
        ax.legend(loc="best")
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, max(30, np.nanmax(iv_res.first_stage_fstat) * 1.1))

    plt.suptitle(
        "High-Frequency IV: Identifying Causal Effects of Monetary Policy",
        fontsize=14,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    # Save figure
    output_dir = Path(__file__).parent / "output"
    output_dir.mkdir(exist_ok=True)

    fig_path = output_dir / "high_frequency_iv_comparison.png"
    plt.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.savefig(fig_path.with_suffix(".pdf"), bbox_inches="tight")
    print(f"    Saved: {fig_path}")
    print(f"    Also saved: {fig_path.with_suffix('.pdf')}")

    plt.close()

    # ========== 6. Summary ==========
    print("\n" + "=" * 70)
    print("Summary: LP vs LP-IV Comparison")
    print("=" * 70)

    print("\nReduced-Form LP (FFR change → outcomes):")
    print("  - Estimates association, not causal effect")
    print("  - Biased if Fed reacts to economic outlook")
    print("  - Bias direction: Typically attenuates (understates) true effect")

    print("\nLP-IV (HF surprise → FFR change → outcomes):")
    print("  - Identifies causal effect via exogenous variation")
    print("  - HF surprise uncorrelated with pre-announcement info")
    print("  - Key assumption: Exclusion restriction (surprise affects outcomes")
    print("    only through policy rate)")

    # Report results for first outcome (GDP for synthetic, IP for FRED)
    first_outcome = list(outcomes.keys())[0]
    first_label = outcomes[first_outcome]
    if first_outcome in lp_results and first_outcome in iv_results:
        print(f"\nResults for {first_label}:")
        print(
            f"  - LP peak effect:    {np.nanmin(lp_results[first_outcome].irf):+.3f} "
            f"(h={np.nanargmin(lp_results[first_outcome].irf)})"
        )
        print(
            f"  - LP-IV peak effect: {np.nanmin(iv_results[first_outcome].irf):+.3f} "
            f"(h={np.nanargmin(iv_results[first_outcome].irf)})"
        )

    if USE_SYNTHETIC:
        print("\nNote: With synthetic data, LP-IV correctly recovers the true effect")
        print("while reduced-form LP is biased due to endogenous policy reaction.")

    print("\n" + "=" * 70)
    print("Done! Check examples/output/ for figures.")
    print("=" * 70)


if __name__ == "__main__":
    main()
