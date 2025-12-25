#!/usr/bin/env python3
"""
Example: Romer-Romer Narrative Monetary Policy Shocks

This example demonstrates how to:
1. Load Romer-Romer (2004) narrative shocks
2. Join with FRED macro data
3. Estimate Local Projection IRFs
4. Compare full sample vs post-1990 subsample

The Romer-Romer shocks are a classic identification scheme in monetary
economics. They extract the "exogenous" component of monetary policy
by regressing intended FFR changes on Greenbook forecasts.

Reference:
    Romer, C. D., & Romer, D. H. (2004). A new measure of monetary policy
    shocks: Derivation and implications. American Economic Review, 94(4).
"""

import os
from pathlib import Path
import numpy as np
import pandas as pd

# Check for FRED API key
if not os.environ.get("FRED_API_KEY"):
    print("=" * 60)
    print("FRED API key not found!")
    print("Set it with: export FRED_API_KEY='your_key'")
    print("Get a free key at: https://fred.stlouisfed.org/docs/api/api_key.html")
    print("=" * 60)
    print("\nRunning with synthetic macro data...\n")
    USE_SYNTHETIC = True
else:
    USE_SYNTHETIC = False

from macro_toolkit.data.narrative import (
    load_narrative_shocks,
    aggregate_narrative_monthly,
    merge_narrative_with_macro,
    cumulate_shocks,
    print_shock_summary,
)
from macro_toolkit.estimation import LocalProjections
from macro_toolkit.plotting import IRFPlotter


def create_synthetic_macro(start: str = "1969-01-01", end: str = "1996-12-31") -> pd.DataFrame:
    """Create synthetic macro data matching RR sample period."""
    np.random.seed(42)

    dates = pd.date_range(start, end, freq="ME")
    n = len(dates)

    # Generate realistic macro series
    ffr = np.cumsum(np.random.randn(n) * 0.15) + 6
    ffr = np.clip(ffr, 2, 18)

    log_ip = 100 * np.log(np.cumsum(np.random.randn(n) * 0.003 + 0.0025) + 50)
    unemployment = 5.5 + np.cumsum(np.random.randn(n) * 0.08)
    unemployment = np.clip(unemployment, 3.5, 11)

    log_pce = 100 * np.log(np.cumsum(np.random.randn(n) * 0.002 + 0.003) + 30)

    return pd.DataFrame(
        {
            "federal_funds_rate": ffr,
            "log_industrial_production": log_ip,
            "unemployment": unemployment,
            "log_pce": log_pce,
        },
        index=dates,
    )


def main():
    """Run the Romer-Romer example."""
    print("=" * 65)
    print("Macro Toolkit: Romer-Romer Narrative Shocks Example")
    print("=" * 65)

    # ========== 1. Load Romer-Romer Shocks ==========
    print("\n[1] Loading Romer-Romer (2004) narrative shocks...")

    try:
        shocks = load_narrative_shocks(source="romer-romer")
        print(f"    Loaded {len(shocks)} FOMC meetings")
    except FileNotFoundError as e:
        print(f"    Error: {e}")
        print("    Please ensure data/shocks/romer_romer_2004.csv exists")
        return

    # Print summary statistics
    print_shock_summary(shocks)

    # ========== 2. Aggregate to Monthly ==========
    print("\n[2] Aggregating shocks to monthly frequency...")

    monthly_shocks = aggregate_narrative_monthly(shocks, method="sum")
    print(f"    Monthly observations: {len(monthly_shocks)}")
    print(f"    Non-zero months: {(monthly_shocks != 0).sum()}")
    print(f"    Date range: {monthly_shocks.index[0]:%Y-%m} to {monthly_shocks.index[-1]:%Y-%m}")

    # Compute cumulated shocks (RR find these have stronger effects)
    cumulated = cumulate_shocks(monthly_shocks, windows=[3, 12, 24])
    print(f"    Created cumulated measures: {list(cumulated.columns)}")

    # ========== 3. Load Macro Data ==========
    print("\n[3] Loading macro data...")

    if USE_SYNTHETIC:
        macro = create_synthetic_macro(start="1969-01-01", end="1996-12-31")
        print(f"    Created synthetic data: {len(macro)} observations")
    else:
        from macro_toolkit.data import FREDLoader

        fred = FREDLoader()
        macro = fred.get_macro_panel(
            start="1969-01-01",
            end="1996-12-31",
            include_yields=False,
            include_financial=False,
            log_transform_levels=True,
        )
        print(f"    Loaded FRED data: {len(macro)} observations")

    print(f"    Variables: {list(macro.columns)}")

    # ========== 4. Merge Shocks with Macro Data ==========
    print("\n[4] Merging shocks with macro data...")

    data = merge_narrative_with_macro(shocks, macro, method="sum")

    # Add cumulated shocks
    for col in cumulated.columns:
        aligned = cumulated[col].reindex(data.index, fill_value=0.0)
        data[col] = aligned

    print(f"    Combined dataset: {len(data)} observations")
    print(f"    Variables: {list(data.columns)}")

    # ========== 5. Estimate IRFs (Full Sample) ==========
    print("\n[5] Estimating Local Projection IRFs (Full Sample: 1969-1996)...")

    lp = LocalProjections(
        data=data,
        horizon=48,  # 48 months (4 years)
        confidence_levels=[0.68, 0.90],
    )

    # Use cumulated shock (RR recommendation)
    shock_var = "shock_cum12" if "shock_cum12" in data.columns else "narrative_shock"

    # Find outcome variable names (handle both real and synthetic)
    ip_col = next((c for c in data.columns if "industrial_production" in c.lower()), None)
    unemp_col = "unemployment" if "unemployment" in data.columns else None
    pce_col = next((c for c in data.columns if "pce" in c.lower()), None)

    outcomes = {}
    if ip_col:
        outcomes[ip_col] = "Industrial Production (100×log)"
    if unemp_col:
        outcomes[unemp_col] = "Unemployment Rate (pp)"
    if pce_col:
        outcomes[pce_col] = "PCE Price Index (100×log)"

    results_full = {}
    for outcome, label in outcomes.items():
        print(f"    Estimating: {outcome}...")
        result = lp.fit(
            outcome=outcome,
            shock=shock_var,
            controls=["federal_funds_rate"],
            n_lags=12,
            shock_lags=0,
            verbose=False,
        )
        results_full[outcome] = result

        # Print peak effect
        peak_idx = np.nanargmax(np.abs(result.irf))
        print(f"      → Peak: {result.irf[peak_idx]:+.4f} at h={peak_idx}")

    # ========== 6. Subsample Comparison (Post-1990) ==========
    print("\n[6] Estimating IRFs for post-1990 subsample...")

    data_post90 = data[data.index >= "1990-01-01"].copy()
    print(f"    Subsample observations: {len(data_post90)}")

    lp_post90 = LocalProjections(
        data=data_post90,
        horizon=48,
        confidence_levels=[0.68, 0.90],
    )

    results_post90 = {}
    for outcome in outcomes.keys():
        result = lp_post90.fit(
            outcome=outcome,
            shock=shock_var,
            controls=["federal_funds_rate"],
            n_lags=12,
            shock_lags=0,
            verbose=False,
        )
        results_post90[outcome] = result

    # ========== 7. Plot Results ==========
    print("\n[7] Creating comparison plots...")

    plotter = IRFPlotter(style="publication")

    # Create output directory
    output_dir = Path(__file__).parent / "output"
    output_dir.mkdir(exist_ok=True)

    # Panel plot for full sample
    fig_full = plotter.plot_panel(
        results_full,
        titles=outcomes,
        layout=(2, 2),
        figsize=(12, 8),
        suptitle="Romer-Romer Shocks: Full Sample (1969-1996)",
    )

    fig_path = output_dir / "romer_romer_full_sample.png"
    plotter.save(fig_path)
    print(f"    Saved: {fig_path}")

    # Panel plot for post-1990
    fig_post90 = plotter.plot_panel(
        results_post90,
        titles=outcomes,
        layout=(2, 2),
        figsize=(12, 8),
        suptitle="Romer-Romer Shocks: Post-1990 Subsample",
    )

    fig_path = output_dir / "romer_romer_post1990.png"
    plotter.save(fig_path)
    print(f"    Saved: {fig_path}")

    # ========== 8. Summary Comparison ==========
    print("\n[8] Results Summary:")
    print("-" * 65)
    print(f"{'Variable':<35} {'Full Sample':>12} {'Post-1990':>12}")
    print("-" * 65)

    for outcome, label in outcomes.items():
        full_peak = results_full[outcome].irf[np.nanargmax(np.abs(results_full[outcome].irf))]
        post_peak = results_post90[outcome].irf[np.nanargmax(np.abs(results_post90[outcome].irf))]
        print(f"{label:<35} {full_peak:>+12.3f} {post_peak:>+12.3f}")

    print("-" * 65)

    # ========== 9. Additional Analysis ==========
    print("\n[9] Shock Properties:")
    print("-" * 65)

    # Non-zero shock months
    monthly = data["narrative_shock"]
    nonzero_months = (monthly != 0).sum()
    print(f"    Months with FOMC action: {nonzero_months} ({nonzero_months/len(monthly)*100:.1f}%)")

    # Correlation with FFR
    ffr_change = data["federal_funds_rate"].diff()
    corr = monthly.corr(ffr_change)
    print(f"    Correlation with FFR change: {corr:.3f}")

    # Persistence
    autocorr = monthly.autocorr(lag=1)
    print(f"    First-order autocorrelation: {autocorr:.3f}")

    print("\n" + "=" * 65)
    print("Done! Check examples/output/ for figures.")
    print("=" * 65)


if __name__ == "__main__":
    main()
