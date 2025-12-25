#!/usr/bin/env python3
"""
Example: Monetary Policy Shock IRFs

This example demonstrates how to:
1. Load macro data from FRED
2. Estimate Local Projection IRFs
3. Create publication-quality plots

For LP-IV with external instruments, see high_frequency_iv.py
"""

import os
from pathlib import Path

# Check for FRED API key
if not os.environ.get("FRED_API_KEY"):
    print("="*60)
    print("FRED API key not found!")
    print("Set it with: export FRED_API_KEY='your_key'")
    print("Get a free key at: https://fred.stlouisfed.org/docs/api/api_key.html")
    print("="*60)
    print("\nRunning with synthetic data instead...\n")
    USE_SYNTHETIC = True
else:
    USE_SYNTHETIC = False

import numpy as np
import pandas as pd

# Import macro_toolkit modules
from macro_toolkit.estimation import LocalProjections
from macro_toolkit.plotting import IRFPlotter, plot_irf_panel
from macro_toolkit.utils.smoothing import smooth_ma


def create_synthetic_data(n_obs: int = 300) -> pd.DataFrame:
    """Create synthetic macro data for demonstration (monthly frequency)."""
    np.random.seed(42)

    # Generate dates
    dates = pd.date_range("1990-01-01", periods=n_obs, freq="ME")

    # Generate correlated macro variables
    ffr = np.cumsum(np.random.randn(n_obs) * 0.1) + 5  # FFR around 5%
    ffr = np.clip(ffr, 0, 10)

    # Shock: random with some persistence
    shock = np.random.randn(n_obs) * 0.25
    for t in range(1, n_obs):
        shock[t] += 0.3 * shock[t-1]

    # Industrial production responds negatively to shock with lag
    log_ip = 100 * np.log(np.cumsum(np.random.randn(n_obs) * 0.002 + 0.002) + 10)
    for t in range(4, n_obs):
        log_ip[t] -= 0.5 * shock[t-4]  # Negative response to shocks

    # Unemployment responds positively to shock with lag
    unemployment = 5 + np.cumsum(np.random.randn(n_obs) * 0.1)
    for t in range(6, n_obs):
        unemployment[t] += 0.3 * shock[t-6]
    unemployment = np.clip(unemployment, 3, 12)

    # PCE price index
    log_pce = 100 * np.log(np.cumsum(np.random.randn(n_obs) * 0.001 + 0.002) + 1)

    df = pd.DataFrame({
        "federal_funds_rate": ffr,
        "monetary_shock": shock,
        "log_industrial_production": log_ip,
        "unemployment": unemployment,
        "log_pce": log_pce,
    }, index=dates)

    return df


def main():
    """Run the monetary policy shock example."""
    print("="*60)
    print("Macro Toolkit: Monetary Policy Shock Example")
    print("="*60)

    # ========== 1. Load Data ==========
    print("\n[1] Loading data...")

    if USE_SYNTHETIC:
        data = create_synthetic_data()
        print(f"    Created synthetic data: {len(data)} observations")
    else:
        from macro_toolkit.data import FREDLoader

        fred = FREDLoader()
        data = fred.get_macro_panel(
            start="1990-01-01",
            end="2019-12-31",  # Pre-COVID for cleaner sample
            include_yields=False,
            include_financial=False,
            log_transform_levels=True,
        )
        print(f"    Loaded FRED data: {len(data)} observations")

        # For this example, we'll use FFR changes as a simple "shock"
        # In practice, you'd use cleaned narrative or HF shocks
        data["monetary_shock"] = data["federal_funds_rate"].diff()

    print(f"    Variables: {list(data.columns)}")
    print(f"    Date range: {data.index[0]} to {data.index[-1]}")

    # ========== 2. Estimate IRFs ==========
    print("\n[2] Estimating Local Projection IRFs...")

    # Initialize LP estimator
    lp = LocalProjections(
        data=data,
        horizon=24,  # 24 months
        confidence_levels=[0.68, 0.90],
    )

    # Estimate IRFs for multiple outcomes (all monthly frequency)
    outcomes = {
        "log_industrial_production": "Industrial Production (100×log)",
        "unemployment": "Unemployment Rate (pp)",
        "log_pce": "PCE Price Index (100×log)",
    }

    results = {}
    for outcome, label in outcomes.items():
        if outcome not in data.columns:
            print(f"    Skipping {outcome} (not in data)")
            continue

        print(f"    Estimating: {outcome}...")
        result = lp.fit(
            outcome=outcome,
            shock="monetary_shock",
            controls=["federal_funds_rate"],
            n_lags=4,
            shock_lags=0,  # Clean shock, no lags needed
            verbose=False,
        )
        results[outcome] = result
        print(f"      → h=0 coef: {result.irf[0]:.4f}, h=12 coef: {result.irf[12]:.4f}")

    # ========== 3. Plot Results ==========
    print("\n[3] Creating plots...")

    plotter = IRFPlotter(style="publication")

    # Panel plot
    fig = plotter.plot_panel(
        results,
        titles={k: v for k, v in outcomes.items() if k in results},
        layout=(2, 2),
        figsize=(12, 8),
    )

    # Save figure
    output_dir = Path(__file__).parent / "output"
    output_dir.mkdir(exist_ok=True)

    fig_path = output_dir / "monetary_shock_irf.png"
    plotter.save(fig_path)
    print(f"    Saved: {fig_path}")
    print(f"    Also saved: {fig_path.with_suffix('.pdf')}")

    # ========== 4. Summary Statistics ==========
    print("\n[4] Summary:")
    print("-"*50)

    for name, result in results.items():
        peak_idx = np.nanargmax(np.abs(result.irf))
        print(f"\n{name}:")
        print(f"  Impact (h=0):  {result.irf[0]:+.4f}")
        print(f"  Peak effect:   {result.irf[peak_idx]:+.4f} at h={peak_idx}")
        print(f"  Observations:  {result.n_obs}")

    print("\n" + "="*60)
    print("Done! Check examples/output/ for figures.")
    print("="*60)


if __name__ == "__main__":
    main()
