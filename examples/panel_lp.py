#!/usr/bin/env python3
"""
Example: Panel Local Projections with Driscoll-Kraay Standard Errors

This example demonstrates how to:
1. Estimate Local Projections with panel data (multiple countries)
2. Use Driscoll-Kraay standard errors (robust to cross-sectional dependence)
3. Include entity (country) fixed effects
4. Handle unbalanced panels gracefully

References:
    - Jordà (2005): Local Projections for IRFs
    - Driscoll & Kraay (1998): Panel SEs with cross-sectional dependence
    - Hoechle (2007): Implementation of Driscoll-Kraay in Stata

Use cases:
    - Multi-country monetary policy analysis
    - Cross-country fiscal multiplier estimation
    - International business cycle transmission
"""

import numpy as np
import pandas as pd
from pathlib import Path

from macro_toolkit.estimation import LocalProjections


def create_panel_data(
    n_countries: int = 10,
    n_periods: int = 100,
    unbalanced: bool = False,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Create synthetic panel data for multiple countries.

    The data has:
    - Common global shock affecting all countries
    - Country-specific responses with heterogeneous coefficients
    - Cross-sectional dependence (common factor)

    Args:
        n_countries: Number of countries
        n_periods: Number of time periods
        unbalanced: If True, create unbalanced panel with gaps
        seed: Random seed

    Returns:
        Panel DataFrame with columns: country, gdp, inflation, shock
    """
    np.random.seed(seed)

    countries = [f"Country_{i:02d}" for i in range(n_countries)]
    dates = pd.date_range("1990-01-01", periods=n_periods, freq="Q")

    # Global shock (common to all countries)
    global_shock = np.random.randn(n_periods) * 0.5
    for t in range(1, n_periods):
        global_shock[t] += 0.2 * global_shock[t - 1]

    # Common factor (creates cross-sectional dependence)
    common_factor = np.cumsum(np.random.randn(n_periods) * 0.3)

    records = []
    for country in countries:
        # Country-specific loading on common factor
        factor_loading = 0.5 + np.random.rand() * 0.5

        # Country-specific response to shock
        response_coef = -0.8 + np.random.randn() * 0.2

        # Generate GDP (log-level, multiplied by 100)
        gdp = 100 + np.cumsum(np.random.randn(n_periods) * 0.5)
        gdp += factor_loading * common_factor  # Common factor exposure

        # Add response to global shock with lag
        for t in range(4, n_periods):
            gdp[t] += response_coef * global_shock[t - 4]

        # Generate inflation
        inflation = 2 + np.cumsum(np.random.randn(n_periods) * 0.2)
        inflation = np.clip(inflation, 0, 10)

        # Add country-specific shock variation
        country_shock = global_shock + np.random.randn(n_periods) * 0.1

        for t, date in enumerate(dates):
            # Skip some observations for unbalanced panel
            if unbalanced:
                if np.random.rand() < 0.05:
                    continue
                # Some countries start later
                if country in countries[:3] and t < 10:
                    continue

            records.append({
                "country": country,
                "date": date,
                "gdp": gdp[t],
                "inflation": inflation[t],
                "shock": country_shock[t],
            })

    df = pd.DataFrame(records)
    df = df.set_index("date")
    return df


def main():
    """Run the panel LP example."""
    print("=" * 60)
    print("Macro Toolkit: Panel Local Projections Example")
    print("=" * 60)

    # ========== 1. Create Panel Data ==========
    print("\n[1] Creating synthetic panel data...")

    # Balanced panel
    panel_balanced = create_panel_data(n_countries=10, n_periods=100, unbalanced=False)
    print(f"    Balanced panel:")
    print(f"      Observations: {len(panel_balanced)}")
    print(f"      Countries: {panel_balanced['country'].nunique()}")
    print(f"      Date range: {panel_balanced.index.min()} to {panel_balanced.index.max()}")

    # Unbalanced panel
    panel_unbalanced = create_panel_data(n_countries=10, n_periods=100, unbalanced=True)
    print(f"\n    Unbalanced panel:")
    print(f"      Observations: {len(panel_unbalanced)}")
    print(f"      Countries: {panel_unbalanced['country'].nunique()}")
    obs_per_country = panel_unbalanced.groupby("country").size()
    print(f"      Obs per country: {obs_per_country.min()}-{obs_per_country.max()}")

    # ========== 2. Estimate with Different SE Types ==========
    print("\n[2] Estimating Panel LPs with different standard errors...")

    horizon = 16  # 16 quarters = 4 years

    # 2a. Standard HAC (ignores cross-sectional dependence)
    print("\n    [2a] Standard HAC (Newey-West)...")
    lp_hac = LocalProjections(panel_balanced, horizon=horizon)
    result_hac = lp_hac.fit(
        outcome="gdp",
        shock="shock",
        controls=["inflation"],
        entity="country",
        cov_type="hac",
        n_lags=2,
        verbose=False,
    )
    print(f"         Impact: {result_hac.irf[0]:.4f} (SE: {result_hac.se[0]:.4f})")
    print(f"         h=4:    {result_hac.irf[4]:.4f} (SE: {result_hac.se[4]:.4f})")

    # 2b. Driscoll-Kraay (robust to cross-sectional dependence)
    print("\n    [2b] Driscoll-Kraay (cross-sectional robust)...")
    lp_dk = LocalProjections(panel_balanced, horizon=horizon)
    result_dk = lp_dk.fit(
        outcome="gdp",
        shock="shock",
        controls=["inflation"],
        entity="country",
        cov_type="driscoll-kraay",
        n_lags=2,
        verbose=False,
    )
    print(f"         Impact: {result_dk.irf[0]:.4f} (SE: {result_dk.se[0]:.4f})")
    print(f"         h=4:    {result_dk.irf[4]:.4f} (SE: {result_dk.se[4]:.4f})")

    # 2c. Driscoll-Kraay with entity fixed effects
    print("\n    [2c] DK + Entity Fixed Effects...")
    lp_dk_fe = LocalProjections(panel_balanced, horizon=horizon)
    result_dk_fe = lp_dk_fe.fit(
        outcome="gdp",
        shock="shock",
        controls=["inflation"],
        entity="country",
        cov_type="driscoll-kraay",
        entity_effects=True,
        n_lags=2,
        verbose=False,
    )
    print(f"         Impact: {result_dk_fe.irf[0]:.4f} (SE: {result_dk_fe.se[0]:.4f})")
    print(f"         h=4:    {result_dk_fe.irf[4]:.4f} (SE: {result_dk_fe.se[4]:.4f})")

    # ========== 3. Compare Standard Errors ==========
    print("\n[3] Standard Error Comparison (HAC vs Driscoll-Kraay):")
    print("-" * 55)
    print(f"{'Horizon':<10} {'HAC SE':<12} {'DK SE':<12} {'Ratio':<10}")
    print("-" * 55)

    for h in [0, 4, 8, 12, 16]:
        ratio = result_dk.se[h] / result_hac.se[h] if result_hac.se[h] > 0 else np.nan
        print(f"{h:<10} {result_hac.se[h]:<12.4f} {result_dk.se[h]:<12.4f} {ratio:<10.2f}")

    print("-" * 55)
    print("Note: DK SE > HAC SE indicates cross-sectional dependence.")
    print("      DK accounts for common shocks affecting all countries.")

    # ========== 4. Unbalanced Panel ==========
    print("\n[4] Handling Unbalanced Panels...")

    lp_unbal = LocalProjections(panel_unbalanced, horizon=horizon)
    result_unbal = lp_unbal.fit(
        outcome="gdp",
        shock="shock",
        controls=["inflation"],
        entity="country",
        cov_type="driscoll-kraay",
        entity_effects=True,
        n_lags=2,
        verbose=False,
    )
    print(f"    Unbalanced panel estimation successful!")
    print(f"    Method: {result_unbal.method}")
    print(f"    Observations: {result_unbal.n_obs}")
    print(f"    Impact: {result_unbal.irf[0]:.4f} (SE: {result_unbal.se[0]:.4f})")

    # ========== 5. Export Results ==========
    print("\n[5] Exporting results...")

    # Convert to DataFrame for easy export
    df_results = pd.DataFrame({
        "horizon": result_dk_fe.horizons,
        "irf": result_dk_fe.irf,
        "se_dk": result_dk_fe.se,
        "ci90_lower": result_dk_fe.ci_lower[90],
        "ci90_upper": result_dk_fe.ci_upper[90],
    })

    output_dir = Path(__file__).parent / "output"
    output_dir.mkdir(exist_ok=True)

    csv_path = output_dir / "panel_lp_results.csv"
    df_results.to_csv(csv_path, index=False)
    print(f"    Saved: {csv_path}")

    # ========== 6. Summary ==========
    print("\n" + "=" * 60)
    print("Summary: Panel LP with Driscoll-Kraay SEs")
    print("=" * 60)

    print(f"""
Key findings:
- DK SEs are typically larger than HAC when cross-sectional dependence exists
- This matters for multi-country studies with common shocks
- Entity fixed effects control for country-specific levels
- Unbalanced panels are handled automatically via within-entity operations

When to use Driscoll-Kraay:
- Panel data with potential cross-sectional correlation
- N (entities) fixed/small relative to T (time periods)
- Common shocks or spillovers across entities
- Conservative inference with proper coverage

References:
- Driscoll & Kraay (1998): Econometrica
- Hoechle (2007): Stata Journal
    """)

    print("Done!")


if __name__ == "__main__":
    main()
