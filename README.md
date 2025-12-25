# Macro Toolkit

A Python toolkit for macroeconomic empirical research. Provides data acquisition from FRED, Local Projection (LP) estimation, LP-IV with external instruments, and publication-quality IRF visualization.

## Installation

```bash
cd macro_toolkit
pip install -e .
```

Or with uv:
```bash
uv pip install -e .
```

## Quick Start

```python
from macro_toolkit import FREDLoader, LocalProjections, IRFPlotter

# 1. Load data from FRED
fred = FREDLoader()  # Uses FRED_API_KEY environment variable
data = fred.get_macro_panel(start="1990-01-01", end="2019-12-31")

# 2. Add your shock variable
data["monetary_shock"] = ...  # Your cleaned shock series

# 3. Estimate LP-IRF
lp = LocalProjections(data, horizon=24)
result = lp.fit(
    outcome="log_gdp_real",
    shock="monetary_shock",
    controls=["federal_funds_rate", "unemployment"],
    n_lags=4,
)

# 4. Plot
plotter = IRFPlotter()
plotter.plot(result, ylabel="GDP Response (%)")
plotter.save("irf_gdp.pdf")
```

## Features

### Data Module (`macro_toolkit.data`)

**FRED Data Loader**
```python
from macro_toolkit.data import FREDLoader

fred = FREDLoader()

# Get individual series
ffr = fred.get_series("federal_funds_rate", start="1990-01-01")
gdp = fred.get_series("gdp_real", transform="log100")

# Get preset bundles
yields = fred.get_bundle("yields")  # 3M, 1Y, 2Y, 5Y, 10Y
macro = fred.get_bundle("macro_core")  # FFR, GDP, IP, UE, CPI, PCE

# Get comprehensive panel ready for LP
data = fred.get_macro_panel(
    start="1990-01-01",
    include_yields=True,
    include_financial=True,
    log_transform_levels=True,  # Applies log*100 to GDP, IP, prices
)
```

**Transforms**
```python
from macro_toolkit.data import log_transform, hp_filter, diff

# Log*100 (1 unit = 1%)
log_gdp = log_transform(gdp, scale=100)

# HP filter decomposition
cycle, trend = hp_filter(gdp, lamb=1600)
```

**Regime Filtering**
```python
from macro_toolkit.data import RegimeFilter, FOMCCalendar

# Exclude ZLB periods
rf = RegimeFilter()
data_no_zlb = rf.exclude(data, "zlb")  # Excludes 2008-2015 and 2020-2022
data_no_covid = rf.exclude(data, "covid")

# Filter to FOMC meeting months only
cal = FOMCCalendar()
meeting_data = cal.filter_to_meeting_months(data)
```

### Estimation Module (`macro_toolkit.estimation`)

**Local Projections (OLS)**
```python
from macro_toolkit.estimation import LocalProjections

lp = LocalProjections(data, horizon=24)

result = lp.fit(
    outcome="log_gdp_real",
    shock="monetary_shock",
    controls=["federal_funds_rate", "unemployment", "log_cpi"],
    n_lags=4,        # Lags of outcome
    k_lags=4,        # Lags of controls
    shock_lags=0,    # Set to 0 for clean shocks (no autocorrelation)
    specification="levels",  # or "cumulative"
    verbose=True,
)

# Access results
result.irf          # Point estimates [H+1]
result.se           # HAC standard errors
result.ci_lower[90] # 90% CI lower bound
result.ci_upper[90] # 90% CI upper bound
result.to_dataframe()  # Export to pandas
```

**LP-IV with External Instruments**
```python
from macro_toolkit.estimation import LPIV

lpiv = LPIV(data, horizon=24, weak_iv_threshold=10.0)

result = lpiv.fit(
    outcome="log_gdp_real",
    endogenous="federal_funds_rate",  # Policy variable to instrument
    instrument="hf_surprise",          # High-frequency surprise
    controls=["unemployment", "log_cpi"],
    n_lags=4,
    verbose=True,
)

# First-stage diagnostics
result.first_stage_fstat   # F-stats for each horizon
result.first_stage_r2      # R² for each horizon
result.weak_instrument_flags  # True where F < threshold
```

**Normalization**
```python
# Normalize IRF to 25bp impact on FFR
normalized = lp.normalize_to_impact(target=0.25)
```

### Plotting Module (`macro_toolkit.plotting`)

**Single IRF**
```python
from macro_toolkit.plotting import IRFPlotter

plotter = IRFPlotter(style="publication")  # or "presentation"

plotter.plot(
    result,
    title="GDP Response to Monetary Shock",
    ylabel="Percent",
    confidence_levels=[68, 90],
)
plotter.save("irf.pdf")
```

**Panel of IRFs**
```python
results = {
    "log_gdp_real": lp.fit(outcome="log_gdp_real", ...),
    "unemployment": lp.fit(outcome="unemployment", ...),
    "log_pce": lp.fit(outcome="log_pce", ...),
}

plotter.plot_panel(
    results,
    layout=(2, 2),
    titles={"log_gdp_real": "Real GDP", "unemployment": "Unemployment"},
)
plotter.save("irf_panel.pdf")
```

**Comparison Plot**
```python
# Compare different shocks
result1 = lp.fit(outcome="log_gdp_real", shock="shock_1", ...)
result2 = lp.fit(outcome="log_gdp_real", shock="shock_2", ...)

plotter.plot_comparison(
    [result1, result2],
    labels=["Narrative Shock", "HF Surprise"],
)
```

### Utilities (`macro_toolkit.utils`)

**IRF Smoothing**
```python
from macro_toolkit.utils import smooth_ma, smooth_lowess

# 3-period moving average (preserves h=0)
smooth_irf = smooth_ma(result.irf, window=3)

# LOWESS smoothing
smooth_irf = smooth_lowess(result.irf, frac=0.25)
```

## Examples

See `examples/` for complete working examples:
- `monetary_policy_shock.py` - Basic LP estimation with FRED data

## Configuration

**FRED API Key**

Get a free key at https://fred.stlouisfed.org/docs/api/api_key.html

```bash
export FRED_API_KEY="your_key_here"
```

## References

- Jordà (2005): "Estimation and Inference of Impulse Responses by Local Projections"
- Stock & Watson (2018): "Identification and Estimation of Dynamic Causal Effects in Macroeconomics"
- Ramey (2016): "Macroeconomic Shocks and Their Propagation"
- Gertler & Karadi (2015): "Monetary Policy Surprises, Credit Costs, and Economic Activity"
- Aruoba & Drechsel (2024): "Identifying Monetary Policy Shocks"

## License

MIT
