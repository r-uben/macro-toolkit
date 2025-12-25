# Status: 005-first-stage-diagnostics-plots

## Current State

- **Status**: `completed`
- **Priority**: Medium
- **Created**: 2024-12-23
- **Last Updated**: 2024-12-23
- **Completed**: 2024-12-23

## Progress Log

| Date | Version | Notes |
|------|---------|-------|
| 2024-12-23 | v0 | Prompt created |
| 2024-12-23 | v1 | Implementation completed |

## Implementation Summary

### Files Created/Modified

1. **`src/macro_toolkit/plotting/diagnostics.py`** (new)
   - `DiagnosticsPlotter` class with publication-quality styling
   - `plot_first_stage_fstat()` - F-stats with Stock-Yogo F=10 threshold
   - `plot_first_stage_coef()` - Coefficient with 95% CI bands
   - `plot_diagnostics()` - Combined 3-panel figure (F-stat, coef, R²)
   - `plot_instrument_comparison()` - Overlay multiple instruments

2. **`src/macro_toolkit/estimation/iv.py`** (modified)
   - Added `plot_diagnostics()` method to `LPIVResult` dataclass

3. **`src/macro_toolkit/plotting/__init__.py`** (modified)
   - Exported all new diagnostic functions

### Features Implemented

- [x] Plot F-statistics across horizons with Stock-Yogo critical value line (F=10)
- [x] Plot first-stage coefficients with confidence bands
- [x] Add first-stage R² plot
- [x] Create combined diagnostic panel (3-panel layout)
- [x] Add to `LPIVResult` as method: `result.plot_diagnostics()`
- [x] Option to overlay multiple instruments for comparison
- [x] Save functionality (.pdf, .png, .svg)
- [x] Publication/presentation style options

### Usage Example

```python
from macro_toolkit.estimation.iv import LPIV
from macro_toolkit.plotting import plot_first_stage_fstat, plot_instrument_comparison

# Estimate LP-IV
lpiv = LPIV(data, horizon=24)
result = lpiv.fit(
    outcome="log_gdp",
    endogenous="ffr",
    instrument="monetary_surprise",
)

# Method on result object
result.plot_diagnostics(save_path="diagnostics.pdf")

# Standalone functions
plot_first_stage_fstat(result, threshold=10.0)

# Compare multiple instruments
result_hf = lpiv.fit(..., instrument="hf_surprise")
result_nar = lpiv.fit(..., instrument="narrative")
plot_instrument_comparison(
    [result_hf, result_nar],
    labels=["High-Frequency", "Narrative"],
)
```

## Output

- Location: `src/macro_toolkit/plotting/diagnostics.py`
- Exports: `DiagnosticsPlotter`, `plot_first_stage_fstat`, `plot_first_stage_coef`, `plot_diagnostics`, `plot_instrument_comparison`
