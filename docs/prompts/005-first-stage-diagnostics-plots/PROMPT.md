# 005: First-Stage Diagnostic Plots for LP-IV

## Objective

Add visualization tools for LP-IV first-stage diagnostics to assess instrument strength across horizons.

## Context

- LP-IV requires strong instruments at each horizon
- First-stage F-stats can vary significantly across h
- Visual diagnostics help identify weak IV horizons
- Critical for valid inference

## Requirements

- [ ] Plot F-statistics across horizons with Stock-Yogo critical value line
- [ ] Plot first-stage coefficients with confidence bands
- [ ] Add first-stage R² plot
- [ ] Create combined diagnostic panel
- [ ] Add to `LPIVResult` as method: `result.plot_diagnostics()`
- [ ] Option to overlay multiple instruments for comparison

## Specification

```python
# After LP-IV estimation
result = lpiv.fit(outcome="log_gdp", endogenous="ffr", instrument="surprise", ...)

# Single diagnostic plot
result.plot_first_stage_fstat()  # F-stats across horizons

# Full diagnostic panel
result.plot_diagnostics()  # F-stat, coefficient, R² in 3 panels

# Compare instruments
result1 = lpiv.fit(..., instrument="mp1")
result2 = lpiv.fit(..., instrument="ff4")
plot_instrument_comparison([result1, result2], labels=["Target", "Path"])
```

## Visual Design

```
┌─────────────────────────────────────────┐
│  First-Stage F-Statistics               │
│  ────────────────────────────────────   │
│  F                                       │
│  │    ●───●                              │
│  │   ●     ●───●                         │
│  │  ●           ●───●───●               │
│  │──────────────────────── F=10 (S-Y)   │
│  └─────────────────────────────── h     │
│        0    6    12   18   24           │
├─────────────────────────────────────────┤
│  First-Stage Coefficient (β)            │
│  [coefficient plot with CI bands]       │
├─────────────────────────────────────────┤
│  First-Stage R²                          │
│  [R² across horizons]                    │
└─────────────────────────────────────────┘
```

## Deliverables

- `src/macro_toolkit/plotting/diagnostics.py` - Diagnostic plotting functions
- Update `LPIVResult` with `plot_diagnostics()` method
- Add to main `__init__.py` exports
- Example usage in `examples/high_frequency_iv.py`

## References

- Stock & Yogo (2005) "Testing for Weak Instruments"
- Andrews, Stock & Sun (2019) "Weak Instruments in IV Regression"
