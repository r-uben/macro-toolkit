# 002: Driscoll-Kraay Standard Errors

## Objective

Implement Driscoll-Kraay standard errors for panel LP estimation with cross-sectional dependence.

## Context

- Standard HAC assumes cross-sectional independence
- Driscoll-Kraay (1998) allows for both serial and cross-sectional correlation
- Useful for: multi-country macro panels, industry-level analysis, regional data

## Requirements

- [x] Implement Driscoll-Kraay covariance estimator
- [x] Add to `LocalProjections` via `cov_type='driscoll-kraay'`
- [x] Support automatic bandwidth selection
- [x] Handle unbalanced panels gracefully
- [x] Document when to use DK vs HAC

## Specification

```python
# Desired API - panel data with entity column
lp = LocalProjections(panel_data, horizon=24)
result = lp.fit(
    outcome="log_gdp",
    shock="monetary_shock",
    entity="country",  # Cross-sectional identifier
    cov_type="driscoll-kraay",  # or "hac" (default)
    bandwidth=None,  # Auto: floor(4*(T/100)^(2/9))
)
```

## Deliverables

- Update `src/macro_toolkit/estimation/inference.py` with DK estimator
- Update `LocalProjections` to accept `entity` and `cov_type` parameters
- Add panel data example in `examples/`
- Tests with simulated panel data

## References

- Driscoll & Kraay (1998) "Consistent Covariance Matrix Estimation with Spatially Dependent Panel Data"
- Hoechle (2007) "Robust Standard Errors for Panel Regressions with Cross-Sectional Dependence"
