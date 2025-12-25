# 001: Bootstrap Inference for Local Projections

## Objective

Implement block bootstrap inference for LP and LP-IV to provide non-asymptotic confidence bands.

## Context

- HAC standard errors assume asymptotic normality, which may not hold in small samples
- Block bootstrap preserves time series dependence structure
- Particularly important for LP-IV where first-stage uncertainty compounds

## Requirements

- [x] Implement moving block bootstrap (MBB) for `LocalProjections`
- [ ] Implement residual bootstrap as alternative (future work)
- [x] Add parallel execution support (joblib)
- [x] Extend to `LPIV` class with proper two-stage bootstrap
- [x] Add percentile confidence intervals
- [ ] Add bias-corrected percentile (BCa) confidence intervals (future work)
- [x] Make bootstrap optional via `inference='hac'` (default) or `inference='bootstrap'`

## Specification

```python
# Desired API
lp = LocalProjections(data, horizon=24)
result = lp.fit(
    outcome="log_gdp",
    shock="monetary_shock",
    inference="bootstrap",  # or "hac" (default)
    n_bootstrap=1000,
    block_size=None,  # Auto: ~5% of sample
    n_jobs=-1,  # Parallel execution
)

result.ci_lower[90]  # Bootstrap 90% CI
result.ci_upper[90]
```

## Deliverables

- `src/macro_toolkit/estimation/bootstrap.py` - Bootstrap implementation
- Updated `LocalProjections.fit()` with `inference` parameter
- Updated `LPIV.fit()` with bootstrap support
- Tests in `tests/test_bootstrap.py`

## References

- Jordà (2005) Section 4.2 on bootstrap inference
- Kilian (1998) "Small-Sample Confidence Intervals for Impulse Responses"
- Montiel Olea & Plagborg-Møller (2021) "Local Projection Inference is More Robust Than You Think"
