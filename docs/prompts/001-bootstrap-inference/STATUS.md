# Status: 001-bootstrap-inference

## Current State

- **Status**: `completed`
- **Priority**: High
- **Created**: 2024-12-23
- **Last Updated**: 2024-12-23

## Progress Log

| Date | Version | Notes |
|------|---------|-------|
| 2024-12-23 | v0 | Prompt created |
| 2024-12-23 | v1 | Implementation complete - MBB with parallel execution |

## Implementation Summary

### Created Files

- `src/macro_toolkit/estimation/bootstrap.py` - Core bootstrap implementation
- `tests/test_bootstrap.py` - 26 comprehensive tests

### Modified Files

- `src/macro_toolkit/estimation/local_projections.py` - Added `inference` parameter
- `src/macro_toolkit/estimation/iv.py` - Added `inference` parameter
- `src/macro_toolkit/estimation/__init__.py` - Exported bootstrap classes
- `pyproject.toml` - Added `joblib>=1.3` dependency

### Features Implemented

1. **Moving Block Bootstrap (MBB)**
   - Preserves temporal dependence structure
   - Automatic block size selection (5% of sample)
   - Alternative rules: Politis-Romano, Lahiri

2. **Parallel Execution**
   - Uses joblib for multiprocessing
   - `n_jobs=-1` uses all cores (default)
   - Reproducible with `seed` parameter

3. **Percentile Confidence Intervals**
   - Non-parametric CI computation
   - Supports multiple confidence levels (68%, 90%, etc.)

4. **API Integration**
   - `LocalProjections.fit(inference='bootstrap', ...)`
   - `LPIV.fit(inference='bootstrap', ...)`
   - Backward compatible: `inference='hac'` is default

### Not Implemented (Future Work)

- Residual bootstrap (alternative to MBB)
- Bias-corrected percentile (BCa) intervals
- Wild bootstrap for heteroskedasticity

## Blockers

- None

## Output

- Location: `src/macro_toolkit/estimation/bootstrap.py`
- Tests: `tests/test_bootstrap.py` (26 tests, all passing)

## Usage Example

```python
from macro_toolkit.estimation import LocalProjections

lp = LocalProjections(data, horizon=24)
result = lp.fit(
    outcome="log_gdp",
    shock="monetary_shock",
    inference="bootstrap",  # Use MBB instead of HAC
    n_bootstrap=1000,
    block_size=None,        # Auto: 5% of sample
    n_jobs=-1,              # Use all cores
)

# Bootstrap standard errors and percentile CIs
result.se           # Bootstrap SE
result.ci_lower[90] # 90% CI lower bound
result.ci_upper[90] # 90% CI upper bound
```
