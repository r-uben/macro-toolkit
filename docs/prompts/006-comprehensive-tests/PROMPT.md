# 006: Comprehensive Test Suite

## Objective

Achieve >80% test coverage with unit tests, integration tests, and regression tests.

## Context

- Current tests cover basic `LocalProjections` functionality
- Need coverage for: LPIV, FRED loader, plotting, transforms, calendar
- Regression tests ensure results don't change unexpectedly
- Integration tests verify end-to-end workflows

## Requirements

### Unit Tests

- [ ] `test_fred.py` - FRED loader (mock API calls)
- [ ] `test_transforms.py` - All transform functions
- [ ] `test_calendar.py` - FOMC dates, regime filtering
- [ ] `test_local_projections.py` - Extended LP tests
- [ ] `test_iv.py` - LP-IV estimation
- [ ] `test_inference.py` - HAC, bandwidth selection
- [ ] `test_plotting.py` - Plot generation (check figure created)
- [ ] `test_smoothing.py` - Smoothing functions

### Integration Tests

- [ ] `test_integration.py` - Full workflow: data → estimation → plotting
- [ ] Test with synthetic data (no API dependency)
- [ ] Test with cached real data (optional, for CI)

### Regression Tests

- [ ] Store expected IRF coefficients for fixed seed synthetic data
- [ ] Compare new runs against stored values
- [ ] Alert on unexpected changes

### Test Infrastructure

- [ ] Fixtures for synthetic data generation
- [ ] Mocking for FRED API calls
- [ ] pytest configuration in pyproject.toml
- [ ] GitHub Actions CI workflow (optional)

## Test Structure

```
tests/
├── __init__.py
├── conftest.py              # Shared fixtures
├── unit/
│   ├── test_fred.py
│   ├── test_transforms.py
│   ├── test_calendar.py
│   ├── test_local_projections.py
│   ├── test_iv.py
│   ├── test_inference.py
│   ├── test_plotting.py
│   └── test_smoothing.py
├── integration/
│   └── test_workflow.py
└── regression/
    ├── test_regression.py
    └── expected_values.json
```

## Deliverables

- Complete test suite in `tests/`
- pytest configuration
- Coverage report configuration
- (Optional) GitHub Actions workflow

## Validation

```bash
# Run all tests with coverage
pytest --cov=macro_toolkit --cov-report=html

# Target: >80% coverage
```
