# 007: Jupyter Notebook Tutorial

## Objective

Create an interactive Jupyter notebook tutorial demonstrating the full macro-toolkit workflow.

## Context

- Notebooks are the standard format for teaching econometrics
- Allows step-by-step explanation with live code
- Can be rendered on GitHub for easy viewing
- Useful for workshops, courses, self-study

## Requirements

- [x] Create `notebooks/` directory
- [x] Tutorial 1: Introduction to Local Projections
- [x] Tutorial 2: LP-IV with External Instruments
- [x] Tutorial 3: Advanced Topics (smoothing, regimes, panels)
- [x] Include visualizations at each step
- [x] Add markdown explanations of econometric concepts
- [ ] Test notebooks run end-to-end

## Notebook Structure

### `01_introduction.ipynb`
1. What are Local Projections?
2. Loading data from FRED
3. Estimating your first IRF
4. Interpreting coefficients and confidence bands
5. Plotting and saving figures

### `02_lp_iv.ipynb`
1. Why use instrumental variables?
2. High-frequency identification
3. First-stage diagnostics
4. Comparing LP-IV with reduced form
5. Weak instrument concerns

### `03_advanced.ipynb`
1. Smoothing methods (MA, LOWESS)
2. Regime filtering (ZLB, COVID)
3. Cumulative vs. level specifications
4. FOMC calendar filtering
5. Panel LP with Driscoll-Kraay SE (if implemented)

## Deliverables

- `notebooks/01_introduction.ipynb`
- `notebooks/02_lp_iv.ipynb`
- `notebooks/03_advanced.ipynb`
- `notebooks/data/` - Any cached data for offline use
- Update README with notebook links

## Technical Notes

- Use `%matplotlib inline` for embedded plots
- Clear outputs before committing (or use nbstripout)
- Test with both real FRED data and synthetic fallback
- Consider adding Binder badge for one-click execution

## Validation

```bash
# Test notebooks execute without error
jupyter nbconvert --execute notebooks/*.ipynb --to html
```
