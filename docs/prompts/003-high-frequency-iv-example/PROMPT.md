# High-Frequency IV Example

## Objective

Create a complete high-frequency monetary policy IV example demonstrating LP-IV estimation with HF surprises as instruments.

## Context

- LP-IV is essential for causal identification in monetary policy research
- FFR changes are endogenous (Fed reacts to economic outlook)
- HF surprises from Fed funds futures provide exogenous variation
- Depends on existing LPIV class in `estimation/iv.py`

## Requirements

- [x] Create `src/macro_toolkit/data/surprises.py` with:
  - [x] `load_hf_surprises()` function supporting Jarociński-Karadi or synthetic data
  - [x] Monthly aggregation of intra-month surprises
  - [x] Merge utilities for combining with macro data
  - [x] Summary statistics functions

- [x] Create `examples/high_frequency_iv.py` that:
  - [x] Loads HF surprises + FRED macro data
  - [x] Runs LP-IV (FFR instrumented with HF surprise)
  - [x] Compares with reduced-form LP
  - [x] Reports first-stage F-stats with weak IV diagnostics
  - [x] Creates comparison plot

- [x] Update `src/macro_toolkit/data/__init__.py` exports

- [x] Works with synthetic data if real data unavailable

## Deliverables

- `src/macro_toolkit/data/surprises.py`
- `examples/high_frequency_iv.py`
- `examples/output/high_frequency_iv_comparison.png`
- `examples/output/high_frequency_iv_comparison.pdf`

## Validation

- Run `uv run python examples/high_frequency_iv.py`
- Verify synthetic data path works (unset FRED_API_KEY)
- Verify FRED data path works (with API key)
- Check first-stage F-stats are reasonable (~28 for synthetic DGP)
- Confirm LP-IV shows larger effects than reduced-form LP (endogeneity correction)

## References

- Gertler & Karadi (2015): Monetary Policy Surprises, Credit Costs, and Activity
- Stock & Watson (2018): Identification and Estimation of Dynamic Causal Effects
- Nakamura & Steinsson (2018): High-Frequency Identification of Monetary Policy
- Jarociński & Karadi (2020): Deconstructing Monetary Policy Surprises
