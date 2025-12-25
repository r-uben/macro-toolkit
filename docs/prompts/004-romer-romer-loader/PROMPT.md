# 004: Romer-Romer Narrative Shock Loader

## Objective

Create a data loader for the Romer & Romer (2004) narrative monetary policy shocks and extensions.

## Context

- Romer-Romer shocks are the classic narrative identification approach
- Based on reading FOMC minutes/Greenbook to identify exogenous policy changes
- Extended by Coibion (2012), Wieland & Yang (2020), and others
- Provides benchmark for comparing with HF identification

## Requirements

- [x] Load original Romer-Romer (2004) shocks from their data appendix
- [x] Load Wieland-Yang (2020) extension through 2007
- [x] Load Coibion (2012) cleaned version
- [x] Aggregate to monthly frequency (handle timing)
- [x] Provide metadata on shock construction methodology
- [x] Option to download from source or use bundled data

## Data Sources

1. **Romer & Romer (2004)**: AER data appendix
   - 1969-1996, monthly
   - Intended FFR changes orthogonalized to Greenbook forecasts

2. **Wieland & Yang (2020)**: Authors' website
   - Extension to 2007
   - Same methodology

3. **Coibion (2012)**: AEJ:Macro data
   - Cleaned/corrected version of RR
   - Addresses some measurement issues

## Specification

```python
from macro_toolkit.data import load_narrative_shocks

# Load Romer-Romer shocks
rr = load_narrative_shocks(
    source="romer-romer",  # or "wieland-yang", "coibion"
    frequency="M",
    start="1969-01-01",
    end="1996-12-31",
)

# Join with macro data
data = fred.get_macro_panel().join(rr)

# Estimate LP
lp.fit(outcome="log_gdp", shock="rr_shock", ...)
```

## Deliverables

- `src/macro_toolkit/data/narrative.py` - Narrative shock loaders
- `data/shocks/` - Bundled shock data files (CSV)
- `examples/romer_romer.py` - Replication example
- Documentation on shock construction

## References

- Romer & Romer (2004) "A New Measure of Monetary Shocks"
- Coibion (2012) "Are the Effects of Monetary Policy Shocks Big or Small?"
- Wieland & Yang (2020) "Financial Dampening"
