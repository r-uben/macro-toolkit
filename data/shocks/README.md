# Shock Data Files

This directory contains data files for various monetary policy shock series.

## Directory Structure

```
data/shocks/
├── bauer_swanson/
│   └── FOMC_Bauer_Swanson.xlsx
├── nakamura_steinsson/
│   └── dataForMatlabTick.csv
├── romer_romer/
│   └── RomerandRomerDataAppendix.xls
└── README.md
```

## Data Sources

### Bauer-Swanson (2023)
- **File**: `bauer_swanson/FOMC_Bauer_Swanson.xlsx`
- **Source**: [SF Fed](https://www.frbsf.org/research-and-insights/data-and-indicators/monetary-policy-surprises/)
- **Paper**: Bauer, M. D., & Swanson, E. T. (2023). A reassessment of monetary policy surprises and high-frequency identification. *NBER Macroeconomics Annual*, 37(1), 87-155.
- **Coverage**: 1988-2019 (323 FOMC events)
- **Key Variables**: `MPS` (raw), `MPS_ORTH` (orthogonalized)

### Nakamura-Steinsson (2018)
- **File**: `nakamura_steinsson/dataForMatlabTick.csv`
- **Source**: [Harvard Dataverse](https://dataverse.harvard.edu/dataset.xhtml?persistentId=doi:10.7910/DVN/HZOXKN)
- **Paper**: Nakamura, E., & Steinsson, J. (2018). High-frequency identification of monetary non-neutrality. *The Quarterly Journal of Economics*, 133(3), 1283-1330.
- **Coverage**: 2000-2014 (106 FOMC events)
- **Key Variables**: `DNY3M`, `DNY6M`, futures changes

### Romer-Romer (2004)
- **File**: `romer_romer/RomerandRomerDataAppendix.xls`
- **Source**: [ICPSR](https://www.openicpsr.org/openicpsr/project/116025/version/V1/view)
- **Paper**: Romer, C. D., & Romer, D. H. (2004). A new measure of monetary shocks: Derivation and implications. *American Economic Review*, 94(4), 1055-1084.
- **Coverage**: 1969-1996 (263 FOMC events)
- **Key Variables**: `RESID` (main shock), `RESIDF` (alternative)

## Auto-Download Series

The following series are downloaded automatically from their sources:

### Jarocinski-Karadi (2020)
- **Source**: [GitHub](https://github.com/marekjarocinski/jkshocks_update_fed_202401)
- **Coverage**: 1990-2024 (event and monthly)
- **Key Variables**: `MP_median`, `CBI_median`

### Miranda-Agrippino-Ricco (2021)
- **Source**: [GitHub](https://github.com/riccardo-degasperi/info-policy-surprises)
- **Coverage**: 1991-2019 (342 events)
- **Key Variables**: `MPS`, `INFO`

## Usage

```python
from macro_toolkit.data.shocks import load_shock, RomerRomerLoader

# Auto-download series
jk = load_shock("jarocinski_karadi", shock_type="monetary")
mar = load_shock("miranda_agrippino_ricco", shock_type="monetary")

# Local data series (uses default paths automatically)
rr = load_shock("romer_romer")
ns = load_shock("nakamura_steinsson")
bs = load_shock("bauer_swanson", shock_type="mps_orth")
```

## Updating Data

To update local data files:

1. Download from the source URLs listed above
2. Extract and place in the appropriate subdirectory
3. Use the same filename as shown in the directory structure
