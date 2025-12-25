"""Data acquisition and transformation utilities."""

from macro_toolkit.data.fred import FREDLoader
from macro_toolkit.data.transforms import log_transform, hp_filter, diff, cumsum
from macro_toolkit.data.calendar import FOMCCalendar, RegimeFilter
from macro_toolkit.data.surprises import (
    load_hf_surprises,
    aggregate_surprises_monthly,
    merge_surprises_with_macro,
    compute_surprise_statistics,
    print_surprise_summary,
)
from macro_toolkit.data.narrative import (
    load_narrative_shocks,
    aggregate_narrative_monthly,
    merge_narrative_with_macro,
    cumulate_shocks,
)

# Stock-Watson (2010) monthly GDP
from macro_toolkit.data.sw2010 import (
    load_monthly_gdp,
    load_monthly_gdp_growth,
    SW2010Loader,
)

# Shock library (new unified interface)
from macro_toolkit.data.shocks import (
    load_shock,
    get_loader,
    list_available,
    print_available_shocks,
    BaseShockLoader,
    ShockMetadata,
    JarocinskiKaradiLoader,
    BauerSwansonLoader,
    RomerRomerLoader,
    NakamuraSteinssonLoader,
    MirandaAgrippinoRiccoLoader,
    KilianOilLoader,
)

__all__ = [
    "FREDLoader",
    "log_transform",
    "hp_filter",
    "diff",
    "cumsum",
    "FOMCCalendar",
    "RegimeFilter",
    # HF surprises (legacy)
    "load_hf_surprises",
    "aggregate_surprises_monthly",
    "merge_surprises_with_macro",
    "compute_surprise_statistics",
    "print_surprise_summary",
    # Narrative shocks (legacy)
    "load_narrative_shocks",
    "aggregate_narrative_monthly",
    "merge_narrative_with_macro",
    "cumulate_shocks",
    # Stock-Watson (2010) monthly GDP
    "load_monthly_gdp",
    "load_monthly_gdp_growth",
    "SW2010Loader",
    # Shock library (new unified interface)
    "load_shock",
    "get_loader",
    "list_available",
    "print_available_shocks",
    "BaseShockLoader",
    "ShockMetadata",
    "JarocinskiKaradiLoader",
    "BauerSwansonLoader",
    "RomerRomerLoader",
    "NakamuraSteinssonLoader",
    "MirandaAgrippinoRiccoLoader",
    "KilianOilLoader",
]
