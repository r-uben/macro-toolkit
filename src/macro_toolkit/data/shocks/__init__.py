"""
Macro Toolkit - Shock Library

A comprehensive library of identified macroeconomic shocks for LP and LP-IV estimation.

Available shock series:
    - jarocinski_karadi: HF shocks decomposed into monetary/information (JK 2020)
    - bauer_swanson: Orthogonalized HF surprises (BS 2023)
    - romer_romer: Narrative shocks from FOMC records (RR 2004)
    - nakamura_steinsson: Policy news shocks (NS 2018)
    - miranda_agrippino_ricco: Information-robust proxy SVAR (MAR 2021)
    - kilian_oil: Oil supply/demand shocks (Kilian 2009)

Usage:
    # Quick load using registry
    >>> from macro_toolkit.data.shocks import load_shock, list_available
    >>> shocks = load_shock("jarocinski_karadi", shock_type="monetary")

    # Use loader directly for more control
    >>> from macro_toolkit.data.shocks import JarocinskiKaradiLoader
    >>> loader = JarocinskiKaradiLoader()
    >>> mp_shocks = loader.load(shock_type="monetary", frequency="monthly")
    >>> loader.print_summary(mp_shocks)

    # List all available shocks
    >>> print_available_shocks()
"""

# Base classes
from .base import BaseShockLoader, ShockMetadata

# Registry functions
from .registry import (
    get_loader,
    load_shock,
    list_available,
    get_all_metadata,
    print_available_shocks,
    register_shock,
)

# Individual loaders (importing registers them)
from .jarocinski_karadi import JarocinskiKaradiLoader
from .bauer_swanson import BauerSwansonLoader
from .romer_romer import RomerRomerLoader
from .nakamura_steinsson import NakamuraSteinssonLoader
from .miranda_agrippino import MirandaAgrippinoRiccoLoader
from .kilian import KilianOilLoader


__all__ = [
    # Base
    "BaseShockLoader",
    "ShockMetadata",
    # Registry
    "get_loader",
    "load_shock",
    "list_available",
    "get_all_metadata",
    "print_available_shocks",
    "register_shock",
    # Loaders
    "JarocinskiKaradiLoader",
    "BauerSwansonLoader",
    "RomerRomerLoader",
    "NakamuraSteinssonLoader",
    "MirandaAgrippinoRiccoLoader",
    "KilianOilLoader",
]
