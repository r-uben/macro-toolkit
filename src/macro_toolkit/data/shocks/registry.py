"""
Shock Registry

Central registry for all available shock loaders.
Provides factory methods and discovery functionality.
"""

from typing import Dict, List, Type, Optional
import pandas as pd

from .base import BaseShockLoader, ShockMetadata


# Global registry
_SHOCK_REGISTRY: Dict[str, Type[BaseShockLoader]] = {}


def register_shock(name: str):
    """
    Decorator to register a shock loader.

    Example:
        @register_shock("jarocinski_karadi")
        class JarocinskiKaradiLoader(BaseShockLoader):
            ...
    """

    def decorator(cls: Type[BaseShockLoader]):
        _SHOCK_REGISTRY[name] = cls
        return cls

    return decorator


def get_loader(name: str, **kwargs) -> BaseShockLoader:
    """
    Get a shock loader by name.

    Args:
        name: Registered name of the shock loader
        **kwargs: Arguments to pass to loader constructor

    Returns:
        Instantiated shock loader

    Raises:
        ValueError: If loader not found

    Example:
        >>> loader = get_loader("jarocinski_karadi")
        >>> shocks = loader.load(start="2000-01-01")
    """
    if name not in _SHOCK_REGISTRY:
        available = list_available()
        raise ValueError(
            f"Unknown shock loader: '{name}'. "
            f"Available loaders: {available}"
        )

    return _SHOCK_REGISTRY[name](**kwargs)


def load_shock(
    name: str,
    start: Optional[str] = None,
    end: Optional[str] = None,
    shock_type: Optional[str] = None,
    **kwargs,
) -> pd.DataFrame:
    """
    Convenience function to load shocks directly.

    Args:
        name: Registered name of the shock loader
        start: Start date
        end: End date
        shock_type: Type of shock (loader-specific)
        **kwargs: Additional arguments for loader

    Returns:
        DataFrame with shock data

    Example:
        >>> shocks = load_shock("jarocinski_karadi", shock_type="monetary")
        >>> shocks = load_shock("romer_romer", start="1970-01-01")
    """
    loader = get_loader(name)
    return loader.load(start=start, end=end, shock_type=shock_type, **kwargs)


def list_available() -> List[str]:
    """Return list of registered shock loader names."""
    return list(_SHOCK_REGISTRY.keys())


def get_all_metadata() -> Dict[str, ShockMetadata]:
    """
    Get metadata for all registered shock loaders.

    Returns:
        Dict mapping loader names to their metadata
    """
    metadata = {}
    for name, loader_cls in _SHOCK_REGISTRY.items():
        try:
            loader = loader_cls()
            metadata[name] = loader.get_metadata()
        except Exception:
            # Skip loaders that can't be instantiated without args
            pass
    return metadata


def print_available_shocks() -> None:
    """Print formatted list of available shock series."""
    print("\n" + "=" * 70)
    print("Available Shock Series")
    print("=" * 70)

    for name in sorted(_SHOCK_REGISTRY.keys()):
        try:
            loader = _SHOCK_REGISTRY[name]()
            meta = loader.get_metadata()
            print(f"\n{name}")
            print(f"  {meta.short_name}: {meta.description}")
            print(f"  Source: {meta.source}")
            print(f"  Frequency: {meta.frequency}")
            if meta.variables:
                print(f"  Variables: {', '.join(meta.variables)}")
        except Exception:
            print(f"\n{name}")
            print("  (loader requires configuration)")

    print("\n" + "=" * 70)
    print(f"Total: {len(_SHOCK_REGISTRY)} shock series available")
    print("=" * 70)
