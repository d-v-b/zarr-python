"""Storage for Zarr implementations.

`zarr_storage.legacy` holds the store API of zarr-python 3 and its stores.
`zarr_storage.experimental` holds the API meant to succeed it; it may change in any release.
"""

from importlib.metadata import version

__version__ = version("zarr-storage")

__all__ = ["__version__"]
