from __future__ import annotations

import subprocess
import sys

ALONE = """
import sys
import zarr_storage.experimental.backends._obstore
import zarr_storage.experimental.testing
unwanted = {"numpy", "donfig", "packaging", "fsspec", "zarr", "zarr_storage.legacy"}
assert not unwanted & sys.modules.keys()
"""


def test_imports_without_the_legacy_api() -> None:
    """The experimental API knows nothing about Zarr: neither the legacy code nor its dependencies."""
    subprocess.run([sys.executable, "-c", ALONE], check=True)
