"""`ZarrArrayIO` against zarrista, a zarrs-based implementation of the same interface.

The same calls on the same stored array must give the same values, store the same
chunk keys, and refuse the same data. zarrista's `store_chunk` takes `ArrayBytes`
and its chunk indices are lists, so the test translates those two; everything else
is called as the interface has it.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from zarr.core.array import ZarrArrayIO
from zarr.storage import LocalStore

if TYPE_CHECKING:
    from pathlib import Path

zarrista = pytest.importorskip("zarrista")

_SHAPE = (5, 3)
_BYTES = {"name": "bytes", "configuration": {"endian": "little"}}
_LAYOUTS: dict[str, tuple[list[int], list[dict[str, Any]]]] = {
    "regular": ([2, 2], [_BYTES]),
    "big-endian": ([2, 2], [{"name": "bytes", "configuration": {"endian": "big"}}]),
    "transposed": (
        [2, 2],
        [{"name": "transpose", "configuration": {"order": [1, 0]}}, _BYTES],
    ),
    "sharded": (
        [4, 4],
        [
            {
                "name": "sharding_indexed",
                "configuration": {
                    "chunk_shape": [2, 2],
                    "codecs": [_BYTES],
                    "index_codecs": [_BYTES, {"name": "crc32c"}],
                    "index_location": "end",
                },
            }
        ],
    ),
}
_DATA_TYPES = [
    ("int8", -1),
    ("uint16", 0),
    ("int32", 7),
    ("int64", 0),
    ("float32", 0.5),
    ("float64", 0.0),
    ("bool", False),
]


class _Zarrista:
    """A zarrista array with zarr-python's spelling of `store_chunk` and chunk indices."""

    def __init__(self, array: Any) -> None:
        self._array = array

    def __getitem__(self, selection: Any) -> Any:
        return self._array[selection]

    def __setitem__(self, selection: Any, data: Any) -> None:
        self._array[selection] = data

    def retrieve_chunk(self, indices: tuple[int, ...]) -> Any:
        return self._array.retrieve_chunk(list(indices))

    def store_chunk(self, indices: tuple[int, ...], data: np.ndarray[Any, Any]) -> None:
        self._array.store_chunk(list(indices), zarrista.ArrayBytes(data.tobytes()))

    def erase_chunk(self, indices: tuple[int, ...]) -> None:
        self._array.erase_chunk(list(indices))


def _metadata(dtype: str, fill_value: Any, layout: str) -> dict[str, Any]:
    chunk_shape, codecs = _LAYOUTS[layout]
    return {
        "zarr_format": 3,
        "node_type": "array",
        "shape": list(_SHAPE),
        "data_type": dtype,
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": chunk_shape}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "fill_value": fill_value,
        "codecs": codecs,
        "attributes": {},
    }


def _open_both(tmp_path: Path, metadata: dict[str, Any]) -> tuple[Any, Any, Path, Path]:
    roots = (tmp_path / "zarr-python", tmp_path / "zarrista")
    for root in roots:
        (root / "a").mkdir(parents=True)
        (root / "a" / "zarr.json").write_text(json.dumps(metadata))
    ours = ZarrArrayIO.open(LocalStore(roots[0]), "a")
    theirs = _Zarrista(zarrista.Array.open(zarrista.store.FilesystemStore(str(roots[1])), "/a"))
    return ours, theirs, *roots


def _chunk_keys(root: Path) -> list[str]:
    return sorted(
        str(path.relative_to(root))
        for path in root.rglob("*")
        if path.is_file() and path.name != "zarr.json"
    )


def _values(rng: np.random.Generator, dtype: str, shape: tuple[int, ...]) -> np.ndarray[Any, Any]:
    if dtype == "bool":
        return rng.integers(0, 2, size=shape).astype(bool)
    info = np.iinfo(dtype) if np.dtype(dtype).kind in "iu" else None
    if info is None:
        return rng.normal(size=shape).astype(dtype)
    return rng.integers(info.min, info.max, size=shape, dtype=dtype, endpoint=True)


def _assert_same(ours: Any, theirs: Any, roots: tuple[Path, Path], grid: tuple[int, ...]) -> None:
    np.testing.assert_array_equal(np.asarray(ours[...]), np.asarray(theirs[...]), strict=True)
    for selection in [(slice(1, 3), slice(-2, None)), (slice(3, 100),), (slice(2, 2),), ()]:
        np.testing.assert_array_equal(
            np.asarray(ours[selection]), np.asarray(theirs[selection]), strict=True
        )
    for indices in np.ndindex(*grid):
        np.testing.assert_array_equal(
            np.asarray(ours.retrieve_chunk(indices)),
            np.asarray(theirs.retrieve_chunk(indices)),
            strict=True,
        )
    assert _chunk_keys(roots[0]) == _chunk_keys(roots[1])


@pytest.mark.parametrize("layout", list(_LAYOUTS))
@pytest.mark.parametrize(("dtype", "fill_value"), _DATA_TYPES)
def test_writes_and_reads_match_zarrista(
    tmp_path: Path, layout: str, dtype: str, fill_value: Any
) -> None:
    """After each write (whole array, partial, clipped and empty subsets, a full edge
    chunk, an all-fill chunk, an erase), both read the same values, subsets and chunks,
    and store the same chunk keys."""
    ours, theirs, *roots = _open_both(tmp_path, _metadata(dtype, fill_value, layout))
    chunk_shape = tuple(_LAYOUTS[layout][0])
    grid = tuple(-(-extent // size) for extent, size in zip(_SHAPE, chunk_shape, strict=True))
    edge = tuple(n - 1 for n in grid)
    edge_inside = tuple(
        extent - index * size for extent, index, size in zip(_SHAPE, edge, chunk_shape, strict=True)
    )
    fill = np.full((), fill_value, dtype=dtype)
    rng = np.random.default_rng(0)

    def write_subset(selection: Any, shape: tuple[int, ...]) -> None:
        data = _values(rng, dtype, shape)
        ours[selection] = data
        theirs[selection] = data

    def write_chunk(indices: tuple[int, ...], data: np.ndarray[Any, Any]) -> None:
        ours.store_chunk(indices, data)
        theirs.store_chunk(indices, data)

    _assert_same(ours, theirs, (roots[0], roots[1]), grid)
    write_subset(..., _SHAPE)
    _assert_same(ours, theirs, (roots[0], roots[1]), grid)
    write_subset((slice(1, 3), slice(-2, None)), (2, 2))
    write_subset((slice(3, 100),), (2, 3))
    write_subset((slice(2, 2),), (0, 3))
    _assert_same(ours, theirs, (roots[0], roots[1]), grid)
    # A full edge chunk whose part past the array's edge holds the fill value.
    edge_chunk = np.full(chunk_shape, fill, dtype=dtype)
    edge_chunk[tuple(slice(0, n) for n in edge_inside)] = _values(rng, dtype, edge_inside)
    write_chunk(edge, edge_chunk)
    _assert_same(ours, theirs, (roots[0], roots[1]), grid)
    write_chunk((0,) * len(grid), np.full(chunk_shape, fill, dtype=dtype))
    ours.erase_chunk(edge)
    theirs.erase_chunk(edge)
    _assert_same(ours, theirs, (roots[0], roots[1]), grid)


@pytest.mark.parametrize(
    "data",
    [np.zeros((5, 3), dtype="int32"), np.zeros((5, 2), dtype="int64"), np.zeros((), "int64")],
    ids=["data-type", "shape", "scalar"],
)
def test_both_refuse_data_that_is_not_exactly_the_region(tmp_path: Path, data: Any) -> None:
    ours, theirs, *_ = _open_both(tmp_path, _metadata("int64", 0, "regular"))
    with pytest.raises((TypeError, ValueError)):
        ours[...] = data
    with pytest.raises(Exception):  # noqa: B017
        theirs[...] = data
