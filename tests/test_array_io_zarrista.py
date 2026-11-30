"""`ZarrArrayIO` against zarrista, a zarrs-based implementation of the same interface.

The same reads and writes on the same stored array must give bit-identical values,
store the same chunk keys and chunks each can read, and refuse the same data. It
covers subset and chunk reads and writes, `store_empty_chunks` and `erase_chunk`;
the metadata members differ between the two (see the PR's table) and are not
compared. zarrista's `store_chunk` takes `ArrayBytes` and its chunk indices are
lists, so the test translates those two.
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
if np.lib.NumpyVersion(np.__version__) < "2.1.0":
    pytest.skip("zarrista exports through DLPack 1.0, from NumPy 2.1", allow_module_level=True)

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

    def store_array_subset(self, selection: Any, data: Any, *, store_empty_chunks: bool) -> None:
        self._array.store_array_subset(selection, data, store_empty_chunks=store_empty_chunks)

    def retrieve_chunk(self, indices: tuple[int, ...]) -> Any:
        return self._array.retrieve_chunk(list(indices))

    def store_chunk(
        self,
        indices: tuple[int, ...],
        data: np.ndarray[Any, Any],
        *,
        store_empty_chunks: bool = False,
    ) -> None:
        self._array.store_chunk(
            list(indices),
            zarrista.ArrayBytes(data.tobytes()),
            store_empty_chunks=store_empty_chunks,
        )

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


def _ours(root: Path) -> ZarrArrayIO:
    return ZarrArrayIO.open(LocalStore(root), "a")


def _theirs(root: Path) -> _Zarrista:
    return _Zarrista(zarrista.Array.open(zarrista.store.FilesystemStore(str(root)), "/a"))


def _open_both(tmp_path: Path, metadata: dict[str, Any]) -> tuple[Any, Any, Path, Path]:
    roots = (tmp_path / "zarr-python", tmp_path / "zarrista")
    for root in roots:
        (root / "a").mkdir(parents=True)
        (root / "a" / "zarr.json").write_text(json.dumps(metadata))
    return _ours(roots[0]), _theirs(roots[1]), *roots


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


def _assert_bits_equal(first: Any, second: Any) -> None:
    """Equal data types, shapes and bytes: `-0.0` is not `0.0`, nor one NaN another."""
    first, second = np.ascontiguousarray(first), np.ascontiguousarray(second)
    assert (first.dtype, first.shape) == (second.dtype, second.shape)
    assert first.tobytes() == second.tobytes()


def _assert_same(ours: Any, theirs: Any, roots: tuple[Path, Path], grid: tuple[int, ...]) -> None:
    """Both read the same values, subsets and chunks from their own stores, each reads
    the other's store the same way, and both stored the same chunk keys."""
    readers = [ours, theirs, _theirs(roots[0]), _ours(roots[1])]
    for selection in [..., (slice(1, 3), slice(-2, None)), (slice(3, 100),), (slice(2, 2),), ()]:
        expected = np.asarray(ours[selection])
        for reader in readers[1:]:
            _assert_bits_equal(expected, np.asarray(reader[selection]))
    for indices in np.ndindex(*grid):
        expected = np.asarray(ours.retrieve_chunk(indices))
        for reader in readers[1:]:
            _assert_bits_equal(expected, np.asarray(reader.retrieve_chunk(indices)))
    assert _chunk_keys(roots[0]) == _chunk_keys(roots[1])


@pytest.mark.parametrize("layout", list(_LAYOUTS))
@pytest.mark.parametrize(("dtype", "fill_value"), _DATA_TYPES)
def test_writes_and_reads_match_zarrista(
    tmp_path: Path, layout: str, dtype: str, fill_value: Any
) -> None:
    """After each write (whole array, partial, clipped and empty subsets, a full edge
    chunk, all-fill chunks with and without `store_empty_chunks`, an erase), both read
    the same values, subsets and chunks, read each other's stores, and store the same
    chunk keys."""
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
    first = (0,) * len(grid)
    write_chunk(first, np.full(chunk_shape, fill, dtype=dtype))
    _assert_same(ours, theirs, (roots[0], roots[1]), grid)
    for target in (ours, theirs):
        target.store_chunk(first, np.full(chunk_shape, fill, dtype=dtype), store_empty_chunks=True)
    _assert_same(ours, theirs, (roots[0], roots[1]), grid)
    # The whole of the first chunk, through a subset, with and without the option.
    region = tuple(slice(0, n) for n in chunk_shape)
    region_shape = tuple(min(n, extent) for n, extent in zip(chunk_shape, _SHAPE, strict=True))
    for store_empty_chunks in (False, True):
        for target in (ours, theirs):
            target.store_array_subset(
                region,
                np.full(region_shape, fill, dtype=dtype),
                store_empty_chunks=store_empty_chunks,
            )
        _assert_same(ours, theirs, (roots[0], roots[1]), grid)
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
