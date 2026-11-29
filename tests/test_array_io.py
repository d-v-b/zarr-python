"""`Array` reads and writes through the private `_ArrayIO` routines."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

import zarr
from zarr.core.array import Array, AsyncArray, _ArrayIO
from zarr.storage import MemoryStore


class _CountingAsyncArray(AsyncArray[Any]):
    """An `AsyncArray` subclass that counts the reads and writes it is asked for."""

    async def _get_selection(self, *args: Any, **kwargs: Any) -> Any:
        vars(self).setdefault("_reads", []).append(1)
        return await super()._get_selection(*args, **kwargs)

    async def _set_selection(self, *args: Any, **kwargs: Any) -> None:
        vars(self).setdefault("_writes", []).append(1)
        await super()._set_selection(*args, **kwargs)


def _operate(array: Array[Any]) -> None:
    array[:] = np.arange(4)
    array.oindex[np.array([0, 1])] = [7, 8]
    array.resize((6,))
    array.append(np.array([4, 5]))
    array.attrs["a"] = 1
    _ = array[:], array.oindex[np.array([0])], array.vindex[np.array([1])], array.blocks[0]


@pytest.mark.parametrize("subclass", [False, True])
def test_array_reads_and_writes_through_array_io(subclass: bool) -> None:
    """An `Array` over an `AsyncArray` reads and writes through `_ArrayIO`; over a
    subclass of `AsyncArray`, through the subclass, so its overrides are called. Both
    give the same array, and every holder of the wrapped `AsyncArray` sees its resizes."""
    created = zarr.create_array(MemoryStore(), shape=(4,), chunks=(2,), dtype="int64")
    wrapped = created.async_array
    if subclass:
        wrapped = _CountingAsyncArray(wrapped.metadata, wrapped.store_path, wrapped.config)
    array = Array(wrapped)
    other = Array(wrapped)
    assert (array._arrayio() is None) is subclass

    _operate(array)

    np.testing.assert_array_equal(array[:], [7, 8, 2, 3, 0, 0, 4, 5])
    assert other.shape == wrapped.shape == (8,)
    assert dict(other.attrs) == {"a": 1}
    counted = (len(vars(wrapped).get("_reads", [])), len(vars(wrapped).get("_writes", [])))
    assert (counted != (0, 0)) is subclass


def test_a_resize_through_the_wrapped_async_array_shows_through_the_array() -> None:
    array = zarr.create_array(MemoryStore(), shape=(4,), chunks=(2,), dtype="int64")
    zarr.core.sync.sync(array.async_array.resize((6,)))
    array[4:] = [1, 2]
    np.testing.assert_array_equal(array[:], [0, 0, 0, 0, 1, 2])


def test_array_io_resize_returns_a_new_value() -> None:
    """`_ArrayIO.resize` stores the resized metadata and returns the resized array; the
    value it was called on, and the `AsyncArray` it was built from, are unchanged."""
    array = zarr.create_array(MemoryStore(), shape=(4,), chunks=(2,), dtype="int64")
    io = _ArrayIO.of(array.async_array)

    resized = zarr.core.sync.sync(io.resize((6,)))

    assert (io.metadata.shape, resized.metadata.shape, array.shape) == ((4,), (6,), (4,))
    assert zarr.open_array(array.store_path.store).shape == (6,)


def test_array_io_resize_rejects_another_number_of_dimensions() -> None:
    array = zarr.create_array(MemoryStore(), shape=(4,), chunks=(2,), dtype="int64")
    with pytest.raises(ValueError, match="same number of dimensions"):
        zarr.core.sync.sync(_ArrayIO.of(array.async_array).resize((4, 4)))
