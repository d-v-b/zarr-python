"""`AsyncArrayIO` reads and writes an array, and `ArrayIO` runs it synchronously."""

from __future__ import annotations

import asyncio
import dataclasses
import json
import pickle
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pytest

import zarr
from zarr.core.array import ArrayIO, AsyncArray, AsyncArrayIO
from zarr.core.sync import SyncContext, sync
from zarr.errors import ZarrUserWarning
from zarr.storage import MemoryStore

if TYPE_CHECKING:
    from collections.abc import Coroutine, Iterator
    from pathlib import Path


class _CountingRunner:
    """A runner that counts the coroutines it runs, through `runner`, or zarr's
    `sync` by default."""

    def __init__(self, runner: asyncio.Runner | None = None) -> None:
        self.runner = runner
        self.runs = 0

    def __call__[T](self, coroutine: Coroutine[Any, Any, T], /) -> T:
        self.runs += 1
        return sync(coroutine) if self.runner is None else self.runner.run(coroutine)


@pytest.fixture
def calling_thread_runner() -> Iterator[asyncio.Runner]:
    """An `asyncio.Runner`, which runs coroutines on the calling thread."""
    with asyncio.Runner() as runner:
        yield runner


@pytest.mark.parametrize("zarr_format", [2, 3])
@pytest.mark.parametrize("from_async", [False, True])
@pytest.mark.parametrize("on_calling_thread", [False, True])
def test_array_io_reads_writes_and_resizes(
    zarr_format: Literal[2, 3],
    from_async: bool,
    on_calling_thread: bool,
    calling_thread_runner: asyncio.Runner,
) -> None:
    """`ArrayIO` reads and writes an array through the runner its context holds, on
    zarr's loop or on the calling thread. `resize` and `update_attributes` store the
    metadata and return the array as it then is, leaving the value they were called on,
    and the array it was made from, as they were."""
    array = zarr.create_array(
        MemoryStore(), shape=(4,), chunks=(2,), dtype="int64", zarr_format=zarr_format
    )
    runner = _CountingRunner(calling_thread_runner if on_calling_thread else None)
    source: AsyncArray[Any] | zarr.Array[Any] = array.async_array if from_async else array
    io = ArrayIO.from_array(source, context=SyncContext(run=runner))

    io.setitem(slice(None), np.arange(4))
    resized = io.resize((6,))
    resized.setitem(slice(4, 6), [7, 8])
    updated = resized.update_attributes({"a": 1})

    np.testing.assert_array_equal(updated.getitem(slice(None)), [0, 1, 2, 3, 7, 8])
    assert (io.shape, resized.shape, array.shape) == ((4,), (6,), (4,))
    assert (resized.metadata.attributes, dict(array.attrs)) == ({}, {})
    reopened = zarr.open_array(array.store_path.store)
    assert (reopened.shape, dict(reopened.attrs)) == ((6,), {"a": 1})
    assert runner.runs == 5


@pytest.mark.parametrize("zarr_format", [2, 3])
def test_async_array_io_is_a_value_over_its_metadata(zarr_format: Literal[2, 3]) -> None:
    """Making an `AsyncArrayIO` from its metadata, location and configuration derives its
    codec pipeline and chunk grid. It equals the value read from an array over the same
    parts, a changed copy derives them again, and it pickles."""
    array = zarr.create_array(
        MemoryStore(), shape=(4,), chunks=(2,), dtype="int64", zarr_format=zarr_format
    )
    made = AsyncArrayIO(metadata=array.metadata, store_path=array.store_path, config=array.config)
    grown = dataclasses.replace(made, metadata=made.metadata.update_shape((8,)))

    assert made == AsyncArrayIO.from_array(array)
    assert made.chunk_grid.grid_shape == array.async_array._chunk_grid.grid_shape
    assert grown.chunk_grid.grid_shape == (4,)
    assert pickle.loads(pickle.dumps(made)) == made
    assert repr(made) == f"<AsyncArrayIO {array.store_path} shape=(4,) dtype=int64>"


def test_async_array_io_takes_its_parts_by_keyword() -> None:
    array = zarr.create_array(MemoryStore(), shape=(4,), chunks=(2,), dtype="int64")
    with pytest.raises(TypeError):
        AsyncArrayIO(array.metadata, array.store_path)  # type: ignore[call-arg]


@pytest.mark.parametrize("zarr_format", [2, 3])
def test_async_array_io_stores_a_repair_then_writes(
    tmp_path: Path, zarr_format: Literal[2, 3]
) -> None:
    """An array read from a stored document whose repair moves chunks writes chunks once
    `store_repair` has stored the repair."""
    path = tmp_path / "legacy.zarr"
    _legacy_array(path, zarr_format)
    with pytest.warns(ZarrUserWarning, match="is read as"):
        io = AsyncArrayIO.from_array(zarr.open_array(path, mode="r+"))

    sync(io.store_repair())
    sync(io.setitem(slice(None), [1, 2, 3]))

    np.testing.assert_array_equal(zarr.open_array(path)[:], [1, 2, 3])


@pytest.mark.parametrize("zarr_format", [2, 3])
def test_async_array_io_refuses_chunk_writes_before_a_repair(
    tmp_path: Path, zarr_format: Literal[2, 3]
) -> None:
    """Writing chunks under metadata read from a document whose repair moves chunks
    raises, writing nothing, until the repair is stored."""
    path = tmp_path / "legacy.zarr"
    _legacy_array(path, zarr_format)
    with pytest.warns(ZarrUserWarning, match="is read as"):
        io = AsyncArrayIO.from_array(zarr.open_array(path, mode="r+"))
    before = {p: p.read_bytes() for p in path.rglob("*") if p.is_file()}

    with pytest.raises(ValueError, match=r"call `store_repair\(\)` before writing chunks"):
        sync(io.setitem(slice(None), [1, 2, 3]))

    assert {p: p.read_bytes() for p in path.rglob("*") if p.is_file()} == before


class _HookedAsyncArray(AsyncArray[Any]):
    """An `AsyncArray` subclass that records its repair hooks and stores no repair."""

    async def _store_repaired_document(self) -> None:
        vars(self).setdefault("_calls", []).append("repair")

    def _stored_document_replaced(self) -> None:
        vars(self).setdefault("_calls", []).append("replaced")
        super()._stored_document_replaced()


@pytest.mark.parametrize("zarr_format", [2, 3])
def test_async_array_goes_through_its_repair_hooks(
    tmp_path: Path, zarr_format: Literal[2, 3]
) -> None:
    """`AsyncArray` stores the repair and records it through its own methods, so a
    subclass that overrides them decides: one that stores no repair writes its chunks,
    and its resize goes through `_stored_document_replaced`."""
    path = tmp_path / "legacy.zarr"
    _legacy_array(path, zarr_format)
    with pytest.warns(ZarrUserWarning, match="is read as"):
        opened = zarr.open_array(path, mode="r+").async_array
    hooked = _HookedAsyncArray(opened.metadata, opened.store_path, opened.config)

    zarr.Array(hooked)[:] = [1, 2, 3]
    zarr.Array(hooked).resize((4,))

    assert vars(hooked)["_calls"] == ["repair", "replaced"]
    assert hooked.shape == (4,)


class _KeepsMarkAsyncArray(AsyncArray[Any]):
    """An `AsyncArray` subclass whose `_stored_document_replaced` keeps the mark."""

    def _stored_document_replaced(self) -> None:
        vars(self).setdefault("_calls", []).append("replaced")


@pytest.mark.parametrize("zarr_format", [2, 3])
def test_async_array_clears_the_repair_mark_through_its_hook(
    tmp_path: Path, zarr_format: Literal[2, 3]
) -> None:
    """`AsyncArray` clears the mark of a stored repair only through its own
    `_stored_document_replaced`: a subclass that keeps it stores the repair again
    before its next chunk write."""
    path = tmp_path / "legacy.zarr"
    _legacy_array(path, zarr_format)
    with pytest.warns(ZarrUserWarning, match="is read as"):
        opened = zarr.open_array(path, mode="r+").async_array
    keeps = _KeepsMarkAsyncArray(opened.metadata, opened.store_path, opened.config)

    zarr.Array(keeps)[:] = [1, 2, 3]
    zarr.Array(keeps)[:] = [4, 5, 6]

    assert vars(keeps)["_calls"] == ["replaced", "replaced"]
    assert keeps.metadata._stored_document is not None


def test_async_array_io_resize_rejects_another_number_of_dimensions() -> None:
    array = zarr.create_array(MemoryStore(), shape=(4,), chunks=(2,), dtype="int64")
    with pytest.raises(ValueError, match="same number of dimensions"):
        sync(AsyncArrayIO.from_array(array).resize((4, 4)))


def _legacy_array(path: Path, zarr_format: Literal[2, 3]) -> None:
    """Store an array of shape (3,) whose stored chunk shape is `[0]`."""
    zarr.create_array(store=path, shape=(3,), chunks=(3,), dtype="int16", zarr_format=zarr_format)
    document_path = path / (".zarray" if zarr_format == 2 else "zarr.json")
    document = json.loads(document_path.read_text())
    if zarr_format == 2:
        document["chunks"] = [0]
    else:
        document["chunk_grid"]["configuration"]["chunk_shape"] = [0]
    document_path.write_text(json.dumps(document))
