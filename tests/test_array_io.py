"""`AsyncArrayIO` and `ArrayIO`: an array as a value, read and written explicitly."""

from __future__ import annotations

import asyncio
import json
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pytest

import zarr
from zarr.core.array import ArrayIO, AsyncArray, AsyncArrayIO
from zarr.core.sync import SyncContext, sync
from zarr.errors import MetadataRepairRequiredError, ZarrUserWarning
from zarr.storage import LocalStore, MemoryStore, StorePath

if TYPE_CHECKING:
    from collections.abc import Coroutine, Iterator
    from pathlib import Path


class _CountingRunner:
    """Runs coroutines through `runner`, or zarr's `sync` without one, counting them."""

    def __init__(self, runner: asyncio.Runner | None = None) -> None:
        self.runner = runner
        self.runs = 0

    def run[T](self, coroutine: Coroutine[Any, Any, T], /) -> T:
        self.runs += 1
        return sync(coroutine) if self.runner is None else self.runner.run(coroutine)


@pytest.fixture
def calling_thread_runner() -> Iterator[asyncio.Runner]:
    """An `asyncio.Runner`, which runs coroutines on the calling thread."""
    with asyncio.Runner() as runner:
        yield runner


@pytest.mark.parametrize("zarr_format", [2, 3])
@pytest.mark.parametrize("made_by", ["open", "from_metadata", "of"])
@pytest.mark.parametrize("on_calling_thread", [False, True])
def test_array_io_reads_writes_and_changes_metadata(
    zarr_format: Literal[2, 3],
    made_by: str,
    on_calling_thread: bool,
    calling_thread_runner: asyncio.Runner,
) -> None:
    """An `ArrayIO` reads and writes through the runner its context holds. Metadata
    changes return new values and store nothing until `store_metadata`; the values they
    were made from, and the array a value was made from, are left as they were.
    `with_attrs` replaces the attributes."""
    store = MemoryStore()
    array = zarr.create_array(
        store,
        name="a",
        shape=(4,),
        chunks=(2,),
        dtype="int64",
        zarr_format=zarr_format,
        attributes={"old": 0},
    )
    runner = _CountingRunner(calling_thread_runner if on_calling_thread else None)
    context = SyncContext(runner=runner)
    if made_by == "open":
        io = ArrayIO.open(store, "a", context=context)
    elif made_by == "from_metadata":
        io = ArrayIO.from_metadata(array.metadata, store, "a", context=context)
    else:
        io = ArrayIO.of(array, context=context)
    array.attrs["late"] = 1

    io[:] = np.arange(4)
    io.store_chunk([1], [7, 8])
    grown = io.with_shape((6,))
    stored_before = zarr.open_array(store, path="a").shape
    labeled = grown.store_metadata().with_attrs({"a": 1}).store_metadata()
    labeled.erase_chunk([0])

    np.testing.assert_array_equal(labeled[:], [0, 0, 7, 8, 0, 0])
    np.testing.assert_array_equal(labeled.retrieve_chunk([1]), [7, 8])
    assert stored_before == (4,)
    assert (io.shape, io.attrs, labeled.attrs) == ((4,), {"old": 0}, {"a": 1})
    reopened = zarr.open_array(store, path="a")
    assert (reopened.shape, dict(reopened.attrs)) == ((6,), {"a": 1})
    assert runner.runs >= 6


async def test_async_array_io_reads_and_writes() -> None:
    """`AsyncArrayIO` opens, reads and writes an array asynchronously, and `as_sync` and
    `as_async` move between it and `ArrayIO`."""
    store = MemoryStore()
    zarr.create_array(store, name="a", shape=(4,), chunks=(2,), dtype="int64")
    io = await AsyncArrayIO.open(store, "a")

    await io.store_array_subset(slice(None), np.arange(4))

    np.testing.assert_array_equal(await io[1:3], [1, 2])
    np.testing.assert_array_equal(await io.retrieve_chunk([1]), [2, 3])
    assert io.as_sync().as_async() is io
    assert repr(io) == f"<AsyncArrayIO {StorePath(store, 'a')} shape=(4,) dtype=int64>"


@pytest.mark.parametrize("zarr_format", [2, 3])
def test_store_metadata_stores_the_repair(tmp_path: Path, zarr_format: Literal[2, 3]) -> None:
    """A value opened from a stored document whose repair moves chunks needs a repair;
    storing its metadata stores the repair, and the value returned writes chunks."""
    path = tmp_path / "legacy.zarr"
    _legacy_array(path, zarr_format)
    with pytest.warns(ZarrUserWarning, match="is read as"):
        io = ArrayIO.open(LocalStore(path))

    repaired = io.store_metadata()
    repaired[:] = [1, 2, 3]

    assert (io.needs_repair, repaired.needs_repair) == (True, False)
    np.testing.assert_array_equal(zarr.open_array(path)[:], [1, 2, 3])


@pytest.mark.parametrize("zarr_format", [2, 3])
def test_chunks_are_refused_until_the_repair_is_stored(
    tmp_path: Path, zarr_format: Literal[2, 3]
) -> None:
    """Storing chunks under metadata whose repair moves chunks, or under a value derived
    from it, raises and writes nothing until the repaired metadata is stored."""
    path = tmp_path / "legacy.zarr"
    _legacy_array(path, zarr_format)
    with pytest.warns(ZarrUserWarning, match="is read as"):
        io = ArrayIO.open(LocalStore(path)).with_attrs({"a": 1})
    before = {p: p.read_bytes() for p in path.rglob("*") if p.is_file()}

    with pytest.raises(MetadataRepairRequiredError, match=r"store_metadata\(\)"):
        io[:] = [1, 2, 3]

    assert {p: p.read_bytes() for p in path.rglob("*") if p.is_file()} == before


def test_array_io_is_made_only_by_its_constructors() -> None:
    with pytest.raises(TypeError, match="AsyncArrayIO.open"):
        AsyncArrayIO()
    with pytest.raises(TypeError, match="ArrayIO.open"):
        ArrayIO()


def test_with_shape_rejects_another_number_of_dimensions() -> None:
    array = zarr.create_array(MemoryStore(), shape=(4,), chunks=(2,), dtype="int64")
    with pytest.raises(ValueError, match="same number of dimensions"):
        AsyncArrayIO.of(array).with_shape((4, 4))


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
