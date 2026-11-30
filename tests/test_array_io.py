"""`AsyncZarrArrayIO` and `ZarrArrayIO`: an array as a value, read and written explicitly."""

from __future__ import annotations

import asyncio
import json
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal, cast

import numcodecs
import numpy as np
import pytest
from typing_extensions import CapsuleType

import zarr
from zarr.abc.array_io import ArrayIO, ArrayResult, AsyncArrayIO, SupportsDLPack
from zarr.codecs.numcodecs import Delta as NumcodecsDelta
from zarr.core.array import AsyncArray, AsyncZarrArrayIO, ZarrArrayIO
from zarr.core.sync import SyncContext, sync
from zarr.errors import ChunkNotFoundError, MetadataRepairRequiredError, ZarrUserWarning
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
@pytest.mark.parametrize("made_by", ["open", "from_metadata", "of", "of-async"])
@pytest.mark.parametrize("on_calling_thread", [False, True])
def test_array_io_reads_writes_and_changes_metadata(
    zarr_format: Literal[2, 3],
    made_by: str,
    on_calling_thread: bool,
    calling_thread_runner: asyncio.Runner,
) -> None:
    """An `ZarrArrayIO` reads and writes through the runner its context holds. Metadata
    changes return new values and store nothing until `store_metadata`; the values they
    were made from, and the array a value was made from, are left as they were.
    `with_attrs` replaces the attributes, and no attribute dict a value takes in or hands
    out reaches another value or the array."""
    store = MemoryStore()
    array = zarr.create_array(
        store,
        name="a",
        shape=(4,),
        chunks=(2,),
        dtype="int64",
        zarr_format=zarr_format,
        attributes={"old": 0, "n": [1]},
    )
    runner = _CountingRunner(calling_thread_runner if on_calling_thread else None)
    context = SyncContext(runner=runner)
    if made_by == "open":
        io = ZarrArrayIO.open(store, "a", context=context)
    elif made_by == "from_metadata":
        io = ZarrArrayIO.from_metadata(array.metadata, store, "a", context=context)
    elif made_by == "of":
        io = ZarrArrayIO.of(array, context=context)
    else:
        io = ZarrArrayIO.of(array.async_array, context=context)
    array.attrs["late"] = 1
    cast("list[int]", io.attrs["n"]).append(2)
    cast("list[int]", cast("dict[str, Any]", io.metadata["attributes"])["n"]).append(3)
    attrs = {"a": [1]}

    io[:] = np.arange(4)
    io.store_chunk([1], np.asarray([7, 8]))
    grown = io.with_shape((6,))
    stored_before = zarr.open_array(store, path="a").shape
    labeled = grown.store_metadata().with_attrs(attrs).store_metadata()
    attrs["a"].append(2)
    labeled.erase_chunk([0])

    np.testing.assert_array_equal(labeled[:], [0, 0, 7, 8, 0, 0])
    np.testing.assert_array_equal(labeled.retrieve_chunk([1]), [7, 8])
    assert stored_before == (4,)
    assert (io.shape, io.attrs, labeled.attrs) == ((4,), {"old": 0, "n": [1]}, {"a": [1]})
    reopened = zarr.open_array(store, path="a")
    assert (reopened.shape, dict(reopened.attrs)) == ((6,), {"a": [1]})
    # One run for each read and write, and for opening.
    assert runner.runs == 7 + (made_by == "open")


async def test_async_array_io_reads_and_writes() -> None:
    """`AsyncZarrArrayIO` opens, reads and writes an array asynchronously, and `as_sync` and
    `as_async` move between it and `ZarrArrayIO`."""
    store = MemoryStore()
    zarr.create_array(store, name="a", shape=(4,), chunks=(2,), dtype="int64")
    io = await AsyncZarrArrayIO.open(store, "a")

    await io.store_array_subset(slice(None), np.arange(4))

    np.testing.assert_array_equal(await io[1:3], [1, 2])
    np.testing.assert_array_equal(await io.retrieve_chunk([1]), [2, 3])
    assert io.as_sync(context=SyncContext()).as_async() is io
    assert repr(io.as_sync(context=SyncContext())) == repr(io).replace(
        "<AsyncZarrArrayIO ", "<ZarrArrayIO ", 1
    )
    assert repr(io) == f"<AsyncZarrArrayIO {StorePath(store, 'a')} shape=(4,) dtype=int64>"


@pytest.mark.parametrize("zarr_format", [2, 3])
def test_store_metadata_stores_the_repair(tmp_path: Path, zarr_format: Literal[2, 3]) -> None:
    """A value opened from a stored document whose repair moves chunks needs a repair;
    storing its metadata stores the repair, and the value returned writes chunks."""
    path = tmp_path / "legacy.zarr"
    _legacy_array(path, zarr_format)
    with pytest.warns(ZarrUserWarning, match="is read as"):
        io = ZarrArrayIO.open(LocalStore(path))

    repaired = io.store_metadata()
    repaired[:] = np.asarray([1, 2, 3], dtype="int16")

    assert (io.needs_repair, repaired.needs_repair) == (True, False)
    assert _stored_chunks(path, zarr_format) == [1]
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
        io = ZarrArrayIO.open(LocalStore(path)).with_attrs({"a": 1})
    before = {p: p.read_bytes() for p in path.rglob("*") if p.is_file()}

    with pytest.raises(MetadataRepairRequiredError, match=r"store_metadata\(\)"):
        io[:] = np.asarray([1, 2, 3], dtype="int16")

    assert {p: p.read_bytes() for p in path.rglob("*") if p.is_file()} == before


@pytest.mark.parametrize("zarr_format", [2, 3])
@pytest.mark.parametrize("separator", [".", "/"])
def test_erase_deletes_chunks_and_metadata(zarr_format: Literal[2, 3], separator: str) -> None:
    """`erase_chunk` and `erase_chunks` delete chunks, inside the chunk grid or left
    outside a smaller shape, and `erase_metadata` deletes the array's documents."""
    store = MemoryStore()
    array = zarr.create_array(
        store,
        name="a",
        shape=(6,),
        chunks=(2,),
        dtype="int64",
        zarr_format=zarr_format,
        chunk_key_encoding={
            "name": "v2" if zarr_format == 2 else "default",
            "separator": separator,
        },
    )
    array[:] = np.arange(1, 7)
    io = ZarrArrayIO.of(array).with_shape((2,)).store_metadata()

    io.erase_chunks([[1], [2]])
    regrown = io.with_shape((6,))
    io.erase_chunk([0])

    np.testing.assert_array_equal(regrown[:], [0, 0, 0, 0, 0, 0])
    io.erase_metadata()
    # The root group's documents stay.
    assert [key for key in sync(_keys(store)) if key.startswith("a/")] == []


def test_a_value_keeps_attributes_changed_where_it_came_from() -> None:
    """Nested attribute values changed through the array a value was taken from, or in
    the document a value was made from, do not reach the value."""
    store = MemoryStore()
    array = zarr.create_array(store, name="a", shape=(2,), dtype="int8", attributes={"n": [1]})
    document = array.metadata.to_dict()
    taken = ZarrArrayIO.of(array)
    made = ZarrArrayIO.from_metadata(MappingProxyType(document), store, "a")

    cast("list[int]", array.attrs["n"]).append(2)
    cast("list[int]", cast("dict[str, Any]", document["attributes"])["n"]).append(3)

    assert (taken.attrs, made.attrs) == ({"n": [1]}, {"n": [1]})


def test_values_not_taken_from_an_array_ignore_the_global_configuration() -> None:
    """`open` and `from_metadata` use fixed defaults, not the global configuration: an
    all-fill-value chunk is not stored, whatever `array.write_empty_chunks` says."""
    store = MemoryStore()
    array = zarr.create_array(store, name="a", shape=(4,), chunks=(2,), dtype="int8")
    with zarr.config.set({"array.write_empty_chunks": True}):
        opened = ZarrArrayIO.open(store, "a")
        made = ZarrArrayIO.from_metadata(array.metadata, store, "a")
    opened[0:2] = np.zeros(2, dtype="int8")
    made[2:4] = np.zeros(2, dtype="int8")

    assert [key for key in sync(_keys(store)) if key.startswith("a/c")] == []


def test_runtime_choices_are_made_per_call() -> None:
    """Whether an all-fill-value chunk is stored, and whether a missing chunk reads as
    the fill value, are chosen by each call, whatever the array the value was taken
    from was configured with; data reads in C order."""
    store = MemoryStore()
    array = zarr.create_array(
        store,
        name="a",
        shape=(2, 4),
        chunks=(2, 2),
        dtype="int8",
        config={"write_empty_chunks": True, "read_missing_chunks": False, "order": "F"},
    )
    io = ZarrArrayIO.of(array)

    zeros = np.zeros((2, 2), dtype="int8")
    io[:, 0:2] = zeros
    io.store_array_subset((slice(None), slice(2, 4)), zeros, store_empty_chunks=True)
    stored = sorted(key for key in sync(_keys(store)) if key.startswith("a/c"))
    io.store_chunk([0, 0], zeros, store_empty_chunks=True)
    io.store_chunk([0, 1], zeros)
    restored = sorted(key for key in sync(_keys(store)) if key.startswith("a/c"))

    assert (stored, restored) == (["a/c/0/1"], ["a/c/0/0"])
    assert cast("np.ndarray[Any, Any]", io[:]).flags.c_contiguous
    np.testing.assert_array_equal(io.retrieve_chunk([0, 1]), np.zeros((2, 2)))
    with pytest.raises(ChunkNotFoundError):
        io.retrieve_array_subset(slice(None), read_missing_chunks=False)
    with pytest.raises(ChunkNotFoundError):
        io.retrieve_chunk([0, 1], read_missing_chunks=False)


class _DLPackOnly:
    """An array that exports only through DLPack, as a PyTorch or JAX tensor can."""

    def __init__(self, array: np.ndarray[Any, Any]) -> None:
        self._array = array

    def __dlpack__(
        self,
        *,
        stream: int | None = None,
        max_version: tuple[int, int] | None = None,
        dl_device: tuple[int, int] | None = None,
        copy: bool | None = None,
    ) -> CapsuleType:
        # NumPy 2.0 (the oldest NumPy supported) takes none of the keywords.
        return self._array.__dlpack__()

    def __dlpack_device__(self) -> tuple[int, int]:
        return self._array.__dlpack_device__()


def test_zarr_array_io_implements_the_interface() -> None:
    """`ZarrArrayIO` and `AsyncZarrArrayIO` are `ArrayIO` and `AsyncArrayIO`: they
    write data that exports only through DLPack, and read `ArrayResult`s with the
    subset's shape that export numeric data through DLPack."""
    array = zarr.create_array(MemoryStore(), shape=(4,), chunks=(2,), dtype="int64")
    io: ArrayIO = ZarrArrayIO.of(array)
    async_io: AsyncArrayIO = AsyncZarrArrayIO.of(array)

    io[:] = _DLPackOnly(np.arange(4))
    point = io[1:2]

    assert isinstance(io, ArrayIO)
    assert isinstance(async_io, AsyncArrayIO)
    assert isinstance(point, ArrayResult)
    assert np.asarray(point).shape == (1,)
    numeric = io[:]
    assert isinstance(numeric, SupportsDLPack)
    np.testing.assert_array_equal(np.from_dlpack(numeric), [0, 1, 2, 3])


class _ArrayWithoutDLPackExport:
    """Data with `__array__` whose DLPack export fails, as a pyarrow array with nulls
    or strings does; it has no `shape`."""

    def __init__(self, values: list[float]) -> None:
        self._values = values

    def __array__(self, dtype: Any = None, copy: bool | None = None) -> np.ndarray[Any, Any]:
        return np.asarray(self._values, dtype=dtype)

    def __dlpack__(self, **kwargs: object) -> CapsuleType:
        raise BufferError("cannot export through DLPack")

    def __dlpack_device__(self) -> tuple[int, int]:
        return (1, 0)


class _DLPackOnlyOnDevice:
    """Data that exports only through DLPack, from a device other than the host."""

    def __dlpack__(self, **kwargs: object) -> CapsuleType:
        raise AssertionError("not exported")

    def __dlpack_device__(self) -> tuple[int, int]:
        return (2, 0)


@pytest.mark.parametrize(
    ("dtype", "zarr_format", "value"),
    [
        (str, 3, "ab\x00"),
        (str, 2, "ab\x00"),
        (">i4", 2, 7),
        ("int64", 3, 7),
    ],
)
def test_zero_dimensional_reads_keep_the_data_type(
    dtype: str | type, zarr_format: Literal[2, 3], value: object
) -> None:
    """A 0-d array reads as a 0-d array of its data type, with the value intact (a
    string keeps its trailing NULs); writes take host data with `__array__` through it,
    even when its DLPack export fails."""
    array = zarr.create_array(MemoryStore(), shape=(), dtype=dtype, zarr_format=zarr_format)
    io = ZarrArrayIO.of(array)
    io[...] = np.asarray(value, dtype=array.dtype)
    floats = ZarrArrayIO.of(zarr.create_array(MemoryStore(), shape=(2,), dtype="float64"))
    floats[:] = _ArrayWithoutDLPackExport([1.0, np.nan])

    point = np.asarray(io[...])

    assert point.shape == ()
    assert point.dtype == array.dtype
    assert point.item() == value
    np.testing.assert_array_equal(np.asarray(floats[:]), [1.0, np.nan])


def test_store_array_subset_refuses_dlpack_only_data_off_the_host() -> None:
    io = ZarrArrayIO.of(zarr.create_array(MemoryStore(), shape=(2,), dtype="float64"))
    with pytest.raises(TypeError, match=r"must be in host memory; it is on DLPack device \(2, 0\)"):
        io[:] = cast("Any", _DLPackOnlyOnDevice())


@pytest.mark.parametrize(
    ("region", "data"),
    [
        (slice(0, 2), np.asarray([[5, 6]])),
        (slice(0, 2), np.arange(3)),
        (slice(0, 2), np.asarray(5)),
        (slice(0, 1), np.asarray(5)),
    ],
    ids=["leading-axis", "longer", "scalar", "one-element-scalar"],
)
def test_store_array_subset_refuses_data_of_another_shape(region: slice, data: Any) -> None:
    """Data is not broadcast, and leading axes of length 1 are not dropped."""
    io = ZarrArrayIO.of(zarr.create_array(MemoryStore(), shape=(4,), chunks=(2,), dtype="int64"))
    with pytest.raises(ValueError, match="does not match the region's shape"):
        io[region] = data


def test_store_chunk_refuses_data_of_only_the_inside_of_an_edge_chunk() -> None:
    io = ZarrArrayIO.of(zarr.create_array(MemoryStore(), shape=(5,), chunks=(2,), dtype="int64"))
    with pytest.raises(ValueError, match="does not match the region's shape"):
        io.store_chunk([2], np.asarray([1]))


@pytest.mark.parametrize(
    ("layout", "chunk", "full_shape"),
    [
        ({"chunks": (2, 2)}, (2, 1), (2, 2)),
        ({"chunks": (2, 2)}, (1, 0), (2, 2)),
        ({"shards": (4, 4), "chunks": (2, 2)}, (1, 0), (4, 4)),
        (
            {
                "chunks": (2, 2),
                "filters": [{"name": "transpose", "configuration": {"order": [1, 0]}}],
            },
            (2, 1),
            (2, 2),
        ),
    ],
    ids=["edge", "inside", "sharded-edge", "transposed-edge"],
)
def test_chunks_are_read_and_written_in_their_full_shape(
    layout: dict[str, Any], chunk: tuple[int, int], full_shape: tuple[int, int]
) -> None:
    """A chunk has its full shape, as zarrs gives it: past the array's edge it reads as
    the fill value, and data written there is not stored."""
    io = ZarrArrayIO.of(
        zarr.create_array(MemoryStore(), shape=(5, 3), dtype="int64", fill_value=-1, **layout)
    )
    io[...] = np.arange(15).reshape(5, 3)
    region = tuple(
        slice(i * n, min((i + 1) * n, extent))
        for i, n, extent in zip(chunk, full_shape, (5, 3), strict=True)
    )
    expected = np.full(full_shape, -1)
    inside = tuple(slice(0, s.stop - s.start) for s in region)
    expected[inside] = np.arange(15).reshape(5, 3)[region]

    read = np.asarray(io.retrieve_chunk(chunk))
    io.store_chunk(chunk, np.full(full_shape, 7))

    np.testing.assert_array_equal(read, expected)
    np.testing.assert_array_equal(np.asarray(io[region]), np.full(expected[inside].shape, 7))
    expected[inside] = 7
    np.testing.assert_array_equal(np.asarray(io.retrieve_chunk(chunk)), expected)


@pytest.mark.parametrize(
    "data",
    [[1, 2], (1, 2), 1, b"12", bytearray(b"12"), memoryview(np.arange(2))],
    ids=["list", "tuple", "int", "bytes", "bytearray", "memoryview"],
)
def test_store_array_subset_refuses_data_that_is_not_a_dlpack_array(data: Any) -> None:
    """Only arrays are written: what a list, a scalar or a byte buffer means differs
    between implementations (`b"12"` is one value to NumPy and two bytes to zarrs)."""
    io = ZarrArrayIO.of(zarr.create_array(MemoryStore(), shape=(2,), dtype="uint8"))
    with pytest.raises(TypeError, match="must be an array that exports through DLPack"):
        io[:] = data
    with pytest.raises(TypeError, match="must be an array that exports through DLPack"):
        io.store_chunk([0], data)


@pytest.mark.parametrize(
    ("dtype", "zarr_format", "data"),
    [
        ("int64", 3, np.asarray([1.0, 2.0])),
        ("int64", 3, np.asarray([1, 2], dtype="int32")),
        ("uint8", 3, np.asarray([1, 300])),
        (">i4", 2, np.asarray([1, 2], dtype=">i8")),
        (str, 3, np.asarray(["a", "b"])),
    ],
)
def test_store_array_subset_refuses_data_of_another_data_type(
    dtype: Any, zarr_format: Literal[2, 3], data: Any
) -> None:
    """Data is not cast, not even when the cast is safe."""
    io = ZarrArrayIO.of(
        zarr.create_array(MemoryStore(), shape=(2,), dtype=dtype, zarr_format=zarr_format)
    )
    with pytest.raises(TypeError, match="does not match the array's data type"):
        io[:] = data


@pytest.mark.parametrize("zarr_format", [2, 3])
@pytest.mark.parametrize("made_by", ["of", "open"])
@pytest.mark.parametrize(
    ("array_dtype", "data", "delta"),
    [
        (">i4", np.asarray([1, 2], dtype="<i4"), False),
        ("<i4", np.asarray([1, 2], dtype=">i4"), False),
        ("<i4", np.asarray([1, 400], dtype=">i4"), True),
        (">i4", np.asarray([1, 2], dtype=">i4"), False),
        (">f8", np.asarray([1.5, 2.5], dtype="<f8"), False),
        (">U2", np.asarray(["ab", "c"], dtype="<U2"), False),
        (
            [("x", ">i4"), ("y", "<f8")],
            np.asarray([(1, 2.5), (3, 4.5)], dtype=[("x", "<i4"), ("y", ">f8")]),
            False,
        ),
    ],
)
def test_store_array_subset_writes_data_in_either_byte_order(
    zarr_format: Literal[2, 3], made_by: str, array_dtype: Any, data: Any, delta: bool
) -> None:
    """Byte order is not part of the data type, however the value was made: data in
    either order writes the same values, through filters that read the data's bytes
    as the array's data type (numcodecs' `Delta`) too, and what one value reads
    another writes."""
    store = MemoryStore()
    filters: Any = "auto"
    if delta:
        filters = (
            [numcodecs.Delta(dtype=array_dtype)]
            if zarr_format == 2
            else [NumcodecsDelta(dtype=array_dtype)]
        )
    array = zarr.create_array(
        store, shape=(2,), dtype=array_dtype, zarr_format=zarr_format, filters=filters
    )
    io = ZarrArrayIO.of(array) if made_by == "of" else ZarrArrayIO.open(store)

    io[:] = data
    ZarrArrayIO.open(store)[:] = np.asarray(ZarrArrayIO.of(array)[:])

    np.testing.assert_array_equal(np.asarray(io[:]), data)
    np.testing.assert_array_equal(array[:], data)


@pytest.mark.parametrize(
    ("dtype", "data"),
    [
        ([("x", "i4"), ("y", "f8")], [(1, 2.0), (3, 4.0), (5, 6.0), (7, 8.0)]),
        ("uint8", [0, 1, 2, 3]),
        ("bool", [False, True, True, False]),
        ("float32", [1.5, 0.0, -2.0, 3.0]),
        ("<U3", ["a", "bc", "def", "g"]),
        (str, ["a", "bc", "def", "g\x00"]),
    ],
)
def test_store_array_subset_writes_arrays_of_the_array_data_type(dtype: Any, data: Any) -> None:
    """An array of the array's own data type is written as `Array` writes it, data types
    DLPack cannot carry (records, strings) included, across chunks."""
    io_store, array_store = MemoryStore(), MemoryStore()
    io = ZarrArrayIO.of(zarr.create_array(io_store, shape=(4,), chunks=(2,), dtype=dtype))
    array = zarr.create_array(array_store, shape=(4,), chunks=(2,), dtype=dtype)

    io[:] = np.asarray(data, dtype=array.dtype)
    io[1:3] = np.asarray(data[:2], dtype=array.dtype)
    array[:] = data
    array[1:3] = data[:2]

    np.testing.assert_array_equal(io[:], array[:])


@pytest.mark.parametrize(
    "selection", [1, np.int64(1), True, (slice(None), 0), None, [0], ((slice(None),),)]
)
def test_selections_refuse_anything_but_slices_and_ellipsis(selection: Any) -> None:
    """Integers are not selections, for reads or writes: implementations differ on
    whether one keeps its axis."""
    io = ZarrArrayIO.of(zarr.create_array(MemoryStore(), shape=(4, 3), dtype="int64"))
    with pytest.raises(TypeError, match="takes slices and Ellipsis"):
        io.retrieve_array_subset(selection)
    with pytest.raises(TypeError, match="takes slices and Ellipsis"):
        io.store_array_subset(selection, np.asarray(0))


@pytest.mark.parametrize("step", [2, 0, -1])
def test_selections_refuse_slices_with_a_step(step: int) -> None:
    io = ZarrArrayIO.of(zarr.create_array(MemoryStore(), shape=(4,), dtype="int64"))
    with pytest.raises(ValueError, match="step of 1"):
        io.retrieve_array_subset(slice(0, 4, step))
    with pytest.raises(ValueError, match="step of 1"):
        io.store_array_subset(slice(0, 4, step), np.asarray(0))


@pytest.mark.parametrize(
    "selection",
    [
        (slice(-2, None),),
        (slice(None, -1), slice(1, 2)),
        slice(2, 100),
        slice(3, 1),
        (Ellipsis, slice(-1, None)),
        slice(None, None, 1),
        (),
    ],
)
def test_slice_bounds_mean_what_they_mean_to_numpy(selection: Any) -> None:
    """Negative bounds count from the end, bounds past the end are clipped, a reversed
    slice is empty and missing trailing entries select whole dimensions, for reads and
    writes alike."""
    expected = np.arange(12).reshape(4, 3)
    io = ZarrArrayIO.of(
        zarr.create_array(MemoryStore(), shape=(4, 3), chunks=(2, 2), dtype="int64")
    )
    io[...] = expected

    np.testing.assert_array_equal(io[selection], expected[selection])
    io[selection] = np.full_like(expected[selection], -1)
    expected[selection] = -1
    np.testing.assert_array_equal(io[...], expected)


def test_chunk_indices_must_be_non_negative() -> None:
    io = ZarrArrayIO.of(zarr.create_array(MemoryStore(), shape=(4,), chunks=(2,), dtype="int64"))
    with pytest.raises(ValueError, match="non-negative"):
        io.erase_chunk([-1])


def test_chunk_indices_need_one_index_for_each_dimension() -> None:
    io = ZarrArrayIO.of(zarr.create_array(MemoryStore(), shape=(4,), chunks=(2,), dtype="int64"))
    with pytest.raises(ValueError, match="one index for each"):
        io.erase_chunk([])


def test_chunk_indices_are_not_booleans() -> None:
    io = ZarrArrayIO.of(zarr.create_array(MemoryStore(), shape=(4,), chunks=(2,), dtype="int64"))
    with pytest.raises(TypeError, match="not booleans"):
        io.retrieve_chunk([True])


def test_chunk_indices_may_be_any_iterable() -> None:
    io = ZarrArrayIO.of(zarr.create_array(MemoryStore(), shape=(4,), chunks=(2,), dtype="int64"))
    io.store_chunk((index for index in (1,)), np.asarray([7, 8]))
    np.testing.assert_array_equal(io.retrieve_chunk(iter([1])), [7, 8])


def test_chunk_reads_need_indices_inside_the_chunk_grid() -> None:
    io = ZarrArrayIO.of(zarr.create_array(MemoryStore(), shape=(4,), chunks=(2,), dtype="int64"))
    with pytest.raises(IndexError, match="outside the chunk grid"):
        io.retrieve_chunk([2])


def test_array_io_is_made_only_by_its_constructors() -> None:
    with pytest.raises(TypeError, match="AsyncZarrArrayIO.open"):
        AsyncZarrArrayIO()
    with pytest.raises(TypeError, match="ZarrArrayIO.open"):
        ZarrArrayIO()


def test_with_shape_rejects_another_number_of_dimensions() -> None:
    array = zarr.create_array(MemoryStore(), shape=(4,), chunks=(2,), dtype="int64")
    with pytest.raises(ValueError, match="same number of dimensions"):
        AsyncZarrArrayIO.of(array).with_shape((4, 4))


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


async def _keys(store: MemoryStore) -> list[str]:
    return [key async for key in store.list()]


def _stored_chunks(path: Path, zarr_format: Literal[2, 3]) -> Any:
    if zarr_format == 2:
        return json.loads((path / ".zarray").read_text())["chunks"]
    return json.loads((path / "zarr.json").read_text())["chunk_grid"]["configuration"][
        "chunk_shape"
    ]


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
