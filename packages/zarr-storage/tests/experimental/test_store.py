"""`Store` behavior that doesn't depend on a backend's own implementation."""

from __future__ import annotations

import asyncio
import copy
import pickle
from typing import TYPE_CHECKING

import pytest

from zarr_storage.experimental import (
    AsyncStore,
    BatchError,
    Copied,
    Found,
    FoundRanges,
    Generation,
    InvalidKeyError,
    Location,
    Missing,
    ObjectMetadata,
    OffsetRequest,
    RangeRequest,
    ReadOnlyError,
    Store,
    SuffixRequest,
    Unchanged,
    Written,
)
from zarr_storage.experimental._byte_range import resolve
from zarr_storage.experimental.backends import MemoryBackend

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from zarr_storage.experimental import ByteRange, Context


class _ReadOnlyBackend:
    """A backend with only the `Readable` capability, over a fixed dict."""

    def __init__(self, values: dict[str, bytes]) -> None:
        self._values = values

    @property
    def resource_key(self) -> str:
        return "test"

    @property
    def location(self) -> Location:
        return Location(("test", id(self)), "")

    @property
    def closed(self) -> bool:
        return False

    @property
    def writable(self) -> bool:
        return False

    def close(self) -> None:
        pass

    def get(self, path: str, byte_range: ByteRange | None) -> Found | Missing:
        data = self._values.get(path)
        if data is None:
            return Missing()
        start, end = resolve(byte_range, len(data))
        return Found(memoryview(data)[start:end], Generation(0))

    def get_if_changed(
        self, path: str, generation: Generation, byte_range: ByteRange | None
    ) -> Found | Missing | Unchanged:
        raise NotImplementedError

    def get_ranges(self, path: str, ranges: Sequence[ByteRange]) -> FoundRanges | Missing:
        raise NotImplementedError

    def head(self, path: str) -> ObjectMetadata | Missing:
        data = self._values.get(path)
        return Missing() if data is None else ObjectMetadata(len(data), Generation(0), None)


class _DeviceBuffer:
    """Stands in for device memory (a GPU array): no buffer protocol, so host code can't view it."""

    def __init__(self, size: int) -> None:
        self._data = bytearray(size)

    def __len__(self) -> int:
        return len(self._data)

    def upload(self, data: memoryview) -> None:
        self._data[: len(data)] = data

    def download(self, n: int) -> bytes:
        return bytes(self._data[:n])


class _DeviceBackend(_ReadOnlyBackend):
    """A backend that reads into `_DeviceBuffer`s only, as a GPU direct storage backend would."""

    def get_into(
        self, path: str, out: _DeviceBuffer, byte_range: ByteRange | None
    ) -> Copied | Missing:
        found = self.get(path, byte_range)
        if isinstance(found, Missing):
            return found
        if len(found.value) > len(out):
            raise ValueError("The output buffer is too short.")
        out.upload(found.value)
        return Copied(len(found.value), found.generation)


@pytest.mark.parametrize(
    ("byte_range", "expected"),
    [(None, b"0123"), (RangeRequest(1, 3), b"12"), (SuffixRequest(1), b"3")],
)
def test_get_into_a_device_buffer(byte_range: ByteRange | None, expected: bytes) -> None:
    """`get_into` takes the buffer type the backend reads into, and applies the store's root."""
    store = Store(_DeviceBackend({"a/k": b"0123"})) / "a"
    out = _DeviceBuffer(4)
    assert store.get_into("k", out, byte_range=byte_range) == Copied(len(expected), Generation(0))
    assert out.download(len(expected)) == expected
    assert store.get_into("missing", out) == Missing()


def test_get_into_many_device_buffers() -> None:
    """Without a batch method of its own, the backend's `get_into` serves `get_into_many`."""
    store = Store(_DeviceBackend({"a/k": b"0123", "a/j": b"45"})) / "a"
    whole, part = _DeviceBuffer(4), _DeviceBuffer(1)
    results = {
        request[0]: result
        for request, result in store.get_into_many(
            [("k", whole), ("j", part, SuffixRequest(1)), ("missing", _DeviceBuffer(1))]
        )
    }
    assert results == {
        "k": Copied(4, Generation(0)),
        "j": Copied(1, Generation(0)),
        "missing": Missing(),
    }
    assert (whole.download(4), part.download(1)) == (b"0123", b"5")


class _BatchBackend(_ReadOnlyBackend):
    """A backend with its own `get_many`, which answers in reverse and records what it was asked."""

    def __init__(self, values: dict[str, bytes]) -> None:
        super().__init__(values)
        self.asked: list[tuple[str, ByteRange | None]] = []

    def get_many(
        self, requests: Sequence[tuple[str, ByteRange | None]], context: Context
    ) -> Iterator[tuple[int, Found | Missing]]:
        self.asked.extend(requests)
        for index in reversed(range(len(requests))):
            yield index, self.get(*requests[index])


def test_get_many_uses_the_backends_batch_method() -> None:
    backend = _BatchBackend({"r/a": b"0123"})
    results = list((Store(backend) / "r").get_many(["a", ("a", RangeRequest(1, 2)), "b"]))
    assert backend.asked == [("r/a", None), ("r/a", RangeRequest(1, 2)), ("r/b", None)]
    assert [(request, type(result)) for request, result in results] == [
        ("b", Missing),
        (("a", RangeRequest(1, 2)), Found),
        ("a", Found),
    ]


class _FailingBackend(MemoryBackend):
    """A memory backend whose `put` and `get` raise for the path `"r/bad"`."""

    def __init__(self) -> None:
        super().__init__()
        self.attempted: list[str] = []

    def put(self, path: str, value: memoryview) -> Written:
        self.attempted.append(path)
        if path == "r/bad":
            raise OSError("refused")
        return super().put(path, value)

    def get(self, path: str, byte_range: ByteRange | None) -> Found | Missing:
        self.attempted.append(path)
        if path == "r/bad":
            raise OSError("refused")
        return super().get(path, byte_range)


def test_put_many_failure_stops_the_batch_and_reports_it() -> None:
    backend = _FailingBackend()
    store = Store(backend).limited(1) / "r"  # one at a time, so the order is known
    with pytest.raises(BatchError) as caught:
        store.put_many([("ok", b"1"), ("bad", b"2"), ("later", b"3")])
    error = caught.value
    assert [type(e) for e in error.exceptions] == [OSError]
    assert [(key, type(result)) for key, result in error.completed] == [("ok", Written)]
    assert error.remaining == ("bad", "later")
    assert backend.attempted == ["r/ok", "r/bad"]
    assert set(store.list()) == {"ok"}


def test_get_many_failure_raises_after_the_reads_before_it() -> None:
    backend = _FailingBackend()
    store = Store(backend).limited(1) / "r"  # one at a time, so the order is known
    store.put("ok", b"1")
    backend.attempted.clear()
    results = store.get_many(["ok", "bad", "later"])
    assert next(results)[0] == "ok"
    with pytest.raises(BatchError) as caught:
        next(results)
    assert (caught.value.completed, caught.value.remaining) == ((), ("bad", "later"))
    assert backend.attempted == ["r/ok", "r/bad"]


def _static_buffer_checks(host: Store[MemoryBackend], device: Store[_DeviceBackend]) -> None:
    """Never run; pyright checks that each marked call is a type error."""
    host.get_into("k", bytearray(4))
    device.get_into("k", _DeviceBuffer(4))
    device.get_into("k", bytearray(4))  # pyright: ignore[reportArgumentType]
    host.get_into("k", _DeviceBuffer(4))  # pyright: ignore[reportArgumentType]
    Store(_ReadOnlyBackend({})).get_into("k", bytearray(4))  # pyright: ignore[reportAttributeAccessIssue]
    device.get_into_many([("k", _DeviceBuffer(4))])
    device.get_into_many([("k", bytearray(4))])  # pyright: ignore[reportArgumentType]
    host.get_into_many([("k", _DeviceBuffer(4), None)])  # pyright: ignore[reportArgumentType]
    Store(_ReadOnlyBackend({})).put_many([("k", b"")])  # pyright: ignore[reportAttributeAccessIssue]


def test_store_over_unwritable_backend_is_read_only() -> None:
    store = Store(_ReadOnlyBackend({}))
    assert store.read_only
    assert (store / "a").read_only


@pytest.mark.parametrize(
    "make",
    [
        lambda: RangeRequest(1.5, 3),  # pyright: ignore[reportArgumentType]
        lambda: RangeRequest(True, 3),
        lambda: OffsetRequest("1"),  # pyright: ignore[reportArgumentType]
        lambda: SuffixRequest(2.0),  # pyright: ignore[reportArgumentType]
    ],
    ids=["float", "bool", "str", "float-suffix"],
)
def test_byte_range_of_non_int_raises(make: object) -> None:
    with pytest.raises(TypeError, match="must be an int"):
        make()  # pyright: ignore[reportCallIssue]


@pytest.mark.parametrize(
    "make",
    [
        lambda: RangeRequest(-1, 3),
        lambda: RangeRequest(3, 1),
        lambda: OffsetRequest(-1),
        lambda: SuffixRequest(-1),
    ],
    ids=["negative-start", "end-before-start", "negative-offset", "negative-suffix"],
)
def test_byte_range_out_of_order_raises(make: object) -> None:
    with pytest.raises(ValueError, match="<=|>="):
        make()  # pyright: ignore[reportCallIssue]


def test_store_is_not_value_equal() -> None:
    backend = MemoryBackend()
    assert Store(backend) != Store(backend)


@pytest.mark.parametrize("read_only", [False, True])
@pytest.mark.parametrize("root", ["", "a/b"])
def test_views_across_sync_and_async(root: str, read_only: bool) -> None:
    """`as_async` and `as_sync` keep the backend, root and read-only flag, and don't own."""
    backend = MemoryBackend()
    owner = Store(backend, read_only=read_only)
    store = owner / root
    async_view = store.as_async()
    sync_view = async_view.as_sync()
    for view in (async_view, sync_view):
        assert (view.backend, view.root, view.read_only) == (backend, root, read_only)
        assert view.shares_backend(store)
        assert view.overlaps(store)
    assert isinstance(async_view, AsyncStore)
    assert isinstance(sync_view, Store)
    asyncio.run(async_view.aclose())
    sync_view.close()
    store.close()
    assert not backend.closed
    owner.close()
    assert backend.closed


class _AsyncClosingBackend(MemoryBackend):
    """A backend whose cleanup is a coroutine; records which close ran."""

    def __init__(self) -> None:
        super().__init__()
        self.closed_by: list[str] = []

    def close(self) -> None:
        self.closed_by.append("close")
        super().close()

    async def aclose(self) -> None:
        self.closed_by.append("aclose")
        super().close()


class _SyncClosingBackend(MemoryBackend):
    def __init__(self) -> None:
        super().__init__()
        self.closed_by: list[str] = []

    def close(self) -> None:
        self.closed_by.append("close")
        super().close()


async def _close_async(store: AsyncStore[_AsyncClosingBackend | _SyncClosingBackend]) -> None:
    async with store:
        pass


@pytest.mark.parametrize(
    ("backend", "expected"),
    [(_AsyncClosingBackend(), ["aclose"]), (_SyncClosingBackend(), ["close"])],
    ids=["closable-async", "sync-close"],
)
def test_async_store_closes_its_backend(
    backend: _AsyncClosingBackend | _SyncClosingBackend, expected: list[str]
) -> None:
    """`AsyncStore` awaits a backend's `aclose` where it has one, and calls `close` otherwise."""
    asyncio.run(_close_async(AsyncStore(backend) / "derived"))
    assert backend.closed_by == []
    asyncio.run(_close_async(AsyncStore(backend)))
    assert backend.closed_by == expected
    assert backend.closed


async def _static_surface_checks(
    store: Store[MemoryBackend], astore: AsyncStore[MemoryBackend]
) -> None:
    """Never run; pyright checks that each marked line is a type error."""
    store.get("k")
    await astore.get("k")
    store.get_async("k")  # pyright: ignore[reportAttributeAccessIssue]
    store.aclose()  # pyright: ignore[reportAttributeAccessIssue]
    astore.close()  # pyright: ignore[reportAttributeAccessIssue]
    await AsyncStore(_ReadOnlyBackend({})).get("k")  # a sync backend serves async callers
    await AsyncStore(_ReadOnlyBackend({})).put("k", b"")  # pyright: ignore[reportAttributeAccessIssue]


def test_pickled_derived_views_do_not_own_the_backend() -> None:
    """Pickled together, a store and its views share one restored backend, which only the store
    closes, as before pickling."""
    store = Store(MemoryBackend())
    store2, view2, async2 = pickle.loads(pickle.dumps((store, store / "a", store.as_async())))
    view2.close()
    asyncio.run(async2.aclose())
    assert not store2.backend.closed
    store2.close()
    assert store2.backend.closed


@pytest.mark.parametrize(
    ("left", "right", "overlaps"),
    [
        (Location(("s",), ""), Location(("s",), "a/b"), True),
        (Location(("s",), "a"), Location(("s",), "a/b"), True),
        (Location(("s",), "a/b"), Location(("s",), "a"), True),
        (Location(("s",), "a"), Location(("s",), "a"), True),
        (Location(("s",), "lat"), Location(("s",), "lat_bnds"), False),
        (Location(("s",), "a"), Location(("s",), "b"), False),
        (Location(("s",), ""), Location(("t",), ""), False),
    ],
)
def test_location_overlaps(left: Location, right: Location, overlaps: bool) -> None:
    assert left.overlaps(right) is overlaps


def test_memory_backends_are_locations_of_their_own() -> None:
    """Two memory backends never see each other's keys; views of one always overlap."""
    a, b = Store(MemoryBackend()), Store(MemoryBackend())
    assert not a.overlaps(b)
    assert (a / "x").overlaps(a)
    assert (a / "x").location.path == "x"


def test_write_batch_checks_its_arguments_before_read_only() -> None:
    """As single writes do: a bad key, or a key named twice, is reported before the refusal."""
    store = Store(MemoryBackend()).as_read_only()
    with pytest.raises(InvalidKeyError):
        store.put_many([("/bad", b"x")])
    with pytest.raises(InvalidKeyError):
        store.delete_many(["/bad"])
    with pytest.raises(ValueError, match="more than once"):
        store.put_many([("k", b"x"), ("k", b"y")])
    with pytest.raises(ReadOnlyError):
        store.put_many([("k", b"x")])


def test_store_over_an_unwritable_backend_says_why_it_is_read_only() -> None:
    store = Store(_ReadOnlyBackend({}))
    with pytest.raises(ReadOnlyError, match="backend can't write"):
        store._writable_path("k")


@pytest.mark.parametrize("path", ["/a", "a/", "a//b", "./a", "a/../b"])
def test_location_of_an_unnormalized_path_raises(path: str) -> None:
    with pytest.raises(InvalidKeyError):
        Location(("s",), path)


def test_shallow_copy_of_a_store_is_the_store() -> None:
    """A shallow copy sharing the backend object would be a second owner; the store is immutable,
    so the copy is the store itself."""
    store = Store(MemoryBackend())
    assert copy.copy(store) is store
    assert copy.copy(store / "a").root == "a"
