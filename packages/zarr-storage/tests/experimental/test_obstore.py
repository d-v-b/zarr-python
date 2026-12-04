from __future__ import annotations

import asyncio
import pickle
from typing import TYPE_CHECKING

import obstore
import pytest
from obstore.exceptions import GenericError
from obstore.store import HTTPStore, LocalStore, MemoryStore, S3Store

from zarr_storage.experimental import (
    Found,
    Generation,
    ObjectMetadata,
    RangeRequest,
    Store,
    Unchanged,
)
from zarr_storage.experimental.backends import LocalBackend, ObjectStoreBackend
from zarr_storage.experimental.backends import _obstore as obstore_backend
from zarr_storage.experimental.backends._obstore import _empty_read_or_raise, _generation
from zarr_storage.experimental.testing import (
    ConditionalPutSuite,
    KeyAndDirectorySuite,
    KeyDirectoryConflictSuite,
    NoConditionalPutSuite,
    PickleSuite,
    StoreSuite,
    UniqueGenerationsSuite,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable
    from pathlib import Path

    from obstore.store import ObjectStore


_SYNC_CALLS = ["get", "get_ranges", "head", "put", "delete", "list_with_delimiter", "copy"]


class _NotOnTheEventLoop:
    """An obstore function that refuses to run on a thread that is running an event loop."""

    def __init__(self, real: Callable[..., object]) -> None:
        self._real = real

    def __call__(self, *args: object, **kwargs: object) -> object:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return self._real(*args, **kwargs)
        raise AssertionError("A blocking obstore call ran inside an async method.")


class NoBlockingCallsInAsyncRuns:
    """Fail any async run of a test that makes a blocking obstore call."""

    @pytest.fixture(autouse=True)
    def _forbid_blocking_calls(
        self, request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        callspec = getattr(request.node, "callspec", None)
        params = {} if callspec is None else callspec.params
        if "async" in (params.get("store"), params.get("api")):
            for name in _SYNC_CALLS:
                monkeypatch.setattr(obstore, name, _NotOnTheEventLoop(getattr(obstore, name)))


class TestObjectStoreMemory(
    StoreSuite,
    UniqueGenerationsSuite,
    ConditionalPutSuite,
    KeyAndDirectorySuite,
    NoBlockingCallsInAsyncRuns,
):
    def make_store(self, directory: Path) -> Store[ObjectStoreBackend]:
        return Store(ObjectStoreBackend(MemoryStore()))


class TestObjectStoreLocal(
    StoreSuite,
    NoConditionalPutSuite,
    KeyDirectoryConflictSuite,
    PickleSuite,
    NoBlockingCallsInAsyncRuns,
):
    def make_store(self, directory: Path) -> Store[ObjectStoreBackend]:
        return Store(ObjectStoreBackend(LocalStore(directory)))


_META = ObjectMetadata(10, _generation("e", None), None)


def test_refused_empty_read_is_empty() -> None:
    result = _empty_read_or_raise(_META, RangeRequest(10, 12), GenericError("refused"))
    assert isinstance(result, Found)
    assert (bytes(result.value), result.generation) == (b"", _META.generation)


def test_refused_readable_range_reraises() -> None:
    error = GenericError("refused")
    with pytest.raises(GenericError, match="refused"):
        _empty_read_or_raise(_META, RangeRequest(2, 5), error)


class _FailFor:
    """An obstore function that raises a transient error for one path and works for the rest."""

    def __init__(self, real: Callable[..., object], path: str) -> None:
        self._real = real
        self._path = path

    def __call__(
        self, store: object, path: str | None = None, *args: object, **kwargs: object
    ) -> object:
        if path == self._path:
            raise GenericError("injected: 503 Service Unavailable")
        return self._real(store, path, *args, **kwargs)


def _list_a(store: Store[ObjectStoreBackend]) -> object:
    return list(store.list("a"))


def _list_dir_a(store: Store[ObjectStoreBackend]) -> object:
    return list(store.list_dir("a"))


def _get_ab(store: Store[ObjectStoreBackend]) -> object:
    return store.get("a/b")


def _head_ab(store: Store[ObjectStoreBackend]) -> object:
    return store.head("a/b")


async def _collect(items: AsyncIterator[object]) -> list[object]:
    return [item async for item in items]


def _list_a_async(store: Store[ObjectStoreBackend]) -> object:
    return asyncio.run(_collect(store.as_async().list("a")))


def _list_dir_a_async(store: Store[ObjectStoreBackend]) -> object:
    return asyncio.run(_collect(store.as_async().list_dir("a")))


def _get_ab_async(store: Store[ObjectStoreBackend]) -> object:
    return asyncio.run(store.as_async().get("a/b"))


@pytest.mark.parametrize(
    ("operation", "failing", "path"),
    [
        (_list_a, "list", "a"),
        (_list_dir_a, "list_with_delimiter", "a"),
        (_get_ab, "get", "a/b"),
        (_head_ab, "head", "a/b"),
        (_list_a_async, "list", "a"),
        (_list_dir_a_async, "list_with_delimiter_async", "a"),
        (_get_ab_async, "get_async", "a/b"),
    ],
    ids=["list", "list_dir", "get", "head", "list_async", "list_dir_async", "get_async"],
)
def test_errors_on_object_stores_are_not_read_as_absent(
    operation: Callable[[Store[ObjectStoreBackend]], object],
    failing: str,
    path: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only a filesystem store's refusals mean "under a key"; elsewhere an error is an error.

    Only the operation's own call fails, so a check of the path's parents would succeed and could
    wrongly turn the error into "absent".
    """
    store = Store(ObjectStoreBackend(MemoryStore()))
    store.put("a", b"x")
    store.put("a/b", b"x")
    monkeypatch.setattr(obstore, failing, _FailFor(getattr(obstore, failing), path))
    with pytest.raises(GenericError):
        operation(store)


def _no_if_none_match(generation: object) -> dict[str, str]:
    return {}


@pytest.mark.parametrize("api", ["sync", "async"])
def test_get_if_changed_without_if_none_match_is_unchanged(
    api: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A store that can't skip the read (it ignores `If-None-Match`) still reports `Unchanged` for
    a value that has the generation."""
    monkeypatch.setattr(obstore_backend, "_if_none_match", _no_if_none_match)
    store = Store(ObjectStoreBackend(MemoryStore()))
    generation = store.put("k", b"x").generation
    if api == "sync":
        result = store.get_if_changed("k", generation)
    else:
        result = asyncio.run(store.as_async().get_if_changed("k", generation))
    assert result == Unchanged(generation, result.read_at)


def _no_identity(e_tag: str | None, version: str | None) -> Generation:
    return Generation(("obstore", None, None))


@pytest.mark.parametrize("api", ["sync", "async"])
def test_get_if_changed_of_a_store_without_etags_or_versions_reads_the_value(
    api: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A store that reports neither (an HTTP server that sends no ETag) gives every value one
    generation, which can't show that a value is unchanged."""
    monkeypatch.setattr(obstore_backend, "_generation", _no_identity)
    store = Store(ObjectStoreBackend(MemoryStore()))
    generation = store.put("k", b"old").generation
    store.put("k", b"new")
    if api == "sync":
        result = store.get_if_changed("k", generation)
    else:
        result = asyncio.run(store.as_async().get_if_changed("k", generation))
    assert isinstance(result, Found)
    assert bytes(result.value) == b"new"


def _s3(bucket: str, prefix: str | None = None) -> Store[ObjectStoreBackend]:
    return Store(ObjectStoreBackend(S3Store(bucket, prefix=prefix, region="us-east-1")))


def _http(url: str) -> Store[ObjectStoreBackend]:
    return Store(ObjectStoreBackend(HTTPStore.from_url(url)))


def _endpoint(endpoint: str) -> Store[ObjectStoreBackend]:
    return Store(ObjectStoreBackend(S3Store("b", region="us-east-1", endpoint=endpoint)))


def _minio(bucket: str) -> Store[ObjectStoreBackend]:
    store = S3Store(bucket, region="us-east-1", endpoint="http://minio:9000")
    return Store(ObjectStoreBackend(store))


@pytest.mark.parametrize(
    ("left", "right", "overlaps"),
    [
        (_s3("b"), _s3("b"), True),
        (_s3("b", "p"), _s3("b", "p/q"), True),
        (_s3("b", "p"), _s3("b", "q"), False),
        (_s3("b"), _s3("c"), False),
        (_minio("b"), _s3("b"), False),
        (Store(ObjectStoreBackend(MemoryStore())), Store(ObjectStoreBackend(MemoryStore())), False),
        (_http("https://example.com/d"), _http("https://example.com/d/"), True),
        (_http("https://example.com/d"), _http("https://example.com/d/sub"), True),
        (_http("https://example.com/d"), _http("https://example.com/e"), False),
        (_http("https://example.com/d"), _http("https://example.org/d"), False),
        (_endpoint("http://localhost:9000"), _endpoint("http://localhost:9000/"), True),
        (_endpoint("http://h:80"), _endpoint("http://h"), True),
        (_endpoint("http://[::1]:9000"), _endpoint("http://[::1:9000]"), False),
        (_http("https://h/a//b"), _http("https://h/a/b"), True),
        (_http("https://h/a%20b"), _http("https://h/") / "a b", True),
        (_http("https://h/a%00b"), _http("https://h/a"), False),
    ],
)
def test_object_store_locations(
    left: Store[ObjectStoreBackend], right: Store[ObjectStoreBackend], overlaps: bool
) -> None:
    """Different backend objects over one bucket and prefix see the same keys; a memory store is a
    space of its own, even though obstore's stores compare equal by configuration."""
    assert left.overlaps(right) is overlaps


@pytest.mark.parametrize(
    "store",
    [
        S3Store("b", region="us-east-1", access_key_id="AKIA", secret_access_key="secret"),
        S3Store("b", region="us-east-1", endpoint="http://user:secret@localhost:9000"),
        HTTPStore.from_url("https://user:secret@example.com/data"),
        HTTPStore.from_url("https://example.com/data?sig=secret"),
    ],
    ids=["s3-keys", "endpoint-userinfo", "url-userinfo", "presigned-query"],
)
def test_object_store_location_has_no_credentials(store: ObjectStore) -> None:
    assert "secret" not in repr(Store(ObjectStoreBackend(store)).location)


def test_local_store_location_is_fixed_when_the_backend_is_made(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A relative `LocalStore` prefix resolves once, as the store's own does, so changing directory
    later doesn't move the location away from where writes land."""
    (tmp_path / "data").mkdir()
    monkeypatch.chdir(tmp_path)
    store = Store(ObjectStoreBackend(LocalStore("data")))
    monkeypatch.chdir(tmp_path / "data")
    assert store.overlaps(Store(LocalBackend(tmp_path / "data")))


def test_pickled_local_store_location_follows_where_it_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unpickled elsewhere, a `LocalStore` resolves a relative prefix again; its location follows."""
    for directory in ("x/rel", "y/rel"):
        (tmp_path / directory).mkdir(parents=True)
    monkeypatch.chdir(tmp_path / "x")
    pickled = pickle.dumps(Store(ObjectStoreBackend(LocalStore("rel"))))
    monkeypatch.chdir(tmp_path / "y")
    store = pickle.loads(pickled)
    store.put("k", b"x")
    assert (tmp_path / "y" / "rel" / "k").exists()
    assert store.overlaps(Store(LocalBackend(tmp_path / "y" / "rel")))


def test_endpoint_with_a_port_that_is_not_a_number_still_constructs() -> None:
    store = S3Store("b", region="us-east-1", endpoint="http://user:secret@localhost:abc")
    location = Store(ObjectStoreBackend(store)).location
    assert "secret" not in repr(location)
