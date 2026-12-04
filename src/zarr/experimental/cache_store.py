from __future__ import annotations

import asyncio
import logging
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from itertools import starmap
from typing import TYPE_CHECKING, Any, Literal, Self

from zarr.abc.store import ByteRequest, Store
from zarr.storage._wrapper import WrapperStore

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from collections.abc import Coroutine, Iterable

    from zarr.core.buffer.core import Buffer, BufferPrototype

# A cache entry identifier.  Plain ``str`` for full-key entries that live in
# the Store-backed cache; ``(str, ByteRequest)`` for byte-range entries that
# live in the in-memory range cache.
_CacheEntryKey = str | tuple[str, ByteRequest]


@dataclass(slots=True)
class _CacheState:
    cache_order: OrderedDict[_CacheEntryKey, None] = field(default_factory=OrderedDict)
    current_size: int = 0
    key_sizes: dict[_CacheEntryKey, int] = field(default_factory=dict)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    hits: int = 0
    misses: int = 0
    evictions: int = 0
    key_insert_times: dict[_CacheEntryKey, float] = field(default_factory=dict)
    range_cache: dict[str, dict[ByteRequest, Buffer]] = field(default_factory=dict)
    pending: dict[str, set[_PendingOp]] = field(default_factory=dict)
    # Operations whose callers were canceled, kept referenced until they finish.
    orphans: set[asyncio.Task[None]] = field(default_factory=set)


@dataclass(slots=True, eq=False)
class _PendingOp:
    """
    A source read or write of `key` that is in flight.

    `current` turns false when a write to `key` reaches the source and settles while this
    operation is in flight. A read that is no longer current may have fetched the value that
    write replaced, so it does not cache it. A write that is no longer current cannot tell
    whether its value or the other write's value ended up in the source, so it drops the
    cache entry instead of caching its value.
    """

    key: str
    current: bool = True


class CacheStore(WrapperStore[Store]):
    """
    A dual-store caching implementation for Zarr stores.

    This cache wraps any Store implementation and uses a separate Store instance
    as the cache backend. This provides persistent caching capabilities with
    time-based expiration, size-based eviction, and flexible cache storage options.

    Full-key reads are cached in the Store-backed cache.  Byte-range reads are
    cached in a separate in-memory dictionary so that partial reads never
    pollute the filesystem (or other persistent backend).  Both caches share
    the same ``max_size`` budget and LRU eviction policy.

    Concurrent reads and writes keep the cache consistent with the source store. A read that
    misses while a write to the same key is in flight does not cache the value that write
    replaces, and when two writes to one key overlap, the key's entry is dropped rather than
    guessing which value the source kept.

    Canceling a write (`set`, `delete`, `set_if_not_exists`, `delete_dir`, `clear`) does not
    stop it: the source call and the cache update run to completion, and an error they raise
    afterwards is logged. Many stores cannot stop a write once started (`LocalStore` writes in
    a thread), so this is the only way the cache can follow the source exactly.

    Parameters
    ----------
    store : Store
        The underlying store to wrap with caching
    cache_store : Store
        The store to use for caching (can be any Store implementation that
        supports deletes)
    max_age_seconds : int or "infinity", optional
        Maximum age of cached entries in seconds. The string "infinity" means
        entries never expire. Default is "infinity".
    max_size : int | None, optional
        Maximum size of the cache in bytes. When exceeded, least recently used
        items are evicted. None means unlimited size. Default is None.
        Note: Individual values larger than max_size will not be cached.
    cache_set_data : bool, optional
        Whether to cache data when it's written to the store. Default is True.

    Examples
    --------
    ```python
    import zarr
    from zarr.storage import MemoryStore
    from zarr.experimental.cache_store import CacheStore

    # Create a cached store
    source_store = MemoryStore()
    cache_store = MemoryStore()
    cached_store = CacheStore(
        store=source_store,
        cache_store=cache_store,
        max_age_seconds=60,
        max_size=1024*1024
    )

    # Use it like any other store
    array = zarr.create(shape=(100,), store=cached_store)
    array[:] = 42
    ```

    """

    _cache: Store
    max_age_seconds: int | Literal["infinity"]
    max_size: int | None
    cache_set_data: bool
    _state: _CacheState

    def __init__(
        self,
        store: Store,
        *,
        cache_store: Store,
        max_age_seconds: int | str = "infinity",
        max_size: int | None = None,
        cache_set_data: bool = True,
    ) -> None:
        super().__init__(store)

        if not cache_store.supports_deletes:
            msg = (
                f"The provided cache store {cache_store} does not support deletes. "
                "The cache_store must support deletes for CacheStore to function properly."
            )
            raise ValueError(msg)

        self._cache = cache_store
        # Validate and set max_age_seconds
        if isinstance(max_age_seconds, str):
            if max_age_seconds != "infinity":
                raise ValueError("max_age_seconds string value must be 'infinity'")
            self.max_age_seconds = "infinity"
        else:
            self.max_age_seconds = max_age_seconds
        self.max_size = max_size
        self.cache_set_data = cache_set_data
        self._state = _CacheState()

    def _with_store(self, store: Store) -> Self:
        # Cannot support this operation because it would share a cache, but have a new store
        # So cache keys would conflict
        raise NotImplementedError("CacheStore does not support this operation.")

    def with_read_only(self, read_only: bool = False) -> Self:
        # Create a new cache store that shares the same cache and mutable state
        store = type(self)(
            store=self._store.with_read_only(read_only),
            cache_store=self._cache,
            max_age_seconds=self.max_age_seconds,
            max_size=self.max_size,
            cache_set_data=self.cache_set_data,
        )
        store._state = self._state
        return store

    def _is_key_fresh(self, entry_key: _CacheEntryKey) -> bool:
        """Check if a cached entry is still fresh based on max_age_seconds.

        Uses monotonic time for accurate elapsed time measurement.
        """
        if self.max_age_seconds == "infinity":
            return True
        now = time.monotonic()
        elapsed = now - self._state.key_insert_times.get(entry_key, 0)
        return elapsed < self.max_age_seconds

    async def _accommodate_value(self, value_size: int) -> None:
        """Evict least recently used entries until a value of `value_size` bytes fits.

        Must be called while holding self._state.lock.
        """
        if self.max_size is None:
            return
        while self._state.current_size + value_size > self.max_size and self._state.cache_order:
            await self._evict_key(next(iter(self._state.cache_order)))

    async def _evict_key(self, entry_key: _CacheEntryKey) -> None:
        """Drop a cache entry to make room, counting it as an eviction.

        Must be called while holding self._state.lock.
        """
        await self._drop_entry(entry_key)
        self._state.evictions += 1

    async def _install_entry(self, entry_key: _CacheEntryKey, value: Buffer) -> None:
        """Make `value` the cache entry for `entry_key`: write it and track its size and recency.

        A value larger than `max_size` is not cached, and any entry it replaces is dropped.
        Writing and tracking happen in this one locked step, so the cache holds no data that
        the size budget does not count, unless a cache-store delete failed. Such data is not
        served, since only tracked keys are.

        Must be called while holding self._state.lock.
        """
        value_size = len(value)
        if self.max_size is not None and value_size > self.max_size:
            await self._drop_entry(entry_key)
            return
        # Release the old entry first, so making room counts only the other entries.
        self._remove_from_tracking(entry_key)
        try:
            await self._accommodate_value(value_size)
            if isinstance(entry_key, str):
                await self._cache.set(entry_key, value)
            else:
                base_key, byte_range = entry_key
                self._state.range_cache.setdefault(base_key, {})[byte_range] = value
        except BaseException:
            # A failed eviction or write can leave the replaced value behind, untracked.
            await self._drop_entry(entry_key)
            raise
        self._state.cache_order[entry_key] = None
        self._state.current_size += value_size
        self._state.key_sizes[entry_key] = value_size
        self._state.key_insert_times[entry_key] = time.monotonic()

    async def _drop_entry(self, entry_key: _CacheEntryKey) -> None:
        """Delete a cache entry's data and release its tracking.

        For `str` keys the entry is deleted from the Store-backed cache, whether or not it is
        tracked. For `(str, ByteRequest)` keys it is removed from the in-memory range cache.
        Tracking is released first, so the entry is no longer served even if the cache-store
        delete fails.

        Must be called while holding self._state.lock.
        """
        self._remove_from_tracking(entry_key)
        if isinstance(entry_key, str):
            await self._cache.delete(entry_key)
        else:
            base_key, byte_range = entry_key
            per_key = self._state.range_cache.get(base_key)
            if per_key is not None:
                per_key.pop(byte_range, None)
                if not per_key:
                    del self._state.range_cache[base_key]

    async def _update_access_order(self, entry_key: _CacheEntryKey) -> None:
        """Update the access order for LRU tracking.

        This takes no lock: nothing is awaited between the membership check and the move, so
        no other task can evict the entry in between, and hits need not queue behind cache
        writes.
        """
        if entry_key in self._state.cache_order:
            self._state.cache_order.move_to_end(entry_key)

    def _remove_from_tracking(self, entry_key: _CacheEntryKey) -> None:
        """Remove an entry from all tracking structures and release its size.

        This is the only place a tracked entry leaves the size accounting, so
        `current_size` always equals the sum of `key_sizes`.

        Must be called while holding self._state.lock.
        """
        self._state.cache_order.pop(entry_key, None)
        self._state.key_insert_times.pop(entry_key, None)
        self._state.current_size -= self._state.key_sizes.pop(entry_key, 0)

    def _invalidate_range_entries(self, key: str) -> None:
        """Remove all byte-range entries for *key* from the range cache and tracking.

        Must be called while holding self._state.lock.
        """
        per_key = self._state.range_cache.pop(key, None)
        if per_key is not None:
            for byte_range in per_key:
                self._remove_from_tracking((key, byte_range))

    async def _reset_cache(self) -> None:
        """Empty the Store-backed cache, the range cache, and all tracking.

        Must be called while holding self._state.lock.
        """
        self._state.key_insert_times.clear()
        self._state.cache_order.clear()
        self._state.key_sizes.clear()
        self._state.range_cache.clear()
        self._state.current_size = 0
        await self._cache.clear()

    # ------------------------------------------------------------------
    # source operations in flight
    # ------------------------------------------------------------------

    def _begin(self, key: str) -> _PendingOp:
        """Register a source read or write of `key`, before it starts."""
        op = _PendingOp(key)
        self._state.pending.setdefault(key, set()).add(op)
        return op

    def _end(self, op: _PendingOp) -> None:
        """Forget a source operation registered by `_begin`, so no later write marks it."""
        ops = self._state.pending.get(op.key)
        if ops is not None:
            ops.discard(op)
            if not ops:
                del self._state.pending[op.key]

    def _supersede(self, key: str) -> None:
        """Mark every source operation on `key` still in flight as overlapped by a write.

        Must be called while holding self._state.lock, after the write reached the source.
        """
        for op in self._state.pending.pop(key, ()):
            op.current = False

    async def _settle_read(
        self, op: _PendingOp, byte_range: ByteRequest | None, result: Buffer | None
    ) -> None:
        """Cache what a source read returned, unless a write to its key completed meanwhile."""
        entry_key: _CacheEntryKey = op.key if byte_range is None else (op.key, byte_range)
        async with self._state.lock:
            self._end(op)
            if not op.current:
                return
            if result is None:
                await self._drop_entry(entry_key)
            else:
                await self._install_entry(entry_key, result)

    async def _run_to_completion(self, operation: Coroutine[Any, Any, None]) -> None:
        """Run `operation` as a task that canceling the caller does not stop.

        If the caller is canceled, the task is kept referenced until it finishes, and an error
        it raises then is logged, since no caller is left to receive it.
        """
        task = asyncio.ensure_future(operation)
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            self._state.orphans.add(task)
            task.add_done_callback(self._orphan_done)
            raise

    def _orphan_done(self, task: asyncio.Task[None]) -> None:
        """Forget an operation whose caller was canceled, logging the error it raised."""
        self._state.orphans.discard(task)
        if not task.cancelled() and (error := task.exception()) is not None:
            logger.warning(
                "A CacheStore operation failed after its caller was canceled", exc_info=error
            )

    async def _write(
        self, key: str, write: Coroutine[Any, Any, None], value: Buffer | None
    ) -> None:
        """Run `write`, a write of `key` to the source store, then settle the cache for it.

        The write and its settling run as one task that canceling the caller does not stop,
        so the cache settles when the source write has really ended: a thread-backed store
        keeps writing after its caller is canceled. A write that raises may still have
        reached the source, so the key's entry is dropped.
        """
        await self._run_to_completion(self._write_and_settle(key, write, value))

    async def _write_and_settle(
        self, key: str, write: Coroutine[Any, Any, None], value: Buffer | None
    ) -> None:
        """The body of `_write`."""
        op = self._begin(key)
        try:
            await write
        except BaseException:
            await self._settle_write(op, None)
            raise
        await self._settle_write(op, value)

    async def _settle_write(self, op: _PendingOp, value: Buffer | None) -> None:
        """Bring the cache in line with a completed source write of `op.key`.

        `value` is cached when it is given and no other write to the key overlapped this one.
        Otherwise the source's value is unknown here, and the key's entry is dropped. Either
        way, its byte-range entries are dropped and the reads in flight for it will not cache
        what they fetched.
        """
        async with self._state.lock:
            self._end(op)
            overlapped = not op.current
            self._supersede(op.key)
            self._invalidate_range_entries(op.key)
            if value is None or overlapped:
                await self._drop_entry(op.key)
            else:
                await self._install_entry(op.key, value)

    async def _settle_delete_dir(self, prefix: str) -> None:
        """Drop every cache entry under `prefix` after a source `delete_dir`."""
        if prefix != "" and not prefix.endswith("/"):
            prefix += "/"
        async with self._state.lock:
            for key in [key for key in self._state.pending if key.startswith(prefix)]:
                self._supersede(key)
            for key in [key for key in self._state.range_cache if key.startswith(prefix)]:
                self._invalidate_range_entries(key)
            for entry_key in list(self._state.key_sizes):
                if isinstance(entry_key, str) and entry_key.startswith(prefix):
                    self._remove_from_tracking(entry_key)
            await self._cache.delete_dir(prefix)

    async def _settle_failed_delete_dir(self, prefix: str) -> None:
        """Drop the cache entries under `prefix` whose keys a failed source deletion may have removed.

        `Store.delete_dir` and `clear` need not be atomic: one that raises may have deleted
        some keys. Only entries for keys the source confirms it still holds are kept; if
        asking the source fails, the entry is dropped.
        """
        if prefix != "" and not prefix.endswith("/"):
            prefix += "/"
        async with self._state.lock:
            # Pending keys too: a read in flight may have fetched a key that is now gone.
            tracked = {key for key in self._state.key_sizes if isinstance(key, str)}
            candidates = sorted(
                key
                for key in tracked.union(self._state.range_cache, self._state.pending)
                if key.startswith(prefix)
            )
            present = await asyncio.gather(
                *map(self._store.exists, candidates), return_exceptions=True
            )
            absent = [
                key for key, exists in zip(candidates, present, strict=True) if exists is not True
            ]
            # Release every absent key before any cache-store I/O, so a failed delete cannot
            # leave the later keys tracked.
            for key in absent:
                self._supersede(key)
                self._invalidate_range_entries(key)
                self._remove_from_tracking(key)
            failures = [
                result
                for result in await asyncio.gather(
                    *map(self._cache.delete, absent), return_exceptions=True
                )
                if isinstance(result, BaseException)
            ]
            if failures:
                raise failures[0]

    async def _settle_clear(self) -> None:
        """Drop every cache entry after a source `clear`."""
        async with self._state.lock:
            for key in list(self._state.pending):
                self._supersede(key)
            await self._reset_cache()

    # ------------------------------------------------------------------
    # get helpers
    # ------------------------------------------------------------------

    async def _fetch(
        self, key: str, prototype: BufferPrototype, byte_range: ByteRequest | None
    ) -> Buffer | None:
        """Read from the source store and cache the result.

        Like a write, settling is shielded from cancellation, so a canceled read cannot leave
        the cache half updated.
        """
        self._state.misses += 1
        op = self._begin(key)
        try:
            result = await super().get(key, prototype, byte_range)
        except BaseException:
            self._end(op)
            raise
        await self._run_to_completion(self._settle_read(op, byte_range, result))
        return result

    async def _get_try_cache(
        self, key: str, prototype: BufferPrototype, byte_range: ByteRequest | None = None
    ) -> Buffer | None:
        """Try to get data from cache first, falling back to source store."""
        if byte_range is None:
            # Full-key read — use Store-backed cache. Only tracked keys are served: data the
            # tracking does not describe (left by an earlier session, or by a failed cache-store
            # delete) may be stale.
            maybe_cached = (
                await self._cache.get(key, prototype)
                if key in self._state.key_insert_times
                else None
            )
            if maybe_cached is not None:
                self._state.hits += 1
                await self._update_access_order(key)
                return maybe_cached
        else:
            # Byte-range read — use in-memory range cache
            entry_key: _CacheEntryKey = (key, byte_range)
            per_key = self._state.range_cache.get(key)
            if per_key is not None:
                cached_buf = per_key.get(byte_range)
                if cached_buf is not None:
                    self._state.hits += 1
                    await self._update_access_order(entry_key)
                    return cached_buf
        return await self._fetch(key, prototype, byte_range)

    async def _get_no_cache(
        self, key: str, prototype: BufferPrototype, byte_range: ByteRequest | None = None
    ) -> Buffer | None:
        """Get data directly from source store and update cache."""
        return await self._fetch(key, prototype, byte_range)

    @property
    def _supports_sync_io(self) -> bool:
        # The caching logic lives only in the async methods. `set_sync` and
        # `delete_sync` refuse to run rather than write around the cache, and
        # `get_sync` reads the source without caching, so opt out of sync IO
        # until the sync surface is cache-aware.
        return False

    async def get(
        self,
        key: str,
        prototype: BufferPrototype,
        byte_range: ByteRequest | None = None,
    ) -> Buffer | None:
        """
        Retrieve data from the store, using cache when appropriate.

        Parameters
        ----------
        key : str
            The key to retrieve
        prototype : BufferPrototype
            Buffer prototype for creating the result buffer
        byte_range : ByteRequest, optional
            Byte range to retrieve

        Returns
        -------
        Buffer | None
            The retrieved data, or None if not found
        """
        entry_key: _CacheEntryKey = (key, byte_range) if byte_range is not None else key
        if not self._is_key_fresh(entry_key):
            return await self._get_no_cache(key, prototype, byte_range)
        else:
            return await self._get_try_cache(key, prototype, byte_range)

    async def set(self, key: str, value: Buffer) -> None:
        """
        Store data in the underlying store and optionally in cache.

        Parameters
        ----------
        key : str
            The key to store under
        value : Buffer
            The data to store
        """
        await self._write(key, super().set(key, value), value if self.cache_set_data else None)

    async def delete(self, key: str) -> None:
        """
        Delete data from both the underlying store and cache.

        Parameters
        ----------
        key : str
            The key to delete
        """
        await self._write(key, super().delete(key), None)

    async def set_if_not_exists(self, key: str, value: Buffer) -> None:
        """
        Store data in the underlying store if `key` is absent there, and invalidate its cache.

        Whether the source store wrote `value` is not reported, so the cached entries for `key`
        are dropped either way; the next read fetches the source's value.
        """
        await self._write(key, super().set_if_not_exists(key, value), None)

    async def _set_many(self, values: Iterable[tuple[str, Buffer]]) -> None:
        """
        Store each pair through `set`, so the cache sees every write.

        Only the last value for a repeated key is written, so the source ends up holding it:
        concurrent `set` calls on one key could leave either value there. Every write ends
        before this returns or raises the first write's error.
        """
        results = await asyncio.gather(
            *starmap(self.set, dict(values).items()), return_exceptions=True
        )
        for result in results:
            if isinstance(result, BaseException):
                raise result

    def set_sync(self, key: str, value: Buffer) -> None:
        """
        Refuse synchronous writes.

        The cache is maintained only by the async methods, so a synchronous write would change
        the source store behind the cache. See `_supports_sync_io`.
        """
        raise TypeError(f"{type(self).__name__} does not support synchronous set.")

    def delete_sync(self, key: str) -> None:
        """
        Refuse synchronous deletes.

        The cache is maintained only by the async methods, so a synchronous delete would leave
        the deleted value in the cache. See `_supports_sync_io`.
        """
        raise TypeError(f"{type(self).__name__} does not support synchronous delete.")

    async def clear(self) -> None:
        """Clear the source store and both caches.

        If clearing the source raises, the entries for keys the source may no longer hold are
        dropped. Like `set`, the source call and the cache update run as one task that
        canceling the caller does not stop.
        """
        await self._run_to_completion(self._clear_and_settle())

    async def _clear_and_settle(self) -> None:
        """The body of `clear`."""
        try:
            await super().clear()
        except BaseException:
            await self._settle_failed_delete_dir("")
            raise
        await self._settle_clear()

    async def delete_dir(self, prefix: str) -> None:
        """Delete a source directory and invalidate its cached entries.

        If deleting from the source raises, the entries for keys the source may no longer hold
        are dropped. Like `set`, the source call and the cache update run as one task that
        canceling the caller does not stop.
        """
        await self._run_to_completion(self._delete_dir_and_settle(prefix))

    async def _delete_dir_and_settle(self, prefix: str) -> None:
        """The body of `delete_dir`."""
        try:
            await super().delete_dir(prefix)
        except BaseException:
            await self._settle_failed_delete_dir(prefix)
            raise
        await self._settle_delete_dir(prefix)

    def cache_info(self) -> dict[str, Any]:
        """Return information about the cache state."""
        return {
            "cache_store_type": type(self._cache).__name__,
            "max_age_seconds": "infinity"
            if self.max_age_seconds == "infinity"
            else self.max_age_seconds,
            "max_size": self.max_size,
            "current_size": self._state.current_size,
            "cache_set_data": self.cache_set_data,
            "tracked_keys": len(self._state.key_insert_times),
            "cached_keys": len(self._state.cache_order),
        }

    def cache_stats(self) -> dict[str, Any]:
        """Return cache performance statistics."""
        total_requests = self._state.hits + self._state.misses
        hit_rate = self._state.hits / total_requests if total_requests > 0 else 0.0
        return {
            "hits": self._state.hits,
            "misses": self._state.misses,
            "evictions": self._state.evictions,
            "total_requests": total_requests,
            "hit_rate": hit_rate,
        }

    async def clear_cache(self) -> None:
        """Clear all cached data and tracking information."""
        await self._run_to_completion(self._clear_cache_locked())

    async def _clear_cache_locked(self) -> None:
        """The body of `clear_cache`."""
        async with self._state.lock:
            await self._reset_cache()

    def __repr__(self) -> str:
        """Return string representation of the cache store."""
        return (
            f"{self.__class__.__name__}("
            f"store={self._store!r}, "
            f"cache_store={self._cache!r}, "
            f"max_age_seconds={self.max_age_seconds}, "
            f"max_size={self.max_size}, "
            f"current_size={self._state.current_size}, "
            f"cached_keys={len(self._state.cache_order)})"
        )
