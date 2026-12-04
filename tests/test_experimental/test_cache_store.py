"""
Tests for the dual-store cache implementation.
"""

import asyncio
import logging
import random
import time
from collections.abc import Awaitable, Callable, Coroutine, MutableMapping
from pathlib import Path
from types import FunctionType
from typing import Any, Literal

import hypothesis.strategies as st
import numpy as np
import pytest
from hypothesis.stateful import RuleBasedStateMachine, initialize, invariant, rule

import zarr
from zarr.abc.store import (
    ByteRequest,
    OffsetByteRequest,
    RangeByteRequest,
    Store,
    SuffixByteRequest,
)
from zarr.core.buffer import Buffer, BufferPrototype
from zarr.core.buffer.core import default_buffer_prototype
from zarr.core.buffer.cpu import Buffer as CPUBuffer
from zarr.core.sync import sync
from zarr.experimental.cache_store import CacheStore
from zarr.storage import LocalStore, MemoryStore
from zarr.storage._wrapper import WrapperStore


class TestCacheStore:
    """Test the dual-store cache implementation."""

    @pytest.fixture
    def source_store(self) -> MemoryStore:
        """Create a source store with some test data."""
        return MemoryStore()

    @pytest.fixture
    def cache_store(self) -> MemoryStore:
        """Create an empty cache store."""
        return MemoryStore()

    @pytest.fixture
    def cached_store(self, source_store: Store, cache_store: Store) -> CacheStore:
        """Create a cached store instance."""
        return CacheStore(source_store, cache_store=cache_store)

    async def test_with_read_only_round_trip(self) -> None:
        """
        Ensure that CacheStore.with_read_only returns another CacheStore with
        the requested read_only state, shares cache state, and does not change
        the original store's read_only flag.
        """
        source = MemoryStore()
        cache = MemoryStore()

        # Start from a read-only underlying store
        source_ro = source.with_read_only(read_only=True)
        cached_ro = CacheStore(store=source_ro, cache_store=cache)
        assert cached_ro.read_only

        buf = CPUBuffer.from_bytes(b"0123")

        # Cannot write through the read-only cache store
        with pytest.raises(
            ValueError, match="store was opened in read-only mode and does not support writing"
        ):
            await cached_ro.set("foo", buf)

        # Create a writable cache store from the read-only one
        writer = cached_ro.with_read_only(read_only=False)
        assert isinstance(writer, CacheStore)
        assert not writer.read_only

        # Cache configuration and state are shared
        assert writer._cache is cached_ro._cache
        assert writer._state is cached_ro._state
        assert writer._state.key_insert_times is cached_ro._state.key_insert_times

        # Writes via the writable cache store succeed and are cached
        await writer.set("foo", buf)
        out = await writer.get("foo", default_buffer_prototype())
        assert out is not None
        assert out.to_bytes() == buf.to_bytes()

        # The original cache store remains read-only
        assert cached_ro.read_only
        with pytest.raises(
            ValueError, match="store was opened in read-only mode and does not support writing"
        ):
            await cached_ro.set("bar", buf)

        # Creating a read-only copy from the writable cache store works and is enforced
        reader = writer.with_read_only(read_only=True)
        assert isinstance(reader, CacheStore)
        assert reader.read_only
        with pytest.raises(
            ValueError, match="store was opened in read-only mode and does not support writing"
        ):
            await reader.set("baz", buf)

    async def test_basic_caching(self, cached_store: CacheStore, source_store: Store) -> None:
        """Test basic cache functionality."""
        # Store some data
        test_data = CPUBuffer.from_bytes(b"test data")
        await cached_store.set("test_key", test_data)

        # Verify it's in both stores
        assert await source_store.exists("test_key")
        assert await cached_store._cache.exists("test_key")

        # Retrieve and verify caching works
        result = await cached_store.get("test_key", default_buffer_prototype())
        assert result is not None
        assert result.to_bytes() == b"test data"

    async def test_cache_miss_and_population(
        self, cached_store: CacheStore, source_store: Store
    ) -> None:
        """Test cache miss and subsequent population."""
        # Put data directly in source store (bypassing cache)
        test_data = CPUBuffer.from_bytes(b"source data")
        await source_store.set("source_key", test_data)

        # First access should miss cache but populate it
        result = await cached_store.get("source_key", default_buffer_prototype())
        assert result is not None
        assert result.to_bytes() == b"source data"

        # Verify data is now in cache
        assert await cached_store._cache.exists("source_key")

    async def test_cache_expiration(self) -> None:
        """Test cache expiration based on max_age_seconds."""
        source_store = MemoryStore()
        cache_store = MemoryStore()
        cached_store = CacheStore(
            source_store,
            cache_store=cache_store,
            max_age_seconds=1,  # 1 second expiration
        )

        # Store data
        test_data = CPUBuffer.from_bytes(b"expiring data")
        await cached_store.set("expire_key", test_data)

        # Should be fresh initially
        assert cached_store._is_key_fresh("expire_key")

        # Wait for expiration
        await asyncio.sleep(1.1)

        # Should now be stale
        assert not cached_store._is_key_fresh("expire_key")

    async def test_cache_set_data_false(self, source_store: Store, cache_store: Store) -> None:
        """Test behavior when cache_set_data=False."""
        cached_store = CacheStore(source_store, cache_store=cache_store, cache_set_data=False)

        test_data = CPUBuffer.from_bytes(b"no cache data")
        await cached_store.set("no_cache_key", test_data)

        # Data should be in source but not cache
        assert await source_store.exists("no_cache_key")
        assert not await cache_store.exists("no_cache_key")

    async def test_delete_removes_from_both_stores(self, cached_store: CacheStore) -> None:
        """Test that delete removes from both source and cache."""
        test_data = CPUBuffer.from_bytes(b"delete me")
        await cached_store.set("delete_key", test_data)

        # Verify in both stores
        assert await cached_store._store.exists("delete_key")
        assert await cached_store._cache.exists("delete_key")

        # Delete
        await cached_store.delete("delete_key")

        # Verify removed from both
        assert not await cached_store._store.exists("delete_key")
        assert not await cached_store._cache.exists("delete_key")

    @pytest.mark.parametrize("operation", ["clear", "delete_dir", "delete_dir_slash"])
    @pytest.mark.parametrize("byte_range", [None, RangeByteRequest(0, 3)])
    async def test_bulk_delete_invalidates_cache(
        self, operation: str, byte_range: RangeByteRequest | None
    ) -> None:
        source = MemoryStore()
        cache = MemoryStore()
        cached = CacheStore(source, cache_store=cache, max_size=100)
        proto = default_buffer_prototype()
        keys = ["data/chunk", "data/nested/chunk", "database/chunk", "data"]
        value = CPUBuffer.from_bytes(b"abcdef")
        for key in keys:
            await source.set(key, value)
            assert await cached.get(key, proto, byte_range) is not None
        # Persistent cache entries may predate this CacheStore's tracking state.
        await cache.set("data/stale", value)
        before_stats = cached.cache_stats()

        if operation == "clear":
            await cached.clear()
        else:
            await cached.delete_dir("data/" if operation == "delete_dir_slash" else "data")

        removed = keys if operation == "clear" else keys[:2]
        retained = [] if operation == "clear" else keys[2:]
        for key in removed:
            assert not await source.exists(key)
            assert await cached.get(key, proto, byte_range) is None
        assert not await cache.exists("data/stale")
        for key in retained:
            assert await source.exists(key)
            result = await cached.get(key, proto, byte_range)
            assert result is not None
            assert result.to_bytes() == (b"abcdef" if byte_range is None else b"abc")

        expected_entries = {key if byte_range is None else (key, byte_range) for key in retained}
        assert set(cached._state.cache_order) == expected_entries
        assert set(cached._state.key_sizes) == expected_entries
        assert set(cached._state.key_insert_times) == expected_entries
        assert set(cached._state.range_cache) == (set(retained) if byte_range else set())
        assert cached.cache_info()["current_size"] == len(retained) * (
            len(value) if byte_range is None else 3
        )
        assert cached.cache_stats()["evictions"] == before_stats["evictions"]
        # Retained entries are still hits, rather than silently flushed and reloaded.
        assert cached.cache_stats()["hits"] == before_stats["hits"] + len(retained)

    async def test_delete_dir_preserves_shared_cache_and_size_budget(self, tmp_path: Path) -> None:
        source = MemoryStore()
        cached = CacheStore(source, cache_store=LocalStore(tmp_path), max_size=20)
        reader = cached.with_read_only(True)
        proto = default_buffer_prototype()
        byte_range = RangeByteRequest(0, 3)
        for key in ["data/chunk", "database/chunk"]:
            await cached.set(key, CPUBuffer.from_bytes(b"abcdef"))
            await reader.get(key, proto, byte_range)
        assert cached.cache_info()["current_size"] == 18

        await cached.delete_dir("data")

        assert await reader.get("data/chunk", proto) is None
        assert await reader.get("data/chunk", proto, byte_range) is None
        assert reader.cache_info()["current_size"] == 9
        before_hits = reader.cache_stats()["hits"]
        for request in [None, byte_range]:
            result = await reader.get("database/chunk", proto, request)
            assert result is not None
            assert result.to_bytes() == (b"abcdef" if request is None else b"abc")
        assert reader.cache_stats()["hits"] == before_hits + 2

        # The freed space is usable, and the remaining entries stay in LRU order.
        await cached.set("next", CPUBuffer.from_bytes(b"0123456789"))
        assert reader.cache_info()["current_size"] == 19
        assert reader.cache_stats()["evictions"] == 0
        await cached.set("last", CPUBuffer.from_bytes(b"XYZ"))
        assert reader.cache_stats()["evictions"] == 1
        assert reader.cache_info()["current_size"] == 16
        assert not await cached._cache.exists("database/chunk")
        assert ("database/chunk", byte_range) in cached._state.cache_order

    async def test_delete_dir_empty_invalidates_both_caches(self) -> None:
        source = MemoryStore()
        cached = CacheStore(source, cache_store=MemoryStore())
        proto = default_buffer_prototype()
        await cached.set("data/chunk", CPUBuffer.from_bytes(b"abcdef"))
        await cached.get("data/chunk", proto, RangeByteRequest(0, 3))

        await cached.delete_dir("")

        assert await cached.get("data/chunk", proto) is None
        assert await cached.get("data/chunk", proto, RangeByteRequest(0, 3)) is None
        assert cached.cache_info()["current_size"] == 0
        assert not cached._state.cache_order
        assert not cached._state.key_sizes
        assert not cached._state.key_insert_times
        assert not cached._state.range_cache

    @pytest.mark.parametrize("operation", ["clear", "delete_dir"])
    async def test_bulk_delete_source_error_preserves_cache(
        self, monkeypatch: pytest.MonkeyPatch, operation: str
    ) -> None:
        source = MemoryStore()
        cached = CacheStore(source, cache_store=MemoryStore())
        proto = default_buffer_prototype()
        await cached.set("data/chunk", CPUBuffer.from_bytes(b"abcdef"))
        await cached.get("data/chunk", proto, RangeByteRequest(0, 3))
        before_info = cached.cache_info()

        async def fail(*args: object) -> None:
            raise OSError("source deletion failed")

        monkeypatch.setattr(source, operation, fail)
        deletion = cached.clear() if operation == "clear" else cached.delete_dir("data")
        with pytest.raises(OSError, match="source deletion failed"):
            await deletion

        assert cached.cache_info() == before_info
        for byte_range in [None, RangeByteRequest(0, 3)]:
            result = await cached.get("data/chunk", proto, byte_range)
            assert result is not None
            assert result.to_bytes() == (b"abcdef" if byte_range is None else b"abc")

    async def test_exists_checks_source_store(
        self, cached_store: CacheStore, source_store: Store
    ) -> None:
        """Test that exists() checks the source store (source of truth)."""
        # Put data directly in source
        test_data = CPUBuffer.from_bytes(b"exists test")
        await source_store.set("exists_key", test_data)

        # Should exist even though not in cache
        assert await cached_store.exists("exists_key")

    async def test_list_operations(self, cached_store: CacheStore, source_store: Store) -> None:
        """Test listing operations delegate to source store."""
        # Add some test data
        test_data = CPUBuffer.from_bytes(b"list test")
        await cached_store.set("list/item1", test_data)
        await cached_store.set("list/item2", test_data)
        await cached_store.set("other/item3", test_data)

        # Test list_dir
        list_items = [key async for key in cached_store.list_dir("list/")]
        assert len(list_items) >= 2  # Should include our items

        # Test list_prefix
        prefix_items = [key async for key in cached_store.list_prefix("list/")]
        assert len(prefix_items) >= 2

    async def test_stale_cache_refresh(self) -> None:
        """Test that stale cache entries are refreshed from source."""
        source_store = MemoryStore()
        cache_store = MemoryStore()
        cached_store = CacheStore(source_store, cache_store=cache_store, max_age_seconds=1)

        # Store initial data
        old_data = CPUBuffer.from_bytes(b"old data")
        await cached_store.set("refresh_key", old_data)

        # Wait for expiration
        await asyncio.sleep(1.1)

        # Update source store directly (simulating external update)
        new_data = CPUBuffer.from_bytes(b"new data")
        await source_store.set("refresh_key", new_data)

        # Access should refresh from source when cache is stale
        result = await cached_store.get("refresh_key", default_buffer_prototype())
        assert result is not None
        assert result.to_bytes() == b"new data"

    async def test_infinity_max_age(self, cached_store: CacheStore) -> None:
        """Test that 'infinity' max_age means cache never expires."""
        test_data = CPUBuffer.from_bytes(b"eternal data")
        await cached_store.set("eternal_key", test_data)

        # Should always be fresh
        assert cached_store._is_key_fresh("eternal_key")

        # Even after time passes
        await asyncio.sleep(0.1)
        assert cached_store._is_key_fresh("eternal_key")

    async def test_cache_returns_cached_data_for_performance(
        self, cached_store: CacheStore, source_store: Store
    ) -> None:
        """Test that cache returns cached data for performance, even if not in source."""
        # Put data in cache but not source (simulates orphaned cache entry)
        test_data = CPUBuffer.from_bytes(b"orphaned data")
        await cached_store._cache.set("orphan_key", test_data)
        cached_store._state.key_insert_times["orphan_key"] = time.monotonic()

        # Cache should return data for performance (no source verification)
        result = await cached_store.get("orphan_key", default_buffer_prototype())
        assert result is not None
        assert result.to_bytes() == b"orphaned data"

        # Cache entry should remain (performance optimization)
        assert await cached_store._cache.exists("orphan_key")
        assert "orphan_key" in cached_store._state.key_insert_times

    async def test_cache_coherency_through_expiration(self) -> None:
        """Test that cache coherency is managed through cache expiration, not source verification."""
        source_store = MemoryStore()
        cache_store = MemoryStore()
        cached_store = CacheStore(
            source_store,
            cache_store=cache_store,
            max_age_seconds=1,  # Short expiration for coherency
        )

        # Add data to both stores
        test_data = CPUBuffer.from_bytes(b"original data")
        await cached_store.set("coherency_key", test_data)

        # Remove from source (simulating external deletion)
        await source_store.delete("coherency_key")

        # Cache should still return cached data (performance optimization)
        result = await cached_store.get("coherency_key", default_buffer_prototype())
        assert result is not None
        assert result.to_bytes() == b"original data"

        # Wait for cache expiration
        await asyncio.sleep(1.1)

        # Now stale cache should be refreshed from source
        result = await cached_store.get("coherency_key", default_buffer_prototype())
        assert result is None  # Key no longer exists in source

    async def test_cache_info(self, cached_store: CacheStore) -> None:
        """Test cache_info method returns correct information."""
        # Test initial state
        info = cached_store.cache_info()

        # Check all expected keys are present
        expected_keys = {
            "cache_store_type",
            "max_age_seconds",
            "max_size",
            "current_size",
            "cache_set_data",
            "tracked_keys",
            "cached_keys",
        }
        assert set(info.keys()) == expected_keys

        # Check initial values
        assert info["cache_store_type"] == "MemoryStore"
        assert info["max_age_seconds"] == "infinity"
        assert info["max_size"] is None  # Default unlimited
        assert info["current_size"] == 0
        assert info["cache_set_data"] is True
        assert info["tracked_keys"] == 0
        assert info["cached_keys"] == 0

        # Add some data and verify tracking
        test_data = CPUBuffer.from_bytes(b"test data for cache info")
        await cached_store.set("info_test_key", test_data)

        # Check updated info
        updated_info = cached_store.cache_info()
        assert updated_info["tracked_keys"] == 1
        assert updated_info["cached_keys"] == 1
        assert updated_info["current_size"] > 0  # Should have some size now

    async def test_cache_info_with_max_size(self) -> None:
        """Test cache_info with max_size configuration."""
        source_store = MemoryStore()
        cache_store = MemoryStore()

        # Create cache with specific max_size and max_age
        cached_store = CacheStore(
            source_store,
            cache_store=cache_store,
            max_size=1024,
            max_age_seconds=300,
        )

        info = cached_store.cache_info()
        assert info["max_size"] == 1024
        assert info["max_age_seconds"] == 300
        assert info["current_size"] == 0

    async def test_clear_cache(self, cached_store: CacheStore) -> None:
        """Test clear_cache method clears all cache data and tracking."""
        # Add some test data
        test_data1 = CPUBuffer.from_bytes(b"test data 1")
        test_data2 = CPUBuffer.from_bytes(b"test data 2")

        await cached_store.set("clear_test_1", test_data1)
        await cached_store.set("clear_test_2", test_data2)

        # Verify data is cached
        info_before = cached_store.cache_info()
        assert info_before["tracked_keys"] == 2
        assert info_before["cached_keys"] == 2
        assert info_before["current_size"] > 0

        # Verify data exists in cache
        assert await cached_store._cache.exists("clear_test_1")
        assert await cached_store._cache.exists("clear_test_2")

        # Clear the cache
        await cached_store.clear_cache()

        # Verify cache is cleared
        info_after = cached_store.cache_info()
        assert info_after["tracked_keys"] == 0
        assert info_after["cached_keys"] == 0
        assert info_after["current_size"] == 0

        # Verify data is removed from cache store (if it supports clear)
        if hasattr(cached_store._cache, "clear"):
            # If cache store supports clear, all data should be gone
            assert not await cached_store._cache.exists("clear_test_1")
            assert not await cached_store._cache.exists("clear_test_2")

        # Verify data still exists in source store
        assert await cached_store._store.exists("clear_test_1")
        assert await cached_store._store.exists("clear_test_2")

    async def test_max_age_infinity(self) -> None:
        """Test cache with infinite max age."""
        source_store = MemoryStore()
        cache_store = MemoryStore()
        cached_store = CacheStore(source_store, cache_store=cache_store, max_age_seconds="infinity")

        # Add data and verify it never expires
        test_data = CPUBuffer.from_bytes(b"test data")
        await cached_store.set("test_key", test_data)

        # Even after time passes, key should be fresh
        assert cached_store._is_key_fresh("test_key")

    async def test_max_age_numeric(self) -> None:
        """Test cache with numeric max age."""
        source_store = MemoryStore()
        cache_store = MemoryStore()
        cached_store = CacheStore(
            source_store,
            cache_store=cache_store,
            max_age_seconds=1,  # 1 second
        )

        # Add data
        test_data = CPUBuffer.from_bytes(b"test data")
        await cached_store.set("test_key", test_data)

        # Key should be fresh initially
        assert cached_store._is_key_fresh("test_key")

        # Manually set old timestamp to test expiration
        cached_store._state.key_insert_times["test_key"] = time.monotonic() - 2  # 2 seconds ago

        # Key should now be stale
        assert not cached_store._is_key_fresh("test_key")

    async def test_cache_set_data_disabled(self) -> None:
        """Test cache behavior when cache_set_data is False."""
        source_store = MemoryStore()
        cache_store = MemoryStore()
        cached_store = CacheStore(source_store, cache_store=cache_store, cache_set_data=False)

        # Set data
        test_data = CPUBuffer.from_bytes(b"test data")
        await cached_store.set("test_key", test_data)

        # Data should be in source but not in cache
        assert await source_store.exists("test_key")
        assert not await cache_store.exists("test_key")

        # Cache info should show no cached data
        info = cached_store.cache_info()
        assert info["cache_set_data"] is False
        assert info["cached_keys"] == 0

    async def test_eviction_with_max_size(self) -> None:
        """Test LRU eviction when max_size is exceeded."""
        source_store = MemoryStore()
        cache_store = MemoryStore()
        cached_store = CacheStore(
            source_store,
            cache_store=cache_store,
            max_size=100,  # Small cache size
        )

        # Add data that exceeds cache size
        small_data = CPUBuffer.from_bytes(b"a" * 40)  # 40 bytes
        medium_data = CPUBuffer.from_bytes(b"b" * 40)  # 40 bytes
        large_data = CPUBuffer.from_bytes(b"c" * 40)  # 40 bytes (would exceed 100 byte limit)

        # Set first two items
        await cached_store.set("key1", small_data)
        await cached_store.set("key2", medium_data)

        # Cache should have 2 items
        info = cached_store.cache_info()
        assert info["cached_keys"] == 2
        assert info["current_size"] == 80

        # Add third item - should trigger eviction of first item
        await cached_store.set("key3", large_data)

        # Cache should still have items but first one may be evicted
        info = cached_store.cache_info()
        assert info["current_size"] <= 100

    async def test_value_exceeds_max_size(self) -> None:
        """Test behavior when a single value exceeds max_size."""
        source_store = MemoryStore()
        cache_store = MemoryStore()
        cached_store = CacheStore(
            source_store,
            cache_store=cache_store,
            max_size=50,  # Small cache size
        )

        # Try to cache data larger than max_size
        large_data = CPUBuffer.from_bytes(b"x" * 100)  # 100 bytes > 50 byte limit
        await cached_store.set("large_key", large_data)

        # Data should be in source but not cached
        assert await source_store.exists("large_key")
        info = cached_store.cache_info()
        assert info["cached_keys"] == 0
        assert info["current_size"] == 0

    async def test_get_nonexistent_key(self) -> None:
        """Test getting a key that doesn't exist in either store."""
        source_store = MemoryStore()
        cache_store = MemoryStore()
        cached_store = CacheStore(source_store, cache_store=cache_store)

        # Try to get nonexistent key
        result = await cached_store.get("nonexistent", default_buffer_prototype())
        assert result is None

        # Should not create any cache entries
        info = cached_store.cache_info()
        assert info["cached_keys"] == 0

    async def test_delete_both_stores(self) -> None:
        """Test that delete removes from both source and cache stores."""
        source_store = MemoryStore()
        cache_store = MemoryStore()
        cached_store = CacheStore(source_store, cache_store=cache_store)

        # Add data
        test_data = CPUBuffer.from_bytes(b"test data")
        await cached_store.set("test_key", test_data)

        # Verify it's in both stores
        assert await source_store.exists("test_key")
        assert await cache_store.exists("test_key")

        # Delete
        await cached_store.delete("test_key")

        # Verify it's removed from both
        assert not await source_store.exists("test_key")
        assert not await cache_store.exists("test_key")

        # Verify tracking is updated
        info = cached_store.cache_info()
        assert info["cached_keys"] == 0

    async def test_invalid_max_age_seconds(self) -> None:
        """Test that invalid max_age_seconds values raise ValueError."""
        source_store = MemoryStore()
        cache_store = MemoryStore()

        with pytest.raises(ValueError, match="max_age_seconds string value must be 'infinity'"):
            CacheStore(source_store, cache_store=cache_store, max_age_seconds="invalid")

    async def test_unlimited_cache_size(self) -> None:
        """Test behavior when max_size is None (unlimited)."""
        source_store = MemoryStore()
        cache_store = MemoryStore()
        cached_store = CacheStore(
            source_store,
            cache_store=cache_store,
            max_size=None,  # Unlimited cache
        )

        # Add large amounts of data
        for i in range(10):
            large_data = CPUBuffer.from_bytes(b"x" * 1000)  # 1KB each
            await cached_store.set(f"large_key_{i}", large_data)

        # All should be cached since there's no size limit
        info = cached_store.cache_info()
        assert info["cached_keys"] == 10
        assert info["current_size"] == 10000  # 10 * 1000 bytes

    async def test_evict_key_exception_handling(self) -> None:
        """Test exception handling in _evict_key method."""
        source_store = MemoryStore()
        cache_store = MemoryStore()
        cached_store = CacheStore(source_store, cache_store=cache_store, max_size=100)

        # Add some data
        test_data = CPUBuffer.from_bytes(b"test data")
        await cached_store.set("test_key", test_data)

        # Manually corrupt the tracking to trigger exception
        # Remove from one structure but not others to create inconsistency
        del cached_store._state.cache_order["test_key"]

        # Try to evict - should handle the KeyError gracefully
        await cached_store._evict_key("test_key")

        # Should still work and not crash
        info = cached_store.cache_info()
        assert isinstance(info, dict)

    async def test_get_no_cache_delete_tracking(self) -> None:
        """Test _get_no_cache when key doesn't exist and needs cleanup."""
        source_store = MemoryStore()
        cache_store = MemoryStore()
        cached_store = CacheStore(source_store, cache_store=cache_store)

        # First, add key to cache tracking but not to source
        test_data = CPUBuffer.from_bytes(b"test data")
        async with cached_store._state.lock:
            await cached_store._install_entry("phantom_key", test_data)

        # Verify it's in tracking
        assert "phantom_key" in cached_store._state.cache_order
        assert "phantom_key" in cached_store._state.key_insert_times

        # Now try to get it - since it's not in source, should clean up tracking
        result = await cached_store._get_no_cache("phantom_key", default_buffer_prototype())
        assert result is None

        # Should have cleaned up tracking
        assert "phantom_key" not in cached_store._state.cache_order
        assert "phantom_key" not in cached_store._state.key_insert_times

    async def test_accommodate_value_no_max_size(self) -> None:
        """Test _accommodate_value early return when max_size is None."""
        source_store = MemoryStore()
        cache_store = MemoryStore()
        cached_store = CacheStore(
            source_store,
            cache_store=cache_store,
            max_size=None,  # No size limit
        )

        # This should return early without doing anything
        await cached_store._accommodate_value(1000000)  # Large value

        # Should not affect anything since max_size is None
        info = cached_store.cache_info()
        assert info["current_size"] == 0

    async def test_concurrent_set_operations(self) -> None:
        """Test that concurrent set operations don't corrupt cache size tracking."""
        source_store = MemoryStore()
        cache_store = MemoryStore()
        cached_store = CacheStore(source_store, cache_store=cache_store, max_size=1000)

        # Create 10 concurrent set operations
        async def set_data(key: str) -> None:
            data = CPUBuffer.from_bytes(b"x" * 50)
            await cached_store.set(key, data)

        # Run concurrently
        await asyncio.gather(*[set_data(f"key_{i}") for i in range(10)])

        info = cached_store.cache_info()
        # Expected: 10 keys * 50 bytes = 500 bytes
        assert info["cached_keys"] == 10
        assert info["current_size"] == 500  # WOULD FAIL due to race condition

    async def test_concurrent_eviction_race(self) -> None:
        """Test concurrent evictions don't corrupt size tracking."""
        source_store = MemoryStore()
        cache_store = MemoryStore()
        cached_store = CacheStore(source_store, cache_store=cache_store, max_size=200)

        # Fill cache to near capacity
        data = CPUBuffer.from_bytes(b"x" * 80)
        await cached_store.set("key1", data)
        await cached_store.set("key2", data)

        # Now trigger two concurrent sets that both need to evict
        async def set_large(key: str) -> None:
            large_data = CPUBuffer.from_bytes(b"y" * 100)
            await cached_store.set(key, large_data)

        await asyncio.gather(set_large("key3"), set_large("key4"))

        info = cached_store.cache_info()
        # Size should be consistent with tracked keys
        assert info["current_size"] <= 200  # Might pass
        # But verify actual cache store size matches tracking
        total_size = sum(
            cached_store._state.key_sizes.get(k, 0) for k in cached_store._state.cache_order
        )
        assert total_size == info["current_size"]  # WOULD FAIL

    async def test_concurrent_get_and_evict(self) -> None:
        """Test get operations during eviction don't cause corruption."""
        source_store = MemoryStore()
        cache_store = MemoryStore()
        cached_store = CacheStore(source_store, cache_store=cache_store, max_size=100)

        # Setup
        data = CPUBuffer.from_bytes(b"x" * 40)
        await cached_store.set("key1", data)
        await cached_store.set("key2", data)

        # Concurrent: read key1 while adding key3 (triggers eviction)
        async def read_key() -> None:
            for _ in range(100):
                await cached_store.get("key1", default_buffer_prototype())

        async def write_key() -> None:
            for i in range(10):
                new_data = CPUBuffer.from_bytes(b"y" * 40)
                await cached_store.set(f"new_{i}", new_data)

        await asyncio.gather(read_key(), write_key())

        # Verify consistency
        info = cached_store.cache_info()
        assert info["current_size"] <= 100
        assert len(cached_store._state.cache_order) == len(cached_store._state.key_sizes)

    async def test_eviction_actually_deletes_from_cache_store(self) -> None:
        """Test that eviction removes keys from cache_store, not just tracking."""
        source_store = MemoryStore()
        cache_store = MemoryStore()
        cached_store = CacheStore(source_store, cache_store=cache_store, max_size=100)

        # Add data that will be evicted
        data1 = CPUBuffer.from_bytes(b"x" * 60)
        data2 = CPUBuffer.from_bytes(b"y" * 60)

        await cached_store.set("key1", data1)

        # Verify key1 is in cache_store
        assert await cache_store.exists("key1")

        # Add key2, which should evict key1
        await cached_store.set("key2", data2)

        # Check tracking - key1 should be removed
        assert "key1" not in cached_store._state.cache_order
        assert "key1" not in cached_store._state.key_sizes

        # CRITICAL: key1 should also be removed from cache_store
        assert not await cache_store.exists("key1"), (
            "Evicted key still exists in cache_store! _evict_key doesn't actually delete."
        )

        # But key1 should still exist in source store
        assert await source_store.exists("key1")

    async def test_eviction_no_orphaned_keys(self) -> None:
        """Test that eviction doesn't leave orphaned keys in cache_store."""
        source_store = MemoryStore()
        cache_store = MemoryStore()
        cached_store = CacheStore(source_store, cache_store=cache_store, max_size=150)

        # Add multiple keys that will cause evictions
        for i in range(10):
            data = CPUBuffer.from_bytes(b"x" * 60)
            await cached_store.set(f"key_{i}", data)

        # Check tracking
        info = cached_store.cache_info()
        tracked_keys = info["cached_keys"]

        # Count actual keys in cache_store
        actual_keys = 0
        async for _ in cache_store.list():
            actual_keys += 1

        # Cache store should have same number of keys as tracking
        assert actual_keys == tracked_keys, (
            f"Cache store has {actual_keys} keys but tracking shows {tracked_keys}. "
            f"Eviction doesn't delete from cache_store!"
        )

    async def test_size_accounting_with_key_updates(self) -> None:
        """Test that updating the same key replaces size instead of accumulating."""
        source_store = MemoryStore()
        cache_store = MemoryStore()
        cached_store = CacheStore(source_store, cache_store=cache_store, max_size=500)

        # Set initial value
        data1 = CPUBuffer.from_bytes(b"x" * 100)
        await cached_store.set("same_key", data1)

        info1 = cached_store.cache_info()
        assert info1["current_size"] == 100

        # Update with different size
        data2 = CPUBuffer.from_bytes(b"y" * 200)
        await cached_store.set("same_key", data2)

        info2 = cached_store.cache_info()

        # Should be 200, not 300 (update replaces, doesn't accumulate)
        assert info2["current_size"] == 200, (
            f"Expected size 200 but got {info2['current_size']}. "
            "Updating same key should replace, not accumulate."
        )

    async def test_all_tracked_keys_exist_in_cache_store(self) -> None:
        """Test invariant: all keys in tracking should exist in cache_store."""
        source_store = MemoryStore()
        cache_store = MemoryStore()
        cached_store = CacheStore(source_store, cache_store=cache_store, max_size=500)

        # Add some data
        for i in range(5):
            data = CPUBuffer.from_bytes(b"x" * 50)
            await cached_store.set(f"key_{i}", data)

        # Every str key in tracking should exist in cache_store
        # (tuple keys are byte-range entries stored in-memory, not in the Store)
        for entry_key in cached_store._state.cache_order:
            if isinstance(entry_key, str):
                assert await cache_store.exists(entry_key), (
                    f"Key '{entry_key}' is tracked but doesn't exist in cache_store"
                )

        # Every str key in _key_sizes should exist in cache_store
        for entry_key in cached_store._state.key_sizes:
            if isinstance(entry_key, str):
                assert await cache_store.exists(entry_key), (
                    f"Key '{entry_key}' has size tracked but doesn't exist in cache_store"
                )

    # Additional coverage tests for 100% coverage

    async def test_cache_store_requires_delete_support(self) -> None:
        """Test that CacheStore validates cache_store supports deletes."""
        from unittest.mock import MagicMock

        # Create a mock store that doesn't support deletes
        source_store = MemoryStore()
        cache_store = MagicMock()
        cache_store.supports_deletes = False

        with pytest.raises(ValueError, match="does not support deletes"):
            CacheStore(store=source_store, cache_store=cache_store)

    async def test_evict_key_exception_handling_with_real_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Test _evict_key exception handling when deletion fails."""
        source_store = MemoryStore()
        cache_store = MemoryStore()
        cached_store = CacheStore(store=source_store, cache_store=cache_store, max_size=100)

        # Set up a key in tracking
        buffer = CPUBuffer.from_bytes(b"test data")
        await cached_store.set("test_key", buffer)

        # Mock the cache delete to raise an exception
        async def failing_delete(key: str) -> None:
            raise RuntimeError("Simulated cache deletion failure")

        monkeypatch.setattr(cache_store, "delete", failing_delete)

        # Attempt to evict should raise the exception
        with pytest.raises(RuntimeError, match="Simulated cache deletion failure"):
            async with cached_store._state.lock:
                await cached_store._evict_key("test_key")

    async def test_cache_stats_method(self) -> None:
        """Test cache_stats method returns correct statistics."""
        source_store = MemoryStore()
        cache_store = MemoryStore()
        cached_store = CacheStore(store=source_store, cache_store=cache_store, max_size=1000)

        # Initially, stats should be zero
        stats = cached_store.cache_stats()
        assert stats["hits"] == 0
        assert stats["misses"] == 0
        assert stats["evictions"] == 0
        assert stats["total_requests"] == 0
        assert stats["hit_rate"] == 0.0

        # Perform some operations
        buffer = CPUBuffer.from_bytes(b"x" * 100)

        # Write to source store directly to avoid affecting stats
        await source_store.set("key1", buffer)

        # First get is a miss (not in cache yet)
        result1 = await cached_store.get("key1", default_buffer_prototype())
        assert result1 is not None

        # Second get is a hit (now in cache)
        result2 = await cached_store.get("key1", default_buffer_prototype())
        assert result2 is not None

        stats = cached_store.cache_stats()
        assert stats["hits"] == 1
        assert stats["misses"] == 1
        assert stats["total_requests"] == 2
        assert stats["hit_rate"] == 0.5

    async def test_cache_stats_with_evictions(self) -> None:
        """Test cache_stats tracks evictions correctly."""
        source_store = MemoryStore()
        cache_store = MemoryStore()
        cached_store = CacheStore(
            store=source_store,
            cache_store=cache_store,
            max_size=150,  # Small size to force eviction
        )

        # Add items that will trigger eviction
        buffer1 = CPUBuffer.from_bytes(b"x" * 100)
        buffer2 = CPUBuffer.from_bytes(b"y" * 100)

        await cached_store.set("key1", buffer1)
        await cached_store.set("key2", buffer2)  # Should evict key1

        stats = cached_store.cache_stats()
        assert stats["evictions"] == 1

    def test_repr_method(self) -> None:
        """Test __repr__ returns useful string representation."""
        source_store = MemoryStore()
        cache_store = MemoryStore()
        cached_store = CacheStore(
            store=source_store, cache_store=cache_store, max_age_seconds=60, max_size=1024
        )

        repr_str = repr(cached_store)

        # Check that repr contains key information
        assert "CacheStore" in repr_str
        assert "max_age_seconds=60" in repr_str
        assert "max_size=1024" in repr_str
        assert "current_size=0" in repr_str
        assert "cached_keys=0" in repr_str

    async def test_cache_stats_zero_division_protection(self) -> None:
        """Test cache_stats handles zero requests correctly."""
        source_store = MemoryStore()
        cache_store = MemoryStore()
        cached_store = CacheStore(store=source_store, cache_store=cache_store)

        # With no requests, hit_rate should be 0.0 (not NaN or error)
        stats = cached_store.cache_stats()
        assert stats["hit_rate"] == 0.0
        assert stats["total_requests"] == 0

    async def test_byte_range_does_not_corrupt_cache(self) -> None:
        """Test that fetching a byte range does not store partial data under the full key.

        Reproduces https://github.com/zarr-developers/zarr-python/issues/3690:
        when a byte-range read populates the cache, subsequent reads of different
        ranges (or the full key) return wrong data.
        """
        source_store = MemoryStore()
        cache_store = MemoryStore()
        cached_store = CacheStore(store=source_store, cache_store=cache_store)

        full_data = b"bar baz"
        await source_store.set("foo", CPUBuffer.from_bytes(full_data))

        proto = default_buffer_prototype()

        # First read: byte range [0, 3) -> b"bar"
        bar = await cached_store.get("foo", proto, byte_range=RangeByteRequest(0, 3))
        assert bar is not None
        assert bar.to_bytes() == b"bar"

        # Second read: different byte range [4, 7) -> b"baz"
        baz = await cached_store.get("foo", proto, byte_range=RangeByteRequest(4, 7))
        assert baz is not None
        assert baz.to_bytes() == b"baz"

        # Third read: full key -> full data
        full = await cached_store.get("foo", proto)
        assert full is not None
        assert full.to_bytes() == full_data

    async def test_full_read_then_byte_range(self) -> None:
        """Test that a cached full read correctly serves subsequent byte-range requests."""
        source_store = MemoryStore()
        cache_store = MemoryStore()
        cached_store = CacheStore(store=source_store, cache_store=cache_store)

        full_data = b"hello world"
        await source_store.set("key", CPUBuffer.from_bytes(full_data))

        proto = default_buffer_prototype()

        # Full read populates cache
        full = await cached_store.get("key", proto)
        assert full is not None
        assert full.to_bytes() == full_data

        # Byte-range reads should return the correct slices
        part = await cached_store.get("key", proto, byte_range=RangeByteRequest(0, 5))
        assert part is not None
        assert part.to_bytes() == b"hello"

        part2 = await cached_store.get("key", proto, byte_range=RangeByteRequest(6, 11))
        assert part2 is not None
        assert part2.to_bytes() == b"world"

        suffix = await cached_store.get("key", proto, byte_range=SuffixByteRequest(5))
        assert suffix is not None
        assert suffix.to_bytes() == b"world"

    async def test_byte_range_set_then_read(self) -> None:
        """Test that data written via set() can be read back with byte ranges."""
        source_store = MemoryStore()
        cache_store = MemoryStore()
        cached_store = CacheStore(store=source_store, cache_store=cache_store)

        full_data = b"abcdefghij"
        await cached_store.set("key", CPUBuffer.from_bytes(full_data))

        proto = default_buffer_prototype()

        # Byte-range reads from the cached data
        mid = await cached_store.get("key", proto, byte_range=RangeByteRequest(3, 7))
        assert mid is not None
        assert mid.to_bytes() == b"defg"

        # Full read should still work
        full = await cached_store.get("key", proto)
        assert full is not None
        assert full.to_bytes() == full_data

    async def test_set_invalidates_cached_byte_ranges(self) -> None:
        """Test that set() invalidates previously cached byte-range entries."""
        source_store = MemoryStore()
        cache_store = MemoryStore()
        cached_store = CacheStore(store=source_store, cache_store=cache_store)

        proto = default_buffer_prototype()

        # Populate source and cache some byte ranges
        await source_store.set("key", CPUBuffer.from_bytes(b"old data!!"))
        r1 = await cached_store.get("key", proto, byte_range=RangeByteRequest(0, 3))
        assert r1 is not None
        assert r1.to_bytes() == b"old"

        # Byte-range entry should be in range_cache
        assert ("key", RangeByteRequest(0, 3)) in cached_store._state.cache_order

        # Overwrite via set() — range entries must be invalidated
        await cached_store.set("key", CPUBuffer.from_bytes(b"NEW DATA!!"))

        # The old range entry should be gone from tracking and range_cache
        assert ("key", RangeByteRequest(0, 3)) not in cached_store._state.cache_order
        assert "key" not in cached_store._state.range_cache

        # A fresh byte-range read should return the new data
        r2 = await cached_store.get("key", proto, byte_range=RangeByteRequest(0, 3))
        assert r2 is not None
        assert r2.to_bytes() == b"NEW"

    async def test_delete_invalidates_cached_byte_ranges(self) -> None:
        """Test that delete() removes previously cached byte-range entries."""
        source_store = MemoryStore()
        cache_store = MemoryStore()
        cached_store = CacheStore(store=source_store, cache_store=cache_store)

        proto = default_buffer_prototype()

        # Populate and cache a byte range
        await source_store.set("key", CPUBuffer.from_bytes(b"hello world"))
        r = await cached_store.get("key", proto, byte_range=RangeByteRequest(0, 5))
        assert r is not None
        assert r.to_bytes() == b"hello"

        assert ("key", RangeByteRequest(0, 5)) in cached_store._state.cache_order

        # Delete the key — range entries must be cleaned up
        await cached_store.delete("key")

        assert ("key", RangeByteRequest(0, 5)) not in cached_store._state.cache_order
        assert "key" not in cached_store._state.range_cache

        # Key is gone from source
        result = await cached_store.get("key", proto)
        assert result is None


@pytest.mark.parametrize("zarr_format", [2, 3])
def test_deleted_cached_array_cannot_be_reopened(zarr_format: Literal[2, 3]) -> None:
    source = MemoryStore()
    cached = CacheStore(source, cache_store=MemoryStore())
    group = zarr.group(store=cached, zarr_format=zarr_format)
    group.create_array("data", data=np.array([10, 20, 30], dtype="i4"))
    array = group["data"]
    assert isinstance(array, zarr.Array)
    np.testing.assert_array_equal(array[:], [10, 20, 30])

    del group["data"]

    assert list(group.keys()) == []
    with pytest.raises(KeyError):
        group["data"]


def test_cache_store_opts_out_of_sync_io() -> None:
    """`CacheStore` must not advertise sync IO capability.

    Its caching logic lives only in the async `get`/`set`/`delete` overrides,
    while the inherited `WrapperStore` sync methods delegate straight to the
    source store. If the fused codec pipeline took the sync fast path, writes
    and deletes would bypass the cache and later async reads would serve stale
    entries. The opt-out forces sync-capable consumers onto the async path,
    which keeps the cache coherent.
    """
    from zarr.abc.store import _store_supports_sync_io
    from zarr.storage import MemoryStore

    cached = CacheStore(MemoryStore(), cache_store=MemoryStore())
    assert _store_supports_sync_io(cached) is False


async def test_cache_coherent_after_fused_pipeline_write() -> None:
    """Writing through the fused pipeline must not leave stale cache entries."""
    import numpy as np

    import zarr
    from zarr.core.config import config as zarr_config
    from zarr.storage import MemoryStore

    source = MemoryStore()
    cached = CacheStore(source, cache_store=MemoryStore())
    with zarr_config.set({"codec_pipeline.path": "zarr.core.codec_pipeline.FusedCodecPipeline"}):
        arr = zarr.create_array(cached, shape=(8,), chunks=(8,), dtype="int32", fill_value=0)
        arr[:] = np.arange(8, dtype="int32")
        np.testing.assert_array_equal(arr[:], np.arange(8))
        # Overwrite, then read back through the same cached handle: the read
        # must observe the overwrite, not a cached copy of the first write.
        arr[:] = np.arange(100, 108, dtype="int32")
        np.testing.assert_array_equal(arr[:], np.arange(100, 108))


# `WrapperStore` and `Store` methods that `CacheStore` may inherit unchanged: they read from the
# source store (correct, if uncached), read through `get`, or manage the wrapper's lifecycle, so
# they cannot leave the cache stale. Every other method writes or deletes, and `CacheStore` must
# override it.
_WRAPPER_METHODS_SAFE_TO_INHERIT = {
    "__enter__",
    "__eq__",
    "__exit__",
    "__init__",
    "__repr__",
    "__str__",
    "_check_writable",
    "_ensure_open",
    "_get_many",
    "_is_open",
    "_open",
    "close",
    "exists",
    "get_partial_values",
    "get_ranges",
    "get_ranges_sync",
    "get_sync",
    "getsize",
    "getsize_prefix",
    "is_empty",
    "list",
    "list_dir",
    "list_prefix",
    "open",
    "read_only",
    "supports_consolidated_metadata",
    "supports_deletes",
    "supports_listing",
    "supports_partial_writes",
    "supports_writes",
}


def test_cache_store_overrides_every_wrapper_store_mutator() -> None:
    """
    Every `WrapperStore` method that writes or deletes forwards straight to the source store,
    around the cache, unless `CacheStore` overrides it. A method added to `WrapperStore` or
    `Store` fails this test until it is classified as safe to inherit or overridden by
    `CacheStore`.
    """
    wrapper_methods = {
        name
        for klass in (WrapperStore, Store)
        for name, attr in vars(klass).items()
        if isinstance(attr, FunctionType | property | classmethod | staticmethod)
    }
    inherited = wrapper_methods - set(vars(CacheStore))
    assert inherited <= _WRAPPER_METHODS_SAFE_TO_INHERIT, (
        inherited - _WRAPPER_METHODS_SAFE_TO_INHERIT
    )


@pytest.mark.parametrize("byte_range", [None, RangeByteRequest(0, 3)])
async def test_set_many_invalidates_cache(byte_range: RangeByteRequest | None) -> None:
    """`_set_many` writes through `set`, so a cached value is replaced, not served stale."""
    source = MemoryStore()
    cached = CacheStore(source, cache_store=MemoryStore())
    proto = default_buffer_prototype()
    await cached.set("k", CPUBuffer.from_bytes(b"old-value"))
    assert await cached.get("k", proto, byte_range) is not None

    await cached._set_many([("k", CPUBuffer.from_bytes(b"new-value"))])

    result = await cached.get("k", proto, byte_range)
    assert result is not None
    assert result.to_bytes() == (b"new-value" if byte_range is None else b"new")


@pytest.mark.parametrize("byte_range", [None, RangeByteRequest(0, 3)])
async def test_set_if_not_exists_invalidates_cache(byte_range: RangeByteRequest | None) -> None:
    """
    `set_if_not_exists` drops the cached entries for its key, so a write to an absent source key
    is not hidden by an entry the cache already holds, such as one a persistent cache kept from
    an earlier session after the source changed.
    """
    source = MemoryStore()
    cache = MemoryStore()
    cached = CacheStore(source, cache_store=cache)
    proto = default_buffer_prototype()
    await cached.set("k", CPUBuffer.from_bytes(b"old-value"))
    assert await cached.get("k", proto, byte_range) is not None
    await source.delete("k")  # the source changes behind the cache

    await cached.set_if_not_exists("k", CPUBuffer.from_bytes(b"new-value"))

    result = await cached.get("k", proto, byte_range)
    assert result is not None
    assert result.to_bytes() == (b"new-value" if byte_range is None else b"new")
    # An existing source key is left alone; the read is a miss that fetches the source's value.
    await cached.set_if_not_exists("k", CPUBuffer.from_bytes(b"ignored"))
    result = await cached.get("k", proto)
    assert result is not None
    assert result.to_bytes() == b"new-value"


def test_set_sync_raises() -> None:
    """A synchronous write would change the source behind the cache, so it is refused."""
    source = MemoryStore()
    cached = CacheStore(source, cache_store=MemoryStore())
    with pytest.raises(TypeError, match="^CacheStore does not support synchronous set\\.$"):
        cached.set_sync("k", CPUBuffer.from_bytes(b"value"))
    assert "k" not in source._store_dict


def test_delete_sync_raises() -> None:
    """A synchronous delete would leave the deleted value in the cache, so it is refused."""
    source = MemoryStore()
    source.set_sync("k", CPUBuffer.from_bytes(b"value"))
    cached = CacheStore(source, cache_store=MemoryStore())
    with pytest.raises(TypeError, match="^CacheStore does not support synchronous delete\\.$"):
        cached.delete_sync("k")
    assert "k" in source._store_dict


def _assert_size_accounting(cached: CacheStore) -> None:
    """The cache's size budget counts exactly the entries it tracks."""
    assert cached.cache_info()["current_size"] == sum(cached._state.key_sizes.values())
    assert set(cached._state.key_sizes) == set(cached._state.cache_order)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda cached: cached.delete("k"),
        lambda cached: cached.set("k", CPUBuffer.from_bytes(b"replaced")),
        lambda cached: cached.set_if_not_exists("k", CPUBuffer.from_bytes(b"ignored")),
        lambda cached: cached._set_many([("k", CPUBuffer.from_bytes(b"replaced"))]),
        lambda cached: cached.delete_dir(""),
        lambda cached: cached.clear(),
    ],
    ids=["delete", "set", "set_if_not_exists", "_set_many", "delete_dir", "clear"],
)
@pytest.mark.parametrize("cache_set_data", [True, False])
async def test_mutators_keep_size_accounting(
    mutate: Callable[[CacheStore], Awaitable[None]], cache_set_data: bool
) -> None:
    """
    Every mutator releases the size of each entry it drops, so `current_size` never counts
    entries that are gone; a leak would shrink the usable budget until the cache holds nothing.
    """
    source = MemoryStore()
    cached = CacheStore(
        source, cache_store=MemoryStore(), max_size=1000, cache_set_data=cache_set_data
    )
    proto = default_buffer_prototype()
    await cached.set("k", CPUBuffer.from_bytes(b"value-of-k"))
    await cached.set("other", CPUBuffer.from_bytes(b"other-value"))
    for byte_range in [None, RangeByteRequest(0, 3)]:
        await cached.get("k", proto, byte_range)
        await cached.get("other", proto, byte_range)
    _assert_size_accounting(cached)

    await mutate(cached)

    _assert_size_accounting(cached)
    for key in ["k", "other"]:
        for byte_range in [None, RangeByteRequest(0, 3)]:
            await cached.get(key, proto, byte_range)
            _assert_size_accounting(cached)


async def test_array_creation_keeps_size_accounting() -> None:
    """
    Creating arrays in a cached group writes the group's metadata with `set_if_not_exists`
    each time; the cache's size budget must stay equal to what it tracks.
    """
    cached = CacheStore(MemoryStore(), cache_store=MemoryStore(), max_size=3000)
    group = zarr.create_group(store=cached)
    for i in range(20):
        group.create_array(f"a{i}", shape=(4,), dtype="i4")
        zarr.open_group(store=cached, mode="r")
    _assert_size_accounting(cached)
    assert len(cached._state.cache_order) > 1


async def test_replacing_an_entry_under_size_pressure_keeps_it_cached() -> None:
    """
    Replacing a tracked value releases the old entry before making room, so eviction neither
    releases its size twice nor deletes the new value from the cache store.
    """
    cache = MemoryStore()
    cached = CacheStore(MemoryStore(), cache_store=cache, max_size=10)
    await cached.set("a", CPUBuffer.from_bytes(b"aaaaa"))
    await cached.set("b", CPUBuffer.from_bytes(b"bbbbb"))

    await cached.set("a", CPUBuffer.from_bytes(b"AAAAAAAA"))

    _assert_size_accounting(cached)
    assert list(cached._state.cache_order) == ["a"]
    stored = await cache.get("a", default_buffer_prototype())
    assert stored is not None
    assert stored.to_bytes() == b"AAAAAAAA"


class _SuspendingDeleteStore(MemoryStore):
    """A cache store whose `delete` yields to the event loop, as any I/O-backed store does."""

    async def delete(self, key: str) -> None:
        await asyncio.sleep(0)
        await super().delete(key)


async def test_concurrent_reads_tolerate_eviction() -> None:
    """
    A cache hit whose entry is evicted by a concurrent miss, while the hit waits for the lock,
    still returns the value instead of raising `KeyError` from the LRU bookkeeping.
    """
    source = MemoryStore()
    for key in ["a", "b", "c"]:
        await source.set(key, CPUBuffer.from_bytes(b"xxxx"))
    cached = CacheStore(source, cache_store=_SuspendingDeleteStore(), max_size=8)
    proto = default_buffer_prototype()
    await cached.get("a", proto)
    await cached.get("b", proto)

    results = await asyncio.gather(cached.get("c", proto), cached.get("a", proto))

    assert [result.to_bytes() for result in results if result is not None] == [b"xxxx", b"xxxx"]
    _assert_size_accounting(cached)


class _PausingReadStore(MemoryStore):
    """A `MemoryStore` whose reads pause after fetching their value, until `resume` is set."""

    def __init__(self) -> None:
        super().__init__()
        self.fetched = asyncio.Event()
        self.resume = asyncio.Event()

    async def get(
        self,
        key: str,
        prototype: BufferPrototype | None = None,
        byte_range: ByteRequest | None = None,
    ) -> Buffer | None:
        result = await super().get(key, prototype, byte_range)
        self.fetched.set()
        await self.resume.wait()
        return result


class _PausingWriteStore(MemoryStore):
    """
    A `MemoryStore` whose writes pause, `"before"` or `"after"` changing the store as `pause`
    says, until `resume` is set.

    Like a store that writes in a thread, a write keeps running when its caller is canceled.
    """

    def __init__(self) -> None:
        super().__init__()
        self.pause: Literal["never", "before", "after"] = "never"
        self.paused = asyncio.Event()
        self.resume = asyncio.Event()

    async def _pause(self, when: Literal["before", "after"]) -> None:
        if self.pause == when:
            self.paused.set()
            await self.resume.wait()

    async def _paused(self, write: Coroutine[Any, Any, None]) -> None:
        await self._pause("before")
        await write
        await self._pause("after")

    async def set(self, key: str, value: Buffer, byte_range: tuple[int, int] | None = None) -> None:
        await asyncio.shield(self._paused(super().set(key, value, byte_range)))

    async def delete(self, key: str) -> None:
        await asyncio.shield(self._paused(super().delete(key)))

    async def clear(self) -> None:
        await asyncio.shield(self._paused(super().clear()))


async def _assert_reads_match_source(cached: CacheStore, key: str) -> None:
    """Every read of `key` through `cached` returns the source's current value."""
    proto = default_buffer_prototype()
    for byte_range in [None, RangeByteRequest(0, 3)]:
        result = await cached.get(key, proto, byte_range)
        expected = await cached._store.get(key, proto, byte_range)
        assert (result is None) == (expected is None)
        if result is not None and expected is not None:
            assert result.to_bytes() == expected.to_bytes()


async def _assert_cache_coherent(cached: CacheStore, *, allow_untracked_data: bool = False) -> None:
    """
    The cache's tracking describes exactly what it holds, and everything it holds equals the
    source's current value. Both stores must be `MemoryStore`s.

    With `allow_untracked_data`, the cache store may also hold data the tracking does not
    describe, as a failed cache-store delete leaves behind; it is never served.
    """
    state = cached._state
    cache = cached._cache
    source = cached._store
    assert isinstance(cache, MemoryStore)
    assert isinstance(source, MemoryStore)
    assert not state.pending, "a finished operation is still registered"
    assert state.current_size == sum(state.key_sizes.values())
    assert set(state.key_sizes) == set(state.cache_order) == set(state.key_insert_times)
    if cached.max_size is not None:
        assert state.current_size <= cached.max_size
    tracked_keys = {key for key in state.key_sizes if isinstance(key, str)}
    assert tracked_keys <= set(cache._store_dict), "tracked keys missing from the cache store"
    if not allow_untracked_data:
        assert set(cache._store_dict) == tracked_keys, "cache store holds untracked data"
    tracked_ranges = {key for key in state.key_sizes if isinstance(key, tuple)}
    assert all(state.range_cache.values()), "empty per-key range dict left behind"
    assert {
        (key, byte_range) for key, ranges in state.range_cache.items() for byte_range in ranges
    } == tracked_ranges
    proto = default_buffer_prototype()
    for entry_key in tracked_keys | tracked_ranges:
        key, byte_range = (entry_key, None) if isinstance(entry_key, str) else entry_key
        held = cache._store_dict[key] if byte_range is None else state.range_cache[key][byte_range]
        expected = await source.get(key, proto, byte_range)
        assert expected is not None, f"{entry_key!r} is cached but absent from the source"
        assert state.key_sizes[entry_key] == len(held)
        assert held.to_bytes() == expected.to_bytes(), f"{entry_key!r} is stale"


_cache_writes = pytest.mark.parametrize(
    "write",
    [
        lambda cached: cached.set("d/k", CPUBuffer.from_bytes(b"new value")),
        lambda cached: cached.delete("d/k"),
        lambda cached: cached.delete_dir("d"),
        lambda cached: cached.clear(),
    ],
    ids=["set", "delete", "delete_dir", "clear"],
)


@_cache_writes
@pytest.mark.parametrize("byte_range", [None, RangeByteRequest(0, 3)])
@pytest.mark.parametrize("cache_set_data", [True, False])
async def test_read_miss_racing_a_write_does_not_cache_the_old_value(
    write: Callable[[CacheStore], Awaitable[None]],
    byte_range: ByteRequest | None,
    cache_set_data: bool,
) -> None:
    """
    A read that fetched a value before a write to the same key completed does not cache that
    value once the write has replaced it.
    """
    source = _PausingReadStore()
    await source.set("d/k", CPUBuffer.from_bytes(b"old value"))
    cached = CacheStore(source, cache_store=MemoryStore(), cache_set_data=cache_set_data)
    read = asyncio.create_task(cached.get("d/k", default_buffer_prototype(), byte_range))
    await source.fetched.wait()

    await write(cached)
    source.resume.set()
    await read

    await _assert_cache_coherent(cached)
    await _assert_reads_match_source(cached, "d/k")
    await _assert_cache_coherent(cached)


async def test_overlapping_writes_leave_the_cache_matching_the_source() -> None:
    """
    When two writes to one key overlap, the cache does not keep the value of the write that
    reached the source first.
    """
    source = _PausingWriteStore()
    cache = MemoryStore()
    cached = CacheStore(source, cache_store=cache)
    source.pause = "after"
    first = asyncio.create_task(cached.set("d/k", CPUBuffer.from_bytes(b"first value")))
    await source.paused.wait()
    source.pause = "never"

    await cached.set("d/k", CPUBuffer.from_bytes(b"second value"))
    source.resume.set()
    await first

    assert (await source.get("d/k", default_buffer_prototype())) is not None
    assert "d/k" not in cache._store_dict or cache._store_dict["d/k"].to_bytes() == b"second value"
    await _assert_cache_coherent(cached)
    await _assert_reads_match_source(cached, "d/k")
    await _assert_cache_coherent(cached)


@_cache_writes
@pytest.mark.parametrize("canceled_while", ["source_call_running", "waiting_for_lock"])
async def test_canceled_write_still_updates_the_cache(
    write: Callable[[CacheStore], Awaitable[None]], canceled_while: str
) -> None:
    """
    Canceling a write's caller, either while the source call is still running or while the
    write waits to update the cache, does not leave the old value cached once the source
    call has landed.
    """
    source = _PausingWriteStore()
    cached = CacheStore(source, cache_store=MemoryStore())
    await cached.set("d/k", CPUBuffer.from_bytes(b"old value"))
    match canceled_while:
        case "source_call_running":
            # The source call keeps running after its caller is canceled, as a thread does,
            # and lands later. A read in between must not leave the old value cached.
            source.pause = "before"
            task = asyncio.ensure_future(write(cached))
            await source.paused.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            await cached.get("d/k", default_buffer_prototype())
            source.resume.set()
            for _ in range(10):
                await asyncio.sleep(0)
        case "waiting_for_lock":
            snapshot = dict(source._store_dict)
            async with cached._state.lock:
                task = asyncio.ensure_future(write(cached))
                for _ in range(10):
                    await asyncio.sleep(0)
                assert source._store_dict != snapshot
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
    # Wait for the shielded cache update, which queued for the lock before this.
    async with cached._state.lock:
        pass

    await _assert_cache_coherent(cached)
    await _assert_reads_match_source(cached, "d/k")
    await _assert_cache_coherent(cached)


async def test_read_settling_ahead_of_a_queued_write_is_replaced_by_it() -> None:
    """
    A read whose cache update is queued for the lock ahead of a write's update to the same key
    does not overwrite the write's update.
    """
    source = MemoryStore()
    await source.set("k", CPUBuffer.from_bytes(b"old value"))
    cached = CacheStore(source, cache_store=MemoryStore())
    async with cached._state.lock:
        read = asyncio.ensure_future(cached.get("k", default_buffer_prototype()))
        for _ in range(10):
            await asyncio.sleep(0)
        write = asyncio.ensure_future(cached.set("k", CPUBuffer.from_bytes(b"new value")))
        for _ in range(10):
            await asyncio.sleep(0)
        assert source._store_dict["k"].to_bytes() == b"new value"
    await asyncio.gather(read, write)

    await _assert_cache_coherent(cached)


async def test_canceled_read_leaves_the_cache_coherent() -> None:
    """A read canceled while waiting to cache its value leaves no trace and no half update."""
    source = MemoryStore()
    await source.set("k", CPUBuffer.from_bytes(b"value"))
    cached = CacheStore(source, cache_store=MemoryStore())
    async with cached._state.lock:
        read = asyncio.ensure_future(cached.get("k", default_buffer_prototype()))
        for _ in range(10):
            await asyncio.sleep(0)
        read.cancel()
        with pytest.raises(asyncio.CancelledError):
            await read
    async with cached._state.lock:
        pass

    await _assert_cache_coherent(cached)


class _FailingCacheStore(MemoryStore):
    """A cache `MemoryStore` whose next `set` or `delete` raises when `fail_next` names it."""

    def __init__(self) -> None:
        super().__init__()
        self.fail_next: str | None = None

    def _maybe_fail(self, method: str) -> None:
        if self.fail_next == method:
            self.fail_next = None
            raise OSError(f"cache {method} failed")

    async def set(self, key: str, value: Buffer, byte_range: tuple[int, int] | None = None) -> None:
        self._maybe_fail("set")
        await super().set(key, value, byte_range)

    async def delete(self, key: str) -> None:
        self._maybe_fail("delete")
        await super().delete(key)


@pytest.mark.parametrize(
    ("write", "failing"),
    [
        (lambda cached: cached.set("k", CPUBuffer.from_bytes(b"new value")), "set"),
        (lambda cached: cached.set("k", CPUBuffer.from_bytes(b"new value")), "delete"),
        (lambda cached: cached.delete("k"), "delete"),
    ],
    ids=["set-cache_set_fails", "set-eviction_fails", "delete-cache_delete_fails"],
)
async def test_cache_store_failure_does_not_leave_the_replaced_value(
    write: Callable[[CacheStore], Awaitable[None]], failing: str
) -> None:
    """
    When the cache store fails while a write updates the cache (writing the new entry,
    evicting another to make room for it, or deleting the old one), the value the write
    replaced is not served afterwards.
    """
    source = MemoryStore()
    cache = _FailingCacheStore()
    cached = CacheStore(source, cache_store=cache, max_size=12)
    await cached.set("other", CPUBuffer.from_bytes(b"other"))
    await cached.set("k", CPUBuffer.from_bytes(b"old"))
    cache.fail_next = failing
    with pytest.raises(OSError, match=f"cache {failing} failed"):
        await write(cached)

    await _assert_cache_coherent(cached, allow_untracked_data=True)
    await _assert_reads_match_source(cached, "k")
    await _assert_reads_match_source(cached, "other")


class _PartlyFailingDeleteStore(_PausingReadStore):
    """
    A `_PausingReadStore` whose deletes, one key at a time, fail after the first
    `succeeding_deletes`, and whose `exists` fails while `exists_fails` is true.
    """

    def __init__(self, *, exists_fails: bool, succeeding_deletes: int = 1) -> None:
        super().__init__()
        self.deletes = 0
        self.exists_fails = exists_fails
        self.succeeding_deletes = succeeding_deletes

    async def exists(self, key: str) -> bool:
        if self.exists_fails:
            raise OSError("source unreachable")
        return await super().exists(key)

    async def delete(self, key: str) -> None:
        self.deletes += 1
        if self.deletes > self.succeeding_deletes:
            raise OSError("source deletion failed")
        await super().delete(key)

    async def clear(self) -> None:
        for key in sorted(self._store_dict):
            await self.delete(key)


_failing_deletions = pytest.mark.parametrize(
    "deletion",
    [lambda cached: cached.delete_dir("d"), lambda cached: cached.clear()],
    ids=["delete_dir", "clear"],
)


@_failing_deletions
@pytest.mark.parametrize("exists_fails", [False, True])
@pytest.mark.parametrize("byte_ranges", [[None, RangeByteRequest(0, 3)], [RangeByteRequest(0, 3)]])
async def test_partly_failed_deletion_drops_deleted_keys(
    deletion: Callable[[CacheStore], Awaitable[None]],
    exists_fails: bool,
    byte_ranges: list[ByteRequest | None],
) -> None:
    """
    A source deletion that raises after deleting some keys leaves none of those keys cached,
    whether as full values or only as byte ranges. It keeps the entries for keys the source
    confirms it still holds, and drops them when the source cannot say.
    """
    source = _PartlyFailingDeleteStore(exists_fails=exists_fails)
    source.resume.set()
    cache = MemoryStore()
    cached = CacheStore(source, cache_store=cache, cache_set_data=False)
    for key in ["d/x", "d/y"]:
        await source.set(key, CPUBuffer.from_bytes(key.encode() * 2))
        for byte_range in byte_ranges:
            await cached.get(key, default_buffer_prototype(), byte_range)
    with pytest.raises(OSError, match="source deletion failed"):
        await deletion(cached)

    source.exists_fails = False
    assert set(source._store_dict) == {"d/y"}
    kept = set() if exists_fails else {"d/y"}
    assert set(cache._store_dict) == (kept if None in byte_ranges else set())
    assert set(cached._state.range_cache) == kept
    await _assert_cache_coherent(cached)
    for key in ["d/x", "d/y"]:
        await _assert_reads_match_source(cached, key)


@_failing_deletions
async def test_cache_store_failure_after_partly_failed_deletion_serves_nothing_deleted(
    deletion: Callable[[CacheStore], Awaitable[None]],
) -> None:
    """
    When dropping the keys a failed source deletion removed fails in the cache store, none of
    those keys is served from the cache afterwards.
    """
    source = _PartlyFailingDeleteStore(exists_fails=False, succeeding_deletes=2)
    source.resume.set()
    cache = _FailingCacheStore()
    cached = CacheStore(source, cache_store=cache)
    for key in ["d/a", "d/b", "d/c"]:
        await cached.set(key, CPUBuffer.from_bytes(key.encode() * 2))
    cache.fail_next = "delete"
    with pytest.raises(OSError, match="cache delete failed"):
        await deletion(cached)

    assert set(source._store_dict) == {"d/c"}
    await _assert_cache_coherent(cached, allow_untracked_data=True)
    for key in ["d/a", "d/b", "d/c"]:
        await _assert_reads_match_source(cached, key)


class _FailingWriteStore(MemoryStore):
    """
    A `MemoryStore` whose writes fail once `resume` is set, and keep running when their caller
    is canceled, as a thread does.
    """

    def __init__(self) -> None:
        super().__init__()
        self.started = asyncio.Event()
        self.resume = asyncio.Event()

    async def _fail_when_resumed(self) -> None:
        self.started.set()
        await self.resume.wait()
        raise OSError("source write failed")

    async def set(self, key: str, value: Buffer, byte_range: tuple[int, int] | None = None) -> None:
        await asyncio.shield(self._fail_when_resumed())


async def test_error_after_the_caller_was_canceled_is_logged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """
    A write that fails after its caller was canceled logs the error, since no caller is left
    to receive it, and leaves nothing behind.
    """
    source = _FailingWriteStore()
    cached = CacheStore(source, cache_store=MemoryStore())
    task = asyncio.ensure_future(cached.set("k", CPUBuffer.from_bytes(b"value")))
    await source.started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert cached._state.orphans

    with caplog.at_level(logging.WARNING, logger="zarr.experimental.cache_store"):
        source.resume.set()
        for _ in range(100):
            if not cached._state.orphans:
                break
            await asyncio.sleep(0)

    assert "failed after its caller was canceled" in caplog.text
    assert not cached._state.orphans
    await _assert_cache_coherent(cached)


@_failing_deletions
@pytest.mark.parametrize("byte_range", [None, RangeByteRequest(0, 3)])
async def test_partly_failed_deletion_supersedes_reads_in_flight(
    deletion: Callable[[CacheStore], Awaitable[None]], byte_range: ByteRequest | None
) -> None:
    """
    A read that fetched a key before a source deletion removed it and then raised does not
    cache the deleted value.
    """
    source = _PartlyFailingDeleteStore(exists_fails=False)
    for key in ["d/x", "d/y"]:
        await source.set(key, CPUBuffer.from_bytes(key.encode() * 2))
    cached = CacheStore(source, cache_store=MemoryStore())
    read = asyncio.create_task(cached.get("d/x", default_buffer_prototype(), byte_range))
    await source.fetched.wait()
    with pytest.raises(OSError, match="source deletion failed"):
        await deletion(cached)
    source.resume.set()
    await read

    assert "d/x" not in source._store_dict
    await _assert_cache_coherent(cached)


@pytest.mark.parametrize("byte_range", [None, RangeByteRequest(0, 3)])
async def test_clear_cache_keeps_reads_in_flight_supersedable(
    byte_range: ByteRequest | None,
) -> None:
    """
    `clear_cache` does not forget a read in flight, so a write that lands after it still keeps
    the read from caching the value it replaced.
    """
    source = _PausingReadStore()
    await source.set("k", CPUBuffer.from_bytes(b"old value"))
    cached = CacheStore(source, cache_store=MemoryStore(), cache_set_data=False)
    read = asyncio.create_task(cached.get("k", default_buffer_prototype(), byte_range))
    await source.fetched.wait()
    await cached.clear_cache()
    await cached.set("k", CPUBuffer.from_bytes(b"new value"))
    source.resume.set()
    await read

    await _assert_cache_coherent(cached)
    await _assert_reads_match_source(cached, "k")


class _FailingReadStore(MemoryStore):
    """A `MemoryStore` whose reads raise."""

    async def get(
        self,
        key: str,
        prototype: BufferPrototype | None = None,
        byte_range: ByteRequest | None = None,
    ) -> Buffer | None:
        raise OSError("source read failed")


@pytest.mark.parametrize("byte_range", [None, RangeByteRequest(0, 3)])
async def test_failed_source_read_leaves_the_cache_unchanged(
    byte_range: ByteRequest | None,
) -> None:
    """A source read that raises caches nothing and leaves no operation registered."""
    cached = CacheStore(_FailingReadStore(), cache_store=MemoryStore())
    with pytest.raises(OSError, match="source read failed"):
        await cached.get("k", default_buffer_prototype(), byte_range)

    await _assert_cache_coherent(cached)
    assert cached.cache_stats()["misses"] == 1


async def test_entries_fill_max_size_exactly() -> None:
    """
    Entries fill the budget up to exactly `max_size`, and a replacement evicts only what it
    must, counting the entry it replaces as free.
    """
    source = MemoryStore()
    cache = MemoryStore()
    cached = CacheStore(source, cache_store=cache, max_size=8)
    await cached.set("a", CPUBuffer.from_bytes(b"aaa"))
    await cached.set("b", CPUBuffer.from_bytes(b"bbbbb"))
    assert set(cache._store_dict) == {"a", "b"}
    await cached.set("b", CPUBuffer.from_bytes(b"BBBBB"))
    assert set(cache._store_dict) == {"a", "b"}
    assert cached.cache_stats()["evictions"] == 0
    await cached.set("c", CPUBuffer.from_bytes(b"cccccccc"))
    assert set(cache._store_dict) == {"c"}
    assert cached.cache_stats()["evictions"] == 2
    await _assert_cache_coherent(cached)


async def test_untracked_cache_store_data_is_not_served() -> None:
    """
    Data a cache store already holds without this `CacheStore` tracking it, such as a
    persistent cache left by an earlier session, is not served: the source may have changed.
    """
    source = MemoryStore()
    cache = MemoryStore()
    await cache.set("k", CPUBuffer.from_bytes(b"earlier value"))
    await source.set("k", CPUBuffer.from_bytes(b"current value"))
    cached = CacheStore(source, cache_store=cache)

    await _assert_reads_match_source(cached, "k")
    await _assert_cache_coherent(cached)


@pytest.mark.parametrize("arrival", ["set", "get", "get_range"])
async def test_values_larger_than_max_size_are_not_cached(arrival: str) -> None:
    """
    A value larger than `max_size` is not written to the cache store, whether it arrives by a
    write or by a read miss. A write of one also drops the entry it replaces.
    """
    source = MemoryStore()
    cache = MemoryStore()
    cached = CacheStore(source, cache_store=cache, max_size=8)
    proto = default_buffer_prototype()
    await cached.set("k", CPUBuffer.from_bytes(b"small"))
    big = CPUBuffer.from_bytes(b"larger than max_size")
    match arrival:
        case "set":
            await cached.set("k", big)
        case "get":
            await cached.clear_cache()
            await source.set("k", big)
            await cached.get("k", proto)
        case "get_range":
            await cached.clear_cache()
            await source.set("k", big)
            await cached.get("k", proto, OffsetByteRequest(0))

    assert cache._store_dict == {}
    assert cached._state.range_cache == {}
    await _assert_cache_coherent(cached)
    result = await cached.get("k", proto)
    assert result is not None
    assert result.to_bytes() == big.to_bytes()


class _YieldingStore(MemoryStore):
    """
    A `MemoryStore` that yields to the event loop around every operation, as I/O-backed stores do.

    How many times it yields is drawn from `schedule`, so concurrent operations interleave in
    varied orders. With `fail_deletes`, deletes fail at random, so `delete_dir` and `clear`
    can fail partway.
    """

    def __init__(
        self,
        store_dict: MutableMapping[str, Buffer] | None = None,
        *,
        read_only: bool = False,
        schedule: random.Random,
        fail_deletes: bool = False,
    ) -> None:
        super().__init__(store_dict, read_only=read_only)
        self.schedule = schedule
        self.fail_deletes = fail_deletes

    def with_read_only(self, read_only: bool = False) -> "_YieldingStore":
        return type(self)(
            self._store_dict,
            read_only=read_only,
            schedule=self.schedule,
            fail_deletes=self.fail_deletes,
        )

    async def _yield(self) -> None:
        for _ in range(self.schedule.randint(0, 3)):
            await asyncio.sleep(0)

    async def get(
        self,
        key: str,
        prototype: BufferPrototype | None = None,
        byte_range: ByteRequest | None = None,
    ) -> Buffer | None:
        await self._yield()
        result = await super().get(key, prototype, byte_range)
        await self._yield()
        return result

    async def set(self, key: str, value: Buffer, byte_range: tuple[int, int] | None = None) -> None:
        await self._yield()
        await super().set(key, value, byte_range)
        await self._yield()

    async def set_if_not_exists(self, key: str, value: Buffer) -> None:
        await self._yield()
        await super().set_if_not_exists(key, value)
        await self._yield()

    async def delete(self, key: str) -> None:
        await self._yield()
        if self.fail_deletes and self.schedule.random() < 0.15:
            raise OSError("injected source delete failure")
        await super().delete(key)
        await self._yield()

    async def clear(self) -> None:
        # Key by key, like a real store's clear: it can fail partway, and it checks read-only.
        for key in sorted(self._store_dict):
            await self.delete(key)

    async def exists(self, key: str) -> bool:
        await self._yield()
        return await super().exists(key)


_SM_KEYS = ("a", "b", "d/x", "d/y", "e/z")
_SM_BYTE_RANGES = (
    None,
    RangeByteRequest(0, 3),
    RangeByteRequest(2, 9),
    OffsetByteRequest(1),
    SuffixByteRequest(4),
)
_SM_WRITES = frozenset({"set", "delete", "set_if_not_exists", "set_many", "delete_dir", "clear"})
_SM_DELETIONS = frozenset({"delete", "delete_dir", "clear"})
_sm_keys = st.sampled_from(_SM_KEYS)
_sm_values = st.binary(max_size=24)
_sm_get = st.tuples(st.just("get"), _sm_keys, st.sampled_from(_SM_BYTE_RANGES))
_sm_set = st.tuples(st.just("set"), _sm_keys, _sm_values)
_sm_delete = st.tuples(st.just("delete"), _sm_keys)
_sm_set_if_not_exists = st.tuples(st.just("set_if_not_exists"), _sm_keys, _sm_values)
_sm_set_many = st.tuples(st.just("set_many"), st.lists(st.tuples(_sm_keys, _sm_values), max_size=3))
_sm_delete_dir = st.tuples(st.just("delete_dir"), st.sampled_from(["", "d", "d/", "e", "a"]))
# Each operation is `(through_read_only_view, (name, *arguments))`. Operations are repeated to
# weight them: reads and writes outnumber the ones that empty the cache, so it fills up.
_sm_operations = st.tuples(
    st.booleans(),
    st.one_of(
        *([_sm_get] * 6),
        *([_sm_set] * 4),
        *([_sm_delete, _sm_set_if_not_exists, _sm_set_many, _sm_delete_dir] * 2),
        st.tuples(st.just("clear")),
        st.tuples(st.just("clear_cache")),
    ),
)


async def _apply_operation(store: CacheStore, operation: tuple[Any, ...]) -> Buffer | None:
    """Run one drawn operation against `store`, returning what a `get` returned."""
    match operation:
        case ("set", key, data):
            await store.set(key, CPUBuffer.from_bytes(data))
        case ("get", key, byte_range):
            return await store.get(key, default_buffer_prototype(), byte_range)
        case ("delete", key):
            await store.delete(key)
        case ("set_if_not_exists", key, data):
            await store.set_if_not_exists(key, CPUBuffer.from_bytes(data))
        case ("set_many", pairs):
            await store._set_many([(key, CPUBuffer.from_bytes(data)) for key, data in pairs])
        case ("delete_dir", prefix):
            await store.delete_dir(prefix)
        case ("clear",):
            await store.clear()
        case ("clear_cache",):
            await store.clear_cache()
    return None


async def _apply_operations(
    machine: "CacheStoreMachine", operations: list[tuple[bool, tuple[Any, ...]]]
) -> list[Buffer | BaseException | None]:
    """
    Run `operations` concurrently, through the read-only view where drawn.

    No task they start may outlive them: it would keep drawing from the finished example's
    `schedule`, and run into the next step.
    """
    before = asyncio.all_tasks()
    results = await asyncio.gather(
        *(
            _apply_operation(machine.read_only if read_only else machine.cached, operation)
            for read_only, operation in operations
        ),
        return_exceptions=True,
    )
    leftover = asyncio.all_tasks() - before
    assert not leftover, f"operations left tasks running: {leftover}"
    return results


class CacheStoreMachine(RuleBasedStateMachine):
    """
    Drive a `CacheStore` through random sequences of reads and writes, some of them concurrent.

    After every step the cache's size and LRU tracking describe exactly what the cache holds,
    and everything the cache holds equals the source's current value.
    """

    @initialize(
        max_size=st.one_of(st.none(), st.integers(0, 48), st.integers(4, 12)),
        cache_set_data=st.booleans(),
        schedule=st.randoms(use_true_random=False),
    )
    def create(self, max_size: int | None, cache_set_data: bool, schedule: random.Random) -> None:
        self.source = _YieldingStore(schedule=schedule, fail_deletes=True)
        self.cache = _YieldingStore(schedule=schedule)
        self.cached = CacheStore(
            self.source, cache_store=self.cache, max_size=max_size, cache_set_data=cache_set_data
        )
        self.read_only = self.cached.with_read_only(True)

    def _check_results(
        self,
        operations: list[tuple[bool, tuple[Any, ...]]],
        results: list[Buffer | BaseException | None],
    ) -> None:
        """
        Only writes through the read-only view may fail, because it is read-only, and
        deletions, because of an injected source failure.
        """
        for (read_only, (name, *_)), result in zip(operations, results, strict=True):
            if isinstance(result, BaseException) and not isinstance(result, Exception):
                # Hypothesis stops an overrunning example from inside the store's `schedule`.
                raise result
            if isinstance(result, ValueError) and read_only and name in _SM_WRITES:
                assert "read-only" in str(result)
            elif isinstance(result, OSError) and name in _SM_DELETIONS:
                assert "injected source delete failure" in str(result)
            elif isinstance(result, BaseException):
                raise result

    @rule(operation=_sm_operations)
    def apply_one(self, operation: tuple[bool, tuple[Any, ...]]) -> None:
        """Run one operation alone; a `get` returns the source's current value."""
        (result,) = sync(_apply_operations(self, [operation]))
        self._check_results([operation], [result])
        read_only, (name, *arguments) = operation
        match name, arguments:
            case "get", [key, byte_range]:
                expected = sync(self.source.get(key, default_buffer_prototype(), byte_range))
                assert isinstance(result, Buffer | None)
                assert (result is None) == (expected is None)
                if result is not None and expected is not None:
                    assert result.to_bytes() == expected.to_bytes()
            case "set_many", [pairs] if not read_only:
                for key, data in dict(pairs).items():
                    assert self.source._store_dict[key].to_bytes() == data

    @rule(operations=st.lists(_sm_operations, min_size=2, max_size=4))
    def apply_concurrently(self, operations: list[tuple[bool, tuple[Any, ...]]]) -> None:
        """Run operations concurrently, so their awaits interleave."""
        self._check_results(operations, sync(_apply_operations(self, operations)))

    @invariant()
    def cache_is_coherent(self) -> None:
        sync(_assert_cache_coherent(self.cached))


TestCacheStoreMachine = CacheStoreMachine.TestCase
