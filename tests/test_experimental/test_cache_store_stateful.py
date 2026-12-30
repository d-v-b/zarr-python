"""
Stateful property test for `CacheStore`.

The machine drives a `CacheStore` through its public reads and writes, and also deletes keys
from the source store directly, which the cache cannot see. It checks two things after every
step: reads agree with a model of the source store, and the cache's size accounting matches
what the cache actually holds.
"""

from __future__ import annotations

import hypothesis.strategies as st
from hypothesis import event, settings
from hypothesis.stateful import (
    RuleBasedStateMachine,
    initialize,
    invariant,
    precondition,
    rule,
    run_state_machine_as_test,
)

from zarr.abc.store import ByteRequest, OffsetByteRequest, RangeByteRequest, SuffixByteRequest
from zarr.core.buffer import default_buffer_prototype
from zarr.core.buffer.cpu import Buffer as CPUBuffer
from zarr.core.sync import sync
from zarr.experimental.cache_store import CacheStore
from zarr.storage import MemoryStore

# A small pool of keys and byte ranges, so the same entry is read, replaced and dropped often.
KEYS = ("a", "b", "g/x", "g/y")
MIN_VALUE_SIZE = 5
MAX_VALUE_SIZE = 12
# Every range lies inside the shortest value.
BYTE_RANGES: tuple[ByteRequest | None, ...] = (
    None,
    RangeByteRequest(0, 3),
    RangeByteRequest(2, 5),
    OffsetByteRequest(1),
    SuffixByteRequest(2),
)

keys = st.sampled_from(KEYS)
values = st.binary(min_size=MIN_VALUE_SIZE, max_size=MAX_VALUE_SIZE)
byte_ranges = st.sampled_from(BYTE_RANGES)


def select_bytes(value: bytes, byte_range: ByteRequest | None) -> bytes:
    """The part of `value` that `byte_range` requests."""
    if byte_range is None:
        return value
    if isinstance(byte_range, RangeByteRequest):
        return value[byte_range.start : byte_range.end]
    if isinstance(byte_range, OffsetByteRequest):
        return value[byte_range.offset :]
    return value[-byte_range.suffix :]


class CacheStoreStateMachine(RuleBasedStateMachine):
    """
    `model` holds what the source store holds. `stale` holds the last value of each key that
    was deleted from the source store behind the cache's back and that no read has yet found
    missing: until then the cache may still serve that value.
    """

    def __init__(self) -> None:
        super().__init__()
        self.model: dict[str, bytes] = {}
        self.stale: dict[str, bytes] = {}
        self.prototype = default_buffer_prototype()

    @initialize(
        # Every value fits in the smallest budget, which holds one entry; the larger budgets
        # hold a few entries and still evict.
        max_size=st.sampled_from([None, MAX_VALUE_SIZE, 2 * MAX_VALUE_SIZE + 3, 60]),
        cache_set_data=st.booleans(),
    )
    def init_store(self, max_size: int | None, cache_set_data: bool) -> None:
        self.source = MemoryStore()
        self.cache = MemoryStore()
        self.cached = CacheStore(
            self.source, cache_store=self.cache, max_size=max_size, cache_set_data=cache_set_data
        )

    def forget(self, key: str) -> None:
        """A write through the cache drops whatever the cache held for `key`."""
        self.stale.pop(key, None)

    @rule(key=keys, value=values)
    def set(self, key: str, value: bytes) -> None:
        sync(self.cached.set(key, CPUBuffer.from_bytes(value)))
        self.model[key] = value
        self.forget(key)

    @rule(key=keys, value=values)
    def set_if_not_exists(self, key: str, value: bytes) -> None:
        sync(self.cached.set_if_not_exists(key, CPUBuffer.from_bytes(value)))
        self.model.setdefault(key, value)
        self.forget(key)

    @rule(items=st.dictionaries(keys, values, max_size=len(KEYS)))
    def set_many(self, items: dict[str, bytes]) -> None:
        sync(self.cached._set_many([(k, CPUBuffer.from_bytes(v)) for k, v in items.items()]))
        self.model.update(items)
        for key in items:
            self.forget(key)

    @rule(key=keys)
    def delete(self, key: str) -> None:
        sync(self.cached.delete(key))
        self.model.pop(key, None)
        self.forget(key)

    @rule(prefix=st.sampled_from(["g", "g", "", None]))
    def delete_many(self, prefix: str | None) -> None:
        """
        Delete a directory, or clear the store when `prefix` is None. One rule covers both, and
        prefers the directory that holds half the keys, so the store is not emptied too often
        for reads to find cached entries.
        """
        if prefix is None:
            sync(self.cached.clear())
        else:
            sync(self.cached.delete_dir(prefix))
        for key in KEYS:
            if not prefix or key.startswith(prefix + "/"):
                self.model.pop(key, None)
                self.forget(key)

    @precondition(lambda self: len(self.model) > 0)
    @rule(data=st.data())
    def delete_from_source(self, data: st.DataObject) -> None:
        """Delete a key from the source store directly; the cache is not told."""
        key = data.draw(st.sampled_from(sorted(self.model)))
        sync(self.source.delete(key))
        self.stale[key] = self.model.pop(key)
        if key in self.cache._store_dict or key in self.cached._state.range_cache:
            event("deleted a cached key from the source")

    @rule(data=st.data())
    def get(self, data: st.DataObject) -> None:
        """
        Read several entries in one step, mostly for keys the source or the cache may hold,
        so a step often re-reads an entry that an earlier read cached.
        """
        known = sorted(self.model) + sorted(self.stale)
        read_keys = st.sampled_from([*KEYS, *known, *known, *known])
        reads = data.draw(st.lists(st.tuples(read_keys, byte_ranges), min_size=1, max_size=8))
        for key, byte_range in reads:
            self.check_read(key, byte_range)

    @rule(key=keys, byte_range=byte_ranges)
    def get_one(self, key: str, byte_range: ByteRequest | None) -> None:
        self.check_read(key, byte_range)

    def check_read(self, key: str, byte_range: ByteRequest | None) -> None:
        result = sync(self.cached.get(key, self.prototype, byte_range))
        observed = None if result is None else result.to_bytes()
        if key in self.model:
            assert observed == select_bytes(self.model[key], byte_range)
        elif key in self.stale:
            if observed is None:
                # The cache has found the key missing, so it may not serve it again.
                event("read found a stale key missing")
                del self.stale[key]
            else:
                event("read served a stale value")
                assert observed == select_bytes(self.stale[key], byte_range)
        else:
            event("read a missing key")
            assert observed is None

    @invariant()
    def check_size_accounting(self) -> None:
        """The size budget counts exactly the tracked entries and stays within `max_size`."""
        state = self.cached._state
        assert state.current_size == sum(state.key_sizes.values())
        assert set(state.key_sizes) == set(state.cache_order)
        assert set(state.key_sizes) == set(state.key_insert_times)
        if self.cached.max_size is not None:
            assert state.current_size <= self.cached.max_size
        if state.evictions > 0:
            event("evicted an entry")

    @invariant()
    def check_tracking_matches_cached_data(self) -> None:
        """Every tracked entry has data of the tracked size, and no data is untracked."""
        state = self.cached._state
        held: dict[object, int] = {key: len(buf) for key, buf in self.cache._store_dict.items()}
        for key, per_key in state.range_cache.items():
            assert len(per_key) > 0
            for byte_range, buf in per_key.items():
                held[(key, byte_range)] = len(buf)
        assert held == state.key_sizes

    @invariant()
    def check_cache_holds_no_wrong_data(self) -> None:
        """Whatever the cache holds for a key is a value the model allows for that key."""
        state = self.cached._state
        for key, buf in self.cache._store_dict.items():
            assert buf.to_bytes() == self.model.get(key, self.stale.get(key))
        for key, per_key in state.range_cache.items():
            value = self.model.get(key, self.stale.get(key))
            assert value is not None
            for byte_range, buf in per_key.items():
                assert buf.to_bytes() == select_bytes(value, byte_range)


def test_cache_store_stateful() -> None:
    run_state_machine_as_test(
        CacheStoreStateMachine, settings=settings(max_examples=200, stateful_step_count=50)
    )
