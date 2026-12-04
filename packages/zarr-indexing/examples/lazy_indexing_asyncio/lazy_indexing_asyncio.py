# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "zarr>=3.1",
#   "zarr-indexing>=0.1",
#   "numpy==2.4.3"
# ]
# ///
#

"""
Plan reads with zarr_indexing.LazyArray, and perform them with asyncio
"""

from __future__ import annotations

import asyncio
from typing import Any

import numpy as np
import zarr
import zarr.api.asynchronous
from zarr.storage import MemoryStore, WrapperStore

from zarr_indexing import (
    BasicSelection,
    IndexDomain,
    IndexTransform,
    LazyArray,
    NoBasicSelectionError,
    Partition,
    ReadContext,
    numpy_reader,
)


class CountingStore(WrapperStore[MemoryStore]):
    """A store that counts how many chunks are read from it."""

    reads = 0

    async def get(self, key: str, prototype: Any, byte_range: Any = None) -> Any:
        if key.startswith("c/"):  # a chunk of the array at the root of the store
            self.reads += 1
        return await self._store.get(key, prototype, byte_range)


class RefuseReads:
    """A reader that fails if anything reads through the wrapper, which here only plans."""

    def read_into(self, source: Any, context: ReadContext, out: Any, /) -> None:
        raise AssertionError("the example read through the wrapper")


def make_source(store: CountingStore) -> zarr.Array:
    """Create a chunked Zarr array, whose data the async handle reads from the same store."""
    array = zarr.create_array(store=store, shape=(40, 30), chunks=(10, 10), dtype="i4")
    array[:] = np.arange(40 * 30).reshape(40, 30)
    return array


# --- Read a view, one request per part ---------------------------------------------------


def zarr_selection(part: Partition) -> BasicSelection | None:
    """The part's read as a selection that `AsyncArray.getitem` accepts, or `None`.

    `source_selection` refuses a part that no basic selection reads, such as a query's
    gather. Zarr accepts integers and positive-step slices, but not NumPy's newaxis (`None`)
    or a negative step, which `source_selection` may contain.
    """
    try:
        selection = part.source_selection
    except NoBasicSelectionError:
        return None
    for item in selection:
        reverses = isinstance(item, slice) and item.step is not None and item.step < 0
        if item is None or reverses:
            return None
    return selection


def finish_in_memory(block: np.ndarray, transform: IndexTransform, view: LazyArray) -> np.ndarray:
    """Read `transform` from a fetched block into a new array of the view's shape."""
    out = np.empty(view.shape, dtype=view.dtype)
    numpy_reader.read_into(block, ReadContext(transform), out)
    return out


async def fetch_part(part: Partition, source: zarr.AsyncArray) -> np.ndarray:
    """Fetch the values of one part through `source`."""
    selection = zarr_selection(part)
    if selection is not None:
        return np.asarray(await source.getitem(selection))
    # Every other part fetches its cover, one ascending slice per axis, which Zarr always
    # accepts. The residual then does the rest in memory: it adds a new axis, reverses,
    # gathers, transposes or broadcasts.
    cover, residual = part.view.transform.decompose()
    block = np.asarray(await source.getitem(cover))
    return finish_in_memory(block, residual, part.view)


async def read(view: LazyArray, source: zarr.AsyncArray) -> np.ndarray:
    """Fetch every part of `view` at once, and place each where it belongs."""
    parts = list(view.parts())
    blocks = await asyncio.gather(*(fetch_part(part, source) for part in parts))
    out = np.empty(view.shape, dtype=view.dtype)
    for part, block in zip(parts, blocks, strict=True):
        out[part.out_selection] = block
    return out


# --- Read many views through a cache of chunks -------------------------------------------


class ChunkCache:
    """Chunks of `source`, each fetched once, keyed by the chunk's domain in the source.

    A part names its chunk with `projection.chunk_domain`, the region of the source that the
    cell of the view's grid covers. Views share cached chunks when their grids agree, as the
    views derived from one `LazyArray` do. Keying by the whole domain, not only its origin,
    keeps a view partitioned differently from reading a chunk of the wrong extent.

    The cache holds tasks rather than arrays, so a read that needs a chunk that another read
    is fetching waits for that fetch. A failed fetch stays cached; a real cache would drop it.
    """

    def __init__(self, source: zarr.AsyncArray) -> None:
        self.source = source
        self.chunks: dict[IndexDomain, asyncio.Task[np.ndarray]] = {}

    def chunk(self, domain: IndexDomain) -> asyncio.Task[np.ndarray]:
        """The chunk whose domain is `domain`, fetched now if no read has needed it yet."""
        if domain not in self.chunks:
            bounds = zip(domain.inclusive_min, domain.exclusive_max, strict=True)
            region = tuple(slice(start, stop) for start, stop in bounds)
            self.chunks[domain] = asyncio.create_task(self.fetch(region))
        return self.chunks[domain]

    async def fetch(self, region: tuple[slice, ...]) -> np.ndarray:
        return np.asarray(await self.source.getitem(region))

    async def read(self, view: LazyArray) -> np.ndarray:
        """Read `view` from cached chunks, fetching the ones it needs at once."""
        parts = list(view.parts())
        # Shielded, so that cancelling this read does not cancel a fetch other reads await.
        fetches = (asyncio.shield(self.chunk(part.projection.chunk_domain)) for part in parts)
        chunks = await asyncio.gather(*fetches)
        out = np.empty(view.shape, dtype=view.dtype)
        for part, chunk in zip(parts, chunks, strict=True):
            try:
                # The part's read, relative to the start of its chunk.
                out[part.out_selection] = chunk[part.chunk_local_selection]
            except NoBasicSelectionError:
                # NumPy reads any transform, such as a gather's, from an array in memory.
                transform = part.projection.chunk_transform
                out[part.out_selection] = finish_in_memory(chunk, transform, part.view)
        return out


# --- Put it together ---------------------------------------------------------------------


async def read_each_part(
    planner: LazyArray, source: zarr.AsyncArray, store: CountingStore, data: np.ndarray
) -> None:
    """Read views of every kind at once, with one request for each part."""
    views_and_expected = [
        # Each part of these lowers to a selection that Zarr accepts, and is fetched with it.
        (planner[5:35, 3:27], data[5:35, 3:27]),
        (planner[::4, 7], data[::4, 7]),
        # The parts of these fetch a cover instead: Zarr has no new axis or negative step,
        # and a gather has no basic selection at all.
        (planner[None, 5:35, 3:27], data[None, 5:35, 3:27]),
        (planner[35:4:-3, ::-2], data[35:4:-3, ::-2]),
        (planner.oindex[[30, 2, 2], 4:10], data[[30, 2, 2]][:, 4:10]),
    ]
    store.reads = 0
    results = await asyncio.gather(*(read(view, source) for view, _ in views_and_expected))
    for result, (_, expected) in zip(results, views_and_expected, strict=True):
        np.testing.assert_array_equal(result, expected)
    parts = sum(len(list(view.parts())) for view, _ in views_and_expected)
    print(f"read {len(results)} views of {parts} parts with {store.reads} chunk reads")
    # Each part lies in one chunk, because the planner's grid is the array's chunk grid.
    assert store.reads == parts


async def read_through_cache(
    planner: LazyArray, source: zarr.AsyncArray, store: CountingStore, data: np.ndarray
) -> None:
    """Read overlapping views at once: each chunk that any of them needs is read once."""
    store.reads = 0
    cache = ChunkCache(source)
    first, second, gathered = await asyncio.gather(
        cache.read(planner[5:25, 3:27]),
        cache.read(planner[15:35, ::2]),
        cache.read(planner.oindex[[30, 2, 2], 4:10]),
    )
    np.testing.assert_array_equal(first, data[5:25, 3:27])
    np.testing.assert_array_equal(second, data[15:35, ::2])
    np.testing.assert_array_equal(gathered, data[[30, 2, 2]][:, 4:10])
    print(f"read 3 views through the cache with {store.reads} chunk reads")
    # The first view needs 9 chunks and the second 9, of which 3 are new. The gather needs
    # 2 chunks, both already requested for the other views.
    assert store.reads == len(cache.chunks) == 12


async def read_views(store: CountingStore, planner: LazyArray, data: np.ndarray) -> None:
    source = await zarr.api.asynchronous.open_array(store=store)
    await read_each_part(planner, source, store, data)
    await read_through_cache(planner, source, store, data)


def main() -> None:
    store = CountingStore(MemoryStore())
    source = make_source(store)
    # The planner reads only the array's shape and chunks; the async code reads its data.
    planner = LazyArray(source).with_reader(RefuseReads())
    asyncio.run(read_views(store, planner, source[:]))


if __name__ == "__main__":
    main()
