# Lazy Indexing with asyncio

This example uses `zarr_indexing.LazyArray` only to plan reads, while its own asyncio code
performs every read through `zarr.AsyncArray`. The package has no scheduler and no async
I/O: `parts()` says which chunks a view needs, what to read from each, and where the values
belong, and the consumer decides when and how to fetch them.

The example shows how to:

- Fetch every part of a view at once with `asyncio.gather`, sending each part's
  `source_selection` (integers and slices, in the array's own coordinates) to
  `AsyncArray.getitem`, and place each block at the part's `out_selection`
- Fetch the parts that Zarr cannot request directly through their cover instead: a
  part with a new axis (`None`) or a negative step, which NumPy accepts and Zarr does not,
  and a part of a gather of more than one coordinate (`oindex`, `vindex`, a mask), for which
  `source_selection` raises `NoBasicSelectionError`. `IndexTransform.decompose()` splits
  the part's read into a cover of ascending slices, which Zarr always accepts, and a
  residual that `numpy_reader` reads from the fetched block
- Cache decoded chunks for many overlapping views: fetch each chunk a part needs
  (`projection.chunk_domain`) once, keyed by that domain, then read the part from the cached
  chunk with `chunk_local_selection`. Overlapping views read at once share the fetches
- Prove that the consumer did all the I/O: the wrapper's reader fails if it is ever used,
  and a store that counts reads shows one read for each part, and through the cache, one
  read for each chunk

`AsyncArray` is only one possible backend. The adapter needs a single
`async def getitem(selection)` that accepts integers and positive-step slices, so the same
code can read from any async source that speaks Zarr's selections. A backend that accepts
all of NumPy's basic selections can send `source_selection` for more parts, and one that
accepts only unit-step slices can fetch the cover of `decompose_unit_step()` for every part.

To read many views through the wrapper's own reader instead, sharing the chunks they have in
common, use the functions of `zarr_indexing.iteration`, such as `iter_values` and
`read_stacked`. They read synchronously.

## Running the Example

The script declares its dependencies inline
([PEP 723](https://peps.python.org/pep-0723/)), so the easiest way to run it is
with [uv](https://docs.astral.sh/uv/), which installs them automatically:

```bash
cd packages/zarr-indexing
uv run --with-editable . examples/lazy_indexing_asyncio/lazy_indexing_asyncio.py
```

Alternatively, run it with plain Python, in which case you must first install
`zarr`, `numpy`, and this checkout of `zarr-indexing` yourself:

```bash
cd packages/zarr-indexing
python examples/lazy_indexing_asyncio/lazy_indexing_asyncio.py
```
