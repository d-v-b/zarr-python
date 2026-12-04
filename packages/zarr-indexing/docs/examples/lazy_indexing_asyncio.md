--8<-- "lazy_indexing_asyncio/README.md"

`LazyArray` owns the plan that indexing determines: which chunks a view touches, what to
request from each, and where each block lands. The consumer's event loop owns concurrency
and I/O. Each part carries its chunk's domain and its read relative to that chunk, so the
cache needs no coordinate arithmetic of its own.

## Source Code

```python
--8<-- "lazy_indexing_asyncio/lazy_indexing_asyncio.py"
```
