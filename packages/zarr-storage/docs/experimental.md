# The experimental API

`zarr_storage.experimental` is a key-value storage layer that knows nothing about
the Zarr format: it stores and lists values under `/`-separated keys, and leaves
arrays, groups and metadata documents to the Zarr implementation built on it. It
is meant to succeed `zarr_storage.legacy`.

!!! warning "Experimental"
    Any release may change this API. `zarr` doesn't use it yet.

The `obstore` extra adds `ObjectStoreBackend` (S3, GCS, Azure, HTTP and more,
through [obstore](https://developmentseed.org/obstore/)), and the `testing`
extra adds the conformance suite.

## Quickstart

A `Store` is a view of a backend at a root directory. Results are small frozen
types, one per outcome, so a `match` handles each:

```python
from zarr_storage.experimental import Found, Missing, Store
from zarr_storage.experimental.backends import MemoryBackend

store = Store(MemoryBackend())
store.put("data/a", b"hello")
match store.get("data/a"):
    case Found(value=value):
        print(bytes(value))  # b'hello'
    case Missing():
        print("absent")

sub = store / "data"         # a view on the same backend
print(list(sub.list()))      # ['a']
```

Conditional operations are separate methods that report a refusal instead of
raising:

```python
found = store.get("data/a")
store.put_if_absent("data/a", b"again")                 # Rejected(...)
store.put_if_match("data/a", b"new", found.generation)  # Written(...)
```

`AsyncStore` has the same methods as coroutines, and `store.as_async()` is an
`AsyncStore` view on the same backend:

```python
astore = store.as_async()
await astore.put("x", b"1")
print(await astore.get("x"))
```

The store that was constructed owns its backend: `store.close()` (or a `with`
block) closes it, and closing a view such as `sub` or `astore` does nothing.

## Where to go next

- [Design](design.md): the contract every backend and store meets.
- [API reference](api/index.md).
