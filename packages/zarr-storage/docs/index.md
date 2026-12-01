# zarr-storage

A Zarr-agnostic key-value storage layer. `zarr-storage` knows nothing about
the Zarr format: it stores and lists values under `/`-separated keys, and
leaves arrays, groups and metadata documents to the Zarr implementation built
on it.

!!! warning "Pre-release"
    The API is not stable yet, and any release may change it.

## Install

`zarr-storage` is developed in the
[zarr-python repository](https://github.com/zarr-developers/zarr-python/tree/main/packages/zarr-storage)
and released independently of `zarr` itself:

```
pip install zarr-storage
```

The `obstore` extra adds `ObjectStoreBackend` (S3, GCS, Azure, HTTP and more,
through [obstore](https://developmentseed.org/obstore/)), and the `testing`
extra adds the conformance suite.

## Quickstart

A `Store` is a view of a backend at a root directory. Results are small frozen
types, one per outcome, so a `match` handles each:

```python
from zarr_storage import Found, Missing, Store
from zarr_storage.backends import MemoryBackend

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
