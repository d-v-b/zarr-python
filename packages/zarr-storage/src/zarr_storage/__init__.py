"""A Zarr-agnostic key-value storage layer.

A `Store` is a view of a backend at a root directory, used through sync methods; an `AsyncStore`
is the same view used through coroutines, with the same method names. Backends implement capability
protocols (`Readable`, `Writable`, `Listable`, their batch variants, and async twins) over backend
paths; the stores validate keys, apply their root, enforce read-only access, schedule and limit
operations with the resources of their `Context`, and are the only objects most callers need.
"""

from importlib.metadata import version

from zarr_storage._errors import (
    BatchError,
    InvalidByteRangeError,
    InvalidKeyError,
    KeyConflictError,
    ReadOnlyError,
    StorageError,
    StoreClosedError,
    UnsupportedOperationError,
)
from zarr_storage._protocols import (
    Backend,
    ClosableAsync,
    DeletableIfMatch,
    DeletableIfMatchAsync,
    Listable,
    ListableAsync,
    Readable,
    ReadableAsync,
    ReadableInto,
    ReadableIntoAsync,
    ReadableIntoMany,
    ReadableIntoManyAsync,
    ReadableMany,
    ReadableManyAsync,
    Writable,
    WritableAsync,
    WritableIfMatch,
    WritableIfMatchAsync,
    WritableMany,
    WritableManyAsync,
)
from zarr_storage._resources import Context, Limiter, Slot, ThreadPool
from zarr_storage._store import AsyncStore, Store
from zarr_storage._types import (
    ByteRange,
    Copied,
    Deleted,
    Entry,
    Found,
    FoundRanges,
    Generation,
    Key,
    ListItem,
    Missing,
    ObjectMetadata,
    OffsetRequest,
    Prefix,
    RangeRequest,
    Rejected,
    SuffixRequest,
    Unchanged,
    Written,
)

__version__ = version("zarr-storage")

__all__ = [
    "AsyncStore",
    "Backend",
    "BatchError",
    "ByteRange",
    "ClosableAsync",
    "Context",
    "Copied",
    "DeletableIfMatch",
    "DeletableIfMatchAsync",
    "Deleted",
    "Entry",
    "Found",
    "FoundRanges",
    "Generation",
    "InvalidByteRangeError",
    "InvalidKeyError",
    "Key",
    "KeyConflictError",
    "Limiter",
    "ListItem",
    "Listable",
    "ListableAsync",
    "Missing",
    "ObjectMetadata",
    "OffsetRequest",
    "Prefix",
    "RangeRequest",
    "ReadOnlyError",
    "Readable",
    "ReadableAsync",
    "ReadableInto",
    "ReadableIntoAsync",
    "ReadableIntoMany",
    "ReadableIntoManyAsync",
    "ReadableMany",
    "ReadableManyAsync",
    "Rejected",
    "Slot",
    "StorageError",
    "Store",
    "StoreClosedError",
    "SuffixRequest",
    "ThreadPool",
    "Unchanged",
    "UnsupportedOperationError",
    "Writable",
    "WritableAsync",
    "WritableIfMatch",
    "WritableIfMatchAsync",
    "WritableMany",
    "WritableManyAsync",
    "Written",
    "__version__",
]
