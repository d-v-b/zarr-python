# zarr-storage design (v0)

Status: experimental; any release may change it. This is the contract that the code in
`zarr_storage.experimental` and its conformance suite implement. It doesn't apply to
`zarr_storage.legacy`, the store API of zarr-python 3 that this one is meant to succeed. "The legacy
API" below means that one.
It is built in iterations; each iteration ends with every backend passing the shared conformance
suite.

Sources, and what each contributed:

- **An earlier prototype of this package**: capability protocols instead of a class hierarchy, a
  sync floor with an async family beside it, generations and result types, `store / "sub"`.
- **TensorStore**: a store is a driver plus a path (`KvStore{driver, path}`); generations with
  "unconditional" and "absent" meanings; reserved file-name suffixes for the file driver's own files;
  in-flight operations outlive the last reference.
- **zarrs**: `list_dir` returning keys and prefixes; the `StoreKey`/`StorePrefix` grammar; a byte-range
  type with suffix ranges; a missing key is a value (`Option<Bytes>`), not an error.
- **Earlier zarr-python store proposals**: result types and `ObjectMetadata`, conditional writes
  that report a refusal instead of raising, the conformance-suite layout.
- **HTTP and Rust `object_store`**: a missing key and an unchanged value are outcomes (`404`, `304`),
  not errors; conditional operations are their own methods (`put` vs `put_opts`).
- **zarr-python's store bugs**: directory prefixes, `Key | Prefix | Entry` listing, `delete` vs `delete_dir`,
  views with the root applied once, the constructed store owns the backend, no value equality.
- **The roadmap**: separate sync and async surfaces, reads into caller-provided buffers, typed explicit
  configuration, transactions later.

## Shape

```
Backend      capability protocols over backend paths; owns shared state and lifecycle
   ▲
_View        (backend, root, read_only, context, owner): validates keys, applies the root,
   ▲         relativizes listings, enforces read-only, limits and schedules every operation with
             its context's resources; `store / "a"` is a view on the same backend
Store        the operations as sync methods; `close()`, `with`; `as_async()`
AsyncStore   the same names as coroutines; `aclose()`, `async with`; `as_sync()`
```

A **backend** is an object that implements some capability protocols (`Readable`, `ReadableInto`,
`Writable`, `Listable`, `WritableIfMatch`, `DeletableIfMatch`, the batch protocols `ReadableMany`,
`ReadableIntoMany` and `WritableMany`, their async twins, and `ClosableAsync`) on *backend paths*:
`/`-separated strings, already joined with the root. Every backend also names its `location`, where
its keys live (see "Views, lifecycle, identity"). Backends never see relative keys and never
join or strip paths. They hold everything that must exist once per backend: the dict, the
filesystem root, a client, locks. They hold no thread pools or limits: a backend names the
`resource_key` its operations are limited under, and the store draws the resources from its
context (see "Contexts"). Backends must be thread-safe.

A **`Store`** or **`AsyncStore`** is the only object users hold. Each is a view: a backend plus a
root, under a context. All key validation, root joining, listing relativization, read-only
enforcement and resource limiting happen in their shared base, once, so no backend can get them
wrong on its own (the source of most bugs in the legacy API: #2190, #2467, #3639, #3922, #4204,
#4452).

**Sync and async are two classes** (as zarrs has separate sync and async storage traits): `Store`
calls a backend's sync protocols, and `AsyncStore` its async ones where the backend has them and
its sync ones on the context's thread pool otherwise (zarrs's `SyncToAsyncStorageAdapter`, with
the pool in place of its `spawn_blocking`), under the same method names, so `store.get(k)` and
`await astore.get(k)` read the same way and neither class carries the other's methods. A backend
that only blocks, such as a filesystem, needs no async code. Every backend serves both; `store.as_async()` and `astore.as_sync()` are
views on the same backend that don't own it. Lifecycle differs too: `Store` has `close()` and
`with`, `AsyncStore` has `await aclose()` and `async with`, which awaits a `ClosableAsync`
backend's `aclose` (a backend whose cleanup awaits a client session) and calls `close` on any other.

## Keys and directories

- **Key:** a string with no leading `/`, no trailing `/`, no empty segment, no `.` or `..` segment, no
  NUL character, and not empty. Validated by `Store` on every key argument; `InvalidKeyError`
  otherwise. A backend may refuse more with `InvalidKeyError`: the local backend refuses its own
  reserved suffix in any case (as TensorStore's file driver does), names too long for the filesystem, and on
  Windows the names Windows reads as something else (`:`, `\`, device names like `NUL`, a trailing `.`
  or space).
- **Directory:** every prefix argument names a directory. `""` is the root; `"a"` and `"a/"` are the same
  directory; otherwise it follows the key grammar. `list("lat")` never sees `lat_bnds/…`.
- **Root:** a store's root is a directory in the backend. `store / "a/b"` appends to it.

## Operations (`Store`; `AsyncStore` has each under the same name, as a coroutine or async iterator)

| Method | Returns | Notes |
|---|---|---|
| `get(key, *, byte_range=None)` | `Found \| Missing` | |
| `get_if_changed(key, generation, *, byte_range=None)` | `Found \| Missing \| Unchanged` | `Unchanged` without reading bytes when the value still has `generation` (HTTP `If-None-Match`), to revalidate a cached copy |
| `get_ranges(key, ranges)` | `FoundRanges \| Missing` | all parts from one generation (object stores pin later reads to the first read's generation, and fall back to one whole read if it changed) |
| `get_into(key, out, *, byte_range=None)` | `Copied \| Missing` | `ReadableInto[O]` capability; `Copied.size` bytes written into `out`, a buffer the caller allocated, of the type the backend reads into (see below); `ValueError` if it is too small or can't be written |
| `head(key)` | `ObjectMetadata \| Missing` | size, generation, last-modified |
| `exists(key)` | `bool` | |
| `put(key, value)` | `Written` | `value` is any C-contiguous buffer, copied; `KeyConflictError` where the backend can't hold a key and a directory with one name |
| `put_if_absent(key, value)` | `Written \| Rejected` | `Rejected` carries the generation of the value already there |
| `put_if_match(key, value, generation)` | `Written \| Rejected \| Missing` | `WritableIfMatch` capability; compare-and-swap |
| `delete(key)` | `Deleted \| Missing` | one key; deleting a directory name finds it `Missing` |
| `delete_if_match(key, generation)` | `Deleted \| Rejected \| Missing` | `DeletableIfMatch` capability |
| `delete_dir(directory)` | `None` | everything under the directory |
| `get_many(requests)` | `Iterator[(request, Found \| Missing)]` | a request is a key or `(key, byte_range)`, echoed back; lazy, in the order reads finish |
| `get_into_many(requests)` | `Iterator[(request, Copied \| Missing)]` | `(key, out)` or `(key, out, byte_range)`; `out` typed as for `get_into` |
| `put_many(items)` | `list[(key, Written)]` | `(key, value)` pairs; eager, results in the order given; a key named twice raises `ValueError` |
| `delete_many(keys)` | `list[(key, Deleted \| Missing)]` | as `put_many` |
| `list(directory="")` | `Iterator[str]` | every key under the directory, relative to the store's root |
| `list_dir(directory="")` | `Iterator[Key \| Prefix \| Entry]` | direct children, names relative to the directory; `Entry` when the backend can't tell; a `Prefix` may hold no keys (an empty directory on a filesystem) |

**Results are closed unions of small frozen types**, one per outcome, so a `match` handles each and a
type checker sees what's left. A method returns only the outcomes it can produce: `get` can't be
`Unchanged`, `put` can't be `Rejected`. That is why conditional operations are separate methods
rather than keyword arguments, and it lets a capability a backend lacks be a type error
(`delete_if_match` on an object store) instead of a runtime refusal. A refusal some stores can only
discover at runtime (`put_if_match` on obstore's `LocalStore`, or on a filesystem that rounds file
times) still raises `UnsupportedOperationError`. `Missing` and the read results carry `read_at`, when
the backend read, so a cache can age an absence like a value.

**Reads into caller buffers, on any device.** `ReadableInto` is generic in the buffer type the
backend writes into, and `Store.get_into` accepts exactly that type. The built-in backends are
`ReadableInto[Buffer]`: any writable C-contiguous host buffer. A GPU direct storage backend (cuFile,
kvikio) would be `ReadableInto[DeviceBuffer]`, reading from disk straight into device memory, and
passing it a host buffer is a type error (and the reverse). The caller allocates, because the caller
knows the size and the device; the store never needs an allocator, so it stays free of Zarr's buffer
classes (zarr-python's `prototype` argument puts allocation in the store instead). `get` keeps
returning host bytes, which is what metadata documents need. Not yet: `get_ranges_into` (several
ranges into several buffers, from one generation, for sharded chunks) and the write-side twin
`put_from`.

**Batches are for throughput, not atomicity.** `get_many`, `get_into_many`, `put_many` and
`delete_many` each do what a loop of the single operation would, and promise nothing more: each
read finds whatever generation is current when it runs, and a batch of writes can land partly
(`get_ranges`, which reads several parts of one value from one generation, is a consistency
guarantee, not a batch). Each result is paired with its request, so `dict(store.get_many(keys))`
works and order doesn't matter. Reads are lazy and come in the order they finish, so a caller can
decode chunks as they arrive. Writes are eager, because a lazy write nobody iterates would silently
write nothing; they return results in the order given. Every key is checked, and every value viewed,
before any operation starts, and a write batch that names a key twice raises, since which write
wins would be a race. If operations raise, the batch starts no new ones (a `Store` batch cancels
those still queued on the pool), lets those running finish,
and raises `BatchError`, an `ExceptionGroup` of the failures whose `completed` holds the writes that
landed with their results and whose `remaining` holds the requests that failed or never started
(`except*` keeps both). Conditional operations have no batch form: compare-and-swap coordinates
single documents, and a batch of it belongs to transactions.

`Store` provides every batch method for any backend that can read or write, running single
operations concurrently under the view's context: `Store` on the context's thread pool, `AsyncStore`
as tasks, at most the context limiter's `limit` at once, each holding its own slot. A backend with
a batch capability (`ReadableMany`, `ReadableIntoMany[O]`, `WritableMany`, and async twins) is
used instead, for batching the store itself can do (one request for many keys, one GPU
submission); it receives the context so it can draw on the same resources. The rule for any
fallback: `Store` may fall back when only speed differs, never when behavior does. A batch of single
operations returns what a native batch would; a `get_into` that read and then copied would not put
the bytes where the backend's buffer type says, which is why `get_into` has no fallback. One pair of batch runners
implements the windowing and failure rule for every fallback.

Listing arguments are checked when the method is called; the items are produced lazily, and taking
one after the store closes raises `StoreClosedError`.

**Byte ranges** (zarrs `ByteRange`, TensorStore `OptionalByteRangeRequest`): `RangeRequest(start, end)`,
`OffsetRequest(start)`, `SuffixRequest(length)`. An end past the value is clamped; a start past the value
raises `InvalidByteRangeError`; a suffix longer than the value returns the whole value.

**Generations** are opaque and compared only by equality. Backends mint them: a counter (memory),
`(device, inode, mtime_ns, size)` (local, as TensorStore's file driver), an ETag (object stores).
A store that reports neither an ETag nor a version (an HTTP server that sends no ETag) gives every
value the same generation, which identifies nothing: `get_if_changed` never answers `Unchanged` for
it, and `put_if_match` raises `UnsupportedOperationError`.

## Views, lifecycle, identity

- `store / "a"`, `store.as_read_only()`, `store.with_context(ctx)`, `store.limited(n)` and
  `store.as_async()` (or `as_sync()`) return views on the same backend. A view keeps its context
  unless it is given another. No view of a read-only store accepts writes. Names follow one rule:
  `as_*` changes the surface or the permission (`as_async`, `as_read_only`), `with_*` gives the
  view a value (`with_context`), and `limited(n)` narrows the limit it already has.
- Construct one store per backend. The constructed store sees the backend from its root and owns
  it: `close()` (`aclose()` on an `AsyncStore`) on it closes the backend; on a derived view it does
  nothing. There is no `root` argument, so a second store over a backend is a view (`store / "a"`),
  not a second owner. After the backend closes, every view raises `StoreClosedError`.
- No value equality: `==` is identity. `shares_backend(other)` asks whether two stores use one
  backend object (and so share its state and lifecycle); `overlaps(other)` asks whether a key could
  be visible through both, even over different backend objects. Each backend names where its keys
  live as a `Location`, a `space` and a `path` in it (TensorStore's kvstore is likewise a driver
  spec plus a path): `("file",)` and the resolved root for `LocalBackend` and obstore's
  `LocalStore` alike (an obstore prefix resolved once, when the backend is made), the endpoint and
  bucket (or account and container) and prefix for object stores, the scheme and host with the
  URL's path for HTTP, and an identity-only space for a memory store or a store of an unknown kind.
  User names, passwords and query strings are dropped from URLs and endpoints. `copy.copy` of a
  store is the store itself, so it can't make a second owner.
  A store's `location` appends its root, and two stores overlap when their spaces are equal and one
  path lies within the other. A location never holds credentials. It can't see aliases the
  filesystem makes (hard links, bind mounts, case-insensitive names) or two endpoints that serve
  one bucket.
- Pickling carries the backend's configuration and the view's root. A pickled memory store carries a
  copy of its data.

## Errors

`StorageError` is the base. `InvalidKeyError` and `InvalidByteRangeError` also subclass `ValueError`;
`UnsupportedOperationError` also subclasses `NotImplementedError`. `KeyConflictError`, `ReadOnlyError`
and `StoreClosedError` complete the set. A missing key is not an error, and neither is reading under a
key (`a/b` when `a` is a key): that reads as absent.

## Backends

| Backend | Generations | `put_if_match` / `delete_if_match` | Key and directory with one name | Pickles |
|---|---|---|---|---|
| `MemoryBackend` | counter | yes / yes | yes | a copy of the data |
| `LocalBackend` | `(dev, inode, mtime_ns, size)`, with each write stamping a unique ns mtime | yes / yes, on filesystems that keep ns times | no (`KeyConflictError`) | the root |
| `ObjectStoreBackend` | ETag and version (obstore's `LocalStore` ETag can repeat on ext4) | if the store supports it / not implemented | as the store does | as the store does |

Every backend has `put_if_absent` and `get_if_changed`. `LocalBackend` is sync only; `AsyncStore`
runs its operations on the context's pool. `MemoryBackend` and `ObjectStoreBackend` are also
natively async. Their resource keys are `"local"`, `"memory"`, and `"obstore."` plus the obstore
store's class name, so every S3 backend in a process shares one limit by default.

`LocalBackend` stages each write in a reserved directory under the root and renames it into place,
holding the lock of the key's directory; the lock lives in that directory, so overlapping roots and
other processes share it. Locks are always taken ancestor before descendant. `delete_dir` removes a
tree bottom-up under each directory's lock, so a write in progress finishes before its directory
goes. Deletes, and writes whose precondition fails, can leave directories behind (pruning raced
every concurrent write). A later write of a key with such a directory's name reclaims it with
`rmdir`, only if no key lies under it, so a reclaim can never remove a key; otherwise the write
raises `KeyConflictError`, whatever its preconditions. A symlink to a file in a key's place is that
key's file. The tree that listings and `delete_dir` walk stops at a symlink to a directory (or a
Windows junction), since what lies beyond one may lie outside the root: listings leave such a link
out and return nothing for a directory reached through one, and `delete_dir` deletes nothing
through one. Where the platform allows (`dir_fd`; not Windows), `delete_dir` walks by file
descriptor, opening each directory relative to its parent and never through a symlink, as
`shutil.rmtree` does, so a directory swapped for a symlink mid-walk is unlinked as a link, never
followed. Single-key operations go through a symlinked directory, as the filesystem resolves the
path. Dangling symlinks and special files (a FIFO, a device) are not keys: they read as absent,
and are never opened in a way that blocks. Each write stamps its file with a nanosecond mtime unique within the process, because
filesystems such as ext4 reuse inodes at once and advance mtimes only per clock tick; on a
filesystem that rounds file times, `put_if_match` and `delete_if_match` raise
`UnsupportedOperationError`.
`LocalBackend` doesn't sync to disk, and needs a root that doesn't span filesystems.
`LocalBackend(root)` changes nothing on disk and needs `root` to be a directory already;
`LocalBackend.create(root)` makes it, and any missing parents, first.

`ObjectStoreBackend.get_ranges` reads the first range unpinned, takes the generation and size from
that response, and reads the rest pinned to it (`If-Match`, and checked against each response);
on a mismatch it reads the value once, whole, and slices it. It does not use obstore's own
`get_ranges`, which can panic when a value shrinks mid-read. Only obstore's `LocalStore` reads a
refusal under a file as an absent key (judged from the refusal's own `ENOTDIR`, since looking at
the parents afterwards races a concurrent delete of the parent), and only there does a write reclaim an empty directory in
its way; for every other store, an error is raised. obstore's `LocalStore` has no locking, so
writes that concurrently create and remove the same directories can surface its errors.

## Conformance suite

`zarr_storage.experimental.testing.StoreSuite` holds the contract every backend meets; optional capabilities come
as mixins a backend's test class adds (`ConditionalPutSuite`, `ConditionalDeleteSuite`,
`ConditionalRaceSuite`, `KeyAndDirectorySuite`, `PickleSuite`, `UniqueGenerationsSuite`) or their
refusing counterparts (`NoConditionalPutSuite`, `KeyDirectoryConflictSuite`). Every test runs twice: through `Store`,
and through an `AsyncStore` over the same backend on one event loop, so the two classes meet one
contract.

`StoreSuite.test_state_machine` drives random sequences of `put`, `put_if_absent`, `put_if_match`,
`put_many`, `delete`, `delete_if_match`, `delete_many`, `delete_dir` and listings through random views, and checks every step against a
dict model, again through both surfaces. After every
step, each stored key reads back as the model says, through `get` and `get_many`, and
`get_if_changed` with its generation is `Unchanged`. The obstore
tests also fail any async run that makes a blocking obstore call.

## Contexts

Resource limits are part of a store's context, as in TensorStore. zarrs has no I/O limits of its
own (its per-call `Resources` carry only a compute target, from Rayon's global pool); it bounds
object-store requests by wrapping the store in object_store's `LimitStore` and sharing that store.

- A **`Context`** holds a `ThreadPool` and a `Limiter` per resource key. It is immutable;
  `ctx.child(threads=..., limits={...})` overrides some resources and takes the rest from its
  parent, and a context with no parent takes the rest from the process-wide defaults
  (`Context.default()`): `ThreadPool.default()` of `max(4, cpu_count)` threads (TensorStore's
  `file_io_concurrency` default) and one `Limiter(32)` per resource key (its
  `s3_request_concurrency` default). A default is shared state, but it changes only speed, never
  what an operation does.
- **Every view carries a context**, `Context.default()` unless given one (`Store(backend,
  context=...)`, `store.with_context(ctx)`). Every operation the view runs holds a slot of
  `context.limiter(backend.resource_key)`; blocking work (a sync backend called through an
  `AsyncStore`, and the operations of a `Store` batch) runs on `context.threads`. A backend's
  native batch method is handed the context and draws on its resources itself. Stores sharing a
  context share its limits, whatever their backends. Like TensorStore's, a context is not part of a
  store's identity: `shares_backend` and `overlaps` ignore it.
- **`store.limited(n)`** is a view whose operations, together, run at most `n` at once, for a burst
  of work: its context is a child whose limiter for the backend's key is `Limiter(n, within=...)`
  the parent's. A limiter `within` another holds a slot of both, so a scoped limit never exceeds the
  limit it narrows. Here the design departs from TensorStore, where a child context's resource
  replaces the parent's: replacing would let a scoped limit escape the process-wide one.
- **Slots are taken innermost first**, so work queued on a narrow limit holds none of the wide one,
  and **where the work runs**: a sync backend's operation called through an `AsyncStore` takes its
  slot on the pool thread that runs it. No operation holds a slot while it waits for a thread, so
  pool threads waiting for slots and slot holders waiting for threads can't block each other. (A
  draft that took slots before handing work to the pool deadlocked once a pool thread itself
  needed a slot: a sync `Store` used on a pool thread, or a backend that delegates to a `Store`.)
- **Cancellation**: an `AsyncStore` operation cancelled before it starts, or while its pool thread
  waits for its slot, never runs, provided the cancellation reaches it before the slot does. One
  already running finishes on its thread, as with `run_in_executor`.
- `limiter.slot()` is a sync or async context manager, and a slot is not re-entrant, as with a lock:
  stores take exactly one slot per operation, and never call each other while holding one. An
  earlier draft made slots re-entrant through a context variable; that leaked into every task and
  thread inheriting the context (`asyncio.gather`, and new threads on free-threaded Python 3.14),
  letting a fan-out run unbounded under one slot.
- A batch started on one of its pool's own threads runs on that thread, one operation at a time,
  and so does an `AsyncStore` operation awaited on one (an event loop running inside the pool's
  work): waiting there for work queued on the same pool could wait forever once every thread does
  it.
- Whoever creates a resource owns it; the default pool can't be shut down. Pickling a context
  pickles its resources' settings, and pickle stores each object once, so stores that shared a
  context or a resource share one after a round trip; a default unpickles as the receiving
  process's default.
- Pools for I/O and for compute should stay separate (TensorStore's `file_io_concurrency` and
  `data_copy_concurrency`): compute waiting on I/O in one pool starves it. A context holds the I/O
  pool; zarr-python's codec pipeline would take its own.

## Caching

Planned for iteration 3; not built yet. A cache is a resource of the store's context, like
TensorStore's `cache_pool`. It is neither a store class that wraps another store (zarr-python's
`CacheStore`) nor a hook on store methods:

- **A wrapper can't get its capabilities right.** A Python class can't have exactly the capabilities
  of the backend it wraps. It would need one class per combination, or it would claim every
  capability and raise at runtime, losing the typed capabilities.
- **A hook that caches is a wrapper.** To serve a hit, a hook has to skip the read and supply the
  result, and then it is a wrapper.

The rule: wrapping is for layers that change what keys mean (zip, sharding). Policies that leave
the meaning alone (limits, caching, retries) are context resources.

- **A `CachePool(tier, total_bytes)` is a context resource**, set with `Context(cache=...)` or
  `ctx.child(cache=...)`. The default pool holds 0 bytes, so caching is off until a context gives it
  a budget. Stores sharing a context share its pool: one byte budget, one eviction order.
- **The cached bytes live in a store, the tier.** The tier is a memory store by default, a local
  store for a disk cache, or any other writable store. Each cached value is a value in the tier, so
  the cache gets the following from the tier without new code:
  - byte-range reads and `get_ranges`, served from one cached whole value;
  - batches, for the hits of a batch;
  - thread safety and both surfaces (a memory tier answers an `AsyncStore` inline);
  - the conformance suite, as the tier's tests.

  zarr-python's `CacheStore` keeps its bytes in a store too; what changes is where the cache sits.
- **A cache is more than a store.** Beside the tier, the pool keeps an index in memory for what a
  store can't hold. Per entry, the index records:
  - the source's generation (the tier mints its own);
  - the source's `read_at`;
  - the entry's size and recency;
  - absences: a `Missing` from the source has no bytes to store.

  The index also runs eviction, and it combines concurrent misses on one key into one source read.
- **Tier keys are opaque and written once.** The index names each entry's bytes with a fresh key
  under a random per-pool prefix. Tier keys don't come from source keys, because the key grammar
  has no way to name the source backend. A refresh writes a new key and points the index at it.
  Eviction removes the index entry, then deletes the key. So no reader sees a tier value change
  under it, and a tier read that returns `Missing` (evicted, or a disk tier someone else cleaned) is
  a miss. Pools sharing a disk tier don't collide.
- **Entries are keyed by backend instance and path**, the identity `shares_backend` uses. Closing a
  backend drops its entries.
- **Each view decides how stale a read may be**, with `store.with_max_age(seconds)`, default `0`.
  TensorStore makes the same split (`recheck_cached_metadata`, `recheck_cached_data`), because
  metadata and chunks need different answers.
  - A hit younger than `max_age` returns without touching the source.
  - An older hit revalidates with `get_if_changed(key, generation)`. On object stores that's a
    conditional GET: one round trip, no bytes.
  - `math.inf` trusts the cache forever, for values that are never rewritten.
  - An absence ages like a value, but only a full read can revalidate it, so caching absences pays
    only when `max_age > 0`: zarr's metadata probes for format versions, for example.
- **Writes keep a pool coherent.** A write or delete through a view whose context holds the pool
  drops that key's entry, and `delete_dir` drops every entry under its prefix. Writes also bump a
  per-key epoch, and a read that started before a write to its key returns its result but
  doesn't fill the cache. So a view
  sees its pool's own writes whatever its `max_age`. Writes from other processes, other pools, or
  straight to the backend show up only through revalidation, as in TensorStore.
- **Hits hold no source slot.** The tier runs under a context of the pool's own, so a hit waits on
  neither the source's limiter nor the process-wide `memory` limiter. A revalidation or a miss holds
  a source slot like any other read.
- Listings are never cached, and neither is a value larger than the budget.
- Pickling a pool pickles its budget and its tier's configuration, never its contents. The
  receiver starts with an empty index and an empty tier.
- `get_into` into a buffer type the tier can't write (device memory, with a host tier) bypasses
  the pool.
- Every `StoreSuite` runs again through a cached view (a pool with a budget, `max_age=0`), where the
  cache must be invisible. The state machine adds writes made straight to the backend, which only
  revalidation can catch.

## Memory-mapped reads and range writes

Planned; not built yet. Both are new capabilities, so nothing existing changes. Neither is a
keyword on an existing method or backend, because each changes a contract, not just speed.

**Memory-mapped reads.** `LocalBackend` never changes a file in place: a write stages a new file
and renames it over the old name, and a delete unlinks. So a mapping of a key's file is a snapshot
of one generation. A later write gives the name a new inode while the mapping keeps the old one, a
delete leaves the inode alive while it is mapped, and the generation, taken by `fstat` on the mapped
descriptor, names exactly the mapped bytes.

- A sync capability `Mappable` with `map(path) -> Mapped | Missing`. `Mapped` is a frozen result
  holding `value` (a `memoryview` over the mapping), `generation` and `read_at`, with `close()` and
  `with` to release the mapping when the caller is done. `Store.map(key)` exists only on
  `Store[Mappable]`; `AsyncStore.map` makes the mapping on the context's pool.
- It is not what `get` returns, because a mapped view does its I/O later, when pages are touched,
  on whatever thread touches them: through `AsyncStore`, that would be the event loop's thread,
  while decoding. A mapping also holds a descriptor and address space for as long as anyone holds
  the view. The method's name says both.
- No fallback to a whole read: that changes when I/O happens and adds a copy, which is a change of
  behavior, not only of speed (see the fallback rule under Operations).
- Where it pays: uncompressed chunks viewed without a copy (`numpy.frombuffer`), and several
  ranges of a large shard sliced from one mapping. For small values a read is faster, and an empty
  file can't be mapped.
- Not on Windows, where a mapped file can't be replaced or deleted: one reader holding a mapping
  would make every write of that key fail.

**Range writes.** Writing part of a value has two designs with different guarantees.

- **Copy-on-write** (planned): a `WritableRange` capability with `put_range(key, offset, value)`
  that copies the value into staging, patches the range, and renames into place under the
  directory's lock, as `put` does, with `if_match` variants as for `put`. Atomic replacement, unique
  generations, mapped snapshots and single-generation `get_ranges` all still hold. The copy costs
  the whole value, except where the filesystem clones files: then the copy shares the original's
  blocks, and only the blocks the patch touches are written. APFS (`clonefile`) and Btrfs, XFS and
  bcachefs (`FICLONE`) clone; ext4 and NTFS don't, and there the copy is a full copy.
- **In place** (not planned): `pwrite` into the existing file. Fast, but it weakens what other
  operations of the same backend promise: readers can see a torn value, `get_ranges` can return
  parts from different moments under one generation, and a mapped reader sees bytes change under
  it. Such writes would still have to hold the directory's lock and stamp a new mtime, or
  conditional operations would compare equal generations of different bytes. Because the contract
  changes for the whole store, this would be a separate backend type with its own documented
  guarantees, not a method of `LocalBackend`, and only if a use case needs it: rewriting one inner
  chunk of a large shard is the likely one, and clones make copy-on-write cheap there.
- Object stores can't write part of a value (S3 has no partial PUT), so `WritableRange` is a local
  capability, and calling `put_range` on a store over obstore is a type error.

## Configuration

No global configuration. Every knob is a constructor parameter with its default in the signature;
resources are passed in a store's context. No parameter decides whether constructing something
changes external state: that is a constructor of its own (`LocalBackend.create`), so a call that
creates a directory reads as one.

## Open

- Durability: no backend syncs to disk; a `sync` option on `LocalBackend` would.
- Staged files left by a crash are never read but are never removed either.
- Windows rules are implemented and unit-tested, not yet run on Windows. There, `delete_dir` walks
  by path, so a directory swapped for a junction or symlink mid-walk can still be followed.
- Listings hold no slot of the context's limiter.
- A write to a `LocalBackend` whose root is gone recreates the root and every missing directory
  above it, so after the volume holding the root is unmounted, writes rebuild its path on the
  filesystem below. Recording the root's device and refusing to create directories on another one
  would stop that, but every directory a write creates would have to go through the check, with the
  same retries for a concurrent `delete_dir` as today (EINVAL as well as ENOENT on macOS), and a
  pickled backend's device number means nothing on another machine. A first attempt at it failed
  review for exactly those races.
- `delete_dir` holds two descriptors per directory level while it walks (the directory and its
  lock), so a tree about 125 levels deep exhausts macOS's default limit of 256.
- A derived view pickled without its owner restores as a view whose backend copy nothing owns;
  `view.backend.close()` closes it.
- A burst through a narrowly limited view of a sync backend (`limited(1)`) can occupy every thread
  of a shared pool, each waiting for that view's slot, so other stores on the pool wait behind the
  burst. That is the cost of taking slots on pool threads (above); a pool per limiter, or slot-aware
  dispatch, would remove it.
- An `AsyncStore` batch makes its window of tasks at once; after a failure, those still waiting for a
  slot run anyway (a `Store` batch cancels its queued ones).
- A slot granted to a task whose event loop then closes without running it again is lost.
- Case-insensitive filesystems (APFS, NTFS) store distinct keys such as `a` and `A` in one file, and
  APFS does the same for differently normalized Unicode names, under `LocalBackend` and obstore's `LocalStore` alike.
- `ObjectStoreBackend` passes obstore's own errors through for keys the grammar allows and obstore
  refuses (control characters; on its `LocalStore`, names ending in `#` and digits).
- `get_ranges_into`, `put_from`, and a GPU direct storage backend whose `get_into_many` submits one
  cuFile batch.
- Caching: range reads of values the pool doesn't hold whole go to the source. Shard indexes are the
  case that matters, and they belong to the codec pipeline, not here: the sharding codec knows where
  an index is and can cache it decoded, keyed by store, key and generation. The storage layer gives
  it what it needs: the generation of every read, and `get_if_changed` with a byte range to
  revalidate one.
- Caching: a disk tier starts cold in every process, because the index lives in memory.
- Caching: a pool over a memory backend copies values for no gain; nothing stops one yet.

## Iterations

1. **Core:** types, `Store`, the memory and local backends, the conformance suite in
   `zarr_storage.experimental.testing`, pickling.
2. **Remote and archive backends:** obstore (S3, GCS, Azure, HTTP; async-native), fsspec, zip.
3. **Composition:** range coalescing, caching (see Caching), retry, a sync bridge for async-only backends, URL specs.
4. **Transactions:** staged writes committed with generations, memory first.
