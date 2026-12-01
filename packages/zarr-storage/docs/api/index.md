---
title: API reference
---

# API reference

- [`zarr_storage`](zarr_storage.md): `Store` and `AsyncStore`, the result
  types, byte-range requests, errors, the capability protocols a backend
  implements, and `Context` with its resources (`ThreadPool`, `Limiter`).
- [`zarr_storage.backends`](backends.md): `MemoryBackend`, `LocalBackend`, and
  `ObjectStoreBackend` (needs the `obstore` extra).
- [`zarr_storage.testing`](testing.md): the conformance suite a backend runs
  (needs the `testing` extra).
