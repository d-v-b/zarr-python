---
title: API reference
---

# API reference

- [`zarr_storage.legacy`](legacy.md): the store interface of zarr-python 3, and
  its stores.
- [`zarr_storage.legacy.testing`](legacy_testing.md): the conformance suite a
  store implementation runs (needs the `testing` extra).
- [`zarr_storage.experimental`](experimental.md): `Store` and `AsyncStore`, the
  result types, byte-range requests, errors, the capability protocols a backend
  implements, and `Context` with its resources.
- [`zarr_storage.experimental.backends`](experimental_backends.md):
  `MemoryBackend`, `LocalBackend`, and `ObjectStoreBackend` (needs the `obstore`
  extra).
- [`zarr_storage.experimental.testing`](experimental_testing.md): the conformance
  suite a backend runs (needs the `testing` extra).
