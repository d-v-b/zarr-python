# zarr-storage

A Zarr-agnostic key-value storage layer: `Store` and `AsyncStore` views over
memory, local-filesystem and object-store backends, with conditional writes,
byte-range reads, reads into caller buffers, batches, and a conformance suite
any backend can run.

The API is pre-release and may change in any release.

```
pip install zarr-storage
```

- Documentation: https://zarr-storage.readthedocs.io/
- Design: [`DESIGN.md`](https://github.com/zarr-developers/zarr-python/blob/main/packages/zarr-storage/DESIGN.md)
- Changelog: [`CHANGELOG.md`](https://github.com/zarr-developers/zarr-python/blob/main/packages/zarr-storage/CHANGELOG.md)
