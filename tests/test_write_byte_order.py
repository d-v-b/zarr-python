"""
Byte order of written values as the codec pipeline sees it.

A codec's `encode` receives arrays in the native dtype of the chunk spec it is given.
Values whose dtype differs from the array's only in byte order must be converted before
they reach the codecs, whatever any particular codec would tolerate.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

import zarr
from zarr.abc.codec import ArrayArrayCodec

if TYPE_CHECKING:
    from zarr.core.array_spec import ArraySpec
    from zarr.core.buffer import NDBuffer


@dataclass(frozen=True)
class _RecordEncodedDtype(ArrayArrayCodec):
    """
    Test-only identity codec that records the dtype of every array it encodes, next to the
    native dtype of the chunk spec it was given.
    """

    is_fixed_size = True
    # (received dtype, chunk spec native dtype) pairs, one per encoded array.
    seen: list[tuple[np.dtype[Any], np.dtype[Any]]] = field(default_factory=list, compare=False)

    def to_dict(self) -> dict[str, Any]:
        return {"name": "_record_encoded_dtype"}

    def resolve_metadata(self, chunk_spec: ArraySpec) -> ArraySpec:
        return chunk_spec

    def compute_encoded_size(self, input_byte_length: int, _spec: ArraySpec) -> int:
        return input_byte_length

    def _record(self, chunk_array: NDBuffer, chunk_spec: ArraySpec) -> NDBuffer:
        self.seen.append((chunk_array.as_ndarray_like().dtype, chunk_spec.dtype.to_native_dtype()))
        return chunk_array

    def _encode_sync(self, chunk_array: NDBuffer, chunk_spec: ArraySpec) -> NDBuffer:
        return self._record(chunk_array, chunk_spec)

    def _decode_sync(self, chunk_array: NDBuffer, chunk_spec: ArraySpec) -> NDBuffer:
        return chunk_array

    async def _encode_single(self, chunk_array: NDBuffer, chunk_spec: ArraySpec) -> NDBuffer:
        return self._record(chunk_array, chunk_spec)

    async def _decode_single(self, chunk_array: NDBuffer, chunk_spec: ArraySpec) -> NDBuffer:
        return chunk_array


@pytest.mark.parametrize(
    "codec_pipeline",
    [
        "zarr.core.codec_pipeline.BatchedCodecPipeline",
        "zarr.core.codec_pipeline.FusedCodecPipeline",
    ],
)
@pytest.mark.parametrize("sharded", [False, True], ids=["unsharded", "sharded"])
@pytest.mark.parametrize(
    "selection",
    [slice(0, 4), slice(1, 2), slice(0, 3)],
    ids=["whole-chunks", "partial-chunk", "whole-and-partial-chunks"],
)
# "<" is little-endian and ">" is big-endian, so each pair below covers a value in the
# array's byte order and a value in the opposite one, on hosts of either byte order.
@pytest.mark.parametrize("value_byteorder", ["<", ">"])
@pytest.mark.parametrize("array_byteorder", ["<", ">"])
@pytest.mark.parametrize("kind", ["i4", "f8", "c8"])
def test_written_values_reach_codecs_in_array_byte_order(
    codec_pipeline: str,
    sharded: bool,
    selection: slice,
    value_byteorder: str,
    array_byteorder: str,
    kind: str,
) -> None:
    """
    Every array an array-to-array codec encodes has the native dtype of its chunk spec,
    in that dtype's byte order, and the written values read back unchanged.

    Regression test: values whose dtype differed from the array's only in byte order were
    not converted when the write covered whole chunks, because the check compared
    `dtype.name`, which ignores byte order. The codecs then received the value's bytes in
    the wrong byte order.
    """
    array_dtype = np.dtype(f"{array_byteorder}{kind}")
    # With shards of 4 elements and inner chunks of 2, "whole-chunks" covers one whole shard
    # and "whole-and-partial-chunks" covers one whole inner chunk.
    shards = (4,) if sharded else None
    value = np.arange(1, selection.stop - selection.start + 1).astype(f"{value_byteorder}{kind}")
    recorder = _RecordEncodedDtype()
    with zarr.config.set({"codec_pipeline.path": codec_pipeline}):
        arr = zarr.create_array(
            {},
            shape=(8,),
            chunks=(2,),
            shards=shards,
            dtype=array_dtype,
            fill_value=0,
            filters=[recorder],
        )
        expected = np.zeros(8, dtype=array_dtype)
        expected[selection] = value
        arr[selection] = value
        actual = arr[:]
    # Values that equal the fill value everywhere skip encoding, so check it happened.
    assert recorder.seen
    assert [received for received, _ in recorder.seen] == [native for _, native in recorder.seen]
    assert all(native == array_dtype for _, native in recorder.seen)
    np.testing.assert_array_equal(actual, expected)
