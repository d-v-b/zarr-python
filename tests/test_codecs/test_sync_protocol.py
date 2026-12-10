from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from zarr.abc.codec import SupportsSyncCodec
from zarr.codecs import (
    BloscCodec,
    BytesCodec,
    Crc32cCodec,
    GzipCodec,
    TransposeCodec,
    VLenBytesCodec,
    VLenUTF8Codec,
    ZstdCodec,
)
from zarr.core.array_spec import ArrayConfig, ArraySpec
from zarr.core.buffer import default_buffer_prototype
from zarr.core.dtype import get_data_type_from_native_dtype

if TYPE_CHECKING:
    from zarr.abc.codec import Codec
    from zarr.core.buffer import Buffer


@pytest.mark.parametrize(
    "codec",
    [
        ZstdCodec(),
        Crc32cCodec(),
        GzipCodec(),
        BytesCodec(),
        BloscCodec(),
        TransposeCodec(order=(0, 1)),
        VLenUTF8Codec(),
        VLenBytesCodec(),
    ],
    ids=lambda codec: type(codec).__name__,
)
def test_codec_supports_sync(codec: Codec) -> None:
    assert isinstance(codec, SupportsSyncCodec)


@pytest.mark.parametrize(
    "codec",
    [
        ZstdCodec(level=1),
        Crc32cCodec(),
        GzipCodec(level=1),
        BloscCodec(typesize=8),
    ],
    ids=lambda codec: type(codec).__name__,
)
def test_bytes_to_bytes_codec_sync_roundtrip(codec: SupportsSyncCodec[Buffer, Buffer]) -> None:
    arr = np.arange(100, dtype="float64")
    zdtype = get_data_type_from_native_dtype(arr.dtype)
    spec = ArraySpec(
        shape=arr.shape,
        dtype=zdtype,
        fill_value=zdtype.cast_scalar(0),
        config=ArrayConfig(order="C", write_empty_chunks=True),
        prototype=default_buffer_prototype(),
    )
    buf = default_buffer_prototype().buffer.from_array_like(arr.view("B"))

    encoded = codec._encode_sync(buf, spec)
    assert encoded is not None
    decoded = codec._decode_sync(encoded, spec)
    result = np.frombuffer(decoded.as_numpy_array(), dtype="float64")
    np.testing.assert_array_equal(arr, result)
