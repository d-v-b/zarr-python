"""
This module provides compatibility for [numcodecs][] in Zarr version 3.

These codecs were previously defined in [numcodecs][], and have now been moved to `zarr`.

```python
import numpy as np
import zarr
import zarr.codecs.numcodecs as numcodecs

store = zarr.storage.MemoryStore()
array = zarr.create_array(
    store=store,
    shape=(1024, 1024),
    chunks=(64, 64),
    dtype="uint32",
    filters=[numcodecs.Delta(dtype="uint32")],
    compressors=[numcodecs.BZ2(level=5)],
    overwrite=True
)
array[:] = np.arange(np.prod(array.shape), dtype=array.dtype).reshape(*array.shape)
```

!!! note
    Please note that the codecs in [zarr.codecs.numcodecs][] are not part of the Zarr version
    3 specification. Using these codecs might cause interoperability issues with other Zarr
    implementations.
"""

from __future__ import annotations

import asyncio
import math
from dataclasses import dataclass, replace
from functools import cached_property
from typing import TYPE_CHECKING, Any, ClassVar, Self

import numpy as np

from zarr.abc.codec import ArrayArrayCodec, ArrayBytesCodec, BytesBytesCodec
from zarr.abc.metadata import Metadata
from zarr.core.array_spec import ArrayConfig, ArraySpec
from zarr.core.buffer import default_buffer_prototype
from zarr.core.buffer.cpu import as_numpy_array_wrapper
from zarr.core.common import JSON, parse_named_configuration, product
from zarr.core.decode_limit import decode_with_limit
from zarr.dtype import UInt8, ZDType, parse_dtype
from zarr.registry import get_numcodec

if TYPE_CHECKING:
    from zarr.abc.numcodec import Numcodec
    from zarr.core.buffer import Buffer, NDBuffer
    from zarr.core.metadata.v3 import ChunkGridMetadata

CODEC_PREFIX = "numcodecs."


def _expect_name_prefix(codec_name: str) -> str:
    if not codec_name.startswith(CODEC_PREFIX):
        raise ValueError(
            f"Expected name to start with '{CODEC_PREFIX}'. Got {codec_name} instead."
        )  # pragma: no cover
    return codec_name.removeprefix(CODEC_PREFIX)


def _parse_codec_configuration(data: dict[str, JSON]) -> dict[str, JSON]:
    parsed_name, parsed_configuration = parse_named_configuration(data)
    if not parsed_name.startswith(CODEC_PREFIX):
        raise ValueError(
            f"Expected name to start with '{CODEC_PREFIX}'. Got {parsed_name} instead."
        )  # pragma: no cover
    id = _expect_name_prefix(parsed_name)
    return {"id": id, **parsed_configuration}


@dataclass(frozen=True)
class _NumcodecsCodec(Metadata):
    codec_name: str
    codec_config: dict[str, JSON]

    def __init_subclass__(cls, *, codec_name: str | None = None, **kwargs: Any) -> None:
        """To be used only when creating the actual public-facing codec class."""
        super().__init_subclass__(**kwargs)
        if codec_name is not None:
            namespace = codec_name

            cls_name = f"{CODEC_PREFIX}{namespace}.{cls.__name__}"
            cls.codec_name = f"{CODEC_PREFIX}{namespace}"
            cls.__doc__ = f"""
            See [{cls_name}][] for more details and parameters.
            """

    def __init__(self, **codec_config: JSON) -> None:
        if not self.codec_name:
            raise ValueError(
                "The codec name needs to be supplied through the `codec_name` attribute."
            )  # pragma: no cover
        unprefixed_codec_name = _expect_name_prefix(self.codec_name)

        if "id" not in codec_config:
            codec_config = {"id": unprefixed_codec_name, **codec_config}
        elif codec_config["id"] != unprefixed_codec_name:
            raise ValueError(
                f"Codec id does not match {unprefixed_codec_name}. Got: {codec_config['id']}."
            )  # pragma: no cover

        object.__setattr__(self, "codec_config", codec_config)

    @cached_property
    def _codec(self) -> Numcodec:
        return get_numcodec(self.codec_config)  # type: ignore[arg-type]

    @classmethod
    def from_dict(cls, data: dict[str, JSON]) -> Self:
        codec_config = _parse_codec_configuration(data)
        return cls(**codec_config)

    def to_dict(self) -> dict[str, JSON]:
        codec_config = self.codec_config.copy()
        codec_config.pop("id", None)
        return {
            "name": self.codec_name,
            "configuration": codec_config,
        }

    def compute_encoded_size(self, input_byte_length: int, chunk_spec: ArraySpec) -> int:
        raise NotImplementedError  # pragma: no cover

    # Override __repr__ because dynamically constructed classes don't seem to work otherwise
    def __repr__(self) -> str:
        codec_config = self.codec_config.copy()
        codec_config.pop("id", None)
        return f"{self.__class__.__name__}(codec_name={self.codec_name!r}, codec_config={codec_config!r})"


def _dtype_mismatch(out: np.ndarray[Any, Any], dtype: np.dtype[Any], codec_name: str) -> ValueError:
    return ValueError(
        f"The {codec_name!r} codec decoded a chunk to data type {out.dtype}, which does not "
        f"match the expected data type {dtype}."
    )


# The two functions below return the output of a numcodecs decoder with the shape and data type of
# `chunk_spec`, or raise ValueError. Never leave a difference in data type to NumPy to convert when
# the chunk is copied: that can change the values, and NumPy < 2.4.5 writes past the end of the
# output when it converts timedelta64 to a short string.
#
# Both accept any data type that casts as "equiv", which allows only a difference in byte order.
# That is safe to convert, and occurs because Zarr V3 metadata has no byte order: an array can be
# reopened with another one than the codec uses.


def _filter_output_as_chunk(
    out: np.ndarray[Any, Any], chunk_spec: ArraySpec, codec_name: str
) -> np.ndarray[Any, Any]:
    """
    Return the output of a filter as a chunk.

    The configuration of a filter names a data type of its own, and the encoder views the chunk as
    that data type. If the items have the same size, view the output as the data type of the chunk
    to undo it.
    """
    dtype = chunk_spec.dtype.to_native_dtype()
    if not np.can_cast(out.dtype, dtype, casting="equiv"):
        # the bytes of an array of objects or variable-length strings are references to memory
        is_reference = any(d.hasobject or d.kind == "T" for d in (out.dtype, dtype))
        if is_reference or out.dtype.itemsize != dtype.itemsize:
            raise _dtype_mismatch(out, dtype, codec_name)
        out = out.view(dtype)
    return out.reshape(chunk_spec.shape)


def _serializer_output_as_chunk(
    out: np.ndarray[Any, Any], chunk_spec: ArraySpec, codec_name: str
) -> np.ndarray[Any, Any]:
    """
    Return the output of a serializer (PCodec, ZFPY) as a chunk.

    An encoded chunk stores its own data type. That is the data type of the chunk, except that a
    signed integer of the same size stands in for:

    - datetime64 and timedelta64, which numcodecs passes to the serializer as int64.
    - float16, float32 and float64, because the `numcodecs.bitround` filter handed the bits of
      the rounded floats on as integers before it kept the data type it declares, so the chunks
      a serializer wrote after it store integers. Whether that filter comes before the serializer
      is not known here, so this is accepted for every array of floats.

    Undo only those. Any other data type means that the chunk was not encoded for this array.
    """
    dtype = chunk_spec.dtype.to_native_dtype()
    if not np.can_cast(out.dtype, dtype, casting="equiv"):
        stored_as_int = dtype.kind in "mM" or dtype in (np.float16, np.float32, np.float64)
        if not stored_as_int or out.dtype != np.dtype(f"i{dtype.itemsize}"):
            raise _dtype_mismatch(out, dtype, codec_name)
        out = out.view(dtype)
    return out.reshape(chunk_spec.shape)


class _NumcodecsBytesBytesCodec(_NumcodecsCodec, BytesBytesCodec):
    _encoded_size_is_bounded: ClassVar[bool] = True

    def __init__(self, **codec_config: JSON) -> None:
        super().__init__(**codec_config)

    def _decode_sync(self, chunk_data: Buffer, chunk_spec: ArraySpec) -> Buffer:
        return as_numpy_array_wrapper(
            lambda data: decode_with_limit(self._codec, data, chunk_spec._decode_limit),
            chunk_data,
            chunk_spec.prototype,
        )

    def _encode_sync(self, chunk_data: Buffer, chunk_spec: ArraySpec) -> Buffer:
        encoded = self._codec.encode(chunk_data.as_array_like())
        if isinstance(encoded, np.ndarray):  # Required for checksum codecs
            return chunk_spec.prototype.buffer.from_bytes(encoded.tobytes())
        return chunk_spec.prototype.buffer.from_bytes(encoded)

    async def _decode_single(self, chunk_data: Buffer, chunk_spec: ArraySpec) -> Buffer:
        return await asyncio.to_thread(self._decode_sync, chunk_data, chunk_spec)

    async def _encode_single(self, chunk_data: Buffer, chunk_spec: ArraySpec) -> Buffer:
        return await asyncio.to_thread(self._encode_sync, chunk_data, chunk_spec)


# numpy kinds of numbers: bool, integers, floats, complex, datetime64, timedelta64
_NUMERIC_KINDS = "biufcmM"


def _reinterpretable(source: np.dtype[Any], target: np.dtype[Any]) -> bool:
    # the bytes of an array of objects or variable-length strings are references to memory
    is_reference = any(d.hasobject or d.kind == "T" for d in (source, target))
    return source != target and source.itemsize == target.itemsize and not is_reference


def _to_numcodec(
    array: np.ndarray[Any, np.dtype[Any]], dtype: np.dtype[Any]
) -> np.ndarray[Any, np.dtype[Any]]:
    """Return `array`, of a dtype zarr declares, as the numcodecs-side `dtype`
    of the same item size.

    numcodecs filters work on buffers: they reinterpret their input with
    `.view(dtype)` and hand back whatever dtype they compute in, so a filter
    configured for another kind of the same width (e.g. `Delta(dtype="<i4")` on
    float32) works on the bits of the values, losslessly. A zarr codec instead
    exchanges arrays whose dtype is part of its contract. So this converts byte
    order by value in the array's own type (component by component, for
    complex and structured dtypes), then reinterprets the bits as `dtype`;
    `_from_numcodec` undoes it. Arrays of another item size, or whose items
    are references (objects, variable-length strings), are returned as is.
    """
    if not _reinterpretable(array.dtype, dtype):
        return array
    return array.astype(array.dtype.newbyteorder(dtype.byteorder), copy=False).view(dtype)


def _from_numcodec(
    array: np.ndarray[Any, np.dtype[Any]], dtype: np.dtype[Any]
) -> np.ndarray[Any, np.dtype[Any]]:
    """Return `array`, of a numcodecs-side dtype, as the zarr-side `dtype`:
    the inverse of `_to_numcodec`, reinterpreting the bits first and then
    converting byte order by value in `dtype`'s own type."""
    if not _reinterpretable(array.dtype, dtype):
        return array
    return array.view(dtype.newbyteorder(array.dtype.byteorder)).astype(dtype, copy=False)


class _NumcodecsArrayArrayCodec(_NumcodecsCodec, ArrayArrayCodec):
    """A numcodecs filter that keeps the array-to-array codec contract.

    `encode` takes an array of the chunk spec's dtype and returns one of the
    dtype and shape `resolve_metadata` declares; `decode` does the reverse.
    In between, the numcodecs filter sees its input with the dtype it is
    configured for (see `_to_numcodec` and `_from_numcodec`).
    """

    def __init__(self, **codec_config: JSON) -> None:
        super().__init__(**codec_config)

    def validate(
        self, *, shape: tuple[int, ...], dtype: ZDType[Any, Any], chunk_grid: ChunkGridMetadata
    ) -> None:
        # Build the numcodecs codec, which is otherwise done when the first chunk is encoded or
        # decoded, so that a configuration that `get_numcodec` refuses for security reasons is
        # refused when an array is created or opened. The filters in a shard are validated before
        # they are evolved, so fill in a data type that is missing from the configuration.
        spec = ArraySpec(
            shape=shape,
            dtype=dtype,
            fill_value=dtype.default_scalar(),
            config=ArrayConfig.from_dict({}),
            prototype=default_buffer_prototype(),
        )
        self.evolve_from_array_spec(spec)._codec  # noqa: B018

    def _numcodec_decoded_dtype(self, dtype: np.dtype[Any]) -> np.dtype[Any]:
        """The dtype the numcodecs filter views its input as when encoding an array of `dtype`."""
        return dtype

    def _numcodec_encoded_dtype(self, dtype: np.dtype[Any]) -> np.dtype[Any]:
        """The dtype the numcodecs filter encodes an array of `dtype` into."""
        return dtype

    def _check_encodable(self, received: np.dtype[Any], viewed: np.dtype[Any]) -> None:
        """Raise if the numcodecs filter, viewing `received` data as `viewed`,
        could write chunks it cannot read back. Checked on write, not when an
        array is opened, so existing arrays stay readable."""
        if viewed.itemsize != received.itemsize:
            raise ValueError(
                f"The {self.codec_name} filter is configured for data type {viewed.str!r}, "
                f"whose item size differs from that of the {received.str!r} data "
                "it receives, so it cannot encode it."
            )

    def _decode_sync(self, chunk_data: NDBuffer, chunk_spec: ArraySpec) -> NDBuffer:
        chunk_ndarray = np.ascontiguousarray(chunk_data.as_ndarray_like())
        # undoes the `_from_numcodec` that ended `_encode_sync`, e.g. for a struct
        # whose fields were converted to the array's byte order
        chunk_ndarray = _to_numcodec(
            chunk_ndarray, self._numcodec_encoded_dtype(chunk_ndarray.dtype)
        )
        out = _from_numcodec(self._codec.decode(chunk_ndarray), chunk_spec.dtype.to_native_dtype())
        return chunk_spec.prototype.nd_buffer.from_ndarray_like(
            _filter_output_as_chunk(out, chunk_spec, self.codec_name)
        )

    def _encode_sync(self, chunk_data: NDBuffer, chunk_spec: ArraySpec) -> NDBuffer:
        # numcodecs codecs flatten with order="A", so an F-contiguous chunk
        # would be encoded in transposed element order (gh-3558)
        chunk_ndarray = np.ascontiguousarray(chunk_data.as_ndarray_like())
        viewed = self._numcodec_decoded_dtype(chunk_ndarray.dtype)
        self._check_encodable(chunk_ndarray.dtype, viewed)
        chunk_ndarray = _to_numcodec(chunk_ndarray, viewed)
        resolved = self.resolve_metadata(chunk_spec)
        out = _from_numcodec(self._codec.encode(chunk_ndarray), resolved.dtype.to_native_dtype())
        # numcodecs filters return a flattened array; reshape it to the
        # output shape so downstream codecs receive the chunk shape that
        # resolve_metadata promised them (gh-4553)
        return chunk_spec.prototype.nd_buffer.from_ndarray_like(out.reshape(resolved.shape))

    async def _encode_single(self, chunk_data: NDBuffer, chunk_spec: ArraySpec) -> NDBuffer:
        return await asyncio.to_thread(self._encode_sync, chunk_data, chunk_spec)

    async def _decode_single(self, chunk_data: NDBuffer, chunk_spec: ArraySpec) -> NDBuffer:
        return await asyncio.to_thread(self._decode_sync, chunk_data, chunk_spec)


class _NumcodecsArrayBytesCodec(_NumcodecsCodec, ArrayBytesCodec):
    def __init__(self, **codec_config: JSON) -> None:
        super().__init__(**codec_config)

    def _decode_sync(self, chunk_data: Buffer, chunk_spec: ArraySpec) -> NDBuffer:
        chunk_bytes = chunk_data.to_bytes()
        out = self._codec.decode(chunk_bytes)
        return chunk_spec.prototype.nd_buffer.from_ndarray_like(
            _serializer_output_as_chunk(out, chunk_spec, self.codec_name)
        )

    def _encode_sync(self, chunk_data: NDBuffer, chunk_spec: ArraySpec) -> Buffer:
        # numcodecs codecs flatten with order="A", so an F-contiguous chunk
        # would be encoded in transposed element order (gh-3558)
        chunk_ndarray = np.ascontiguousarray(chunk_data.as_ndarray_like())
        out = self._codec.encode(chunk_ndarray)
        return chunk_spec.prototype.buffer.from_bytes(out)

    async def _encode_single(self, chunk_data: NDBuffer, chunk_spec: ArraySpec) -> Buffer:
        return await asyncio.to_thread(self._encode_sync, chunk_data, chunk_spec)

    async def _decode_single(self, chunk_data: Buffer, chunk_spec: ArraySpec) -> NDBuffer:
        return await asyncio.to_thread(self._decode_sync, chunk_data, chunk_spec)


# bytes-to-bytes codecs
class Blosc(_NumcodecsBytesBytesCodec, codec_name="blosc"):
    pass


class LZ4(_NumcodecsBytesBytesCodec, codec_name="lz4"):
    pass


class Zstd(_NumcodecsBytesBytesCodec, codec_name="zstd"):
    pass


class Zlib(_NumcodecsBytesBytesCodec, codec_name="zlib"):
    pass


class GZip(_NumcodecsBytesBytesCodec, codec_name="gzip"):
    pass


class BZ2(_NumcodecsBytesBytesCodec, codec_name="bz2"):
    pass


class LZMA(_NumcodecsBytesBytesCodec, codec_name="lzma"):
    pass


class Shuffle(_NumcodecsBytesBytesCodec, codec_name="shuffle"):
    def evolve_from_array_spec(self, array_spec: ArraySpec) -> Shuffle:
        if self.codec_config.get("elementsize") is None:
            dtype = array_spec.dtype.to_native_dtype()
            return Shuffle(**{**self.codec_config, "elementsize": dtype.itemsize})
        return self  # pragma: no cover


# array-to-array codecs ("filters")
class _NumcodecsDtypeAstypeCodec(_NumcodecsArrayArrayCodec):
    """A numcodecs filter configured with `dtype` (decoded) and `astype` (encoded)."""

    def _numcodec_decoded_dtype(self, dtype: np.dtype[Any]) -> np.dtype[Any]:
        return self._codec.dtype  # type: ignore[attr-defined,no-any-return]

    def _numcodec_encoded_dtype(self, dtype: np.dtype[Any]) -> np.dtype[Any]:
        return self._codec.astype  # type: ignore[attr-defined,no-any-return]

    def resolve_metadata(self, chunk_spec: ArraySpec) -> ArraySpec:
        # numcodecs encodes into `astype`, which defaults to `dtype`. A configured
        # `astype` is declared whatever the input, as it always was. Otherwise,
        # for numeric data, declaring `dtype` (not the input's dtype) hands the
        # next codec the kind of values the filter computed, e.g. the integer
        # deltas of `Delta(dtype="<i4")` on float32 rather than those integers'
        # bits read as floats. Raw bytes, strings and structs keep their own
        # dtype, which the filter's output bits are viewed back as, and so does
        # data of another item size than `dtype`, which the filter cannot
        # encode (see `_check_encodable`): declaring a multi-byte dtype there
        # would make `bytes` require an `endian` their stored metadata need
        # not have, and such arrays could no longer be opened.
        astype = self.codec_config.get("astype")
        if astype is None:
            dtype = self.codec_config.get("dtype")
            received = chunk_spec.dtype.to_native_dtype()
            if (
                dtype is None
                or received.kind not in _NUMERIC_KINDS
                or np.dtype(dtype).itemsize != received.itemsize  # type: ignore[call-overload]
            ):
                return chunk_spec
            astype = dtype
        return replace(chunk_spec, dtype=parse_dtype(np.dtype(astype), zarr_format=3))  # type: ignore[call-overload]


class Delta(_NumcodecsDtypeAstypeCodec, codec_name="delta"):
    def _check_encodable(self, received: np.dtype[Any], viewed: np.dtype[Any]) -> None:
        super()._check_encodable(received, viewed)
        # numcodecs Delta cannot sum datetime64 deltas back up, and in
        # timedelta64 arithmetic a NaT (the default fill value) turns every value
        # after it into NaT, losing data; integers of the same width wrap instead
        for name, dtype in (("dtype", viewed), ("astype", self._numcodec_encoded_dtype(viewed))):
            if dtype.kind in "mM":
                raise ValueError(
                    f"The {self.codec_name} filter's {name} is {dtype.str!r}, but it cannot "
                    "round-trip datetime64 or timedelta64 data; configure it with the "
                    "integer data type of the same width, e.g. '<i8'."
                )


class BitRound(_NumcodecsArrayArrayCodec, codec_name="bitround"):
    def _numcodec_decoded_dtype(self, dtype: np.dtype[Any]) -> np.dtype[Any]:
        # numcodecs BitRound looks up the number of mantissa bits by the
        # dtype's name, which only native-byte-order floats have
        return dtype.newbyteorder("=")


class FixedScaleOffset(_NumcodecsDtypeAstypeCodec, codec_name="fixedscaleoffset"):
    def evolve_from_array_spec(self, array_spec: ArraySpec) -> FixedScaleOffset:
        if self.codec_config.get("dtype") is None:
            dtype = array_spec.dtype.to_native_dtype()
            return FixedScaleOffset(**{**self.codec_config, "dtype": str(dtype)})
        return self


class Quantize(_NumcodecsDtypeAstypeCodec, codec_name="quantize"):
    def __init__(self, **codec_config: JSON) -> None:
        super().__init__(**codec_config)

    def evolve_from_array_spec(self, array_spec: ArraySpec) -> Quantize:
        if self.codec_config.get("dtype") is None:
            dtype = array_spec.dtype.to_native_dtype()
            return Quantize(**{**self.codec_config, "dtype": str(dtype)})
        return self


class PackBits(_NumcodecsArrayArrayCodec, codec_name="packbits"):
    def resolve_metadata(self, chunk_spec: ArraySpec) -> ArraySpec:
        return replace(
            chunk_spec,
            shape=(1 + math.ceil(product(chunk_spec.shape) / 8),),
            dtype=UInt8(),
        )

    # todo: remove this type: ignore when this class can be defined w.r.t.
    # a single zarr dtype API
    def validate(self, *, dtype: ZDType[Any, Any], **_kwargs: Any) -> None:
        # this is bugged and will fail
        _dtype = dtype.to_native_dtype()
        if _dtype != np.dtype("bool"):
            raise ValueError(f"Packbits filter requires bool dtype. Got {dtype}.")


class AsType(_NumcodecsArrayArrayCodec, codec_name="astype"):
    def _numcodec_decoded_dtype(self, dtype: np.dtype[Any]) -> np.dtype[Any]:
        return self._codec.decode_dtype  # type: ignore[attr-defined,no-any-return]

    # no decoding hook: `resolve_metadata` declares `encode_dtype` itself, so the
    # array `decode` receives already has the dtype numcodecs views it as

    def resolve_metadata(self, chunk_spec: ArraySpec) -> ArraySpec:
        dtype = parse_dtype(np.dtype(self.codec_config["encode_dtype"]), zarr_format=3)  # type: ignore[arg-type]
        return replace(chunk_spec, dtype=dtype)

    def evolve_from_array_spec(self, array_spec: ArraySpec) -> AsType:
        if self.codec_config.get("decode_dtype") is None:
            # TODO: remove these coverage exemptions the correct way, i.e. with tests
            dtype = array_spec.dtype.to_native_dtype()  # pragma: no cover
            return AsType(**{**self.codec_config, "decode_dtype": str(dtype)})  # pragma: no cover
        return self


# bytes-to-bytes checksum codecs
class _NumcodecsChecksumCodec(_NumcodecsBytesBytesCodec):
    is_fixed_size = True

    def compute_encoded_size(self, input_byte_length: int, chunk_spec: ArraySpec) -> int:
        return input_byte_length + 4  # pragma: no cover


class CRC32(_NumcodecsChecksumCodec, codec_name="crc32"):
    pass


class CRC32C(_NumcodecsChecksumCodec, codec_name="crc32c"):
    pass


class Adler32(_NumcodecsChecksumCodec, codec_name="adler32"):
    pass


class Fletcher32(_NumcodecsChecksumCodec, codec_name="fletcher32"):
    pass


class JenkinsLookup3(_NumcodecsChecksumCodec, codec_name="jenkins_lookup3"):
    pass


# array-to-bytes codecs
class PCodec(_NumcodecsArrayBytesCodec, codec_name="pcodec"):
    pass


class ZFPY(_NumcodecsArrayBytesCodec, codec_name="zfpy"):
    pass
