"""Codecs build their buffers from the prototype they are given, not from `zarr.config`.

A read or write takes a `BufferPrototype`; `zarr.config` names another
(`buffer` / `ndbuffer`). These tests set the two to different buffer kinds and
check that only the given prototype's kind appears: in the array a read
returns, in the values the store receives, and in the arrays each codec sees.

The test buffer kind (`TestBuffer` / `NDBufferUsingTestNDArrayLike`) subclasses
the CPU kind, so the tests compare exact types: a value of the configured kind
leaking out would otherwise pass an `isinstance` check.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import numcodecs
import numpy as np
import pytest

import zarr
from zarr.abc.codec import ArrayArrayCodec, ArrayBytesCodec, BytesBytesCodec
from zarr.codecs import (
    BytesCodec,
    Crc32cCodec,
    GzipCodec,
    ShardingCodec,
    TransposeCodec,
)
from zarr.codecs import numcodecs as zarr_numcodecs
from zarr.codecs._v2 import V2Codec
from zarr.core.array_spec import ArrayConfig, ArraySpec
from zarr.core.buffer import Buffer, BufferPrototype, NDBuffer, cpu, default_buffer_prototype
from zarr.core.config import config
from zarr.core.dtype import get_data_type_from_native_dtype
from zarr.registry import fully_qualified_name, register_buffer, register_ndbuffer
from zarr.storage import MemoryStore
from zarr.testing.buffer import NDBufferUsingTestNDArrayLike, TestBuffer, TestNDArrayLike

if TYPE_CHECKING:
    from zarr.abc.codec import Codec

TEST_PROTOTYPE = BufferPrototype(buffer=TestBuffer, nd_buffer=NDBufferUsingTestNDArrayLike)
TEST_CONFIG = {
    "buffer": fully_qualified_name(TestBuffer),
    "ndbuffer": fully_qualified_name(NDBufferUsingTestNDArrayLike),
}
PIPELINES = (
    "zarr.core.codec_pipeline.BatchedCodecPipeline",
    "zarr.core.codec_pipeline.FusedCodecPipeline",
)


@dataclass(frozen=True)
class Direction:
    """A prototype to call with, and a `zarr.config` naming a different buffer kind."""

    name: str
    prototype: BufferPrototype
    buffer_config: dict[str, str]
    array_type: type[np.ndarray[Any, Any]]


DIRECTIONS = (
    # The configured kind is the test kind; the call asks for the CPU kind.
    Direction("config-test-call-cpu", cpu.buffer_prototype, TEST_CONFIG, np.ndarray),
    # The configured kind is the default CPU kind; the call asks for the test kind.
    Direction("config-cpu-call-test", TEST_PROTOTYPE, {}, TestNDArrayLike),
)


@pytest.fixture(autouse=True)
def _register_test_buffers() -> None:
    register_buffer(TestBuffer)
    register_ndbuffer(NDBufferUsingTestNDArrayLike)


class RecordingStore(MemoryStore):
    """A `MemoryStore` that records the type of every chunk value written to it."""

    def __init__(self) -> None:
        super().__init__()
        self.chunk_value_types: set[type[Buffer]] = set()

    def _record(self, key: str, value: Buffer) -> None:
        if not key.endswith((".json", ".zarray", ".zattrs", ".zgroup")):
            self.chunk_value_types.add(type(value))

    async def set(self, key: str, value: Buffer, byte_range: tuple[int, int] | None = None) -> None:
        self._record(key, value)
        await super().set(key, value, byte_range)

    def set_sync(self, key: str, value: Buffer) -> None:
        self._record(key, value)
        super().set_sync(key, value)


@dataclass(frozen=True)
class ExpectPrototypeCodec(ArrayArrayCodec):
    """A no-op codec that fails unless its input has the exact type the spec's prototype names.

    Placed first in a codec chain, it sees the array the pipeline hands to the
    codecs on encode, and the array the rest of the chain decodes on decode.
    """

    is_fixed_size = True

    def to_dict(self) -> dict[str, Any]:
        return {"name": "test-expect-prototype"}

    def compute_encoded_size(self, input_byte_length: int, _chunk_spec: ArraySpec) -> int:
        return input_byte_length

    def _check(self, chunk_array: NDBuffer, chunk_spec: ArraySpec) -> NDBuffer:
        assert type(chunk_array) is chunk_spec.prototype.nd_buffer, (
            f"expected {chunk_spec.prototype.nd_buffer}, got {type(chunk_array)}"
        )
        return chunk_array

    _encode_sync = _check
    _decode_sync = _check

    async def _encode_single(self, chunk_array: NDBuffer, chunk_spec: ArraySpec) -> NDBuffer:
        return self._check(chunk_array, chunk_spec)

    async def _decode_single(self, chunk_array: NDBuffer, chunk_spec: ArraySpec) -> NDBuffer:
        return self._check(chunk_array, chunk_spec)


@dataclass(frozen=True)
class AsyncOnlyCodec(BytesBytesCodec):
    """A no-op codec with only the async interface, like codecs written before the sync one."""

    is_fixed_size = True

    def to_dict(self) -> dict[str, Any]:
        return {"name": "test-async-only"}

    def compute_encoded_size(self, input_byte_length: int, _chunk_spec: ArraySpec) -> int:
        return input_byte_length

    async def _encode_single(self, chunk_bytes: Buffer, chunk_spec: ArraySpec) -> Buffer:
        return chunk_bytes

    async def _decode_single(self, chunk_bytes: Buffer, chunk_spec: ArraySpec) -> Buffer:
        return chunk_bytes


@dataclass(frozen=True)
class ConfigBufferCodec(BytesBytesCodec):
    """A no-op codec that ignores `chunk_spec.prototype` and builds its output from `zarr.config`.

    Stands for a codec written outside zarr that predates prototypes. It records
    that it ran, so a test can tell it was not skipped.
    """

    is_fixed_size = True
    calls: list[str] = field(default_factory=list, compare=False, hash=False)

    def to_dict(self) -> dict[str, Any]:
        return {"name": "test-config-buffer"}

    def compute_encoded_size(self, input_byte_length: int, _chunk_spec: ArraySpec) -> int:
        return input_byte_length

    def _convert(self, chunk_bytes: Buffer, direction: str) -> Buffer:
        self.calls.append(direction)
        return default_buffer_prototype().buffer.from_bytes(chunk_bytes.to_bytes())

    def _encode_sync(self, chunk_bytes: Buffer, chunk_spec: ArraySpec) -> Buffer:
        return self._convert(chunk_bytes, "encode")

    def _decode_sync(self, chunk_bytes: Buffer, chunk_spec: ArraySpec) -> Buffer:
        return self._convert(chunk_bytes, "decode")

    async def _encode_single(self, chunk_bytes: Buffer, chunk_spec: ArraySpec) -> Buffer:
        return self._encode_sync(chunk_bytes, chunk_spec)

    async def _decode_single(self, chunk_bytes: Buffer, chunk_spec: ArraySpec) -> Buffer:
        return self._decode_sync(chunk_bytes, chunk_spec)


def _zarr_chain() -> list[Codec]:
    return [ExpectPrototypeCodec(), TransposeCodec(order=(1, 0)), BytesCodec(), GzipCodec()]


def _numcodecs_chain() -> list[Codec]:
    return [
        ExpectPrototypeCodec(),
        zarr_numcodecs.Delta(dtype="<i4"),
        BytesCodec(),
        zarr_numcodecs.Zlib(),
        zarr_numcodecs.CRC32(),
    ]


def _async_only_chain() -> list[Codec]:
    return [ExpectPrototypeCodec(), BytesCodec(), AsyncOnlyCodec(), Crc32cCodec()]


CHAINS = {"zarr": _zarr_chain, "numcodecs": _numcodecs_chain, "async-only": _async_only_chain}
Layout = Literal["v3", "v3-sharded", "v3-nested-sharded", "v2"]


def _chain_kwargs(chain: list[Codec]) -> dict[str, Any]:
    """Split a v3 codec chain into `create_array`'s filters, serializer and compressors."""
    return {
        "filters": [c for c in chain if isinstance(c, ArrayArrayCodec)],
        "serializer": next(c for c in chain if isinstance(c, ArrayBytesCodec)),
        "compressors": [c for c in chain if isinstance(c, BytesBytesCodec)],
    }


def _create(store: MemoryStore, layout: Layout, chain: list[Codec]) -> zarr.Array[Any]:
    """An (8, 8) int32 array of the given layout, with 2x2 chunks inside 4x4 shards."""
    common: dict[str, Any] = {"shape": (8, 8), "dtype": "int32", "fill_value": 0}
    if layout == "v2":
        return zarr.create_array(
            store,
            zarr_format=2,
            chunks=(2, 2),
            filters=[numcodecs.Delta(dtype="<i4")],
            compressors=numcodecs.Zlib(),
            **common,
        )
    if layout == "v3":
        return zarr.create_array(store, chunks=(2, 2), **_chain_kwargs(chain), **common)
    inner: list[Codec] = chain
    if layout == "v3-nested-sharded":
        inner = [ShardingCodec(chunk_shape=(1, 1), codecs=chain)]
    return zarr.create_array(
        store,
        chunks=(4, 4),
        serializer=ShardingCodec(chunk_shape=(2, 2), codecs=inner),
        compressors=None,
        **common,
    )


async def _round_trip(
    array: zarr.Array[Any], prototype: BufferPrototype
) -> list[tuple[Any, np.ndarray[Any, Any]]]:
    """Write all of `array`, then part of it, then read all and part of it back.

    Returns each read result with its expected value. The partial write and read
    each cross inner-chunk and shard boundaries.
    """
    async_array = array._async_array
    expected = np.arange(64, dtype="int32").reshape(8, 8)
    await async_array.setitem((slice(None), slice(None)), expected, prototype=prototype)
    await async_array.setitem(
        (slice(1, 5), slice(3, 6)), np.full((4, 3), -7, dtype="int32"), prototype=prototype
    )
    expected[1:5, 3:6] = -7
    full = await async_array.getitem((slice(None), slice(None)), prototype=prototype)
    part = await async_array.getitem((slice(1, 6), slice(2, 7)), prototype=prototype)
    return [(full, expected), (part, expected[1:6, 2:7])]


# A v2 array takes numcodecs filters and compressors, not a codec chain (see `_create`).
LAYOUT_CHAINS = [
    *((layout, chain) for layout in ("v3", "v3-sharded", "v3-nested-sharded") for chain in CHAINS),
    ("v2", "numcodecs"),
]


@pytest.mark.parametrize("pipeline", PIPELINES)
@pytest.mark.parametrize("direction", DIRECTIONS, ids=lambda d: d.name)
@pytest.mark.parametrize(("layout", "chain"), LAYOUT_CHAINS)
def test_codecs_use_the_given_prototype(
    pipeline: str, direction: Direction, layout: Layout, chain: str
) -> None:
    """Reads and writes produce the given prototype's buffer kind, whatever `zarr.config` names.

    The `numcodecs` chain uses zarr's numcodecs wrappers and the `async-only`
    chain a codec with no sync interface, both of the shape codecs from other
    packages take. v2 arrays always use numcodecs filters and compressors.
    """
    store = RecordingStore()
    with config.set({**direction.buffer_config, "codec_pipeline.path": pipeline}):
        array = _create(store, layout, CHAINS[chain]())
        results = asyncio.run(_round_trip(array, direction.prototype))
        for got, expected in results:
            assert type(got) is direction.array_type
            np.testing.assert_array_equal(got, expected)
    assert store.chunk_value_types == {direction.prototype.buffer}


@pytest.mark.parametrize("pipeline", PIPELINES)
@pytest.mark.parametrize("direction", DIRECTIONS, ids=lambda d: d.name)
def test_sharding_converts_buffers_from_codecs_that_ignore_the_prototype(
    pipeline: str, direction: Direction
) -> None:
    """A shard gets the given prototype's buffer kind even when an inner codec ignores it.

    `ConfigBufferCodec` returns buffers of the configured kind. The sharding codec
    converts them before they reach the shard it writes or the reads it serves.
    """
    codec = ConfigBufferCodec()
    store = RecordingStore()
    with config.set({**direction.buffer_config, "codec_pipeline.path": pipeline}):
        array = _create(store, "v3-sharded", [BytesCodec(), codec])
        results = asyncio.run(_round_trip(array, direction.prototype))
        for got, expected in results:
            assert type(got) is direction.array_type
            np.testing.assert_array_equal(got, expected)
    assert store.chunk_value_types == {direction.prototype.buffer}
    assert {"encode", "decode"} <= set(codec.calls)


@pytest.mark.parametrize("direction", DIRECTIONS, ids=lambda d: d.name)
def test_v2_codec_decodes_into_the_given_prototype(direction: Direction) -> None:
    """`V2Codec` returns the spec's prototype's array kind, not the configured one.

    The pipeline copies a decoded chunk into an output buffer of the call's kind,
    so an array read alone would not show a decoded chunk of the wrong kind.
    """
    zdtype = get_data_type_from_native_dtype(np.dtype("int32"))
    spec = ArraySpec(
        shape=(2, 2),
        dtype=zdtype,
        fill_value=zdtype.cast_scalar(0),
        config=ArrayConfig.from_dict({}),
        prototype=direction.prototype,
    )
    codec = V2Codec(filters=(numcodecs.Delta(dtype="<i4"),), compressor=numcodecs.Zlib())
    chunk = direction.prototype.nd_buffer.from_numpy_array(
        np.arange(4, dtype="int32").reshape(2, 2)
    )
    with config.set(direction.buffer_config):
        encoded = codec._encode_sync(chunk, spec)
        assert encoded is not None
        decoded = codec._decode_sync(encoded, spec)
    assert type(decoded) is direction.prototype.nd_buffer
    np.testing.assert_array_equal(decoded.as_numpy_array(), chunk.as_numpy_array())
