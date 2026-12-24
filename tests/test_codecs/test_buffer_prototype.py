"""Codecs and codec pipelines use the prototype they are given, not `zarr.config`.

A read or write takes a `BufferPrototype`; `zarr.config` names another
(`buffer` / `ndbuffer`). These tests set the two to different buffer kinds and
check that only the given prototype's kind appears: in the array a read
returns, in the values the store receives, and in the arrays each codec sees.

The second buffer kind is the fake device kind in `tests.test_codecs.buffer_kinds`,
which, like CuPy, refuses to be mixed with host memory.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field, replace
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
from zarr.core.chunk_utils import ChunkTransform, scatter_chunk
from zarr.core.codec_pipeline import AsyncChunkTransform, BatchedCodecPipeline
from zarr.core.config import config
from zarr.core.dtype import get_data_type_from_native_dtype
from zarr.storage import MemoryStore

from .buffer_kinds import (
    DEVICE_PROTOTYPE,
    DIRECTIONS,
    PIPELINES,
    UNUSABLE_CONFIG_DIRECTIONS,
    Direction,
    RecordingStore,
    host,
    install_fake_device_kind,
    round_trip,
)

if TYPE_CHECKING:
    from collections.abc import Iterable

    from zarr.abc.codec import Codec


@pytest.fixture(autouse=True)
def _host_refuses_device_arrays(monkeypatch: pytest.MonkeyPatch) -> None:
    install_fake_device_kind(monkeypatch)


# --- codecs of the shapes codecs from other packages take --------------------------


@dataclass(frozen=True)
class RecordingCodec:
    """Records each direction it runs in, so a test can tell the codec was not skipped."""

    calls: list[str] = field(default_factory=list, compare=False, hash=False)

    is_fixed_size = True

    def compute_encoded_size(self, input_byte_length: int, _chunk_spec: ArraySpec) -> int:
        return input_byte_length


@dataclass(frozen=True)
class ExpectPrototypeCodec(RecordingCodec, ArrayArrayCodec):
    """A no-op codec that fails unless its input has the exact type the spec's prototype names."""

    def to_dict(self) -> dict[str, Any]:
        return {"name": "test-expect-prototype"}

    def _check(self, chunk_array: NDBuffer, chunk_spec: ArraySpec, direction: str) -> NDBuffer:
        self.calls.append(direction)
        assert type(chunk_array) is chunk_spec.prototype.nd_buffer, (
            f"expected {chunk_spec.prototype.nd_buffer}, got {type(chunk_array)}"
        )
        return chunk_array

    def _encode_sync(self, chunk_array: NDBuffer, chunk_spec: ArraySpec) -> NDBuffer:
        return self._check(chunk_array, chunk_spec, "encode")

    def _decode_sync(self, chunk_array: NDBuffer, chunk_spec: ArraySpec) -> NDBuffer:
        return self._check(chunk_array, chunk_spec, "decode")

    async def _encode_single(self, chunk_array: NDBuffer, chunk_spec: ArraySpec) -> NDBuffer:
        return self._encode_sync(chunk_array, chunk_spec)

    async def _decode_single(self, chunk_array: NDBuffer, chunk_spec: ArraySpec) -> NDBuffer:
        return self._decode_sync(chunk_array, chunk_spec)


@dataclass(frozen=True)
class ExpectPrototypeBytesCodec(RecordingCodec, BytesBytesCodec):
    """The bytes-to-bytes twin of `ExpectPrototypeCodec`."""

    def to_dict(self) -> dict[str, Any]:
        return {"name": "test-expect-prototype-bytes"}

    def _check(self, chunk_bytes: Buffer, chunk_spec: ArraySpec, direction: str) -> Buffer:
        self.calls.append(direction)
        assert type(chunk_bytes) is chunk_spec.prototype.buffer, (
            f"expected {chunk_spec.prototype.buffer}, got {type(chunk_bytes)}"
        )
        return chunk_bytes

    def _encode_sync(self, chunk_bytes: Buffer, chunk_spec: ArraySpec) -> Buffer:
        return self._check(chunk_bytes, chunk_spec, "encode")

    def _decode_sync(self, chunk_bytes: Buffer, chunk_spec: ArraySpec) -> Buffer:
        return self._check(chunk_bytes, chunk_spec, "decode")

    async def _encode_single(self, chunk_bytes: Buffer, chunk_spec: ArraySpec) -> Buffer:
        return self._encode_sync(chunk_bytes, chunk_spec)

    async def _decode_single(self, chunk_bytes: Buffer, chunk_spec: ArraySpec) -> Buffer:
        return self._decode_sync(chunk_bytes, chunk_spec)


@dataclass(frozen=True)
class AsyncOnlyCodec(RecordingCodec, BytesBytesCodec):
    """A no-op codec with only the async interface, which builds its output from `zarr.config`.

    Like a codec written before both the sync interface and prototypes.
    """

    def to_dict(self) -> dict[str, Any]:
        return {"name": "test-async-only"}

    async def _encode_single(self, chunk_bytes: Buffer, chunk_spec: ArraySpec) -> Buffer:
        self.calls.append("encode")
        return default_buffer_prototype().buffer.from_bytes(chunk_bytes.to_bytes())

    async def _decode_single(self, chunk_bytes: Buffer, chunk_spec: ArraySpec) -> Buffer:
        self.calls.append("decode")
        return default_buffer_prototype().buffer.from_bytes(chunk_bytes.to_bytes())


@dataclass(frozen=True)
class ConfigBufferCodec(RecordingCodec, BytesBytesCodec):
    """A no-op codec that ignores `chunk_spec.prototype` and builds its output from `zarr.config`."""

    def to_dict(self) -> dict[str, Any]:
        return {"name": "test-config-buffer"}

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


@dataclass(frozen=True)
class ConfigArrayCodec(RecordingCodec, ArrayArrayCodec):
    """A no-op codec that ignores `chunk_spec.prototype` and builds its output from `zarr.config`."""

    def to_dict(self) -> dict[str, Any]:
        return {"name": "test-config-array"}

    def _convert(self, chunk_array: NDBuffer, direction: str) -> NDBuffer:
        self.calls.append(direction)
        return default_buffer_prototype().nd_buffer.from_numpy_array(chunk_array.as_numpy_array())

    def _encode_sync(self, chunk_array: NDBuffer, chunk_spec: ArraySpec) -> NDBuffer:
        return self._convert(chunk_array, "encode")

    def _decode_sync(self, chunk_array: NDBuffer, chunk_spec: ArraySpec) -> NDBuffer:
        return self._convert(chunk_array, "decode")

    async def _encode_single(self, chunk_array: NDBuffer, chunk_spec: ArraySpec) -> NDBuffer:
        return self._encode_sync(chunk_array, chunk_spec)

    async def _decode_single(self, chunk_array: NDBuffer, chunk_spec: ArraySpec) -> NDBuffer:
        return self._decode_sync(chunk_array, chunk_spec)


def _zarr_chain() -> list[Codec]:
    return [
        ExpectPrototypeCodec(),
        TransposeCodec(order=(1, 0)),
        BytesCodec(),
        GzipCodec(),
        Crc32cCodec(),
    ]


def _numcodecs_chain() -> list[Codec]:
    return [
        ExpectPrototypeCodec(),
        zarr_numcodecs.Delta(dtype="int32"),
        BytesCodec(),
        zarr_numcodecs.Zlib(),
        zarr_numcodecs.CRC32(),
    ]


def _async_only_chain() -> list[Codec]:
    """The async-only codec at the end of the chain and inside it, each next to a checking codec."""
    return [
        ExpectPrototypeCodec(),
        BytesCodec(),
        AsyncOnlyCodec(),
        ExpectPrototypeBytesCodec(),
        AsyncOnlyCodec(),
        Crc32cCodec(),
        AsyncOnlyCodec(),
    ]


def _config_chain() -> list[Codec]:
    """Codecs that ignore the prototype at each end of the chain and inside it.

    Each checking codec follows one that ignores the prototype in both
    directions, so it sees that codec's output after the chain converted it.
    """
    return [
        ConfigArrayCodec(),
        ExpectPrototypeCodec(),
        ConfigArrayCodec(),
        BytesCodec(),
        ConfigBufferCodec(),
        ExpectPrototypeBytesCodec(),
        ConfigBufferCodec(),
        GzipCodec(),
        ConfigBufferCodec(),
    ]


def _no_chain() -> list[Codec]:
    """For a v2 array, which takes numcodecs filters and compressors instead (see `_create`)."""
    return []


CHAINS = {
    "zarr": _zarr_chain,
    "numcodecs": _numcodecs_chain,
    "async-only": _async_only_chain,
    "ignores-prototype": _config_chain,
}
Layout = Literal["v3", "v3-sharded", "v3-sharded-index-at-start", "v3-nested-sharded", "v2"]
LAYOUT_CHAINS = [
    *(
        (layout, chain)
        for layout in ("v3", "v3-sharded", "v3-sharded-index-at-start", "v3-nested-sharded")
        for chain in CHAINS
    ),
    ("v2", "numcodecs-filters"),
]
# numcodecs codecs work on host memory only: on a device array (CuPy) they fail,
# with or without this module's conversions. The fake device array is a NumPy
# array underneath, so it would let them pass; these run with a host prototype only.
HOST_ONLY_CHAINS = ("numcodecs", "numcodecs-filters")


def _cases(directions: Iterable[Direction], layout_chains: Iterable[tuple[str, str]]) -> list[Any]:
    """The (direction, layout, chain) cases where the chain can run on the direction's prototype."""
    return [
        pytest.param(direction, layout, chain, id=f"{layout}-{chain}-{direction.name}")
        for direction in directions
        for layout, chain in layout_chains
        if chain not in HOST_ONLY_CHAINS or direction.prototype is cpu.buffer_prototype
    ]


def _chain_kwargs(chain: list[Codec]) -> dict[str, Any]:
    """Split a v3 codec chain into `create_array`'s filters, serializer and compressors."""
    return {
        "filters": [c for c in chain if isinstance(c, ArrayArrayCodec)],
        "serializer": next(c for c in chain if isinstance(c, ArrayBytesCodec)),
        "compressors": [c for c in chain if isinstance(c, BytesBytesCodec)],
    }


def _create(store: MemoryStore, layout: Layout, chain: list[Codec]) -> zarr.Array[Any]:
    """An (8, 8) int32 array of the given layout, with 2x2 chunks inside 4x4 shards.

    `v3-sharded-index-at-start` also encodes the shard index with `BytesCodec`
    alone: no checksum codec copies the index bytes to the host on the way.
    """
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
    sharding: dict[str, Any] = {"chunk_shape": (2, 2), "codecs": chain}
    if layout == "v3-nested-sharded":
        sharding["codecs"] = [ShardingCodec(chunk_shape=(1, 1), codecs=chain)]
    if layout == "v3-sharded-index-at-start":
        sharding["index_codecs"] = [BytesCodec()]
        sharding["index_location"] = "start"
    return zarr.create_array(
        store, chunks=(4, 4), serializer=ShardingCodec(**sharding), compressors=None, **common
    )


@pytest.mark.parametrize("pipeline", PIPELINES)
@pytest.mark.parametrize(("direction", "layout", "chain"), _cases(DIRECTIONS, LAYOUT_CHAINS))
def test_codecs_use_the_given_prototype(
    pipeline: str, direction: Direction, layout: Layout, chain: str
) -> None:
    """Reads and writes produce the given prototype's buffer kind, whatever `zarr.config` names.

    The chains cover zarr's codecs, zarr's numcodecs wrappers, a codec with no sync
    interface, and codecs that ignore the prototype and build their buffers from
    `zarr.config`; codecs from other packages take these shapes.
    """
    codecs = _no_chain() if layout == "v2" else CHAINS[chain]()
    store = RecordingStore()
    with config.set({**direction.buffer_config, "codec_pipeline.path": pipeline}):
        array = _create(store, layout, codecs)
        results = asyncio.run(round_trip(array, direction.prototype))
    for got, expected in results:
        assert type(got) is direction.array_type
        np.testing.assert_array_equal(host(got), expected)
    assert store.chunk_value_types == {direction.prototype.buffer}
    for codec in codecs:
        if isinstance(codec, RecordingCodec):
            assert {"encode", "decode"} <= set(codec.calls), codec


@pytest.mark.parametrize("direction", DIRECTIONS, ids=lambda d: d.name)
def test_v2_codec_decodes_into_the_given_prototype(direction: Direction) -> None:
    """`V2Codec` returns the spec's prototype's array kind, not the configured one.

    The pipeline copies a decoded chunk into an output buffer of the call's kind,
    so an array read alone would not show a decoded chunk of the wrong kind. No
    filters or compressor: numcodecs runs on host memory only, and a GPU v2 array
    without them is a real case.
    """
    zdtype = get_data_type_from_native_dtype(np.dtype("int32"))
    spec = ArraySpec(
        shape=(2, 2),
        dtype=zdtype,
        fill_value=zdtype.cast_scalar(0),
        config=ArrayConfig.from_dict({}),
        prototype=direction.prototype,
    )
    codec = V2Codec(filters=None, compressor=None)
    data = np.arange(4, dtype="int32").reshape(2, 2)
    chunk = direction.prototype.nd_buffer.from_numpy_array(data)
    with config.set(direction.buffer_config):
        encoded = codec._encode_sync(chunk, spec)
        assert encoded is not None
        decoded = codec._decode_sync(encoded, spec)
    assert type(decoded) is direction.prototype.nd_buffer
    np.testing.assert_array_equal(decoded.as_numpy_array(), data)


# Chains whose codecs all follow the prototype; the others read `zarr.config` by design.
PROTOTYPE_LAYOUT_CHAINS = [
    (layout, chain)
    for layout, chain in LAYOUT_CHAINS
    if chain in ("zarr", "numcodecs", "numcodecs-filters")
]


@pytest.mark.parametrize("pipeline", PIPELINES)
@pytest.mark.parametrize(
    ("direction", "layout", "chain"), _cases(UNUSABLE_CONFIG_DIRECTIONS, PROTOTYPE_LAYOUT_CHAINS)
)
def test_codecs_read_no_buffer_config(
    pipeline: str, direction: Direction, layout: Layout, chain: str
) -> None:
    """With a prototype given and codecs that follow it, no buffer is built from `zarr.config`."""
    codecs = _no_chain() if layout == "v2" else CHAINS[chain]()
    store = RecordingStore()
    # The array's metadata is written with the configured kind, so create it first.
    with config.set({"codec_pipeline.path": pipeline}):
        array = _create(store, layout, codecs)
    with config.set({**direction.buffer_config, "codec_pipeline.path": pipeline}):
        results = asyncio.run(round_trip(array, direction.prototype))
    for got, expected in results:
        assert type(got) is direction.array_type
        np.testing.assert_array_equal(host(got), expected)
    assert store.chunk_value_types == {direction.prototype.buffer}


def _other_kind(prototype: BufferPrototype) -> BufferPrototype:
    return DEVICE_PROTOTYPE if prototype is cpu.buffer_prototype else cpu.buffer_prototype


def _int32_spec(prototype: BufferPrototype) -> ArraySpec:
    zdtype = get_data_type_from_native_dtype(np.dtype("int32"))
    return ArraySpec(
        shape=(2, 2),
        dtype=zdtype,
        fill_value=zdtype.cast_scalar(0),
        config=ArrayConfig.from_dict({}),
        prototype=prototype,
    )


async def _run_chain(
    runner: str,
    direction: Literal["encode", "decode"],
    chunk: Any,
    spec: ArraySpec,
    codecs: tuple[Codec, ...] = (BytesCodec(),),
) -> Any:
    if runner == "chunk-transform":
        transform = ChunkTransform(codecs=codecs)
        if direction == "encode":
            return transform.encode_chunk(chunk, spec)
        return transform.decode_chunk(chunk, spec)
    if runner == "async-chunk-transform":
        async_transform = AsyncChunkTransform(codecs=codecs)
        if direction == "encode":
            return await async_transform.encode_chunk(chunk, spec)
        return await async_transform.decode_chunk(chunk, spec)
    pipeline = BatchedCodecPipeline.from_codecs(codecs)
    if direction == "encode":
        return next(iter(await pipeline.encode([(chunk, spec)])))
    return next(iter(await pipeline.decode([(chunk, spec)])))


RUNNERS = ["chunk-transform", "async-chunk-transform", "batched-pipeline"]


@pytest.mark.parametrize("runner", RUNNERS)
@pytest.mark.parametrize(
    "prototype", [cpu.buffer_prototype, DEVICE_PROTOTYPE], ids=["host", "device"]
)
def test_codec_chains_convert_input_of_another_kind(
    runner: str, prototype: BufferPrototype
) -> None:
    """A chain given a chunk of another buffer kind than its spec names converts it first.

    The shard index takes this route: its bytes arrive in the shard's kind, and
    its spec names host memory.
    """
    spec = _int32_spec(prototype)
    data = np.arange(4, dtype="int32").reshape(2, 2)
    other = _other_kind(prototype)
    encoded = asyncio.run(
        _run_chain(runner, "encode", other.nd_buffer.from_numpy_array(data), spec)
    )
    assert type(encoded) is prototype.buffer
    decoded = asyncio.run(
        _run_chain(runner, "decode", other.buffer.from_bytes(encoded.to_bytes()), spec)
    )
    assert type(decoded) is prototype.nd_buffer
    np.testing.assert_array_equal(decoded.as_numpy_array(), data)


@pytest.mark.parametrize(
    "prototype", [cpu.buffer_prototype, DEVICE_PROTOTYPE], ids=["host", "device"]
)
def test_scatter_chunk_converts_a_chunk_of_another_kind(prototype: BufferPrototype) -> None:
    """`scatter_chunk` converts a decoded chunk to the output's kind before assigning it.

    A partial decode hands the array-bytes codec's output straight to it.
    """
    spec = _int32_spec(prototype)
    data = np.arange(4, dtype="int32").reshape(2, 2)
    out = prototype.nd_buffer.create(shape=(2, 2), dtype="int32", fill_value=0)
    chunk = _other_kind(prototype).nd_buffer.from_numpy_array(data)
    scatter_chunk(
        chunk, out, chunk_spec=spec, out_selection=(slice(None), slice(None)), drop_axes=()
    )
    np.testing.assert_array_equal(out.as_numpy_array(), data)


@dataclass(frozen=True)
class SwitchPrototypeCodec(ArrayArrayCodec):
    """A no-op codec that names another prototype for the codecs after it."""

    target: BufferPrototype
    is_fixed_size = True

    def to_dict(self) -> dict[str, Any]:
        return {"name": "test-switch-prototype"}

    def compute_encoded_size(self, input_byte_length: int, _chunk_spec: ArraySpec) -> int:
        return input_byte_length

    def resolve_metadata(self, chunk_spec: ArraySpec) -> ArraySpec:
        return replace(chunk_spec, prototype=self.target)

    def _encode_sync(self, chunk_array: NDBuffer, chunk_spec: ArraySpec) -> NDBuffer:
        assert type(chunk_array) is chunk_spec.prototype.nd_buffer
        return chunk_array

    def _decode_sync(self, chunk_array: NDBuffer, chunk_spec: ArraySpec) -> NDBuffer:
        assert type(chunk_array) is chunk_spec.prototype.nd_buffer
        return chunk_array

    async def _encode_single(self, chunk_array: NDBuffer, chunk_spec: ArraySpec) -> NDBuffer:
        return self._encode_sync(chunk_array, chunk_spec)

    async def _decode_single(self, chunk_array: NDBuffer, chunk_spec: ArraySpec) -> NDBuffer:
        return self._decode_sync(chunk_array, chunk_spec)


@pytest.mark.parametrize("runner", RUNNERS)
@pytest.mark.parametrize(
    "prototype", [cpu.buffer_prototype, DEVICE_PROTOTYPE], ids=["host", "device"]
)
def test_codec_chains_give_each_codec_its_own_specs_kind(
    runner: str, prototype: BufferPrototype
) -> None:
    """A codec gets the kind its own spec names; the chain returns the kind the caller's spec names.

    `SwitchPrototypeCodec` names the other kind for the codecs after it, which
    `ExpectPrototypeCodec` checks. `ConfigArrayCodec`, first in the chain, returns
    the configured (host) kind from the decode, which the chain converts.
    """
    spec = _int32_spec(prototype)
    expect = ExpectPrototypeCodec()
    expect_bytes = ExpectPrototypeBytesCodec()
    codecs = (
        ConfigArrayCodec(),
        SwitchPrototypeCodec(target=_other_kind(prototype)),
        expect,
        BytesCodec(),
        expect_bytes,
    )
    data = np.arange(4, dtype="int32").reshape(2, 2)
    chunk = prototype.nd_buffer.from_numpy_array(data)
    encoded = asyncio.run(_run_chain(runner, "encode", chunk, spec, codecs))
    assert type(encoded) is prototype.buffer
    decoded = asyncio.run(_run_chain(runner, "decode", encoded, spec, codecs))
    assert type(decoded) is prototype.nd_buffer
    np.testing.assert_array_equal(decoded.as_numpy_array(), data)
    assert {"encode", "decode"} <= set(expect.calls)
    assert {"encode", "decode"} <= set(expect_bytes.calls)


@dataclass(frozen=True)
class AsyncOnlyRawFilterCodec(ArrayArrayCodec):
    """A no-op codec whose decode returns a NumPy array, not an `NDBuffer`; async interface only."""

    is_fixed_size = True

    def to_dict(self) -> dict[str, Any]:
        return {"name": "test-raw-filter"}

    def compute_encoded_size(self, input_byte_length: int, _chunk_spec: ArraySpec) -> int:
        return input_byte_length

    def _encode_raw(self, chunk_array: NDBuffer, chunk_spec: ArraySpec) -> NDBuffer:
        return chunk_array

    def _decode_raw(self, chunk_array: Any, chunk_spec: ArraySpec) -> Any:
        return np.asarray(chunk_array)

    async def _encode_single(self, chunk_array: NDBuffer, chunk_spec: ArraySpec) -> NDBuffer:
        return self._encode_raw(chunk_array, chunk_spec)

    async def _decode_single(self, chunk_array: Any, chunk_spec: ArraySpec) -> Any:
        return self._decode_raw(chunk_array, chunk_spec)


@dataclass(frozen=True)
class AsyncOnlyRawSerializerCodec(ArrayBytesCodec):
    """A codec whose decode takes `bytes` or a `Buffer` and returns a NumPy array; async only."""

    is_fixed_size = True

    def to_dict(self) -> dict[str, Any]:
        return {"name": "test-raw-serializer"}

    def compute_encoded_size(self, input_byte_length: int, _chunk_spec: ArraySpec) -> int:
        return input_byte_length

    def _encode_raw(self, chunk_array: NDBuffer, chunk_spec: ArraySpec) -> Buffer:
        return chunk_spec.prototype.buffer.from_bytes(chunk_array.as_numpy_array().tobytes())

    def _decode_raw(self, chunk_bytes: Any, chunk_spec: ArraySpec) -> Any:
        raw = chunk_bytes if isinstance(chunk_bytes, bytes) else chunk_bytes.to_bytes()
        dtype = chunk_spec.dtype.to_native_dtype()
        return np.frombuffer(raw, dtype=dtype).reshape(chunk_spec.shape)

    async def _encode_single(self, chunk_array: NDBuffer, chunk_spec: ArraySpec) -> Buffer:
        return self._encode_raw(chunk_array, chunk_spec)

    async def _decode_single(self, chunk_bytes: Any, chunk_spec: ArraySpec) -> Any:
        return self._decode_raw(chunk_bytes, chunk_spec)


@dataclass(frozen=True)
class AsyncOnlyRawBytesCodec(BytesBytesCodec):
    """A no-op codec whose decode returns `bytes`, not a `Buffer`; async interface only."""

    is_fixed_size = True

    def to_dict(self) -> dict[str, Any]:
        return {"name": "test-raw-bytes"}

    def compute_encoded_size(self, input_byte_length: int, _chunk_spec: ArraySpec) -> int:
        return input_byte_length

    def _encode_raw(self, chunk_bytes: Buffer, chunk_spec: ArraySpec) -> Buffer:
        return chunk_bytes

    def _decode_raw(self, chunk_bytes: Buffer, chunk_spec: ArraySpec) -> Any:
        return chunk_bytes.to_bytes()

    async def _encode_single(self, chunk_bytes: Buffer, chunk_spec: ArraySpec) -> Buffer:
        return self._encode_raw(chunk_bytes, chunk_spec)

    async def _decode_single(self, chunk_bytes: Buffer, chunk_spec: ArraySpec) -> Any:
        return self._decode_raw(chunk_bytes, chunk_spec)


@dataclass(frozen=True)
class RawFilterCodec(AsyncOnlyRawFilterCodec):
    """`AsyncOnlyRawFilterCodec` with the sync interface too."""

    def _encode_sync(self, chunk: Any, chunk_spec: ArraySpec) -> Any:
        return self._encode_raw(chunk, chunk_spec)

    def _decode_sync(self, chunk: Any, chunk_spec: ArraySpec) -> Any:
        return self._decode_raw(chunk, chunk_spec)


@dataclass(frozen=True)
class RawSerializerCodec(AsyncOnlyRawSerializerCodec):
    """`AsyncOnlyRawSerializerCodec` with the sync interface too."""

    def _encode_sync(self, chunk: Any, chunk_spec: ArraySpec) -> Any:
        return self._encode_raw(chunk, chunk_spec)

    def _decode_sync(self, chunk: Any, chunk_spec: ArraySpec) -> Any:
        return self._decode_raw(chunk, chunk_spec)


@dataclass(frozen=True)
class RawBytesCodec(AsyncOnlyRawBytesCodec):
    """`AsyncOnlyRawBytesCodec` with the sync interface too."""

    def _encode_sync(self, chunk: Any, chunk_spec: ArraySpec) -> Any:
        return self._encode_raw(chunk, chunk_spec)

    def _decode_sync(self, chunk: Any, chunk_spec: ArraySpec) -> Any:
        return self._decode_raw(chunk, chunk_spec)


@pytest.mark.parametrize("pipeline", PIPELINES)
@pytest.mark.parametrize("sharded", [False, True], ids=["v3", "v3-sharded"])
@pytest.mark.parametrize("sync", [True, False], ids=["sync", "async-only"])
def test_codecs_that_return_raw_arrays_and_bytes_keep_working(
    pipeline: str, sharded: bool, sync: bool
) -> None:
    """Decoded values that are not `Buffer`/`NDBuffer` pass through the chain unchanged.

    The codec contract asks for `Buffer`/`NDBuffer`, but codecs outside zarr
    whose decode returns a NumPy array or `bytes` could be written and read
    before the pipelines converted buffers, and still can. (A partial write
    through them failed before and still does: it merges into the raw array.)
    The sync-capable codecs run through the sync chain runner in the fused
    pipeline; the async-only ones through the async runner.
    """
    codecs: list[Codec] = (
        [RawFilterCodec(), RawSerializerCodec(), RawBytesCodec()]
        if sync
        else [AsyncOnlyRawFilterCodec(), AsyncOnlyRawSerializerCodec(), AsyncOnlyRawBytesCodec()]
    )
    common: dict[str, Any] = {"shape": (8, 8), "dtype": "int32", "fill_value": 0}
    with config.set({"codec_pipeline.path": pipeline}):
        if sharded:
            array = zarr.create_array(
                MemoryStore(),
                chunks=(4, 4),
                serializer=ShardingCodec(chunk_shape=(2, 2), codecs=codecs),
                compressors=None,
                **common,
            )
        else:
            array = zarr.create_array(
                MemoryStore(), chunks=(2, 2), **_chain_kwargs(codecs), **common
            )
        expected = np.arange(64, dtype="int32").reshape(8, 8)
        array[:] = expected
        full, part = array[:], array[1:6, 2:7]
    np.testing.assert_array_equal(full, expected)
    np.testing.assert_array_equal(part, expected[1:6, 2:7])
