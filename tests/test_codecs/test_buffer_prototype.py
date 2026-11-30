"""Codecs and codec pipelines use the prototype they are given, not `zarr.config`.

A read or write takes a `BufferPrototype`; `zarr.config` names another
(`buffer` / `ndbuffer`). These tests set the two to different buffer kinds and
check that only the given prototype's kind appears: in the array a read
returns, in the values the store receives, and in the arrays each codec sees.

The second buffer kind is a fake device kind that, like CuPy, refuses to be
mixed with host memory: host buffers refuse to hold its arrays, and its arrays
refuse to be combined with host arrays. So a buffer of the wrong kind fails
here as it would on a GPU, instead of passing silently on the CPU.
"""

from __future__ import annotations

import asyncio
import warnings
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, Self

import numcodecs
import numpy as np
import numpy.typing as npt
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
from zarr.core.buffer import Buffer, BufferPrototype, NDBuffer, core, cpu, default_buffer_prototype
from zarr.core.chunk_utils import ChunkTransform, scatter_chunk
from zarr.core.codec_pipeline import AsyncChunkTransform, BatchedCodecPipeline
from zarr.core.config import config
from zarr.core.dtype import get_data_type_from_native_dtype
from zarr.errors import ZarrUserWarning
from zarr.registry import fully_qualified_name, register_buffer, register_ndbuffer
from zarr.storage import MemoryStore

if TYPE_CHECKING:
    from collections.abc import Iterable

    from zarr.abc.codec import Codec


# --- a fake device buffer kind ----------------------------------------------------


def _is_host_array(value: object) -> bool:
    return isinstance(value, np.ndarray) and not isinstance(value, DeviceArray) and value.ndim > 0


class DeviceArray(np.ndarray[Any, np.dtype[Any]]):
    """An array in fake device memory: combining it with a host array raises, as in CuPy."""

    def __array_ufunc__(self, ufunc: Any, method: str, *inputs: Any, **kwargs: Any) -> Any:
        if any(_is_host_array(x) for x in inputs):
            raise TypeError(f"{ufunc} mixes host and device arrays")
        args = [x.view(np.ndarray) if isinstance(x, DeviceArray) else x for x in inputs]
        if "out" in kwargs:
            kwargs["out"] = tuple(
                o.view(np.ndarray) if isinstance(o, DeviceArray) else o for o in kwargs["out"]
            )
        result = getattr(ufunc, method)(*args, **kwargs)
        return result.view(DeviceArray) if isinstance(result, np.ndarray) else result

    def __array_function__(self, func: Any, types: Any, args: Any, kwargs: Any) -> Any:
        flat = [a for arg in args for a in (arg if isinstance(arg, list | tuple) else [arg])]
        if any(_is_host_array(a) for a in flat):
            raise TypeError(f"{func.__name__} mixes host and device arrays")
        return super().__array_function__(func, types, args, kwargs)


def _to_device(array: npt.ArrayLike) -> Any:
    """Copy `array` to fake device memory, as `cupy.asarray` copies a host array."""
    return np.array(array, copy=True).view(DeviceArray)


def _to_host(array: Any) -> npt.NDArray[Any]:
    """Copy a fake device array to host memory, as `cupy.asnumpy` does."""
    return np.array(array.view(np.ndarray), copy=True)


class DeviceBuffer(core.Buffer):
    """A `Buffer` in fake device memory, modeled on `zarr.core.buffer.gpu.Buffer`."""

    def __init__(self, array_like: Any) -> None:
        data: Any = array_like if isinstance(array_like, DeviceArray) else _to_device(array_like)
        super().__init__(data)

    @classmethod
    def create_zero_length(cls) -> Self:
        return cls(_to_device(np.array([], dtype="B")))

    @classmethod
    def from_buffer(cls, buffer: core.Buffer) -> Self:
        return cls(buffer.as_array_like())

    @classmethod
    def from_bytes(cls, bytes_like: Any) -> Self:
        return cls(_to_device(np.frombuffer(bytes_like, dtype="B")))

    def as_numpy_array(self) -> npt.NDArray[Any]:
        return _to_host(self._data)

    def combine(self, others: Iterable[core.Buffer]) -> Self:
        data: list[Any] = [self._data]
        for other in others:
            if not isinstance(other, DeviceBuffer):
                # As `zarr.core.buffer.gpu.Buffer.combine` does, by way of its constructor.
                warnings.warn(
                    "combining host memory takes the slow path", ZarrUserWarning, stacklevel=2
                )
            data.append(DeviceBuffer(other.as_array_like())._data)
        return self.__class__(np.concatenate(data))


class DeviceNDBuffer(core.NDBuffer):
    """An `NDBuffer` in fake device memory, modeled on `zarr.core.buffer.gpu.NDBuffer`."""

    def __init__(self, array: Any) -> None:
        data: Any = array if isinstance(array, DeviceArray) else _to_device(array)
        super().__init__(data)

    @classmethod
    def create(
        cls,
        *,
        shape: Iterable[int],
        dtype: npt.DTypeLike,
        order: Literal["C", "F"] = "C",
        fill_value: Any | None = None,
    ) -> Self:
        ret = cls(_to_device(np.empty(tuple(shape), dtype=dtype, order=order)))
        if fill_value is not None:
            ret.fill(fill_value)
        return ret

    @classmethod
    def empty(
        cls, shape: tuple[int, ...], dtype: npt.DTypeLike, order: Literal["C", "F"] = "C"
    ) -> Self:
        return cls(_to_device(np.empty(shape, dtype=dtype, order=order)))

    @classmethod
    def from_numpy_array(cls, array_like: npt.ArrayLike) -> Self:
        return cls(_to_device(array_like))

    def as_numpy_array(self) -> npt.NDArray[Any]:
        return _to_host(self._data)

    def __getitem__(self, key: Any) -> Self:
        return self.__class__(self._data.__getitem__(key))

    def __setitem__(self, key: Any, value: Any) -> None:
        if isinstance(value, core.NDBuffer):
            value = value.as_ndarray_like()
        # Like CuPy, assigning a host array copies it to the device.
        self._data.__setitem__(key, value.view(DeviceArray) if _is_host_array(value) else value)


DEVICE_PROTOTYPE = BufferPrototype(buffer=DeviceBuffer, nd_buffer=DeviceNDBuffer)
DEVICE_CONFIG = {
    "buffer": fully_qualified_name(DeviceBuffer),
    "ndbuffer": fully_qualified_name(DeviceNDBuffer),
}


class UnusableBuffer(cpu.Buffer):
    """A buffer kind that cannot be built, so a buffer made from `zarr.config` fails."""

    def __init__(self, array_like: Any) -> None:
        raise RuntimeError("a buffer was built from zarr.config")


class UnusableNDBuffer(cpu.NDBuffer):
    """An array buffer kind that cannot be built, so a buffer made from `zarr.config` fails."""

    def __init__(self, array: Any) -> None:
        raise RuntimeError("an array buffer was built from zarr.config")


UNUSABLE_CONFIG = {
    "buffer": fully_qualified_name(UnusableBuffer),
    "ndbuffer": fully_qualified_name(UnusableNDBuffer),
}


@pytest.fixture(autouse=True)
def _host_refuses_device_arrays(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make host buffers refuse device arrays, as NumPy refuses CuPy arrays.

    Also registers this module's buffer kinds so `zarr.config` can name them.
    """
    register_buffer(DeviceBuffer)
    register_ndbuffer(DeviceNDBuffer)
    register_buffer(UnusableBuffer)
    register_ndbuffer(UnusableNDBuffer)

    def refuse(value: object) -> None:
        if isinstance(value, DeviceArray | DeviceBuffer | DeviceNDBuffer):
            raise TypeError("a host buffer was given device memory")

    buffer_init = cpu.Buffer.__init__
    nd_buffer_init = cpu.NDBuffer.__init__
    nd_buffer_setitem = cpu.NDBuffer.__setitem__

    def host_buffer_init(self: cpu.Buffer, array_like: Any) -> None:
        refuse(array_like)
        buffer_init(self, array_like)

    def host_nd_buffer_init(self: cpu.NDBuffer, array: Any) -> None:
        refuse(array)
        nd_buffer_init(self, array)

    def host_nd_buffer_setitem(self: cpu.NDBuffer, key: Any, value: Any) -> None:
        refuse(value._data if isinstance(value, core.NDBuffer) else value)
        nd_buffer_setitem(self, key, value)

    monkeypatch.setattr(cpu.Buffer, "__init__", host_buffer_init)
    monkeypatch.setattr(cpu.NDBuffer, "__init__", host_nd_buffer_init)
    monkeypatch.setattr(cpu.NDBuffer, "__setitem__", host_nd_buffer_setitem)


@dataclass(frozen=True)
class Direction:
    """A prototype to call with, and the buffer kind `zarr.config` names."""

    name: str
    prototype: BufferPrototype
    buffer_config: dict[str, str]
    array_type: type[np.ndarray[Any, Any]]


DIRECTIONS = (
    Direction("config-device-call-host", cpu.buffer_prototype, DEVICE_CONFIG, np.ndarray),
    Direction("config-host-call-device", DEVICE_PROTOTYPE, {}, DeviceArray),
    # The configured prototype, as in GPU mode before this change: nothing to convert.
    Direction("config-device-call-device", DEVICE_PROTOTYPE, DEVICE_CONFIG, DeviceArray),
)
PIPELINES = (
    "zarr.core.codec_pipeline.BatchedCodecPipeline",
    "zarr.core.codec_pipeline.FusedCodecPipeline",
)


# --- codecs of the shapes codecs from other packages take --------------------------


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
        zarr_numcodecs.Delta(dtype="<i4"),
        BytesCodec(),
        zarr_numcodecs.Zlib(),
        zarr_numcodecs.CRC32(),
    ]


def _async_only_chain() -> list[Codec]:
    """The async-only codec both inside the chain and at its end."""
    return [ExpectPrototypeCodec(), BytesCodec(), AsyncOnlyCodec(), Crc32cCodec(), AsyncOnlyCodec()]


def _config_chain() -> list[Codec]:
    """Codecs that ignore the prototype, both inside the chain and at each end."""
    return [
        ExpectPrototypeCodec(),
        ConfigArrayCodec(),
        BytesCodec(),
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


async def _round_trip(
    array: zarr.Array[Any], prototype: BufferPrototype
) -> list[tuple[Any, npt.NDArray[Any]]]:
    """Write part of the empty `array`, then all of it, then part again; read all and part back.

    Returns each read result with its expected value. The partial writes and read
    each cross inner-chunk and shard boundaries; the first lands in absent shards.
    """
    async_array = array._async_array
    region = (slice(1, 5), slice(3, 6))
    patch = np.full((4, 3), -7, dtype="int32")
    expected = np.arange(64, dtype="int32").reshape(8, 8)
    await async_array.setitem(region, patch, prototype=prototype)
    await async_array.setitem((slice(None), slice(None)), expected, prototype=prototype)
    await async_array.setitem(region, patch, prototype=prototype)
    expected[1:5, 3:6] = -7
    full = await async_array.getitem((slice(None), slice(None)), prototype=prototype)
    part = await async_array.getitem((slice(1, 6), slice(2, 7)), prototype=prototype)
    return [(full, expected), (part, expected[1:6, 2:7])]


def _host(array: Any) -> npt.NDArray[Any]:
    return _to_host(array) if isinstance(array, DeviceArray) else np.asarray(array)


@pytest.mark.parametrize("pipeline", PIPELINES)
@pytest.mark.parametrize("direction", DIRECTIONS, ids=lambda d: d.name)
@pytest.mark.parametrize(("layout", "chain"), LAYOUT_CHAINS)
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
        results = asyncio.run(_round_trip(array, direction.prototype))
    for got, expected in results:
        assert type(got) is direction.array_type
        np.testing.assert_array_equal(_host(got), expected)
    assert store.chunk_value_types == {direction.prototype.buffer}
    for codec in codecs:
        if isinstance(codec, RecordingCodec):
            assert {"encode", "decode"} <= set(codec.calls), codec


@pytest.mark.parametrize("direction", DIRECTIONS, ids=lambda d: d.name)
def test_v2_codec_decodes_into_the_given_prototype(direction: Direction) -> None:
    """`V2Codec` returns the spec's prototype's array kind, not the configured one."""
    zdtype = get_data_type_from_native_dtype(np.dtype("int32"))
    spec = ArraySpec(
        shape=(2, 2),
        dtype=zdtype,
        fill_value=zdtype.cast_scalar(0),
        config=ArrayConfig.from_dict({}),
        prototype=direction.prototype,
    )
    codec = V2Codec(filters=(numcodecs.Delta(dtype="<i4"),), compressor=numcodecs.Zlib())
    data = np.arange(4, dtype="int32").reshape(2, 2)
    chunk = direction.prototype.nd_buffer.from_numpy_array(data)
    with config.set(direction.buffer_config):
        encoded = codec._encode_sync(chunk, spec)
        assert encoded is not None
        decoded = codec._decode_sync(encoded, spec)
    assert type(decoded) is direction.prototype.nd_buffer
    np.testing.assert_array_equal(decoded.as_numpy_array(), data)


# Chains whose codecs all follow the prototype: the ones that may run with no usable config.
PROTOTYPE_CHAINS = ("zarr", "numcodecs")


@pytest.mark.parametrize("pipeline", PIPELINES)
@pytest.mark.parametrize(
    "prototype", [cpu.buffer_prototype, DEVICE_PROTOTYPE], ids=["host", "device"]
)
@pytest.mark.parametrize(
    ("layout", "chain"),
    [
        (layout, chain)
        for layout, chain in LAYOUT_CHAINS
        if chain in (*PROTOTYPE_CHAINS, "numcodecs-filters")
    ],
)
def test_codecs_read_no_buffer_config(
    pipeline: str, prototype: BufferPrototype, layout: Layout, chain: str
) -> None:
    """With a prototype given and codecs that follow it, no buffer is built from `zarr.config`.

    `zarr.config` names a buffer kind that cannot be built; reads and writes still work.
    """
    codecs = _no_chain() if layout == "v2" else CHAINS[chain]()
    with config.set({"codec_pipeline.path": pipeline}):
        array = _create(RecordingStore(), layout, codecs)
    with config.set({**UNUSABLE_CONFIG, "codec_pipeline.path": pipeline}):
        results = asyncio.run(_round_trip(array, prototype))
    for got, expected in results:
        np.testing.assert_array_equal(_host(got), expected)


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
    runner: str, direction: Literal["encode", "decode"], chunk: Any, spec: ArraySpec
) -> Any:
    codecs = (BytesCodec(),)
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


@pytest.mark.parametrize("runner", ["chunk-transform", "async-chunk-transform", "batched-pipeline"])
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
