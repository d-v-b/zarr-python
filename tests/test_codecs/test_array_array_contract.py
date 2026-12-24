"""The contract every array-to-array codec must keep, checked for every one of them.

`resolve_metadata(spec)` is the codec's promise to the next codec in the chain:
`encode` returns an array with exactly that dtype and shape, and `decode` takes
such an array and returns one with the dtype and shape of `spec`. The pipeline
relies on that promise without checking it, so a codec that keeps a different
dtype (for example a filter configured with the other byte order) corrupts data
only when a dtype-aware neighbor or a read-modify-write meets it.

The cases deliberately include array dtypes in both byte orders and codec
configurations whose byte order, or encoded dtype, differs from the array's,
and the data is random integers so arithmetic carries across bytes. numcodecs
filters work on the bits of their input, so a filter configured for another
kind of the same width (e.g. `Delta(dtype="<i4")` on float32) is lossless and
has cases here too.
"""

from __future__ import annotations

import asyncio
import re
import sys
from typing import Literal

import numcodecs
import numpy as np
import pytest

import zarr
from zarr.abc.codec import ArrayArrayCodec
from zarr.codecs import BytesCodec
from zarr.codecs import numcodecs as zn
from zarr.codecs.cast_value import CastValue
from zarr.codecs.scale_offset import ScaleOffset
from zarr.codecs.transpose import TransposeCodec
from zarr.core.array_spec import ArrayConfig, ArraySpec
from zarr.core.buffer import default_buffer_prototype
from zarr.core.dtype import get_data_type_from_native_dtype
from zarr.storage import MemoryStore

try:
    import cast_value_rs  # noqa: F401
except ImportError:
    HAS_CAST_VALUE_RS = False
else:
    HAS_CAST_VALUE_RS = True

requires_cast_value_rs = pytest.mark.skipif(
    not HAS_CAST_VALUE_RS, reason="cast-value-rs not installed"
)

PIPELINES = [
    "zarr.core.codec_pipeline.BatchedCodecPipeline",
    "zarr.core.codec_pipeline.FusedCodecPipeline",
]

# The native byte order and the other one, so every case that names a byte
# order tests the same native/non-native pairing on little- and big-endian hosts.
N = "<" if sys.byteorder == "little" else ">"
X = ">" if N == "<" else "<"

# (codec, array dtype). Every lossy codec is paired with data it represents
# exactly (see `_sample`), so all round trips are compared for equality.
CASES = [
    pytest.param(zn.Delta(dtype=f"{N}i4"), f"{N}i4", id="delta"),
    pytest.param(zn.Delta(dtype=f"{X}i4"), f"{N}i4", id="delta-filter-nonnative"),
    pytest.param(zn.Delta(dtype=f"{N}i4"), f"{X}i4", id="delta-array-nonnative"),
    pytest.param(zn.Delta(dtype=f"{N}i8", astype=f"{N}i4"), f"{N}i8", id="delta-astype"),
    pytest.param(zn.Delta(dtype=f"{X}u4"), f"{N}i4", id="delta-unsigned-filter-nonnative"),
    pytest.param(zn.Delta(dtype=f"{N}i4"), f"{N}f4", id="delta-float-bits"),
    pytest.param(zn.Delta(dtype=f"{X}i8"), f"{N}f8", id="delta-float-bits-filter-nonnative"),
    pytest.param(zn.Delta(dtype=f"{N}i8"), f"{X}c8", id="delta-complex-bits-array-nonnative"),
    pytest.param(
        zn.Delta(dtype=f"{N}i4"),
        "|V4",
        id="delta-raw-bytes",
        marks=pytest.mark.filterwarnings("ignore::zarr.errors.UnstableSpecificationWarning"),
    ),
    pytest.param(
        zn.Delta(dtype=f"{N}i4"),
        [("a", f"{X}i2"), ("b", f"{X}i2")],
        id="delta-struct-array-nonnative",
        marks=pytest.mark.filterwarnings("ignore::zarr.errors.UnstableSpecificationWarning"),
    ),
    pytest.param(
        zn.Delta(dtype=f"{N}i8"),
        f"{X}U2",
        id="delta-unicode-array-nonnative",
        marks=pytest.mark.filterwarnings("ignore::zarr.errors.UnstableSpecificationWarning"),
    ),
    pytest.param(zn.Delta(dtype=f"{N}i8"), f"{X}M8[s]", id="delta-datetime-array-nonnative"),
    pytest.param(zn.Delta(dtype=f"{X}i8"), f"{N}m8[s]", id="delta-timedelta-filter-nonnative"),
    pytest.param(zn.Delta(dtype=f"{N}i4", astype=f"{X}i4"), f"{N}i4", id="delta-astype-nonnative"),
    pytest.param(
        zn.Delta(dtype=f"{X}i8", astype=f"{N}i4"), f"{N}i8", id="delta-astype-filter-nonnative"
    ),
    pytest.param(
        zn.FixedScaleOffset(offset=1, scale=8, dtype=f"{N}f8", astype=f"{N}i4"),
        f"{N}f8",
        id="fixedscaleoffset",
    ),
    pytest.param(
        zn.FixedScaleOffset(offset=1, scale=8, dtype=f"{X}f8", astype=f"{X}i4"),
        f"{N}f8",
        id="fixedscaleoffset-filter-nonnative",
    ),
    pytest.param(
        zn.FixedScaleOffset(offset=1, scale=8, dtype=f"{N}f8", astype=f"{X}i2"),
        f"{X}f8",
        id="fixedscaleoffset-array-nonnative",
    ),
    pytest.param(zn.FixedScaleOffset(offset=1, scale=1), f"{X}i4", id="fixedscaleoffset-evolved"),
    pytest.param(zn.Quantize(digits=3, dtype=f"{N}f8"), f"{N}f8", id="quantize"),
    pytest.param(zn.Quantize(digits=3, dtype=f"{X}f8"), f"{N}f8", id="quantize-filter-nonnative"),
    pytest.param(zn.Quantize(digits=3, dtype=f"{N}f4"), f"{X}f4", id="quantize-array-nonnative"),
    pytest.param(
        zn.Quantize(digits=3, dtype=f"{N}f8", astype=f"{N}f4"), f"{N}f8", id="quantize-astype"
    ),
    pytest.param(zn.Quantize(digits=3), f"{X}f8", id="quantize-evolved"),
    pytest.param(zn.AsType(encode_dtype=f"{N}f4", decode_dtype=f"{N}f8"), f"{N}f8", id="astype"),
    pytest.param(
        zn.AsType(encode_dtype=f"{X}f8", decode_dtype=f"{N}f8"),
        f"{N}f8",
        id="astype-byte-order-only",
    ),
    pytest.param(
        zn.AsType(encode_dtype=f"{X}f4", decode_dtype=f"{N}f8"),
        f"{N}f8",
        id="astype-encoded-nonnative",
    ),
    pytest.param(
        zn.AsType(encode_dtype=f"{N}f4", decode_dtype=f"{X}f8"),
        f"{N}f8",
        id="astype-decoded-nonnative",
    ),
    pytest.param(
        zn.AsType(encode_dtype=f"{N}f4", decode_dtype=f"{N}f8"),
        f"{X}f8",
        id="astype-array-nonnative",
    ),
    pytest.param(zn.BitRound(keepbits=10), f"{N}f4", id="bitround"),
    pytest.param(zn.BitRound(keepbits=10), f"{X}f4", id="bitround-array-nonnative"),
    pytest.param(zn.BitRound(keepbits=10), f"{N}f8", id="bitround-f8"),
    pytest.param(zn.PackBits(), "|b1", id="packbits"),
    pytest.param(ScaleOffset(offset=1, scale=2), f"{N}f8", id="scale_offset"),
    pytest.param(ScaleOffset(offset=1, scale=2), f"{X}i4", id="scale_offset-array-nonnative"),
    pytest.param(TransposeCodec(order=(1, 0)), f"{X}i4", id="transpose-array-nonnative"),
    pytest.param(
        CastValue(data_type="float32"), f"{N}f8", id="cast_value", marks=requires_cast_value_rs
    ),
    pytest.param(
        CastValue(data_type="float32"),
        f"{X}f8",
        id="cast_value-array-nonnative",
        marks=requires_cast_value_rs,
    ),
]

# Every case above as a one-codec chain, plus chains that put a dtype-aware
# codec after a filter, so a filter that hands on a different dtype than it
# declared changes the values the next codec sees.
CHAINS = [
    *(
        pytest.param((case.values[0],), case.values[1], id=case.id, marks=case.marks)
        for case in CASES
    ),
    pytest.param(
        (zn.AsType(encode_dtype=f"{N}f4", decode_dtype=f"{N}f8"), zn.Delta(dtype=f"{X}f4")),
        f"{N}f8",
        id="astype-then-delta",
    ),
    pytest.param(
        (zn.BitRound(keepbits=10), zn.Delta(dtype=f"{N}i4")), f"{N}f4", id="bitround-then-delta"
    ),
    pytest.param(
        (zn.Delta(dtype=f"{N}i4"), ScaleOffset(offset=0, scale=1)),
        f"{N}f4",
        id="delta-float-bits-then-scale_offset",
    ),
    pytest.param(
        (zn.Delta(dtype=f"{X}i8"), zn.FixedScaleOffset(offset=0, scale=1)),
        f"{N}f8",
        id="delta-float-bits-filter-nonnative-then-fixedscaleoffset",
    ),
    pytest.param(
        (zn.BitRound(keepbits=10), ScaleOffset(offset=1, scale=2)),
        f"{N}f4",
        id="bitround-then-scale_offset",
    ),
    pytest.param(
        (zn.Delta(dtype=f"{X}i4"), ScaleOffset(offset=1, scale=2)),
        f"{N}i4",
        id="delta-filter-nonnative-then-scale_offset",
    ),
    pytest.param(
        (zn.Quantize(digits=3, dtype=f"{X}f8"), ScaleOffset(offset=1, scale=2)),
        f"{N}f8",
        id="quantize-filter-nonnative-then-scale_offset",
    ),
]


def _subclasses(cls: type) -> set[type]:
    found: set[type] = set()
    direct: type
    for direct in cls.__subclasses__():
        found |= {direct, *_subclasses(direct)}
    return found


def test_every_array_array_codec_has_a_case() -> None:
    """A new array-to-array codec in zarr gets a case in `CASES`."""
    covered = {type(case.values[0]) for case in CASES}
    public = {
        cls
        for cls in _subclasses(ArrayArrayCodec)
        if cls.__module__.startswith("zarr.") and not cls.__name__.startswith("_")
    }
    assert public - covered == set()


def _sample(dtype: np.dtype[np.generic], shape: tuple[int, ...], seed: int) -> np.ndarray:
    """Random data that every lossy codec in `CASES` keeps exactly.

    Floats are multiples of 1/8 below 125 in magnitude: exact in float32,
    with at most 10 significant mantissa bits (`BitRound(keepbits=10)`), on the
    1/1024 grid of `Quantize(digits=3)`, and integral after `FixedScaleOffset`
    scales them by 8. Integers span several bytes so that differences carry.
    """
    rng = np.random.default_rng(seed)
    if dtype.kind == "b":
        return rng.integers(0, 2, shape).astype(dtype)
    values = rng.integers(-1000, 1000, shape)
    if dtype.kind == "f":
        return (values / 8).astype(dtype)
    if dtype.kind == "c":
        return (values + 1j * values[::-1]).astype(dtype)
    if dtype.kind == "V" and dtype.fields is None:
        return values.astype("<i4").view(dtype)
    if dtype.kind == "V":
        return np.rec.fromarrays([values, values[::-1]], names="a,b").astype(dtype)
    if dtype.kind == "U":
        letters = np.array([chr(ord("a") + v % 26) for v in values.ravel()])
        return np.asarray(np.char.add(letters, letters[::-1]), dtype=dtype).reshape(shape)
    if dtype.kind in "mM":
        return values.astype(np.dtype("i8")).view(dtype.newbyteorder("=")).astype(dtype)
    return values.astype(dtype)


def _native_twin(codec: ArrayArrayCodec) -> ArrayArrayCodec:
    """`codec` with every dtype in its configuration in native byte order."""
    if not isinstance(codec, zn._codecs._NumcodecsCodec):
        return codec
    config = {
        key: np.dtype(str(value)).newbyteorder("=").str
        if key in ("dtype", "astype", "encode_dtype", "decode_dtype")
        else value
        for key, value in codec.codec_config.items()
    }
    return type(codec)(**config)


def _chunk_spec(dtype: np.dtype[np.generic], shape: tuple[int, ...]) -> ArraySpec:
    zdtype = get_data_type_from_native_dtype(dtype)
    return ArraySpec(
        shape=shape,
        dtype=zdtype,
        fill_value=zdtype.default_scalar(),
        config=ArrayConfig(order="C", write_empty_chunks=True),
        prototype=default_buffer_prototype(),
    )


@pytest.mark.parametrize(("codec", "dtype"), CASES)
def test_array_array_codec_contract(codec: ArrayArrayCodec, dtype: str) -> None:
    """`encode` returns the dtype and shape `resolve_metadata` declares, and the
    values the same codec computes in native byte order; `decode` returns the
    input spec's dtype and shape; the round trip keeps the values."""
    native = np.dtype(dtype)
    spec = _chunk_spec(native, (4, 6))
    codec = codec.evolve_from_array_spec(spec)
    codec.validate(shape=spec.shape, dtype=spec.dtype, chunk_grid=None)  # type: ignore[arg-type]
    resolved = codec.resolve_metadata(spec)
    data = _sample(native, spec.shape, seed=0)
    chunk = default_buffer_prototype().nd_buffer.from_ndarray_like(data)

    (encoded,) = asyncio.run(codec.encode([(chunk, spec)]))
    assert encoded is not None
    encoded_array = encoded.as_ndarray_like()
    assert encoded_array.dtype == resolved.dtype.to_native_dtype()
    assert encoded_array.shape == resolved.shape

    # Byte order is a storage detail: neither the array's nor the codec's may
    # change the encoded values. (A codec that relabels bytes instead of
    # converting them can still round-trip, e.g. delta under a byte swap.)
    native_spec = _chunk_spec(native.newbyteorder("="), spec.shape)
    twin = _native_twin(codec).evolve_from_array_spec(native_spec)
    twin_chunk = default_buffer_prototype().nd_buffer.from_ndarray_like(
        data.astype(native_spec.dtype.to_native_dtype())
    )
    (reference,) = asyncio.run(twin.encode([(twin_chunk, native_spec)]))
    assert reference is not None
    np.testing.assert_array_equal(encoded_array, reference.as_ndarray_like())

    (decoded,) = asyncio.run(codec.decode([(encoded, spec)]))
    assert decoded is not None
    decoded_array = decoded.as_ndarray_like()
    assert decoded_array.dtype == native
    assert decoded_array.shape == spec.shape
    np.testing.assert_array_equal(decoded_array, data)


@pytest.mark.parametrize("pipeline", PIPELINES)
@pytest.mark.parametrize(("filters", "dtype"), CHAINS)
def test_array_array_codec_writes(
    filters: tuple[ArrayArrayCodec, ...], dtype: str, pipeline: str
) -> None:
    """A full write and then a write that covers one chunk whole and three in
    part, with values in the other byte order, read back as written through
    every codec pipeline, both from the array and after reopening it."""
    native = np.dtype(dtype)
    expected = _sample(native, (8, 12), seed=1)
    patch = _sample(native, (6, 9), seed=2)
    store = MemoryStore()
    with zarr.config.set({"codec_pipeline.path": pipeline}):
        array = zarr.create_array(
            store,
            shape=expected.shape,
            chunks=(4, 6),
            dtype=native,
            filters=filters,
            compressors=None,
        )
        array[...] = expected
        np.testing.assert_array_equal(array[...], expected)

        array[0:6, 0:9] = patch.astype(patch.dtype.newbyteorder())
        expected[0:6, 0:9] = patch
        np.testing.assert_array_equal(array[...], expected)
        np.testing.assert_array_equal(zarr.open_array(store, mode="r")[...], expected)


def test_codecs_validated_against_their_input_dtype() -> None:
    """Array metadata validates each codec against the data type the codecs
    before it hand on: PackBits takes bools, which AsType makes of the uint8
    array, when the array is created and when it is opened."""
    expected = np.array([0, 1, 1, 0, 1, 0, 0, 1], dtype="|u1")
    store = MemoryStore()
    array = zarr.create_array(
        store,
        shape=expected.shape,
        chunks=(8,),
        dtype="|u1",
        filters=[zn.AsType(encode_dtype="|b1", decode_dtype="|u1"), zn.PackBits()],
        fill_value=0,
    )
    array[...] = expected
    np.testing.assert_array_equal(zarr.open_array(store, mode="r")[...], expected)


@pytest.mark.parametrize("endian", ["little", "big"])
@pytest.mark.parametrize("order", ["<", ">"])
@pytest.mark.parametrize(("kind", "filter_kind"), [("f4", "i4"), ("c8", "i8")])
def test_filter_on_float_bits_reads_existing_chunks(
    kind: str, filter_kind: str, order: str, endian: Literal["little", "big"]
) -> None:
    """Chunks a numcodecs filter wrote on the bits of floats (or complex
    numbers) read back as those values, and new writes store the same bytes:
    the filter's integer deltas, in the `bytes` codec's byte order. numcodecs'
    own encoding is the reference."""
    data = _sample(np.dtype(f"{order}{kind}"), (8,), seed=4)
    filter_dtype = np.dtype(f"{order}{filter_kind}")
    deltas = numcodecs.Delta(dtype=filter_dtype).encode(data.view(filter_dtype))
    stored = deltas.astype(filter_dtype.newbyteorder("<" if endian == "little" else ">")).tobytes()
    store = MemoryStore()
    array = zarr.create_array(
        store,
        shape=data.shape,
        chunks=data.shape,
        dtype=data.dtype,
        filters=[zn.Delta(dtype=filter_dtype.str)],
        serializer=BytesCodec(endian=endian),
        compressors=None,
        fill_value=0,
    )
    asyncio.run(store.set("c/0", default_buffer_prototype().buffer.from_bytes(stored)))
    np.testing.assert_array_equal(array[...], data)

    array[...] = data
    written = asyncio.run(store.get("c/0", default_buffer_prototype()))
    assert written is not None
    assert written.to_bytes() == stored


@pytest.mark.parametrize(
    ("filter_", "dtype"),
    [
        (zn.Delta(dtype="<i8"), "|u1"),
        (zn.FixedScaleOffset(offset=0, scale=1, dtype="<f4", astype="|u1"), "<f8"),
    ],
    ids=["delta", "fixedscaleoffset-astype"],
)
def test_filter_dtype_of_another_width_rejected_on_write(
    filter_: ArrayArrayCodec, dtype: str
) -> None:
    """A filter configured for a data type of another item size than the one
    it receives cannot encode it, and says so on write. Creating the array,
    whose `bytes` codec has no `endian`, shows such arrays still open: the
    filter declares 1-byte data (its `astype`, or, without one, the data it
    receives). The failed write stores no chunk, so the array reads as fill."""
    store = MemoryStore()
    array = zarr.create_array(
        store,
        shape=(8,),
        chunks=(4,),
        dtype=dtype,
        filters=[filter_],
        serializer=BytesCodec(endian=None),
        compressors=None,
    )
    with pytest.raises(ValueError, match="whose item size differs from that of the"):
        array[...] = 1
    np.testing.assert_array_equal(zarr.open_array(store, mode="r")[...], array.fill_value)


@pytest.mark.parametrize("dtype", ["<M8[s]", "<m8[s]"])
def test_delta_datetime_dtype_rejected_on_write(dtype: str) -> None:
    """numcodecs Delta cannot decode datetime64 data, and loses every
    timedelta64 value after a NaT, so a Delta whose dtype is either refuses
    to write."""
    array = zarr.create_array(
        MemoryStore(),
        shape=(8,),
        chunks=(4,),
        dtype=dtype,
        filters=[zn.Delta(dtype=dtype)],
        compressors=None,
    )
    with pytest.raises(
        ValueError, match=f"dtype is '{re.escape(dtype)}', but it cannot round-trip"
    ):
        array[...] = np.ones((), dtype=dtype)


def test_delta_datetime_astype_rejected_on_write() -> None:
    """A Delta that would encode into datetime64 refuses to write, as it could
    not decode the chunks."""
    array = zarr.create_array(
        MemoryStore(),
        shape=(8,),
        chunks=(4,),
        dtype="<i8",
        filters=[zn.Delta(dtype="<i8", astype="<M8[s]")],
        compressors=None,
    )
    with pytest.raises(ValueError, match="astype is '<M8\\[s\\]', but it cannot round-trip"):
        array[...] = 1
