"""Codecs and codec pipelines from other packages, given a prototype `zarr.config` does not name.

Each case runs codecs or a codec pipeline from a package outside zarr through
the round trip in `tests.test_codecs.buffer_kinds`, with the fake device
buffer kind on one side of the call's prototype and `zarr.config`'s buffer
kind, or on both. The aim is to catch zarr changes that break those packages,
so the codecs are the packages' own, not stand-ins.

The fake device array is an `np.ndarray` subclass in host memory, so it
refuses to be mixed with host arrays in NumPy calls, but C or Rust code that
reads its buffer takes it as host memory. With CuPy, numcodecs codecs and
zarrs fail where they read a device array directly, so those cases run with a
host prototype only (`Case.host_only`); imagecodecs' zarr 3 codecs copy to the
host themselves and run in every direction. zarrs ignores the prototype, so
its cases check that it stays compatible with zarr's `CodecPipeline` interface.

The packages are optional: a case is skipped when its package is not
installed. The `third-party-codecs` hatch environment installs them.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pytest

import zarr
from zarr.codecs import BytesCodec, Crc32cCodec, ShardingCodec, TransposeCodec, ZstdCodec
from zarr.core.buffer import cpu
from zarr.core.config import config
from zarr.registry import get_pipeline_class
from zarr.storage import LocalStore

from .buffer_kinds import (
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
    from collections.abc import Callable, Iterable
    from pathlib import Path

    from zarr.abc.codec import ArrayArrayCodec, ArrayBytesCodec, BytesBytesCodec, Codec
    from zarr.abc.store import Store


@pytest.fixture(autouse=True)
def _host_refuses_device_arrays(monkeypatch: pytest.MonkeyPatch) -> None:
    install_fake_device_kind(monkeypatch)


Layout = Literal["v3", "v3-sharded", "v3-nested-sharded", "v2"]
V3_LAYOUTS: tuple[Layout, ...] = ("v3", "v3-sharded", "v3-nested-sharded")
ZARRS_PIPELINE = "zarrs.ZarrsCodecPipeline"


@dataclass(frozen=True)
class V3Chain:
    """A v3 codec chain, split as `create_array` takes it."""

    filters: tuple[ArrayArrayCodec, ...]
    serializer: ArrayBytesCodec
    compressors: tuple[BytesBytesCodec, ...]

    def codecs(self) -> list[Codec]:
        return [*self.filters, self.serializer, *self.compressors]


@dataclass(frozen=True)
class V2Codecs:
    """A v2 array's numcodecs filters and compressor."""

    filters: tuple[Any, ...]
    compressor: Any


@dataclass(frozen=True)
class Case:
    """Codecs from another package, or another package's codec pipeline, to run a round trip through.

    `requires` names the modules the case imports; it is skipped if one is
    missing. `v3` and `v2` build the codecs for each format; `None` means the
    case has no codecs of that format. `pipelines` are the codec pipelines to
    run it under. A `host_only` case reads device arrays directly (numcodecs
    codecs, zarrs' Rust code), which fails on CuPy whatever zarr does; the fake
    device array is host memory underneath and would let it pass, so it runs
    with a host prototype only.
    """

    name: str
    requires: tuple[str, ...]
    dtype: str
    v3: Callable[[], V3Chain] | None
    v2: Callable[[], V2Codecs] | None
    pipelines: tuple[str, ...] = PIPELINES
    host_only: bool = False

    def layouts(self) -> tuple[Layout, ...]:
        return (*(V3_LAYOUTS if self.v3 else ()), *(("v2",) if self.v2 else ()))


# --- imagecodecs ------------------------------------------------------------------
# `imagecodecs.zarr` holds zarr 3 codecs, registered with `zarr.registry.register_codec`
# by `imagecodecs.zarr.register_codecs`; `imagecodecs.numcodecs` holds numcodecs codecs,
# registered with numcodecs by `imagecodecs.numcodecs.register_codecs`.

IMAGECODECS_ZARR_CODECS = (
    "delta",
    "xor",
    "byteshuffle",
    "zstd",
    "lz4",
    "checksum",
    "pcodec",
    "zfp",
    "blosc2",
    "png",
)


def _register_imagecodecs() -> None:
    import imagecodecs.numcodecs
    import imagecodecs.zarr

    imagecodecs.zarr.register_codecs(IMAGECODECS_ZARR_CODECS, verbose=False)
    imagecodecs.numcodecs.register_codecs(verbose=False)


def _imagecodecs_filters_and_compressors() -> V3Chain:
    """Array-to-array and bytes-to-bytes codecs, around imagecodecs' byte shuffle."""
    from imagecodecs import zarr as icz

    _register_imagecodecs()
    return V3Chain(
        filters=(icz.Delta(), icz.Xor()),
        serializer=icz.Byteshuffle(),
        compressors=(icz.Zstd(), icz.Lz4(), icz.Checksum()),
    )


def _imagecodecs_pcodec() -> V3Chain:
    from imagecodecs import zarr as icz

    _register_imagecodecs()
    return V3Chain(filters=(), serializer=icz.Pcodec(), compressors=())


def _imagecodecs_zfp() -> V3Chain:
    from imagecodecs import zarr as icz

    _register_imagecodecs()
    return V3Chain(filters=(), serializer=icz.Zfp(mode="reversible"), compressors=(icz.Blosc2(),))


def _imagecodecs_png() -> V3Chain:
    """An image codec, which encodes each 2-D chunk as an image."""
    from imagecodecs import zarr as icz

    _register_imagecodecs()
    return V3Chain(filters=(), serializer=icz.Png(), compressors=())


def _imagecodecs_numcodecs() -> V2Codecs:
    """An imagecodecs numcodecs filter, for the 2x2 int32 chunks of a v2 array.

    It decodes a flat buffer, so it needs the chunk's data type and shape. One
    filter only: imagecodecs' numcodecs filters encode to `bytes`, which a second
    filter with a shape refuses.
    """
    from imagecodecs import numcodecs as icn

    _register_imagecodecs()
    return V2Codecs(filters=(icn.Delta(dtype="<i4", shape=(2, 2)),), compressor=icn.Zstd())


# --- numcodecs codecs backed by other packages -------------------------------------


def _pcodec_v3() -> V3Chain:
    from zarr.codecs.numcodecs import PCodec

    return V3Chain(filters=(), serializer=PCodec(), compressors=())


def _pcodec_v2() -> V2Codecs:
    import numcodecs

    return V2Codecs(filters=(), compressor=numcodecs.PCodec())


def _zfpy_config() -> dict[str, Any]:
    """zfpy at full precision: lossless for the small integers in the round trip."""
    import zfpy

    return {"mode": zfpy.mode_fixed_precision, "precision": 64}


def _zfpy_v3() -> V3Chain:
    from zarr.codecs.numcodecs import ZFPY

    return V3Chain(filters=(), serializer=ZFPY(**_zfpy_config()), compressors=())


def _zfpy_v2() -> V2Codecs:
    import numcodecs

    return V2Codecs(filters=(), compressor=numcodecs.ZFPY(**_zfpy_config()))


# --- zarrs, a codec pipeline -------------------------------------------------------


def _zarrs_v3() -> V3Chain:
    """zarr's codecs, which zarrs implements itself."""
    return V3Chain(
        filters=(TransposeCodec(order=(1, 0)),),
        serializer=BytesCodec(),
        compressors=(ZstdCodec(), Crc32cCodec()),
    )


def _zarrs_v2() -> V2Codecs:
    import numcodecs

    return V2Codecs(filters=(), compressor=numcodecs.Zlib())


CASES = (
    Case(
        "imagecodecs-filters-compressors",
        ("imagecodecs",),
        "int32",
        _imagecodecs_filters_and_compressors,
        None,
    ),
    Case("imagecodecs-pcodec", ("imagecodecs",), "int32", _imagecodecs_pcodec, None),
    Case("imagecodecs-zfp", ("imagecodecs",), "float32", _imagecodecs_zfp, None),
    Case("imagecodecs-png", ("imagecodecs",), "uint8", _imagecodecs_png, None),
    Case(
        "imagecodecs-numcodecs",
        ("imagecodecs",),
        "int32",
        None,
        _imagecodecs_numcodecs,
        host_only=True,
    ),
    Case("numcodecs-pcodec", ("pcodec",), "int32", _pcodec_v3, _pcodec_v2, host_only=True),
    Case("numcodecs-zfpy", ("zfpy",), "float64", _zfpy_v3, _zfpy_v2, host_only=True),
    Case(
        "zarrs",
        ("zarrs",),
        "int32",
        _zarrs_v3,
        _zarrs_v2,
        pipelines=(ZARRS_PIPELINE,),
        host_only=True,
    ),
)


def _cases(directions: Iterable[Direction]) -> list[Any]:
    """The (case, layout, pipeline, direction) combinations each case can run in."""
    return [
        pytest.param(
            case,
            layout,
            pipeline,
            direction,
            id=f"{case.name}-{layout}-{pipeline.rsplit('.', 1)[-1]}-{direction.name}",
        )
        for case in CASES
        for layout in case.layouts()
        for pipeline in case.pipelines
        for direction in directions
        if not case.host_only or direction.prototype is cpu.buffer_prototype
    ]


def _create(store: Store, layout: Layout, case: Case) -> zarr.Array[Any]:
    """An (8, 8) array of the given layout, with 2x2 chunks inside 4x4 shards."""
    common: dict[str, Any] = {"shape": (8, 8), "dtype": case.dtype, "fill_value": 0}
    if layout == "v2":
        assert case.v2 is not None
        v2 = case.v2()
        return zarr.create_array(
            store,
            zarr_format=2,
            chunks=(2, 2),
            filters=list(v2.filters) or None,
            compressors=v2.compressor,
            **common,
        )
    assert case.v3 is not None
    chain = case.v3()
    if layout == "v3":
        return zarr.create_array(
            store,
            chunks=(2, 2),
            filters=list(chain.filters),
            serializer=chain.serializer,
            compressors=list(chain.compressors),
            **common,
        )
    inner = chain.codecs()
    if layout == "v3-nested-sharded":
        inner = [ShardingCodec(chunk_shape=(1, 1), codecs=inner)]
    return zarr.create_array(
        store,
        chunks=(4, 4),
        serializer=ShardingCodec(chunk_shape=(2, 2), codecs=inner),
        compressors=None,
        **common,
    )


def _store(pipeline: str, tmp_path: Path) -> Store:
    """A store the pipeline reads and writes itself: zarrs takes a local directory."""
    if pipeline == ZARRS_PIPELINE:
        return LocalStore(tmp_path)
    return RecordingStore()


def _require(case: Case) -> None:
    for module in case.requires:
        pytest.importorskip(module)


def _pipeline_config(pipeline: str) -> dict[str, Any]:
    # zarrs falls back to zarr's own pipeline for arrays it cannot handle, unless strict.
    return {"codec_pipeline.path": pipeline, "codec_pipeline.strict": True}


def _round_trip_case(
    case: Case, layout: Layout, pipeline: str, direction: Direction, tmp_path: Path
) -> None:
    """Create the case's array, then run the round trip in `direction` and check what it returns.

    The read results must be the direction's array kind and hold the written
    values; the values a `RecordingStore` receives must be its buffer kind.
    """
    for module in case.requires:
        pytest.importorskip(module)
    store = _store(pipeline, tmp_path)
    # zarrs falls back to zarr's own pipeline for arrays it cannot handle, unless strict.
    pipeline_config = {"codec_pipeline.path": pipeline, "codec_pipeline.strict": True}
    # The array's metadata is written with the configured kind, so create it first.
    with config.set(pipeline_config):
        array = _create(store, layout, case)
        # A misspelled path would leave zarr's default pipeline in place.
        assert type(array._async_array.codec_pipeline) is get_pipeline_class()
    with config.set({**direction.buffer_config, **pipeline_config}):
        results = asyncio.run(round_trip(array, direction.prototype))
    for got, expected in results:
        assert type(got) is direction.array_type
        np.testing.assert_array_equal(host(got), expected)
    if isinstance(store, RecordingStore):
        assert store.chunk_value_types == {direction.prototype.buffer}


@pytest.mark.parametrize(("case", "layout", "pipeline", "direction"), _cases(DIRECTIONS))
def test_third_party_codecs_use_the_given_prototype(
    case: Case, layout: Layout, pipeline: str, direction: Direction, tmp_path: Path
) -> None:
    """Reads and writes through another package's codecs produce the given prototype's kind."""
    _round_trip_case(case, layout, pipeline, direction, tmp_path)


@pytest.mark.parametrize(
    ("case", "layout", "pipeline", "direction"), _cases(UNUSABLE_CONFIG_DIRECTIONS)
)
def test_third_party_codecs_read_no_buffer_config(
    case: Case, layout: Layout, pipeline: str, direction: Direction, tmp_path: Path
) -> None:
    """With a prototype given, no buffer is built from `zarr.config`.

    `zarr.config` names a buffer kind that cannot be built. The other test
    cannot see a buffer zarr builds from `zarr.config` when the pipeline
    converts it to the given kind afterwards.
    """
    _round_trip_case(case, layout, pipeline, direction, tmp_path)
