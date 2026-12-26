from __future__ import annotations

import copy
import json
import pickle
from typing import TYPE_CHECKING, cast

import pytest

from tests.model._cases import mutate_nested_containers
from zarr_metadata import UNSET
from zarr_metadata.definition import EmptyConfiguration
from zarr_metadata.model import ZarrV3ArrayMetadata, replace_codecs_v3
from zarr_metadata.problems import MetadataValidationError
from zarr_metadata.v2.definition import CORE_V2_CONTEXT
from zarr_metadata.v3.definition import (
    CORE_AND_EXTENSIONS_CONTEXT,
    ArrayBytesCodecDefinition,
    ZarrV3Context,
)

if TYPE_CHECKING:
    from zarr_metadata import JSONValue
    from zarr_metadata.model import ZarrV3CodecsUpdate
    from zarr_metadata.v3.codec.bytes import BytesCodecObject
    from zarr_metadata.v3.codec.gzip import GzipCodecObject
    from zarr_metadata.v3.codec.sharding_indexed import ShardingIndexedCodecObject
    from zarr_metadata.v3.codec.transpose import TransposeCodecObject
    from zarr_metadata.v3.definition import ZarrV3CodecDeclaration

BYTES: BytesCodecObject = {"name": "bytes", "configuration": {"endian": "little"}}
GZIP: GzipCodecObject = {"name": "gzip", "configuration": {"level": 5}}
BAD_GZIP: GzipCodecObject = {"name": "gzip", "configuration": {"level": 99}}
TRANSPOSE: TransposeCodecObject = {"name": "transpose", "configuration": {"order": (1, 0)}}
SHARD: ShardingIndexedCodecObject = {
    "name": "sharding_indexed",
    "configuration": {
        "chunk_shape": (2, 2),
        "codecs": (BYTES, GZIP),
        "index_codecs": (BYTES, "crc32c"),
    },
}
ACME_CONTEXT = CORE_AND_EXTENSIONS_CONTEXT.union(
    ZarrV3Context(
        codecs=[
            ArrayBytesCodecDefinition(
                name="acme.encode", configuration=EmptyConfiguration, size="dynamic"
            )
        ]
    )
)


@pytest.mark.parametrize(
    ("before", "given", "context", "after"),
    [
        ((TRANSPOSE, BYTES, GZIP), {}, CORE_AND_EXTENSIONS_CONTEXT, (TRANSPOSE, BYTES, GZIP)),
        (
            (BYTES, GZIP),
            {"array_array": (TRANSPOSE,)},
            CORE_AND_EXTENSIONS_CONTEXT,
            (TRANSPOSE, BYTES, GZIP),
        ),
        ((TRANSPOSE, BYTES, GZIP), {"array_array": ()}, CORE_AND_EXTENSIONS_CONTEXT, (BYTES, GZIP)),
        (
            (TRANSPOSE, BYTES, GZIP),
            {"array_bytes": SHARD},
            CORE_AND_EXTENSIONS_CONTEXT,
            (TRANSPOSE, SHARD, GZIP),
        ),
        (
            (TRANSPOSE, BYTES),
            {"bytes_bytes": (GZIP, "crc32c")},
            CORE_AND_EXTENSIONS_CONTEXT,
            (TRANSPOSE, BYTES, GZIP, "crc32c"),
        ),
        (
            (TRANSPOSE, BYTES, GZIP),
            {"bytes_bytes": ()},
            CORE_AND_EXTENSIONS_CONTEXT,
            (TRANSPOSE, BYTES),
        ),
        (
            (BYTES,),
            {"array_array": (TRANSPOSE,), "array_bytes": SHARD, "bytes_bytes": (GZIP,)},
            CORE_AND_EXTENSIONS_CONTEXT,
            (TRANSPOSE, SHARD, GZIP),
        ),
        ((SHARD,), {"bytes_bytes": (GZIP,)}, CORE_AND_EXTENSIONS_CONTEXT, (SHARD, GZIP)),
        (
            SHARD["configuration"]["codecs"],
            {"array_bytes": SHARD},
            CORE_AND_EXTENSIONS_CONTEXT,
            (SHARD, GZIP),
        ),
        (
            SHARD["configuration"]["index_codecs"],
            {"bytes_bytes": ()},
            CORE_AND_EXTENSIONS_CONTEXT,
            (BYTES,),
        ),
        (
            ("acme.a", "bytes", "acme.z"),
            {"array_array": ()},
            CORE_AND_EXTENSIONS_CONTEXT,
            ("bytes", "acme.z"),
        ),
        (
            ("acme.a", "bytes", "acme.z"),
            {"bytes_bytes": ()},
            CORE_AND_EXTENSIONS_CONTEXT,
            ("acme.a", "bytes"),
        ),
        (
            (TRANSPOSE, "acme.x", GZIP),
            {"bytes_bytes": ()},
            CORE_AND_EXTENSIONS_CONTEXT,
            (TRANSPOSE, "acme.x"),
        ),
        ((BYTES, GZIP), {"array_bytes": "acme.x"}, CORE_AND_EXTENSIONS_CONTEXT, ("acme.x", GZIP)),
        (
            (BYTES,),
            {"array_array": ("acme.a",), "array_bytes": "acme.x"},
            CORE_AND_EXTENSIONS_CONTEXT,
            ("acme.a", "acme.x"),
        ),
        (
            ("acme.a", "acme.encode", "acme.z"),
            {"bytes_bytes": ()},
            ACME_CONTEXT,
            ("acme.a", "acme.encode"),
        ),
        (
            (BYTES, BAD_GZIP),
            {"array_array": (TRANSPOSE,)},
            CORE_AND_EXTENSIONS_CONTEXT,
            (TRANSPOSE, BYTES, BAD_GZIP),
        ),
    ],
)
def test_replaces_only_the_given_kinds(
    before: tuple[ZarrV3CodecDeclaration, ...],
    given: ZarrV3CodecsUpdate,
    context: ZarrV3Context,
    after: tuple[ZarrV3CodecDeclaration, ...],
) -> None:
    pristine = copy.deepcopy((before, given))
    assert replace_codecs_v3(before, context=context, **given) == after
    assert (before, given) == pristine


def test_accepts_the_lists_that_json_loads_returns() -> None:
    old, new = json.loads(json.dumps(([TRANSPOSE, BYTES], [GZIP])))
    assert replace_codecs_v3(old, bytes_bytes=new) == (TRANSPOSE, BYTES, GZIP)


def test_the_result_shares_nothing_with_the_codecs_given() -> None:
    kept, new = copy.deepcopy(BYTES), copy.deepcopy(GZIP)
    mutate_nested_containers(replace_codecs_v3((kept,), bytes_bytes=(new,)))
    assert (kept, new) == (BYTES, GZIP)


@pytest.mark.parametrize(
    ("given", "context", "expected"),
    [
        (
            {"array_array": ("acme.a", GZIP)},
            CORE_AND_EXTENSIONS_CONTEXT,
            [(("array_array", 1), "array -> array, got 'gzip' of kind bytes -> bytes", GZIP)],
        ),
        (
            {"array_array": (BAD_GZIP,)},
            CORE_AND_EXTENSIONS_CONTEXT,
            [(("array_array", 0), "array -> array, got 'gzip' of kind bytes -> bytes", BAD_GZIP)],
        ),
        (
            {"array_array": (BYTES,), "array_bytes": "acme.x"},
            CORE_AND_EXTENSIONS_CONTEXT,
            [(("array_array", 0), "array -> array, got 'bytes' of kind array -> bytes", BYTES)],
        ),
        (
            {"array_bytes": TRANSPOSE},
            CORE_AND_EXTENSIONS_CONTEXT,
            [
                (
                    ("array_bytes",),
                    "array -> bytes, got 'transpose' of kind array -> array",
                    TRANSPOSE,
                )
            ],
        ),
        (
            {"array_bytes": GZIP, "bytes_bytes": ("crc32c", BYTES)},
            CORE_AND_EXTENSIONS_CONTEXT,
            [
                (("array_bytes",), "array -> bytes, got 'gzip' of kind bytes -> bytes", GZIP),
                (("bytes_bytes", 1), "bytes -> bytes, got 'bytes' of kind array -> bytes", BYTES),
            ],
        ),
        (
            {"bytes_bytes": ("acme.encode",)},
            ACME_CONTEXT,
            [
                (
                    ("bytes_bytes", 0),
                    "bytes -> bytes, got 'acme.encode' of kind array -> bytes",
                    "acme.encode",
                )
            ],
        ),
    ],
)
def test_error_a_new_codec_of_the_wrong_kind(
    given: ZarrV3CodecsUpdate,
    context: ZarrV3Context,
    expected: list[tuple[tuple[str | int, ...], str, ZarrV3CodecDeclaration]],
) -> None:
    with pytest.raises(MetadataValidationError) as raised:
        replace_codecs_v3((BYTES,), context=context, **given)
    assert [(each.loc, each.message, each.input) for each in raised.value.problems] == [
        (loc, f"expected a codec of kind {message}", value) for loc, message, value in expected
    ]


@pytest.mark.parametrize(
    ("codecs", "expected"),
    [
        ((GZIP, BYTES), (("codecs", 1), BYTES)),
        ((BYTES, BYTES), (("codecs", 1), BYTES)),
        ((GZIP,), (("codecs",), (GZIP,))),
        ((), (("codecs",), ())),
    ],
)
def test_error_a_pipeline_out_of_order(
    codecs: tuple[ZarrV3CodecDeclaration, ...], expected: tuple[tuple[str | int, ...], JSONValue]
) -> None:
    with pytest.raises(MetadataValidationError) as raised:
        replace_codecs_v3(codecs, array_array=())
    assert [(each.loc, each.input) for each in raised.value.problems] == [expected]
    assert pickle.loads(pickle.dumps(raised.value)).problems == raised.value.problems


@pytest.mark.parametrize(
    ("codecs", "given", "locs"),
    [
        ((GZIP, BYTES), {"bytes_bytes": (BYTES,)}, [("codecs", 1), ("bytes_bytes", 0)]),
        ((3,), {"bytes_bytes": (4,)}, [("codecs", 0), ("bytes_bytes", 0)]),
    ],
)
def test_error_problems_in_the_pipeline_and_the_new_codecs(
    codecs: tuple[object, ...],
    given: dict[str, object],
    locs: list[tuple[str | int, ...]],
) -> None:
    with pytest.raises(MetadataValidationError) as raised:
        replace_codecs_v3(
            cast("tuple[ZarrV3CodecDeclaration, ...]", codecs), **cast("ZarrV3CodecsUpdate", given)
        )
    assert [problem.loc for problem in raised.value.problems] == locs


@pytest.mark.parametrize("before", [("acme.x", "acme.y"), (TRANSPOSE, "acme.x", "acme.y", GZIP)])
def test_error_the_array_to_bytes_codec_cannot_be_told(
    before: tuple[ZarrV3CodecDeclaration, ...],
) -> None:
    with pytest.raises(ValueError, match=r'"acme.x", "acme.y"; pass a context') as raised:
        replace_codecs_v3(before, bytes_bytes=())
    assert not isinstance(raised.value, MetadataValidationError)


@pytest.mark.parametrize(
    ("given", "loc"),
    [
        ({"array_array": "transpose"}, ("array_array",)),
        ({"array_bytes": (BYTES,)}, ("array_bytes",)),
        ({"bytes_bytes": (3,)}, ("bytes_bytes", 0)),
        ({"bytes_bytes": None}, ("bytes_bytes",)),
        ({"bytes_bytes": UNSET}, ("bytes_bytes",)),
        ({"array_bytes": {"name": "bytes", "config": {}}}, ("array_bytes", "config")),
    ],
)
def test_error_a_new_codec_of_the_wrong_json_type(
    given: dict[str, object], loc: tuple[str | int, ...]
) -> None:
    with pytest.raises(MetadataValidationError) as raised:
        replace_codecs_v3((BYTES,), **cast("ZarrV3CodecsUpdate", given))
    assert [problem.loc for problem in raised.value.problems] == [loc]


@pytest.mark.parametrize(
    ("codecs", "loc"),
    [
        (None, ("codecs",)),
        ("bytes", ("codecs",)),
        (BYTES, ("codecs",)),
        ((BYTES, 3), ("codecs", 1)),
        (({"configuration": {}},), ("codecs", 0, "name")),
        (({**BYTES, "config": {}},), ("codecs", 0, "config")),
    ],
)
def test_error_a_pipeline_of_the_wrong_json_type(
    codecs: object, loc: tuple[str | int, ...]
) -> None:
    with pytest.raises(MetadataValidationError) as raised:
        replace_codecs_v3(cast("tuple[ZarrV3CodecDeclaration, ...]", codecs), bytes_bytes=())
    assert [problem.loc for problem in raised.value.problems] == [loc]


@pytest.mark.parametrize(
    ("given", "match"),
    [
        ({"compressors": ()}, "unknown member 'compressors'"),
        (
            {"array_bytes": ZarrV3ArrayMetadata.create_default().codecs[0]},
            "array_bytes: a member is given as a document writes it",
        ),
    ],
)
def test_error_an_argument_of_another_type(given: dict[str, object], match: str) -> None:
    with pytest.raises(TypeError, match=match):
        replace_codecs_v3((BYTES,), **cast("ZarrV3CodecsUpdate", given))


def test_error_a_v2_context() -> None:
    with pytest.raises(TypeError, match="read in a scope of that format, got a v2 scope"):
        replace_codecs_v3((BYTES,), context=cast("ZarrV3Context", CORE_V2_CONTEXT))


def test_error_the_codecs_of_a_model() -> None:
    codecs = ZarrV3ArrayMetadata.create_default().codecs
    with pytest.raises(TypeError, match="codecs: a member is given as a document writes it"):
        replace_codecs_v3(cast("tuple[ZarrV3CodecDeclaration, ...]", codecs), bytes_bytes=())
