"""Tests that every `safe_parse_*` function returns a `SafeParseSuccess` or a `SafeParseFailure`."""

from __future__ import annotations

import dataclasses
import pickle
from collections.abc import Callable
from typing import Any, get_type_hints

import pytest

from zarr_metadata.definition import RefusedDeclaration
from zarr_metadata.model import (
    RepairedSafeParseResult,
    SafeParseFailure,
    SafeParseResult,
    SafeParseSuccess,
    ZarrV2ArrayMetadata,
    ZarrV2ConsolidatedMetadata,
    ZarrV2GroupMetadata,
    ZarrV3ArrayMetadata,
    ZarrV3ConsolidatedMetadata,
    ZarrV3GroupMetadata,
    safe_parse_array_metadata_v2,
    safe_parse_array_metadata_v3,
    safe_parse_consolidated_metadata_v2,
    safe_parse_consolidated_metadata_v3,
    safe_parse_group_metadata_v2,
    safe_parse_group_metadata_v3,
    safe_parse_node_metadata_v2,
    safe_parse_node_metadata_v3,
    safe_parse_openable_node_metadata_v3,
    safe_parse_repaired_consolidated_metadata_v2,
    safe_parse_repaired_node_metadata_v2,
    safe_parse_repaired_node_metadata_v3,
)
from zarr_metadata.problems import ValidationProblem
from zarr_metadata.v2.definition import ZarrV2Context
from zarr_metadata.v3.definition import ZarrV3Context

ARRAY_V3: dict[str, Any] = {
    "zarr_format": 3,
    "node_type": "array",
    "shape": [4],
    "data_type": "uint8",
    "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2]}},
    "chunk_key_encoding": {"name": "default"},
    "fill_value": 0,
    "codecs": [{"name": "bytes"}, {"name": "gzip", "configuration": {"level": 1}}],
}
GROUP_V3: dict[str, Any] = {"zarr_format": 3, "node_type": "group", "attributes": {"a": 1}}
CONSOLIDATED_V3: dict[str, Any] = {
    "kind": "inline",
    "must_understand": False,
    "metadata": {"a": ARRAY_V3},
}
ARRAY_V2: dict[str, Any] = {
    "zarr_format": 2,
    "shape": [4],
    "chunks": [2],
    "dtype": "<f4",
    "fill_value": 0,
    "order": "C",
    "compressor": {"id": "zlib", "level": 1},
    "filters": None,
}
GROUP_V2: dict[str, Any] = {"zarr_format": 2}
CONSOLIDATED_V2: dict[str, Any] = {
    "zarr_consolidated_format": 1,
    "metadata": {".zgroup": GROUP_V2, "a/.zarray": ARRAY_V2},
}

Model = (
    ZarrV3ArrayMetadata
    | ZarrV3GroupMetadata
    | ZarrV3ConsolidatedMetadata
    | ZarrV2ArrayMetadata
    | ZarrV2GroupMetadata
    | ZarrV2ConsolidatedMetadata
)
Parser = Callable[[Any], SafeParseResult[Model]]

ACCEPTED: list[tuple[Parser, Any, type]] = [
    (safe_parse_array_metadata_v3, ARRAY_V3, ZarrV3ArrayMetadata),
    (safe_parse_group_metadata_v3, GROUP_V3, ZarrV3GroupMetadata),
    (safe_parse_consolidated_metadata_v3, CONSOLIDATED_V3, ZarrV3ConsolidatedMetadata),
    (safe_parse_node_metadata_v3, ARRAY_V3, ZarrV3ArrayMetadata),
    (safe_parse_node_metadata_v3, GROUP_V3, ZarrV3GroupMetadata),
    (safe_parse_openable_node_metadata_v3, ARRAY_V3, ZarrV3ArrayMetadata),
    (safe_parse_array_metadata_v2, ARRAY_V2, ZarrV2ArrayMetadata),
    (safe_parse_group_metadata_v2, GROUP_V2, ZarrV2GroupMetadata),
    (safe_parse_consolidated_metadata_v2, CONSOLIDATED_V2, ZarrV2ConsolidatedMetadata),
    (safe_parse_node_metadata_v2, {".zarray": ARRAY_V2}, ZarrV2ArrayMetadata),
    (safe_parse_node_metadata_v2, {".zgroup": GROUP_V2}, ZarrV2GroupMetadata),
]
"""Each `safe_parse_*` function that does not repair, an input it accepts, and the model class."""

NOT_A_DOCUMENT = "not a document"
BAD_GZIP = {"name": "gzip", "configuration": {"level": 99}}
BAD_ARRAY_V3: dict[str, Any] = {**ARRAY_V3, "codecs": [{"name": "bytes"}, BAD_GZIP]}
BAD_ARRAY_V2: dict[str, Any] = {**ARRAY_V2, "compressor": {"id": "zlib", "level": 99}}

Locs = list[tuple[str | int, ...]]

REJECTED: list[tuple[Parser, Any, Locs]] = [
    (safe_parse_array_metadata_v3, NOT_A_DOCUMENT, []),
    (
        safe_parse_array_metadata_v3,
        BAD_ARRAY_V3,
        [("data_type",), ("chunk_grid",), ("chunk_key_encoding",), ("codecs", 0), ("codecs", 1)],
    ),
    (safe_parse_group_metadata_v3, NOT_A_DOCUMENT, []),
    (safe_parse_consolidated_metadata_v3, NOT_A_DOCUMENT, []),
    (safe_parse_consolidated_metadata_v3, {**CONSOLIDATED_V3, "metadata": {"a": BAD_ARRAY_V3}}, []),
    (safe_parse_node_metadata_v3, NOT_A_DOCUMENT, []),
    (
        safe_parse_node_metadata_v3,
        BAD_ARRAY_V3,
        [("data_type",), ("chunk_grid",), ("chunk_key_encoding",), ("codecs", 0), ("codecs", 1)],
    ),
    (safe_parse_openable_node_metadata_v3, NOT_A_DOCUMENT, []),
    (safe_parse_array_metadata_v2, NOT_A_DOCUMENT, []),
    (safe_parse_array_metadata_v2, BAD_ARRAY_V2, [("dtype",), ("compressor",)]),
    (safe_parse_group_metadata_v2, NOT_A_DOCUMENT, []),
    (safe_parse_consolidated_metadata_v2, NOT_A_DOCUMENT, []),
    (
        safe_parse_consolidated_metadata_v2,
        {**CONSOLIDATED_V2, "metadata": {".zgroup": GROUP_V2, "a/.zarray": BAD_ARRAY_V2}},
        [],
    ),
    (safe_parse_node_metadata_v2, {}, []),
    (safe_parse_node_metadata_v2, {".zarray": NOT_A_DOCUMENT}, []),
    (
        safe_parse_node_metadata_v2,
        {".zarray": BAD_ARRAY_V2},
        [(".zarray", "dtype"), (".zarray", "compressor")],
    ),
]
"""Each `safe_parse_*` function that does not repair, an input it rejects, and where the failure's declarations are."""


def _name(case: tuple[Parser, Any, object]) -> str:
    """Return a test id that names the function and the type of its input."""
    parse, value, _ = case
    kind = value.get("node_type", "") if isinstance(value, dict) else ""
    files = "+".join(value) if isinstance(value, dict) and "zarr_format" not in value else ""
    held = "declarations" if case[2] not in ([], ()) and isinstance(case[2], list) else ""
    return "-".join(part for part in (parse.__name__, kind, files[:12], held) if part)


@pytest.mark.parametrize("case", ACCEPTED, ids=_name)
def test_an_accepted_input_gives_a_success_with_the_model(
    case: tuple[Parser, Any, type],
) -> None:
    """For an input it accepts, each `safe_parse_*` function returns a `SafeParseSuccess`. Its `metadata` is the model, its `problems` is empty and its `success` is True. It equals a `SafeParseSuccess` built from the model, and a pickled copy equals it."""
    parse, value, model = case
    result = parse(value)
    assert isinstance(result, SafeParseSuccess)
    assert type(result.metadata) is model
    assert result.problems == ()
    assert result.success is True
    assert result == SafeParseSuccess(result.metadata)
    assert pickle.loads(pickle.dumps(result)) == result


@pytest.mark.parametrize("case", REJECTED, ids=_name)
def test_a_rejected_input_gives_a_failure_with_problems_and_declarations(
    case: tuple[Parser, Any, Locs],
) -> None:
    """For an input it rejects, each `safe_parse_*` function returns a `SafeParseFailure`. Its `problems` is not empty, its `metadata` is None and its `success` is False. Its `declarations` holds each declaration that was resolved with its location, which for a node read from v2 files starts with the file's key. A failure for consolidated metadata holds no declarations. A pickled copy equals it."""
    parse, value, locs = case
    result = parse(value)
    assert isinstance(result, SafeParseFailure)
    assert len(result.problems) > 0
    assert result.metadata is None
    assert result.success is False
    assert [loc for loc, _ in result.declarations] == locs
    assert pickle.loads(pickle.dumps(result)) == result


ARRAY_V3_LOCS: Locs = [
    ("data_type",),
    ("chunk_grid",),
    ("chunk_key_encoding",),
    ("codecs", 0),
    ("codecs", 1),
]


@pytest.mark.parametrize(
    ("parse", "value", "locs"),
    [
        (safe_parse_array_metadata_v3, ARRAY_V3, ARRAY_V3_LOCS),
        (safe_parse_node_metadata_v3, ARRAY_V3, ARRAY_V3_LOCS),
        (safe_parse_group_metadata_v3, GROUP_V3, []),
        (
            safe_parse_consolidated_metadata_v3,
            CONSOLIDATED_V3,
            [("metadata", "a", *loc) for loc in ARRAY_V3_LOCS],
        ),
        (safe_parse_array_metadata_v2, ARRAY_V2, [("dtype",), ("compressor",)]),
        (safe_parse_node_metadata_v2, {".zarray": ARRAY_V2}, [("dtype",), ("compressor",)]),
        (
            safe_parse_consolidated_metadata_v2,
            CONSOLIDATED_V2,
            [("metadata", "a/.zarray", "dtype"), ("metadata", "a/.zarray", "compressor")],
        ),
    ],
    ids=[
        "array_v3",
        "node_v3",
        "group_v3",
        "consolidated_v3",
        "array_v2",
        "node_v2",
        "consolidated_v2",
    ],
)
def test_a_success_holds_the_declarations_of_its_model(
    parse: Parser, value: object, locs: Locs
) -> None:
    """The `declarations` of a `SafeParseSuccess` is a tuple of the declarations its model yields, in the same order. A node read from v2 files locates them in the merged document."""
    result = parse(value)
    assert isinstance(result, SafeParseSuccess)
    assert [loc for loc, _ in result.declarations] == locs
    assert result.declarations == tuple(result.metadata.iter_declarations())


def test_a_group_result_holds_the_context_it_was_given() -> None:
    """The model of a group holds the context that the function was given, not the default context."""
    context_v3 = ZarrV3Context()
    result_v3 = safe_parse_group_metadata_v3(GROUP_V3, context=context_v3)
    assert result_v3.metadata is not None
    assert result_v3.metadata.context is context_v3
    context_v2 = ZarrV2Context()
    result_v2 = safe_parse_group_metadata_v2(GROUP_V2, context=context_v2)
    assert result_v2.metadata is not None
    assert result_v2.metadata.context is context_v2


def test_failures_with_different_declarations_are_not_equal() -> None:
    """Two `SafeParseFailure`s are equal when their problems and their declarations are equal."""
    result = safe_parse_array_metadata_v3(BAD_ARRAY_V3)
    assert isinstance(result, SafeParseFailure)
    assert result == SafeParseFailure(result.problems, result.declarations)
    assert result != SafeParseFailure(result.problems)


@pytest.mark.parametrize(
    "annotated",
    [
        safe_parse_array_metadata_v3,
        safe_parse_group_metadata_v3,
        safe_parse_consolidated_metadata_v3,
        safe_parse_node_metadata_v3,
        safe_parse_openable_node_metadata_v3,
        safe_parse_array_metadata_v2,
        safe_parse_group_metadata_v2,
        safe_parse_consolidated_metadata_v2,
        safe_parse_node_metadata_v2,
        safe_parse_repaired_node_metadata_v3,
        safe_parse_repaired_node_metadata_v2,
        safe_parse_repaired_consolidated_metadata_v2,
        SafeParseSuccess,
        SafeParseFailure,
        RepairedSafeParseResult,
    ],
    ids=lambda annotated: annotated.__name__,
)
def test_annotations_resolve_at_run_time(annotated: Callable[..., object]) -> None:
    """`typing.get_type_hints` resolves the annotations of each `safe_parse_*` function and of each result class."""
    assert len(get_type_hints(annotated)) > 0


def test_a_failure_holds_a_refused_declaration() -> None:
    """A codec whose configuration its definition rejects is a `RefusedDeclaration` in the `declarations` of the failure."""
    result = safe_parse_array_metadata_v3(BAD_ARRAY_V3)
    assert isinstance(result, SafeParseFailure)
    held = dict(result.declarations)
    assert isinstance(held["codecs", 1], RefusedDeclaration)
    assert not isinstance(held["codecs", 0], RefusedDeclaration)


def test_a_result_narrows_on_its_metadata() -> None:
    """`result.metadata is not None` tells a `SafeParseSuccess` from a `SafeParseFailure`, so the model's members are reachable without another check."""
    result = safe_parse_array_metadata_v3(ARRAY_V3)
    assert result.metadata is not None
    assert result.metadata.shape == (4,)
    rejected = safe_parse_array_metadata_v3(NOT_A_DOCUMENT)
    assert rejected.metadata is None
    assert rejected.declarations == ()


def test_error_a_failure_needs_a_problem() -> None:
    """A `SafeParseFailure` with no problems cannot be built."""
    with pytest.raises(ValueError, match="at least one problem"):
        SafeParseFailure(())


PROBLEM = ValidationProblem((), "expected an object", "invalid_type")


@pytest.mark.parametrize(
    ("build", "arguments", "refused"),
    [
        (SafeParseSuccess, {"metadata": 1, "success": True}, "success"),
        (SafeParseSuccess, {"metadata": 1, "problems": ()}, "problems"),
        (SafeParseFailure, {"problems": (PROBLEM,), "success": False}, "success"),
        (SafeParseFailure, {"problems": (PROBLEM,), "metadata": None}, "metadata"),
    ],
    ids=["success-success", "success-problems", "failure-success", "failure-metadata"],
)
def test_error_a_result_does_not_take_its_fixed_fields(
    build: Callable[..., object], arguments: dict[str, object], refused: str
) -> None:
    """The constructor of a `SafeParseSuccess` takes only the model, and that of a `SafeParseFailure` only the problems and the declarations. `success`, the `problems` of a success and the `metadata` of a failure are fixed."""
    with pytest.raises(TypeError, match=refused):
        build(**arguments)


@pytest.mark.parametrize(
    ("parse", "value", "field"),
    [
        (safe_parse_group_metadata_v3, GROUP_V3, "metadata"),
        (safe_parse_group_metadata_v3, NOT_A_DOCUMENT, "problems"),
        (safe_parse_repaired_node_metadata_v3, GROUP_V3, "repairs"),
    ],
    ids=["success", "failure", "repaired"],
)
def test_error_a_result_is_frozen(
    parse: Callable[[object], object], value: object, field: str
) -> None:
    """A field of a `SafeParseSuccess`, a `SafeParseFailure` or a `RepairedSafeParseResult` cannot be assigned."""
    result = parse(value)
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(result, field, None)


def test_a_v3_array_model_has_the_pipeline_of_its_codecs() -> None:
    """`ZarrV3ArrayMetadata.pipeline` has one stage per codec, each with the chunk the codec receives."""
    result = safe_parse_array_metadata_v3(ARRAY_V3)
    model = result.metadata
    assert model is not None
    assert [stage.codec.name for stage in model.pipeline] == ["bytes", "gzip"]
    first, second = model.pipeline
    assert first.incoming is not None
    assert first.incoming.rank == 1
    assert second.incoming is None


@pytest.mark.parametrize("case", ACCEPTED, ids=_name)
def test_a_model_has_no_reading_attribute(case: tuple[Parser, Any, type]) -> None:
    """A model does not expose the record it was built from: it has no `reading` attribute."""
    parse, value, _ = case
    model = parse(value).metadata
    assert model is not None
    assert not hasattr(model, "reading")


@pytest.mark.parametrize(
    ("parse_repaired", "parse", "value"),
    [
        (safe_parse_repaired_node_metadata_v3, safe_parse_node_metadata_v3, ARRAY_V3),
        (safe_parse_repaired_node_metadata_v3, safe_parse_node_metadata_v3, NOT_A_DOCUMENT),
        (safe_parse_repaired_node_metadata_v2, safe_parse_node_metadata_v2, {".zarray": ARRAY_V2}),
        (safe_parse_repaired_node_metadata_v2, safe_parse_node_metadata_v2, {}),
        (
            safe_parse_repaired_consolidated_metadata_v2,
            safe_parse_consolidated_metadata_v2,
            CONSOLIDATED_V2,
        ),
        (
            safe_parse_repaired_consolidated_metadata_v2,
            safe_parse_consolidated_metadata_v2,
            NOT_A_DOCUMENT,
        ),
    ],
    ids=[
        "node_v3",
        "node_v3-rejected",
        "node_v2",
        "node_v2-rejected",
        "consolidated_v2",
        "consolidated_v2-rejected",
    ],
)
def test_a_repaired_result_holds_the_result_of_the_repaired_input(
    parse_repaired: Callable[[Any], RepairedSafeParseResult[Model]], parse: Parser, value: object
) -> None:
    """Each `safe_parse_repaired_*` function returns a `RepairedSafeParseResult`. It holds the repairs and, as `safe_parse_result`, the `SafeParseSuccess` or `SafeParseFailure` of the repaired input. For an input that needs no repair, that is the result of the strict function. It has no `problems`, `metadata` or `reading` of its own, and a pickled copy equals it."""
    repaired = parse_repaired(value)
    assert isinstance(repaired, RepairedSafeParseResult)
    assert repaired.repairs == ()
    assert repaired.safe_parse_result == parse(value)
    assert [field.name for field in dataclasses.fields(repaired)] == [
        "safe_parse_result",
        "repairs",
    ]
    assert not hasattr(repaired, "reading")
    assert pickle.loads(pickle.dumps(repaired)) == repaired
