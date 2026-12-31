"""Tests that every `safe_parse_*` function returns a `SafeParseResult`, and that a model shows what its result holds."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import Any

import pytest

from zarr_metadata.model import (
    SafeParseResult,
    ZarrV2RepairedConsolidatedMetadataSafeParseResult,
    ZarrV2RepairedNodeMetadataSafeParseResult,
    ZarrV2UnknownNodeMetadataSafeParseResult,
    ZarrV3RepairedNodeMetadataSafeParseResult,
    ZarrV3UnknownNodeMetadataSafeParseResult,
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

Parser = Callable[[Any], SafeParseResult[object]]

DIRECT: list[tuple[Parser, Any]] = [
    (safe_parse_array_metadata_v3, ARRAY_V3),
    (safe_parse_group_metadata_v3, GROUP_V3),
    (safe_parse_consolidated_metadata_v3, CONSOLIDATED_V3),
    (safe_parse_node_metadata_v3, ARRAY_V3),
    (safe_parse_node_metadata_v3, GROUP_V3),
    (safe_parse_openable_node_metadata_v3, ARRAY_V3),
    (safe_parse_array_metadata_v2, ARRAY_V2),
    (safe_parse_group_metadata_v2, GROUP_V2),
    (safe_parse_consolidated_metadata_v2, CONSOLIDATED_V2),
    (safe_parse_node_metadata_v2, {".zarray": ARRAY_V2}),
    (safe_parse_node_metadata_v2, {".zgroup": GROUP_V2}),
    (safe_parse_repaired_node_metadata_v3, ARRAY_V3),
    (safe_parse_repaired_node_metadata_v2, {".zarray": ARRAY_V2}),
    (safe_parse_repaired_consolidated_metadata_v2, CONSOLIDATED_V2),
]
"""Each `safe_parse_*` function, with an input it accepts."""

NOT_A_DOCUMENT = "not a document"

REJECTED: list[tuple[Parser, Any]] = [
    (safe_parse_array_metadata_v3, NOT_A_DOCUMENT),
    (safe_parse_group_metadata_v3, NOT_A_DOCUMENT),
    (safe_parse_consolidated_metadata_v3, NOT_A_DOCUMENT),
    (safe_parse_node_metadata_v3, NOT_A_DOCUMENT),
    (safe_parse_openable_node_metadata_v3, NOT_A_DOCUMENT),
    (safe_parse_array_metadata_v2, NOT_A_DOCUMENT),
    (safe_parse_group_metadata_v2, NOT_A_DOCUMENT),
    (safe_parse_consolidated_metadata_v2, NOT_A_DOCUMENT),
    (safe_parse_node_metadata_v2, {}),
    (safe_parse_node_metadata_v2, {".zarray": NOT_A_DOCUMENT}),
    (safe_parse_repaired_node_metadata_v3, NOT_A_DOCUMENT),
    (safe_parse_repaired_node_metadata_v2, {}),
    (safe_parse_repaired_consolidated_metadata_v2, NOT_A_DOCUMENT),
]
"""Each `safe_parse_*` function, with an input it rejects."""


def _name(case: tuple[Parser, Any]) -> str:
    """Return a test id that names the function and the type of its input."""
    parse, value = case
    kind = value.get("node_type", "") if isinstance(value, dict) else ""
    files = "+".join(value) if isinstance(value, dict) and "zarr_format" not in value else ""
    return "-".join(part for part in (parse.__name__, kind, files[:12]) if part)


@pytest.mark.parametrize("case", DIRECT, ids=_name)
def test_an_accepted_input_gives_a_result_with_the_model_and_no_problems(
    case: tuple[Parser, Any],
) -> None:
    """Each `safe_parse_*` function returns a `SafeParseResult`. For an input it accepts, `problems` is empty and `metadata` is the model, and the model yields the declarations the result yields, in the same order. The location the model gives is the end of the location the result gives, which for a node read from v2 files starts with the file's key."""
    parse, value = case
    result = parse(value)
    assert isinstance(result, SafeParseResult)
    assert result.problems == ()
    model: Any = result.metadata
    assert model is not None
    ours = list(model.declarations())
    theirs = list(result.declarations())
    assert len(ours) == len(theirs)
    for (our_loc, ours_declaration), (their_loc, their_declaration) in zip(
        ours, theirs, strict=True
    ):
        assert ours_declaration is their_declaration
        # A node read from v2 files locates a declaration under its file's key.
        assert their_loc[len(their_loc) - len(our_loc) :] == our_loc


@pytest.mark.parametrize("case", REJECTED, ids=_name)
def test_a_rejected_input_gives_a_result_with_problems_and_no_model(
    case: tuple[Parser, Any],
) -> None:
    """For an input it rejects, each `safe_parse_*` function still returns a `SafeParseResult`. Its `metadata` is None and its `problems` is not empty."""
    parse, value = case
    result = parse(value)
    assert isinstance(result, SafeParseResult)
    assert result.metadata is None
    assert len(result.problems) > 0


@pytest.mark.parametrize(
    "result",
    [
        safe_parse_node_metadata_v3(NOT_A_DOCUMENT),
        safe_parse_node_metadata_v2({}),
    ],
    ids=["v3", "v2"],
)
def test_the_result_of_an_unknown_node_never_holds_a_model(
    result: SafeParseResult[object],
) -> None:
    """The result of an input that is neither an array nor a group is a `SafeParseResult` whose `metadata` is always None. Its class takes no `metadata` argument, and it yields no declarations."""
    cls = type(result)
    assert cls in (
        ZarrV3UnknownNodeMetadataSafeParseResult,
        ZarrV2UnknownNodeMetadataSafeParseResult,
    )
    assert result.metadata is None
    assert list(result.declarations()) == []
    with pytest.raises(TypeError, match="metadata"):
        cls(problems=result.problems, metadata=None)  # pyright: ignore[reportCallIssue]


def test_a_v3_array_model_shows_the_pipeline_of_its_result() -> None:
    """`ZarrV3ArrayMetadata.pipeline` is the `pipeline` of the result the model was built from: one stage per codec, each with the chunk the codec receives."""
    result = safe_parse_array_metadata_v3(ARRAY_V3)
    model = result.metadata
    assert model is not None
    assert model.pipeline is result.pipeline
    assert [stage.codec.name for stage in model.pipeline] == ["bytes", "gzip"]
    first, second = model.pipeline
    assert first.incoming is not None
    assert first.incoming.rank == 1
    assert second.incoming is None


@pytest.mark.parametrize("case", DIRECT, ids=_name)
def test_a_model_has_no_reading_attribute(case: tuple[Parser, Any]) -> None:
    """A model does not expose the result it was built from: it has no `reading` attribute."""
    parse, value = case
    model = parse(value).metadata
    assert model is not None
    assert not hasattr(model, "reading")


@pytest.mark.parametrize(
    ("repaired", "strict"),
    [
        (safe_parse_repaired_node_metadata_v3(ARRAY_V3), safe_parse_node_metadata_v3(ARRAY_V3)),
        (
            safe_parse_repaired_node_metadata_v2({".zarray": ARRAY_V2}),
            safe_parse_node_metadata_v2({".zarray": ARRAY_V2}),
        ),
        (
            safe_parse_repaired_consolidated_metadata_v2(CONSOLIDATED_V2),
            safe_parse_consolidated_metadata_v2(CONSOLIDATED_V2),
        ),
    ],
    ids=["node_v3", "node_v2", "consolidated_v2"],
)
def test_a_repaired_result_holds_the_result_of_the_repaired_input(
    repaired: ZarrV3RepairedNodeMetadataSafeParseResult
    | ZarrV2RepairedNodeMetadataSafeParseResult
    | ZarrV2RepairedConsolidatedMetadataSafeParseResult,
    strict: SafeParseResult[object],
) -> None:
    """Each `safe_parse_repaired_*` function returns a `SafeParseResult` that also holds the repairs and, as `safe_parse_result`, the result of the repaired input. Its `problems`, `metadata` and declarations are those of that result. For an input that needs no repair, that is the result of the strict function."""
    assert repaired.repairs == ()
    assert repaired.safe_parse_result == strict
    assert repaired.problems == strict.problems
    assert repaired.metadata == strict.metadata
    assert list(repaired.declarations()) == list(strict.declarations())
    assert not hasattr(repaired, "reading")


@pytest.mark.parametrize(
    ("repaired", "other"),
    [
        (
            safe_parse_repaired_node_metadata_v3(ARRAY_V3),
            safe_parse_node_metadata_v3(NOT_A_DOCUMENT),
        ),
        (
            safe_parse_repaired_node_metadata_v2({".zarray": ARRAY_V2}),
            safe_parse_node_metadata_v2({}),
        ),
        (
            safe_parse_repaired_consolidated_metadata_v2(CONSOLIDATED_V2),
            safe_parse_consolidated_metadata_v2(NOT_A_DOCUMENT),
        ),
    ],
    ids=["node_v3", "node_v2", "consolidated_v2"],
)
def test_a_repaired_result_takes_its_problems_and_model_from_the_result_it_holds(
    repaired: ZarrV3RepairedNodeMetadataSafeParseResult
    | ZarrV2RepairedNodeMetadataSafeParseResult
    | ZarrV2RepairedConsolidatedMetadataSafeParseResult,
    other: SafeParseResult[object],
) -> None:
    """A repaired result is built from the result it holds and the repairs. Its `problems` and `metadata` are always those of that result: the constructor does not take them, and `dataclasses.replace` with another result changes them too."""
    cls: Any = type(repaired)
    assert cls(repaired.safe_parse_result, repaired.repairs) == repaired
    with pytest.raises(TypeError, match="problems"):
        cls(problems=(), safe_parse_result=repaired.safe_parse_result, repairs=())
    with pytest.raises(TypeError, match="metadata"):
        cls(metadata=None, safe_parse_result=repaired.safe_parse_result, repairs=())
    replaced = dataclasses.replace(repaired, safe_parse_result=other)
    assert replaced.metadata is None
    assert replaced.problems == other.problems
    assert len(replaced.problems) > 0


def test_error_the_base_class_cannot_be_built() -> None:
    """`SafeParseResult` is abstract. Building it raises `TypeError`, because only the result class of a document knows its declarations."""
    with pytest.raises(TypeError, match="abstract"):
        SafeParseResult(problems=())  # pyright: ignore[reportAbstractUsage]
