"""`unclaimed_declarations`: every declaration of a node that nothing in its scope claims, at any depth, which is what a reader must understand before it opens the node."""

from __future__ import annotations

from typing import Any, NotRequired

import pytest
from hypothesis import given
from hypothesis import strategies as st
from typing_extensions import TypedDict

from zarr_metadata import UNSET
from zarr_metadata._json import value_at
from zarr_metadata.definition import UnclaimedDeclaration
from zarr_metadata.model import (
    ZarrV2ArrayMetadata,
    ZarrV2GroupMetadata,
    ZarrV2NodeMetadata,
    ZarrV3ArrayMetadata,
    ZarrV3GroupMetadata,
    ZarrV3NodeMetadata,
    read_node_metadata_v3,
    read_openable_node_metadata_v3,
)
from zarr_metadata.model._shared import restored_loc, without_items
from zarr_metadata.v3 import CORE_CONTEXT
from zarr_metadata.v3.definition import (
    ArrayExtraFieldDefinition,
    GroupExtraFieldDefinition,
    ZarrV3CodecDeclaration,
    ZarrV3Context,
)

ARRAY: dict[str, Any] = dict(ZarrV3ArrayMetadata.create_default(shape=(4,)).to_json())
GROUP: dict[str, Any] = {"zarr_format": 3, "node_type": "group"}
V2_ARRAY: dict[str, Any] = dict(ZarrV2ArrayMetadata.create_default(shape=(4,)).to_json())
ZSTD = {"name": "zstd", "configuration": {"level": 1, "checksum": False}}


class _MirrorConfiguration(TypedDict, closed=True):
    """The value of an `acme.mirror` member: a codec, and the waiver."""

    codec: ZarrV3CodecDeclaration
    must_understand: NotRequired[bool]


MIRRORING = CORE_CONTEXT.union(
    ZarrV3Context(
        array_extra_fields=[
            ArrayExtraFieldDefinition(name="acme.mirror", configuration=_MirrorConfiguration)
        ]
    )
)
"""`CORE_CONTEXT`, with a definition of an `acme.mirror` member that holds a codec."""

GROUP_MIRRORING = CORE_CONTEXT.union(
    ZarrV3Context(
        group_extra_fields=[
            GroupExtraFieldDefinition(name="acme.mirror", configuration=_MirrorConfiguration)
        ]
    )
)
"""`CORE_CONTEXT`, with a definition of an `acme.mirror` member of a group that holds a codec."""

SHARD: dict[str, Any] = {
    "name": "sharding_indexed",
    "configuration": {
        "chunk_shape": (2,),
        "codecs": ("bytes", ZSTD),
        "index_codecs": ({"name": "bytes", "configuration": {"endian": "little"}},),
    },
}
IGNORABLE_ZSTD = {**ZSTD, "must_understand": False}
"""A codec `CORE_CONTEXT` does not claim, which says a reader may ignore it."""
SHARD_OF_IGNORABLE = {
    **SHARD,
    "configuration": {**SHARD["configuration"], "codecs": ("bytes", IGNORABLE_ZSTD)},
}
"""A shard a reader must understand, whose inner codecs hold one it may ignore."""
IGNORABLE_SHARD = {**SHARD, "must_understand": False}
"""A shard a reader may ignore whole, with the unclaimed codec it holds."""
IGNORABLE: tuple[tuple[str, dict[str, Any], set[tuple[str | int, ...]]], ...] = (
    ("an-ignorable-codec", {**ARRAY, "codecs": ("bytes", IGNORABLE_ZSTD)}, set()),
    (
        "a-codec-that-says-it-must-be-understood",
        {**ARRAY, "codecs": ("bytes", {**ZSTD, "must_understand": True})},
        {("codecs", 1)},
    ),
    ("an-ignorable-codec-inside-a-shard", {**ARRAY, "codecs": (SHARD_OF_IGNORABLE,)}, set()),
    (
        "a-storage-transformer",
        {**ARRAY, "storage_transformers": ({"name": "acme.cache"},)},
        {("storage_transformers", 0)},
    ),
    (
        "an-ignorable-storage-transformer",
        {**ARRAY, "storage_transformers": ({"name": "acme.cache", "must_understand": False},)},
        set(),
    ),
)
"""Documents with a codec or a storage transformer that says whether a reader must understand it, each with an id and the locations of the unclaimed declarations a reader must understand, in `CORE_CONTEXT`. A reader that ignores what it may ignore can use what is left of each."""
ACME_X = {"name": "acme.x", "must_understand": False}
ACME_Y = {"name": "acme.y", "must_understand": False}
"""Two codecs nothing claims, that say a reader may ignore them."""
INT16: dict[str, Any] = {**ARRAY, "data_type": "int16"}
"""An array of two-byte values, whose `bytes` codec must say an `endian`."""


@pytest.mark.parametrize(
    ("model", "unclaimed"),
    [
        (ZarrV3ArrayMetadata(ARRAY, context=CORE_CONTEXT), set()),
        (
            ZarrV3ArrayMetadata({**ARRAY, "codecs": ("bytes", ZSTD)}, context=CORE_CONTEXT),
            {("codecs", 1)},
        ),
        (
            ZarrV3ArrayMetadata({**ARRAY, "codecs": (SHARD,)}, context=CORE_CONTEXT),
            {("codecs", 0, "configuration", "codecs", 1)},
        ),
        (ZarrV3ArrayMetadata({**ARRAY, "acme": {"x": 1}}, context=CORE_CONTEXT), {("acme",)}),
        (
            ZarrV3ArrayMetadata(
                {**ARRAY, "acme": {"must_understand": False}}, context=CORE_CONTEXT
            ),
            set(),
        ),
        (ZarrV3GroupMetadata({**GROUP, "acme": 1}, context=CORE_CONTEXT), {("acme",)}),
        (ZarrV2ArrayMetadata({**V2_ARRAY, "compressor": {"id": "acme"}}), {("compressor",)}),
        (ZarrV2GroupMetadata.create_default(), set()),
        (
            ZarrV3ArrayMetadata(
                {**ARRAY, "acme.mirror": {"codec": {"name": "acme.zip"}}}, context=MIRRORING
            ),
            {("acme.mirror", "codec")},
        ),
        (
            ZarrV3ArrayMetadata(
                {**ARRAY, "acme.mirror": {"codec": {"name": "acme.zip"}, "must_understand": False}},
                context=MIRRORING,
            ),
            set(),
        ),
        (
            ZarrV3GroupMetadata(
                {**GROUP, "acme.mirror": {"codec": {"name": "acme.zip"}}}, context=GROUP_MIRRORING
            ),
            {("acme.mirror", "codec")},
        ),
        (
            ZarrV3GroupMetadata(
                {**GROUP, "acme.mirror": {"codec": {"name": "acme.zip"}, "must_understand": False}},
                context=GROUP_MIRRORING,
            ),
            set(),
        ),
        (
            ZarrV3ArrayMetadata(
                {**ARRAY, "acme.mirror": {"codec": {"name": "acme.zip", "must_understand": False}}},
                context=MIRRORING,
            ),
            set(),
        ),
        (
            ZarrV3GroupMetadata(
                {**GROUP, "acme.mirror": {"codec": {"name": "acme.zip", "must_understand": False}}},
                context=GROUP_MIRRORING,
            ),
            set(),
        ),
        (
            ZarrV3ArrayMetadata({**ARRAY, "codecs": (IGNORABLE_SHARD,)}, context=CORE_CONTEXT),
            set(),
        ),
        *(
            (ZarrV3ArrayMetadata(document, context=CORE_CONTEXT), unclaimed)
            for _, document, unclaimed in IGNORABLE
        ),
    ],
    ids=[
        "all-claimed",
        "a-codec",
        "a-codec-inside-a-shard",
        "an-extra-member",
        "a-waived-extra-member",
        "a-group-member",
        "a-v2-codec",
        "a-v2-group",
        "a-codec-inside-a-claimed-member",
        "a-codec-inside-a-claimed-member-that-waives",
        "a-codec-inside-a-claimed-group-member",
        "a-codec-inside-a-claimed-group-member-that-waives",
        "an-ignorable-codec-inside-a-claimed-member",
        "an-ignorable-codec-inside-a-claimed-group-member",
        "a-codec-inside-an-ignorable-shard",
        *(name for name, _, _ in IGNORABLE),
    ],
)
def test_unclaimed_declarations_are_what_a_reader_must_understand(
    model: Any,  # noqa: ANN401 - a model of either format
    unclaimed: set[tuple[str | int, ...]],
) -> None:
    """`unclaimed_declarations` maps the location of each declaration nothing in scope claims to the declaration, at any depth: a codec inside a shard is located inside the shard's configuration. An extra field that says `"must_understand": false` is left out with every declaration inside it, claimed or not, as the spec lets a reader ignore it. So a reader can open a node exactly when it is empty."""
    found = model.unclaimed_declarations
    assert set(found) == unclaimed
    assert all(isinstance(declaration, UnclaimedDeclaration) for declaration in found.values())


@pytest.mark.parametrize(
    ("kind", "document", "context"),
    [(ZarrV3ArrayMetadata, ARRAY, MIRRORING), (ZarrV3GroupMetadata, GROUP, GROUP_MIRRORING)],
    ids=["array", "group"],
)
@pytest.mark.parametrize(
    ("member", "wider", "narrower"),
    [
        (
            {"codec": {"name": "gzip", "configuration": {"level": 1}}},
            {("acme.mirror",)},
            set(),
        ),
        ({"codec": {"name": "acme.zip"}}, {("acme.mirror",)}, {("acme.mirror", "codec")}),
        ({"codec": {"name": "acme.zip"}, "must_understand": False}, set(), set()),
    ],
    ids=["a-claimed-codec", "an-unclaimed-codec", "waived"],
)
def test_a_model_that_refines_another_has_no_more_to_understand(
    kind: Any,  # noqa: ANN401 - a v3 node model class
    document: dict[str, Any],
    context: Any,  # noqa: ANN401 - a v3 scope
    member: dict[str, Any],
    wider: set[tuple[str | int, ...]],
    narrower: set[tuple[str | int, ...]],
) -> None:
    """A scope that claims more of a document reads a model that refines the model of a scope that claims less, and its `unclaimed_declarations` lie at or inside those of the model it refines, for an array and for a group. Here `CORE_CONTEXT` leaves an unwaived `acme.mirror` member unclaimed as a whole; the scope that claims the member leaves at most the codec inside it, which lies inside the member, and a waived member is left out by both."""
    claimed_less = kind({**document, "acme.mirror": member}, context=CORE_CONTEXT)
    claimed_more = kind({**document, "acme.mirror": member}, context=context)
    assert claimed_more.refines(claimed_less)
    assert set(claimed_less.unclaimed_declarations) == wider
    assert set(claimed_more.unclaimed_declarations) == narrower
    assert all(
        any(loc[: len(outer)] == outer for outer in claimed_less.unclaimed_declarations)
        for loc in claimed_more.unclaimed_declarations
    )


def test_node_type_tells_a_type_checker_which_model_a_node_is() -> None:
    """`node_type` and `zarr_format` are literal types, so branching on them narrows a union of node models for a type checker as well as at run time. pyright checks this test: it reads `shape` only on arrays, and `consolidated()` only on a v3 group."""
    nodes: list[ZarrV2NodeMetadata | ZarrV3NodeMetadata] = [
        ZarrV3ArrayMetadata.create_default(shape=(4,)),
        ZarrV3GroupMetadata.create_default(),
        ZarrV2ArrayMetadata.create_default(shape=(4,)),
        ZarrV2GroupMetadata.create_default(),
    ]
    shapes = [node.shape for node in nodes if node.node_type == "array"]
    assert shapes == [(4,), (4,)]
    for node in nodes:
        if node.zarr_format == 3 and node.node_type == "group":
            assert node.consolidated() is None


@pytest.mark.parametrize(
    ("document", "context", "unclaimed", "problems"),
    [
        (ARRAY, CORE_CONTEXT, set(), set()),
        ({**ARRAY, "codecs": ("bytes", ZSTD)}, CORE_CONTEXT, {("codecs", 1)}, set()),
        (
            {**ARRAY, "codecs": (SHARD,)},
            CORE_CONTEXT,
            {("codecs", 0, "configuration", "codecs", 1)},
            set(),
        ),
        ({**ARRAY, "acme": 1}, CORE_CONTEXT, {("acme",)}, set()),
        ({**ARRAY, "acme": {"must_understand": False}}, CORE_CONTEXT, set(), set()),
        ({**GROUP, "acme": {"name": "acme"}}, CORE_CONTEXT, {("acme",)}, set()),
        ({**GROUP, "acme": {"must_understand": False}}, CORE_CONTEXT, set(), set()),
        (
            {**ARRAY, "acme.mirror": {"codec": {"name": "acme.zip"}}},
            MIRRORING,
            {("acme.mirror", "codec")},
            set(),
        ),
        (
            {**ARRAY, "acme.mirror": {"codec": {"name": "acme.zip"}, "must_understand": False}},
            MIRRORING,
            set(),
            set(),
        ),
        (
            {**ARRAY, "fill_value": "x", "codecs": ("bytes", ZSTD)},
            CORE_CONTEXT,
            {("codecs", 1)},
            {("fill_value",)},
        ),
        ({**GROUP, "node_type": "acme"}, CORE_CONTEXT, set(), {("node_type",)}),
        ("not a node", CORE_CONTEXT, set(), {()}),
        *((document, CORE_CONTEXT, unclaimed, set()) for _, document, unclaimed in IGNORABLE),
        (
            {**ARRAY, "codecs": ("bytes", IGNORABLE_ZSTD, {"name": "zstd"})},
            CORE_CONTEXT,
            {("codecs", 2)},
            set(),
        ),
        (
            {**ARRAY, "fill_value": "x", "codecs": ("bytes", IGNORABLE_ZSTD)},
            CORE_CONTEXT,
            set(),
            {("fill_value",)},
        ),
        (
            {
                **ARRAY,
                "codecs": ("bytes", ACME_X, {"name": "gzip", "configuration": {"level": 99}}),
            },
            CORE_CONTEXT,
            set(),
            {("codecs", 2, "configuration", "level")},
        ),
    ],
    ids=[
        "all-claimed",
        "a-codec",
        "a-codec-inside-a-shard",
        "an-extra-member",
        "a-waived-extra-member",
        "a-group-member",
        "a-waived-group-member",
        "a-codec-inside-a-claimed-member",
        "a-codec-inside-a-claimed-member-that-waives",
        "with-other-problems",
        "an-unknown-node-type",
        "not-an-object",
        *(name for name, _, _ in IGNORABLE),
        "an-unclaimed-codec-after-an-ignorable-one",
        "an-ignorable-codec-with-a-problem-elsewhere",
        "a-problem-after-an-ignorable-codec-is-reported-once",
    ],
)
def test_read_openable_node_metadata_v3_reports_what_a_reader_must_understand(
    document: object,
    context: Any,  # noqa: ANN401 - a v3 scope
    unclaimed: set[tuple[str | int, ...]],
    problems: set[tuple[str | int, ...]],
) -> None:
    """`read_openable_node_metadata_v3` keeps every problem `read_node_metadata_v3` finds and adds one of kind `unclaimed_declaration` at the location of each declaration `unclaimed_declarations` lists, with what the document writes there as its input, whether or not the document has other problems. It gives a model exactly when there are no problems, and the model is the one `read_node_metadata_v3` gives."""
    plain = read_node_metadata_v3(document, context=context)
    reading = read_openable_node_metadata_v3(document, context=context)
    assert reading.problems[: len(plain.problems)] == plain.problems
    assert {problem.loc for problem in plain.problems} == problems
    added = reading.problems[len(plain.problems) :]
    assert {problem.loc for problem in added} == unclaimed
    assert all(problem.kind == "unclaimed_declaration" for problem in added)
    assert all(problem.input is not UNSET for problem in added)
    if plain.metadata is not None:
        assert set(plain.metadata.unclaimed_declarations) == unclaimed
    if len(reading.problems) == 0:
        assert reading.metadata == plain.metadata
        assert reading.metadata is not None
    else:
        assert reading.metadata is None


NO_ENDIAN = "expected an endian, since each 'int16' value takes several bytes"
NO_CODECS = "expected an array of strings or objects with at least 1 element, got []"
"""Two messages of the array reader, for a `bytes` codec of two-byte values that says no `endian` and for a shard with no inner codec."""


def _shard_of(*codecs: object) -> dict[str, Any]:
    """A shard a reader must understand, with `codecs` as its inner codecs."""
    return {**SHARD, "configuration": {**SHARD["configuration"], "codecs": codecs}}


@pytest.mark.parametrize(
    ("document", "found"),
    [
        (
            {**ARRAY, "codecs": (ACME_X,)},
            [
                (
                    ("codecs",),
                    "invalid_value",
                    "expected an array -> bytes codec, got none, with 'acme.x' ignored",
                )
            ],
        ),
        (
            {**ARRAY, "codecs": ({"name": "gzip", "configuration": {"level": 1}}, ACME_X)},
            [
                (
                    ("codecs",),
                    "invalid_value",
                    "expected an array -> bytes codec, got none, with 'acme.x' ignored",
                )
            ],
        ),
        (
            {**INT16, "codecs": (ACME_X, {"name": "bytes"})},
            [
                (
                    ("codecs", 1, "configuration"),
                    "missing_key",
                    f"{NO_ENDIAN}, with 'acme.x' ignored",
                )
            ],
        ),
        (
            {**INT16, "codecs": (ACME_X, ACME_Y, {"name": "bytes"}, ACME_X)},
            [
                (
                    ("codecs", 2, "configuration"),
                    "missing_key",
                    f"{NO_ENDIAN}, with 'acme.x', 'acme.y', 'acme.x' ignored",
                )
            ],
        ),
        (
            {**ARRAY, "codecs": (IGNORABLE_SHARD,)},
            [
                (
                    ("codecs",),
                    "invalid_value",
                    "expected an array -> bytes codec, got none, with 'sharding_indexed' ignored",
                )
            ],
        ),
        (
            {**ARRAY, "codecs": (_shard_of(ACME_X),)},
            [
                (
                    ("codecs", 0, "configuration", "codecs"),
                    "invalid_value",
                    f"{NO_CODECS}, with 'acme.x' ignored",
                )
            ],
        ),
        (
            {**INT16, "codecs": (ACME_Y, _shard_of(ACME_X, {"name": "bytes"}))},
            [
                (
                    ("codecs", 1, "configuration", "codecs", 1, "configuration"),
                    "missing_key",
                    f"{NO_ENDIAN}, with 'acme.y', 'acme.x' ignored",
                )
            ],
        ),
    ],
    ids=[
        "the-only-codec",
        "the-only-array-bytes-codec",
        "the-codec-that-made-an-endian-unnecessary",
        "two-codecs-before-the-problem",
        "a-shard-that-holds-a-codec-nothing-claims",
        "the-only-codec-inside-a-shard",
        "inside-a-shard-after-an-ignored-codec",
    ],
)
def test_error_read_openable_node_metadata_v3_reports_what_is_left_that_a_reader_cannot_use(
    document: dict[str, Any], found: list[tuple[tuple[str | int, ...], str, str]]
) -> None:
    """A reader that understands the scope ignores a codec it may ignore and does not understand, and one it may ignore that holds a codec it must understand and does not. The codecs that are left must be ones it can use, so each problem they have is reported, where the document writes it, and the reading has no model. `read_node_metadata_v3` reads the same document without a problem, since a reader that understands more may be able to use it."""
    assert read_node_metadata_v3(document, context=CORE_CONTEXT).problems == ()
    reading = read_openable_node_metadata_v3(document, context=CORE_CONTEXT)
    assert [(problem.loc, problem.kind, problem.message) for problem in reading.problems] == found
    assert reading.metadata is None


_JSON = st.recursive(
    st.integers(0, 3),
    lambda inner: st.lists(inner, max_size=4) | st.dictionaries(st.sampled_from("ab"), inner),
    max_leaves=20,
)
"""JSON with arrays and objects nested in each other."""


def _locs(value: object, at: tuple[str | int, ...] = ()) -> list[tuple[str | int, ...]]:
    """The location of every value in `value`, the JSON at `at`."""
    found = [at]
    if isinstance(value, dict):
        for key, member in value.items():
            found.extend(_locs(member, (*at, key)))
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            found.extend(_locs(item, (*at, index)))
    return found


@given(value=_JSON, data=st.data())
def test_a_location_in_a_document_without_some_items_is_restored(
    value: object, data: st.DataObject
) -> None:
    """`without_items` takes the items at some locations out of a document, and `restored_loc` maps each location in the result to where the same value is in the document: the values at the two are equal once the same items are taken from each, and no location is one that was taken out or inside one."""
    items = [loc for loc in _locs(value) if len(loc) != 0 and isinstance(loc[-1], int)]
    left_out = data.draw(st.lists(st.sampled_from(items), unique=True) if items else st.just([]))
    left = without_items(value, left_out)
    for loc in _locs(left):
        restored = restored_loc(loc, left_out)
        assert not any(restored[: len(gone)] == gone for gone in left_out)
        assert value_at(left, loc) == without_items(value_at(value, restored), left_out, restored)
    kept = [loc for loc in _locs(value) if not any(loc[: len(gone)] == gone for gone in left_out)]
    assert sorted(map(repr, kept)) == sorted(
        repr(restored_loc(loc, left_out)) for loc in _locs(left)
    )
