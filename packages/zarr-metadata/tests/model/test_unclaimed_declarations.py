"""`unclaimed_declarations`: every declaration of a node that nothing in its scope claims and that a reader must understand, at any depth. `read_openable_node_metadata_v3` reports each one, and what is wrong with the codecs that are left once a reader ignores the ones it may ignore."""

from __future__ import annotations

from collections import UserList
from typing import Annotated, Any, NotRequired

import pytest
from annotated_types import MinLen
from hypothesis import example, given
from hypothesis import strategies as st
from typing_extensions import TypedDict

from zarr_metadata import UNSET
from zarr_metadata._json import value_at
from zarr_metadata.definition import UnclaimedDeclaration, resolve
from zarr_metadata.definition._definition import declarations_of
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
from zarr_metadata.model._shared import (
    ignored_declarations_of,
    restored_loc,
    shifts_of,
    unclaimed_declarations_of,
    without_items,
)
from zarr_metadata.v3 import CORE_CONTEXT
from zarr_metadata.v3.definition import (
    ArrayExtraFieldDefinition,
    CodecDefinition,
    GroupExtraFieldDefinition,
    StorageTransformerDefinition,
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
"""Documents with a codec or a storage transformer that says whether a reader must understand it, each with an id and the locations of the unclaimed declarations a reader must understand, in `CORE_CONTEXT`. What is left of each once a reader ignores what it may ignore has no problem, other than each unclaimed declaration listed."""
IGNORED = {"must_understand": False}
"""The member that says a reader may ignore the declaration it is in."""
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
        (
            ZarrV3GroupMetadata({**GROUP, "acme": {"must_understand": 0}}, context=CORE_CONTEXT),
            {("acme",)},
        ),
        (
            ZarrV3GroupMetadata({**GROUP, "acme": {"must_understand": None}}, context=CORE_CONTEXT),
            {("acme",)},
        ),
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
        "a-group-member-whose-must-understand-is-zero",
        "a-group-member-whose-must-understand-is-null",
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
    """`unclaimed_declarations` maps the location of each declaration nothing in scope claims to the declaration, at any depth: a codec inside a shard is located inside the shard's configuration. An extra field, a codec or a storage transformer that says `"must_understand": false` is left out with every declaration inside it, claimed or not, as the spec lets a reader ignore it. So when it is empty, each declaration the scope does not claim is one a reader may ignore, or is inside one."""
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
        ({**ARRAY, "codecs": ({"name": "bytes", **IGNORED},)}, CORE_CONTEXT, set(), set()),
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
        "a-claimed-codec-that-may-be-ignored-is-used",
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


NOTHING_CLAIMS = "nothing in scope claims the codec"
TO_OPEN = "which a reader must understand to open the node"
"""The two parts of the message for a codec nothing claims, around its name."""
NO_ENDIAN = "expected an endian, since each 'int16' value takes several bytes"
NO_CODECS = "expected an array of strings or objects with at least 1 element, got []"
"""Two messages of the array reader, for a `bytes` codec of two-byte values that says no `endian` and for an array or a shard with no codec."""


def _shard_of(*codecs: object) -> dict[str, Any]:
    """A shard a reader must understand, with `codecs` as its inner codecs."""
    return {**SHARD, "configuration": {**SHARD["configuration"], "codecs": codecs}}


@pytest.mark.parametrize(
    ("document", "found"),
    [
        (
            {**ARRAY, "codecs": (ACME_X,)},
            [(("codecs",), "invalid_value", f"{NO_CODECS}, with 'acme.x' ignored")],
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
                    f"{NO_CODECS}, with 'sharding_indexed' ignored",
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
        (
            {
                **ARRAY,
                "codecs": ({**_shard_of({**_shard_of("bytes", ZSTD), **IGNORED}), **IGNORED},),
            },
            [
                (
                    ("codecs", 0, "configuration", "codecs"),
                    "invalid_value",
                    f"{NO_CODECS}, with 'sharding_indexed' ignored",
                )
            ],
        ),
        (
            {
                **INT16,
                "codecs": (
                    ACME_X,
                    {"name": "bytes"},
                    {"name": "gzip", "configuration": {"level": 1}, **IGNORED},
                ),
            },
            [
                (
                    ("codecs", 1, "configuration"),
                    "missing_key",
                    f"{NO_ENDIAN}, with 'acme.x' ignored",
                )
            ],
        ),
        (
            {
                **INT16,
                "codecs": (ACME_X, {"name": "bytes"}),
                "storage_transformers": ({"name": "acme.cache", **IGNORED},),
            },
            [
                (
                    ("codecs", 1, "configuration"),
                    "missing_key",
                    f"{NO_ENDIAN}, with 'acme.x', 'acme.cache' ignored",
                )
            ],
        ),
        (
            {**INT16, "fill_value": "x", "codecs": (ACME_X, {"name": "bytes"}, {"name": "zstd"})},
            [
                (("codecs", 2), "unclaimed_declaration", f"{NOTHING_CLAIMS} 'zstd', {TO_OPEN}"),
                (
                    ("codecs", 1, "configuration"),
                    "missing_key",
                    f"{NO_ENDIAN}, with 'acme.x' ignored",
                ),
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
        "the-innermost-of-two-shards-that-may-be-ignored",
        "a-claimed-codec-that-may-be-ignored-is-not-named",
        "an-ignored-storage-transformer-is-named",
        "after-the-other-problems",
    ],
)
def test_error_read_openable_node_metadata_v3_reports_what_is_left_that_a_reader_cannot_use(
    document: dict[str, Any], found: list[tuple[tuple[str | int, ...], str, str]]
) -> None:
    """A reader that understands the scope ignores a codec it may ignore and does not understand, and one it may ignore that holds a codec it must understand and does not. The codecs that are left must be ones it can use, so each problem they have is reported, where the document writes it, and the reading has no model. `read_node_metadata_v3` does not report these problems for the same document, since a reader that understands more may be able to use it."""
    plain = read_node_metadata_v3(document, context=CORE_CONTEXT)
    reading = read_openable_node_metadata_v3(document, context=CORE_CONTEXT)
    assert reading.problems[: len(plain.problems)] == plain.problems
    assert [
        (problem.loc, problem.kind, problem.message)
        for problem in reading.problems[len(plain.problems) :]
    ] == found
    assert reading.metadata is None


@pytest.mark.parametrize(
    ("declaration", "ignored", "unclaimed"),
    [
        (ACME_X, [()], []),
        ({"name": "acme.x"}, [], [()]),
        ({**_shard_of("bytes", ZSTD), **IGNORED}, [()], []),
        ({**_shard_of(_shard_of("bytes", ZSTD)), **IGNORED}, [()], []),
        (
            _shard_of({**_shard_of("bytes", ZSTD), **IGNORED}),
            [("configuration", "codecs", 0)],
            [],
        ),
        (_shard_of("bytes", ZSTD), [], [("configuration", "codecs", 1)]),
        ({**_shard_of("bytes"), **IGNORED}, [()], []),
        (_shard_of("bytes", {"name": "gzip", "configuration": {"level": 1}, **IGNORED}), [], []),
    ],
    ids=[
        "ignorable-and-unclaimed",
        "unclaimed",
        "an-ignorable-shard-that-holds-an-unclaimed-codec",
        "an-ignorable-shard-that-holds-a-shard-that-holds-one",
        "a-shard-that-holds-an-ignorable-shard-that-holds-one",
        "a-shard-that-holds-an-unclaimed-codec",
        "an-ignorable-shard-that-is-not-an-item",
        "an-ignorable-codec-the-scope-claims-in-a-list",
    ],
)
def test_the_declarations_a_reader_ignores_and_the_ones_it_must_understand(
    declaration: dict[str, Any],
    ignored: list[tuple[str | int, ...]],
    unclaimed: list[tuple[str | int, ...]],
) -> None:
    """`ignored_declarations_of` and `unclaimed_declarations_of` read the declarations of one declaration as they read a document's: the declaration itself is at `()`, which is not an item of a list, and it is ignored whole when it is ignored."""
    resolved, problems = resolve(declaration, CodecDefinition, CORE_CONTEXT)
    assert problems == ()
    found = list(declarations_of(resolved))
    assert list(ignored_declarations_of(found)) == ignored
    assert list(unclaimed_declarations_of(found)) == unclaimed


NOT_JSON = b"x"
"""A value no JSON document holds. A declaration that holds one is refused, and has no `json`."""


def _nested(depth: int) -> object:
    """The number 1 inside `depth` arrays, each the only element of the next."""
    value: object = 1
    for _ in range(depth):
        value = [value]
    return value


TOO_DEEP = _nested(300)
"""A JSON value nested deeper than a reader walks. A declaration that holds one has no `json` either."""
UNCLAIMED_IN_SHARD = ("codecs", 0, "configuration", "codecs", 1)
"""Where `SHARD`, as the first codec, holds `zstd`, which `CORE_CONTEXT` does not claim."""


class _WrapConfiguration(TypedDict, closed=True):
    """The configuration of an `acme.wrap` storage transformer: a codec."""

    codec: ZarrV3CodecDeclaration


WRAPPING = CORE_CONTEXT.union(
    ZarrV3Context(
        storage_transformers=[
            StorageTransformerDefinition(name="acme.wrap", configuration=_WrapConfiguration)
        ]
    )
)
"""`CORE_CONTEXT`, with a definition of an `acme.wrap` storage transformer that holds a codec."""
MIRROR = {"codec": {"name": "acme.zip"}}
WRAP = {"name": "acme.wrap", "configuration": {"codec": {"name": "acme.zip"}}}
"""An `acme.mirror` member and an `acme.wrap` storage transformer, each holding a codec nothing claims."""


def _holding(document: dict[str, Any], at: tuple[str | int, ...], value: object) -> dict[str, Any]:
    """`document` with `value` as the `junk` member of the declaration at `at`, a top-level member or one of its items."""
    member = document[str(at[0])]
    if len(at) == 1:
        return {**document, str(at[0]): {**member, "junk": value}}
    index = int(at[1])
    spoiled = {**member[index], "junk": value}
    return {**document, str(at[0]): (*member[:index], spoiled, *member[index + 1 :])}


def _must_understand(
    loc: tuple[str | int, ...], name: str
) -> tuple[tuple[str | int, ...], str, str]:
    """The problem `read_openable_node_metadata_v3` reports for the codec `name` at `loc`, which nothing claims."""
    return (loc, "unclaimed_declaration", f"{NOTHING_CLAIMS} {name!r}, {TO_OPEN}")


@pytest.mark.parametrize("unread", [NOT_JSON, TOO_DEEP], ids=["not-json", "too-deep"])
@pytest.mark.parametrize(
    ("document", "at", "context", "added"),
    [
        ({**GROUP, "acme.mirror": {**MIRROR, **IGNORED}}, ("acme.mirror",), GROUP_MIRRORING, []),
        ({**ARRAY, "acme.mirror": {**MIRROR, **IGNORED}}, ("acme.mirror",), MIRRORING, []),
        ({**ARRAY, "codecs": (IGNORABLE_SHARD,)}, ("codecs", 0), CORE_CONTEXT, []),
        (
            {**ARRAY, "fill_value": "x", "codecs": ("bytes", IGNORABLE_SHARD)},
            ("codecs", 1),
            CORE_CONTEXT,
            [],
        ),
        (
            {**ARRAY, "storage_transformers": ({**WRAP, **IGNORED},)},
            ("storage_transformers", 0),
            WRAPPING,
            [],
        ),
        (
            {**ARRAY, "fill_value": "x", "storage_transformers": ({**WRAP, **IGNORED},)},
            ("storage_transformers", 0),
            WRAPPING,
            [],
        ),
        (
            {**GROUP, "acme.mirror": MIRROR},
            ("acme.mirror",),
            GROUP_MIRRORING,
            [_must_understand(("acme.mirror", "codec"), "acme.zip")],
        ),
        (
            {**GROUP, "acme.mirror": {**MIRROR, "must_understand": 0}},
            ("acme.mirror",),
            GROUP_MIRRORING,
            [_must_understand(("acme.mirror", "codec"), "acme.zip")],
        ),
        (
            {**ARRAY, "codecs": (SHARD,)},
            ("codecs", 0),
            CORE_CONTEXT,
            [_must_understand(UNCLAIMED_IN_SHARD, "zstd")],
        ),
        (
            {**ARRAY, "storage_transformers": (WRAP,)},
            ("storage_transformers", 0),
            WRAPPING,
            [_must_understand(("storage_transformers", 0, "configuration", "codec"), "acme.zip")],
        ),
    ],
    ids=[
        "an-ignorable-group-member",
        "an-ignorable-array-member",
        "an-ignorable-shard",
        "an-ignorable-shard-beside-a-fill-value-of-the-wrong-type",
        "an-ignorable-storage-transformer",
        "an-ignorable-storage-transformer-beside-a-fill-value-of-the-wrong-type",
        "a-group-member-a-reader-must-understand",
        "a-group-member-whose-must-understand-is-zero",
        "a-shard-a-reader-must-understand",
        "a-storage-transformer-a-reader-must-understand",
    ],
)
def test_error_read_openable_node_metadata_v3_asks_the_document_about_a_declaration_that_is_not_json(
    document: dict[str, Any],
    at: tuple[str | int, ...],
    context: ZarrV3Context,
    added: list[tuple[tuple[str | int, ...], str, str]],
    unread: object,
) -> None:
    """A declaration that holds a value a reader cannot read as JSON is refused and holds no `json`, so it cannot say whether a reader may ignore it. The document says it. So a codec nothing claims inside a member, a shard or a storage transformer that says `"must_understand": false` is not one a reader must understand, as it is not when the value is left out. The declaration is not left out for a second reading. Where the first reading did not compare the members of the document, a problem between two of them, like a fill value of the wrong type, is then not reported as a result of ignoring it. Inside a declaration that does not say `false`, the codec is reported."""
    spoiled = _holding(document, at, unread)
    plain = read_node_metadata_v3(spoiled, context=context)
    assert len(plain.problems) != 0
    assert dict(plain.declarations())[at].json is UNSET
    reading = read_openable_node_metadata_v3(spoiled, context=context)
    assert reading.problems[: len(plain.problems)] == plain.problems
    assert [
        (problem.loc, problem.kind, problem.message)
        for problem in reading.problems[len(plain.problems) :]
    ] == added
    assert reading.metadata is None


class _PipeConfiguration(TypedDict, closed=True):
    """The value of an `acme.pipe` member: one codec, or a list of at least one, and the waiver."""

    codec: NotRequired[ZarrV3CodecDeclaration]
    codecs: NotRequired[Annotated[tuple[ZarrV3CodecDeclaration, ...], MinLen(1)]]
    must_understand: NotRequired[bool]


PIPING = CORE_CONTEXT.union(
    ZarrV3Context(
        array_extra_fields=[
            ArrayExtraFieldDefinition(name="acme.pipe", configuration=_PipeConfiguration)
        ],
        group_extra_fields=[
            GroupExtraFieldDefinition(name="acme.pipe", configuration=_PipeConfiguration)
        ],
    )
)
"""`CORE_CONTEXT`, with a definition of an `acme.pipe` member of an array or a group that holds codecs."""


@pytest.mark.parametrize("node", [ARRAY, GROUP], ids=["array", "group"])
@pytest.mark.parametrize(
    "member",
    [
        {"codecs": (ACME_X,), **IGNORED},
        {"codecs": ({**_shard_of("bytes", ZSTD), **IGNORED},), **IGNORED},
        {"codec": {**_shard_of("bytes", ZSTD), **IGNORED}},
        {
            "codec": {
                **SHARD,
                "configuration": {**SHARD["configuration"], "index_codecs": (ACME_X,)},
                **IGNORED,
            }
        },
        {"codecs": ("bytes", ACME_X)},
    ],
    ids=[
        "an-ignorable-codec-in-a-waived-member",
        "an-ignored-shard-in-a-waived-member",
        "an-ignored-shard-that-is-not-an-item",
        "an-ignorable-codec-inside-an-ignored-shard",
        "an-ignorable-codec-in-a-member-that-is-not-waived",
    ],
)
def test_read_openable_node_metadata_v3_leaves_what_an_ignored_declaration_holds(
    node: dict[str, Any], member: dict[str, Any]
) -> None:
    """A declaration a reader ignores is ignored whole: nothing is taken from inside it, so nothing inside it is a problem. A declaration that may be ignored and is not an item of a list, as an extra field is not, is one a reader can always ignore."""
    document = {**node, "acme.pipe": member}
    plain = read_node_metadata_v3(document, context=PIPING)
    assert plain.problems == ()
    assert read_openable_node_metadata_v3(document, context=PIPING) == plain


@pytest.mark.parametrize("node", [ARRAY, GROUP], ids=["array", "group"])
def test_error_read_openable_node_metadata_v3_reads_a_member_without_the_items_a_reader_ignores(
    node: dict[str, Any],
) -> None:
    """A member a reader must understand, of an array or of a group, is read without the codecs it holds that the reader ignores. A problem this finds keeps its `ctx`, and its `input` is what the document as written has there, or `UNSET`."""
    document = {**node, "acme.pipe": {"codecs": ({**_shard_of("bytes", ZSTD), **IGNORED},)}}
    assert read_node_metadata_v3(document, context=PIPING).problems == ()
    reading = read_openable_node_metadata_v3(document, context=PIPING)
    assert [(problem.loc, problem.kind, problem.message) for problem in reading.problems] == [
        (
            ("acme.pipe", "codecs"),
            "invalid_value",
            f"{NO_CODECS}, with 'sharding_indexed' ignored",
        )
    ]
    # The problem keeps the data of its message, and holds what the document
    # has at its location, the ignored codec included.
    assert reading.problems[0].ctx == {"min_length": 1}
    assert reading.problems[0].input == document["acme.pipe"]["codecs"]
    assert reading.metadata is None
    # A sequence a problem cannot hold is not replaced by what the second
    # reading saw in its place.
    unheld = {**node, "acme.pipe": {"codecs": UserList(document["acme.pipe"]["codecs"])}}
    reading = read_openable_node_metadata_v3(unheld, context=PIPING)
    assert [(problem.loc, problem.input) for problem in reading.problems] == [
        (("acme.pipe", "codecs"), UNSET)
    ]


UNREAD_SHARD = {**IGNORABLE_SHARD, "junk": NOT_JSON}
"""A shard a reader may ignore, which holds a codec nothing claims and a value that is not JSON, so that it has no `json`."""


@pytest.mark.parametrize(
    ("document", "added"),
    [
        (
            {
                **ARRAY,
                "codecs": (
                    {
                        **UNREAD_SHARD,
                        "configuration": {
                            **SHARD["configuration"],
                            "codecs": (ACME_X,),
                            "index_codecs": (*SHARD["configuration"]["index_codecs"], ZSTD),
                        },
                    },
                ),
            },
            [],
        ),
        ({**ARRAY, "acme.pipe": {"codecs": (UNREAD_SHARD,)}}, []),
        (
            {
                **INT16,
                "codecs": (ACME_X, {"name": "bytes"}),
                "acme.pipe": {"codecs": (UNREAD_SHARD,)},
            },
            [
                (
                    ("codecs", 1, "configuration"),
                    "missing_key",
                    f"{NO_ENDIAN}, with 'acme.x' ignored",
                )
            ],
        ),
    ],
    ids=[
        "an-ignorable-codec-inside-it",
        "it-is-an-item-of-a-member",
        "an-ignorable-codec-beside-it",
    ],
)
def test_error_read_openable_node_metadata_v3_leaves_a_declaration_that_is_not_json_where_it_is(
    document: dict[str, Any], added: list[tuple[tuple[str | int, ...], str, str]]
) -> None:
    """A declaration a reader ignores that is not JSON is not left out for the second reading, wherever it is an item: in `codecs` or in a list a member holds. It is still ignored whole, so nothing is taken from inside it. An item that is JSON is still left out beside it."""
    plain = read_node_metadata_v3(document, context=PIPING)
    assert len(plain.problems) != 0
    reading = read_openable_node_metadata_v3(document, context=PIPING)
    assert reading.problems[: len(plain.problems)] == plain.problems
    assert [
        (problem.loc, problem.kind, problem.message)
        for problem in reading.problems[len(plain.problems) :]
    ] == added
    assert reading.metadata is None


_JSON = st.recursive(
    st.integers(0, 10**9),
    lambda inner: (
        st.lists(inner, min_size=1, max_size=6)
        | st.dictionaries(st.sampled_from("ab"), inner, max_size=2)
    ),
    max_leaves=30,
)
"""JSON with arrays and objects nested in each other, and numbers that are almost surely all different."""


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


@st.composite
def _documents_and_items(
    draw: st.DrawFn,
) -> tuple[list[Any], list[tuple[str | int, ...]]]:
    """An array, and the locations of some of the array items in it, at any depth: at least one."""
    value = draw(st.lists(_JSON, min_size=2, max_size=6))
    items = [loc for loc in _locs(value) if len(loc) != 0 and isinstance(loc[-1], int)]
    return value, draw(st.lists(st.sampled_from(items), unique=True, min_size=1))


@given(_documents_and_items())
@example(([10, 11, 12, 13], [(0,), (1,)]))
@example(([10, 11, 12, 13], [(1,), (2,)]))
@example(([10, [20, 21, 22], 12, [30, 31]], [(0,), (1, 1), (3, 0), (2,)]))
@example(([10, {"a": [20, 21, [30, 31]]}], [(1, "a", 0), (1, "a", 2, 0), (1, "a", 2)]))
def test_a_location_in_a_document_without_some_items_is_restored(
    drawn: tuple[list[Any], list[tuple[str | int, ...]]],
) -> None:
    """`without_items` takes the items at some locations out of a document, and `restored_loc` maps each location in the result to where the same value is in the document. The locations it gives are exactly the ones that were not taken out and are not inside one that was, and each number is where it was."""
    value, left_out = drawn
    left = without_items(value, left_out)
    shifts = shifts_of(left_out)
    restored = {loc: restored_loc(loc, shifts) for loc in _locs(left)}
    kept = [loc for loc in _locs(value) if not any(loc[: len(gone)] == gone for gone in left_out)]
    assert sorted(map(repr, restored.values())) == sorted(map(repr, kept))
    for loc, original in restored.items():
        there = value_at(left, loc)
        if isinstance(there, int):
            assert value_at(value, original) == there
        else:
            assert type(value_at(value, original)) in (dict, list)
