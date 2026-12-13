"""Reading the members of a typed document by steps: a step is placed where the last name it reads is read (`plan`), and runs when what it reads was read (`read_members`). The rule is the same for every format."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, NotRequired

import pytest
from typing_extensions import TypedDict

from zarr_metadata._common import JSONValue
from zarr_metadata._json import ValidationProblem
from zarr_metadata.definition import (
    AcceptedDeclaration,
    RefusedDeclaration,
    ResolvedDeclaration,
    UnclaimedDeclaration,
)
from zarr_metadata.definition._definition import typed_document
from zarr_metadata.model import read_array_metadata_v2, read_array_metadata_v3
from zarr_metadata.model._array_v2 import ARRAY_PLAN_V2, ARRAY_STEPS_V2, ArrayReadV2
from zarr_metadata.model._array_v3 import ARRAY_PLAN_V3, ARRAY_STEPS_V3, ArrayReadV3
from zarr_metadata.model._steps import Check, Plan, Product, Step, plan, read_members
from zarr_metadata.v2 import CORE_V2_CONTEXT
from zarr_metadata.v2.array import ZarrV2ArrayMetadataJSON
from zarr_metadata.v2.definition import ZarrV2CodecDefinition
from zarr_metadata.v3 import CORE_CONTEXT
from zarr_metadata.v3._common import ZarrV3CodecDeclaration
from zarr_metadata.v3.array import ZarrV3ArrayMetadataJSON
from zarr_metadata.v3.definition import CodecDefinition

if TYPE_CHECKING:
    from collections.abc import Callable

    from zarr_metadata._json import Problems
    from zarr_metadata._typed_json import Loc


class _Box(TypedDict, closed=True):
    """A document with no declarations: three lengths, and a label that is not required."""

    width: int
    height: int
    depth: int
    label: NotRequired[str]


class _Nothing(TypedDict, closed=True, total=False):
    """What the steps of a plan with no product give."""


class _Area(TypedDict, closed=True, total=False):
    """What the steps of a plan with the product `area` give."""

    area: int


class _Volume(TypedDict, closed=True, total=False):
    """What the steps of a plan with the products `area` and `volume` give."""

    area: int
    volume: int


def _problem(member: str, message: str) -> Problems:
    return (ValidationProblem((member,), message, "invalid_value"),)


class _Width(TypedDict):
    width: int


def _width(read: _Width) -> Problems:
    return () if read["width"] < 10 else _problem("width", "too wide")


class _HeightOverWidth(TypedDict):
    height: int
    width: int


def _height(read: _HeightOverWidth) -> Problems:
    return () if read["height"] <= read["width"] else _problem("height", "taller than wide")


def _area(read: _HeightOverWidth) -> tuple[int, Problems]:
    return read["height"] * read["width"], ()


class _DepthOverArea(TypedDict):
    depth: int
    area: int


def _depth(read: _DepthOverArea) -> Problems:
    return () if read["depth"] <= read["area"] else _problem("depth", "deeper than the area")


def _volume(read: _DepthOverArea) -> tuple[int, Problems]:
    return read["depth"] * read["area"], ()


class _WidthOverVolume(TypedDict):
    width: int
    volume: int


def _area_of_volume(read: _WidthOverVolume) -> tuple[int, Problems]:
    return read["volume"] // read["width"], ()


class _LabelOverWidth(TypedDict):
    label: str
    width: int


def _label(read: _LabelOverWidth) -> Problems:
    return () if len(read["label"]) <= read["width"] else _problem("label", "longer than wide")


class _LabelMaybe(TypedDict):
    width: int
    label: NotRequired[str]


def _width_under_label(read: _LabelMaybe) -> Problems:
    if read["width"] != 0:
        return ()
    return _problem("width", "no room for the label" if "label" in read else "no width")


class _Coded(TypedDict, closed=True):
    """A document that declares a length before the codec the length depends on."""

    size: int
    codec: ZarrV3CodecDeclaration


class _CodedRead(TypedDict, total=False):
    """What the steps of a plan for `_Coded` give: its codec, as a scope read it."""

    codec: ResolvedDeclaration[CodecDefinition[Any]]


class _CodedLoosely(TypedDict, closed=True):
    """A document that may leave its codec out."""

    size: int
    codec: NotRequired[ZarrV3CodecDeclaration]


class _Piped(TypedDict, closed=True):
    """A document that may leave its codecs out."""

    size: int
    codecs: NotRequired[tuple[ZarrV3CodecDeclaration, ...]]


class _PipedRead(TypedDict, total=False):
    """What the steps of a plan for `_Piped` give: its codecs, as a scope read them."""

    codecs: tuple[ResolvedDeclaration[CodecDefinition[Any]], ...]


class _SizeOverCodec(TypedDict):
    size: int
    codec: ResolvedDeclaration[CodecDefinition[Any]]


def _size(read: _SizeOverCodec) -> Problems:
    if isinstance(read["codec"], AcceptedDeclaration):
        return ()
    return _problem("size", "no codec in scope to size")


class _AreaAlone(TypedDict):
    area: int


def _area_alone(read: _AreaAlone) -> Problems:
    return () if read["area"] < 100 else _problem("height", "too large")


WIDTH = Check(_Width, _width)
HEIGHT = Check(_HeightOverWidth, _height)
AREA = Product(_HeightOverWidth, "area", _area)
DEPTH = Check(_DepthOverArea, _depth)
VOLUME = Product(_DepthOverArea, "volume", _volume)
LABEL = Check(_LabelOverWidth, _label)


def _names(planned: Plan[Any]) -> list[str]:
    """Each step of `planned`, in order, by a name: a member that holds declarations by its key, a product by what it gives, and a check by its rule."""
    names: list[str] = []
    for step, _, _ in planned.steps:
        if isinstance(step, str):
            names.append(step)
        elif isinstance(step, Product):
            names.append(step.gives)
        else:
            names.append(step.rule.__name__)
    return names


@pytest.mark.parametrize(
    ("planned", "expected"),
    [
        (plan(_Box, _Nothing, ()), []),
        # The order the TypedDict declares the members in decides, not
        # the order the steps are written in.
        (plan(_Box, _Nothing, (LABEL, HEIGHT, WIDTH)), ["_width", "_height", "_label"]),
        (plan(_Box, _Nothing, (WIDTH, HEIGHT, LABEL)), ["_width", "_height", "_label"]),
        # A product is placed as a check is, and a step that reads it is
        # placed no earlier.
        (
            plan(_Box, _Volume, (AREA, VOLUME, DEPTH, LABEL, HEIGHT, WIDTH)),
            ["_width", "area", "_height", "volume", "_depth", "_label"],
        ),
        # Two steps with one place run in the order they are written.
        (plan(_Box, _Area, (HEIGHT, AREA, DEPTH)), ["_height", "area", "_depth"]),
        # A step that reads only a product has the product's place.
        (
            plan(_Box, _Area, (AREA, Check(_AreaAlone, _area_alone), HEIGHT)),
            ["area", "_area_alone", "_height"],
        ),
        # A step that reads a member declared after the one its problems
        # are at runs after the scope read that member.
        (plan(_Coded, _CodedRead, (Check(_SizeOverCodec, _size),)), ["codec", "_size"]),
        (
            ARRAY_PLAN_V3,
            [
                "data_type",
                "chunk_grid",
                "chunk_lengths",
                "chunk_key_encoding",
                "_fill_value",
                "codecs",
                "_codec_order",
                "pipeline",
                "storage_transformers",
                "_dimension_names",
            ],
        ),
        (ARRAY_PLAN_V2, ["_chunks", "dtype", "compressor", "_fill_value", "filters"]),
    ],
    ids=[
        "no-steps",
        "checks-written-last-first",
        "checks-written-first-first",
        "products",
        "two-steps-with-one-place",
        "a-step-that-reads-only-a-product",
        "a-declaration-declared-after-the-member-checked",
        "a-v3-array",
        "a-v2-array",
    ],
)
def test_a_plan_places_each_step_where_the_last_name_it_reads_is_read(
    planned: Plan[Any], expected: list[str]
) -> None:
    """Members are read in the order the TypedDict declares them, and a step runs where the last name it reads is read: a member at its place, after the scope read it if it holds a declaration, and a product where its step runs."""
    assert _names(planned) == expected


@pytest.mark.parametrize(
    ("members", "given", "problems"),
    [
        ({"width": 2, "height": 1, "depth": 1}, {"area": 2, "volume": 2}, []),
        (
            {"width": 2, "height": 3, "depth": 9, "label": "abc"},
            {"area": 6, "volume": 54},
            ["height", "depth", "label"],
        ),
        # A step whose view requires a member that was not read does not
        # run, and neither does a step that reads what it would give.
        ({"width": 20, "depth": 9, "label": "abc"}, {}, ["width"]),
        ({"height": 3, "depth": 9, "label": "abc"}, {}, []),
        ({"width": 2, "height": 3, "label": "abc"}, {"area": 6}, ["height", "label"]),
    ],
    ids=["no-problem", "each-check-finds-one", "no-height", "no-width", "no-depth"],
)
def test_read_members_runs_each_step_once_what_it_reads_was_read(
    members: dict[object, object], given: dict[str, object], problems: list[str]
) -> None:
    """A step runs when each key its view requires was read: a member with no problem of its type, or a product that ran. What the products give is returned, and each problem, in the order the steps run."""
    planned = plan(_Box, _Volume, (AREA, VOLUME, DEPTH, LABEL, HEIGHT, WIDTH))
    typed = typed_document(members, _Box)
    read, found = read_members(typed, planned, CORE_CONTEXT)
    assert read == given
    assert [problem.loc for problem in found] == [(name,) for name in problems]


def test_a_step_runs_without_a_member_its_view_does_not_require() -> None:
    """A key that a step's view marks `NotRequired` is read when it is there, and does not stop the step when the document does not have it: the step runs either way, and sees whether the member is there."""
    planned = plan(_Box, _Nothing, (Check(_LabelMaybe, _width_under_label),))
    without = typed_document({"width": 0, "height": 1, "depth": 1}, _Box)
    with_label = typed_document({"width": 0, "height": 1, "depth": 1, "label": "a"}, _Box)
    assert [problem.message for problem in read_members(without, planned, CORE_CONTEXT)[1]] == [
        "no width"
    ]
    assert [problem.message for problem in read_members(with_label, planned, CORE_CONTEXT)[1]] == [
        "no room for the label"
    ]


@pytest.mark.parametrize(
    ("codec", "kind", "problems"),
    [("bytes", AcceptedDeclaration, []), ("acme.codec", UnclaimedDeclaration, [("size",)])],
    ids=["a-codec-in-scope", "a-codec-nothing-claims"],
)
def test_a_step_reads_a_declaration_as_the_scope_read_it(
    codec: str, kind: type[object], problems: list[Loc]
) -> None:
    """A step that reads a member that holds a declaration reads what the scope read, and what the read gives holds it."""
    planned = plan(_Coded, _CodedRead, (Check(_SizeOverCodec, _size),))
    typed = typed_document({"size": 1, "codec": codec}, _Coded)
    read, found = read_members(typed, planned, CORE_CONTEXT)
    assert [problem.loc for problem in found] == problems
    assert isinstance(read.get("codec"), kind)


@pytest.mark.parametrize(
    "codec",
    [{"configuration": {}}, {"name": "bytes", "configuration": 5}, {"name": "bytes", "x": b"x"}],
    ids=["no-name", "a-configuration-that-is-not-an-object", "not-json"],
)
def test_error_a_step_does_not_run_when_a_declaration_it_reads_is_not_one(codec: object) -> None:
    """A member that has its type but holds something that is not a declaration is reported by the scope, kept in what the read gives, and withheld from the steps that read it: `_size` reports a problem for every codec that is not accepted, and reports none here."""
    planned = plan(_Coded, _CodedRead, (Check(_SizeOverCodec, _size),))
    typed = typed_document({"size": 1, "codec": codec}, _Coded)
    read, found = read_members(typed, planned, CORE_CONTEXT)
    assert len(found) != 0
    assert {problem.loc[0] for problem in found} == {"codec"}
    assert isinstance(read.get("codec"), RefusedDeclaration)


class _CodecMaybe(TypedDict):
    size: int
    codec: NotRequired[ResolvedDeclaration[CodecDefinition[Any]]]


def _size_under_codec_maybe(read: _CodecMaybe) -> Problems:
    if "codec" not in read:
        return _problem("size", "no codec")
    return () if isinstance(read["codec"], AcceptedDeclaration) else _problem("size", "unsized")


@pytest.mark.parametrize(
    ("doc", "expected"),
    [
        ({"size": 1, "codec": "bytes"}, []),
        ({"size": 1, "codec": "acme.codec"}, ["unsized"]),
        ({"size": 1}, ["no codec"]),
    ],
    ids=["a-codec-in-scope", "a-codec-nothing-claims", "no-codec"],
)
def test_a_step_reads_a_declaration_its_view_does_not_require_once_the_scope_read_it(
    doc: dict[object, object], expected: list[str]
) -> None:
    """A step whose view names a declaration without requiring it still runs after the scope read that member, and reads it as the scope read it, never as the document wrote it. It runs without the member when the document does not have it."""
    planned = plan(_CodedLoosely, _CodedRead, (Check(_CodecMaybe, _size_under_codec_maybe),))
    assert _names(planned) == ["codec", "_size_under_codec_maybe"]
    _, found = read_members(typed_document(doc, _CodedLoosely), planned, CORE_CONTEXT)
    assert [problem.message for problem in found if problem.loc == ("size",)] == expected


class _AreaMaybe(TypedDict):
    depth: int
    area: NotRequired[int]


def _depth_under_area_maybe(read: _AreaMaybe) -> Problems:
    return _problem("depth", "no area") if "area" not in read else ()


class _CodecsMaybe(TypedDict):
    size: int
    codecs: NotRequired[tuple[ResolvedDeclaration[CodecDefinition[Any]], ...]]


def _size_under_codecs_maybe(read: _CodecsMaybe) -> Problems:
    return _problem("size", "no codecs") if "codecs" not in read else ()


@pytest.mark.parametrize(
    ("shape", "read", "steps", "doc", "wrong"),
    [
        (
            _Box,
            _Nothing,
            (Check(_LabelMaybe, _width_under_label),),
            {"width": 0, "height": 1, "depth": 1, "label": 5},
            "label",
        ),
        (
            _Piped,
            _PipedRead,
            (Check(_CodecsMaybe, _size_under_codecs_maybe),),
            {"size": 1, "codecs": 5},
            "codecs",
        ),
        (
            _CodedLoosely,
            _CodedRead,
            (Check(_CodecMaybe, _size_under_codec_maybe),),
            {"size": 1, "codec": {"configuration": {}}},
            "codec",
        ),
    ],
    ids=[
        "a-member-that-has-not-its-type",
        "a-declaration-that-has-not-its-type",
        "a-declaration-that-is-not-one",
    ],
)
def test_error_a_step_does_not_run_when_a_name_its_view_does_not_require_could_not_be_read(
    shape: type, read: type, steps: tuple[Step, ...], doc: dict[object, object], wrong: str
) -> None:
    """A document that writes a member wrongly does not mean what a document without it means. So a step does not read as missing a member that was written and could not be read: it does not run, and the only problems are those of the member that is wrong. Each step here reports a problem when it runs without the member."""
    typed = typed_document(doc, shape)
    _, found = read_members(typed, plan(shape, read, steps), CORE_CONTEXT)
    assert {problem.loc[0] for problem in (*typed.problems, *found)} == {wrong}


class _LabelAsNumber(TypedDict):
    width: int
    label: NotRequired[int]


def _width_under_label_as_number(read: _LabelAsNumber) -> Problems:
    return () if read.get("label", 0) < read["width"] else _problem("width", "narrow")


@pytest.mark.parametrize(
    ("shape", "read", "steps", "name"),
    [
        (_Coded, _CodedRead, (Check(_CodecMaybe, _size_under_codec_maybe),), "codec"),
        (_Box, _Area, (AREA, Check(_AreaMaybe, _depth_under_area_maybe)), "area"),
    ],
    ids=["a-member-the-document-must-have", "a-product"],
)
def test_error_a_view_that_does_not_require_a_name_a_document_cannot_leave_out_is_refused(
    shape: type, read: type, steps: tuple[Step, ...], name: str
) -> None:
    """A view may leave out only what a document may leave out. A member the TypedDict requires is a problem when it is missing, and a product is given or was stopped by a problem, so a step that read either as missing would blame one member for another."""
    with pytest.raises(TypeError, match=rf"does not require \['{name}'\]; only a member"):
        plan(shape, read, steps)


@pytest.mark.parametrize("view", [_Nothing, dict], ids=["no-key", "not-a-typeddict"])
def test_error_a_view_that_is_not_a_typeddict_with_a_key_is_refused(view: type) -> None:
    """A step runs where the last name its view reads is read, so a view names at least one."""
    with pytest.raises(TypeError, match="the view of a step is a TypedDict with at least one key"):
        plan(_Box, _Nothing, (Check(view, _width),))


class _Compressed(TypedDict):
    compressor: ResolvedDeclaration[ZarrV2CodecDefinition[Any]] | None


def _compressor(read: _Compressed) -> Problems:
    return _problem("compressor", "null" if read["compressor"] is None else "a codec")


@pytest.mark.parametrize(
    ("compressor", "expected"),
    [(None, ["null"]), ({"id": "zlib"}, ["a codec"]), ({"id": 5}, [])],
    ids=["null", "a-codec", "not-a-codec"],
)
def test_a_step_reads_a_member_that_is_null_where_a_declaration_may_be(
    compressor: object, expected: list[str]
) -> None:
    """A member that may hold a declaration or `null` was read when it is `null`: a step that reads it runs, and reads None. One that holds something that is not a declaration is withheld."""
    planned = plan(
        ZarrV2ArrayMetadataJSON, ArrayReadV2, (*ARRAY_STEPS_V2, Check(_Compressed, _compressor))
    )
    typed = typed_document({"compressor": compressor}, ZarrV2ArrayMetadataJSON)
    read, found = read_members(typed, planned, CORE_V2_CONTEXT)
    assert [problem.message for problem in found if problem.loc == ("compressor",)] == expected
    assert "compressor" in read


class _WithUnits(ZarrV3ArrayMetadataJSON):
    """A v3 array document with one more member: a unit for each dimension. The v3 array document says that any member it does not declare is a JSON value, so a TypedDict that extends it declares the member as one, and the member's step checks what it holds."""

    units: NotRequired[JSONValue]


class _UnitsOverShape(TypedDict):
    units: JSONValue
    shape: tuple[int, ...]


def _units(read: _UnitsOverShape) -> Problems:
    units = read["units"]
    if isinstance(units, tuple) and len(units) == len(read["shape"]):
        return ()
    return _problem("units", "expected one unit per dimension of shape")


def test_a_wider_typeddict_adds_a_member_and_a_step_that_reads_the_others() -> None:
    """A document type that adds a member to another adds a step for it, which reads the members it depends on as any step does: the plan puts it in its place, after the steps of the members declared before it, and the same loop runs it."""
    planned = plan(_WithUnits, ArrayReadV3, (Check(_UnitsOverShape, _units), *ARRAY_STEPS_V3))
    assert _names(planned) == [*_names(ARRAY_PLAN_V3), "_units"]
    doc: dict[object, object] = {
        "zarr_format": 3,
        "node_type": "array",
        "data_type": "uint8",
        "shape": [4],
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2, 2]}},
        "chunk_key_encoding": {"name": "default"},
        "fill_value": 0,
        "codecs": ["bytes"],
        "dimension_names": ["x", "y"],
        "units": ["m", "s"],
    }
    typed = typed_document(doc, _WithUnits)
    assert typed.problems == ()
    read, found = read_members(typed, planned, CORE_CONTEXT)
    assert [problem.loc for problem in found] == [
        ("chunk_grid", "configuration", "chunk_shape"),
        ("dimension_names",),
        ("units",),
    ]
    assert read.get("chunk_lengths") == (None,)
    assert [stage.incoming is not None for stage in read.get("pipeline", ())] == [True]


def _reversed(doc: dict[str, object]) -> dict[str, object]:
    return dict(reversed(doc.items()))


_V3_FAULTS: dict[str, object] = {
    "zarr_format": 3,
    "node_type": "array",
    "data_type": "uint8",
    "shape": [4],
    "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2, 2]}},
    "chunk_key_encoding": {"name": "default", "configuration": {"separator": "x"}},
    "fill_value": 300,
    "codecs": [
        {"name": "transpose", "configuration": {"order": [1, 0]}},
        "bytes",
        {"name": "gzip", "configuration": {"level": 99}},
    ],
    "storage_transformers": [{"name": "acme.t", "must_understand": False}],
    "dimension_names": ["x", "y"],
}
"""A v3 array document in which each member has its type, and each member that a scope reads or a step checks has a problem, except `data_type`."""

_V2_FAULTS: dict[str, object] = {
    "zarr_format": 2,
    "shape": [4],
    "chunks": [2, 2],
    "dtype": "|u1",
    "compressor": {"id": "zlib", "level": 99},
    "fill_value": 300,
    "order": "C",
    "filters": [{"id": "zlib", "level": 99}, {"id": "delta"}],
}
"""A v2 array document in which each member has its type, and each member that a scope reads or a step checks has a problem, but the dtype, which the fill value is checked against."""


@pytest.mark.parametrize(
    ("read", "doc", "expected"),
    [
        (
            read_array_metadata_v3,
            _V3_FAULTS,
            [
                ("chunk_grid", "configuration", "chunk_shape"),
                ("chunk_key_encoding", "configuration", "separator"),
                ("fill_value",),
                ("codecs", 2, "configuration", "level"),
                ("codecs", 0, "configuration", "order"),
                ("storage_transformers", 0, "must_understand"),
                ("dimension_names",),
            ],
        ),
        (
            read_array_metadata_v2,
            _V2_FAULTS,
            [
                ("chunks",),
                ("compressor", "level"),
                ("fill_value",),
                ("filters", 0, "level"),
                ("filters", 1, "dtype"),
            ],
        ),
    ],
    ids=["v3", "v2"],
)
def test_error_members_are_read_in_the_order_the_typeddict_declares_them(
    read: Callable[[object], Any], doc: dict[str, object], expected: list[Loc]
) -> None:
    """In either format, the problems found reading the members come member by member, in the order the TypedDict declares the members, whatever order the document writes them in: the problems of the declarations a member holds, then of each check that reads it last."""
    assert [problem.loc for problem in read(doc).problems] == expected
    assert [problem.loc for problem in read(_reversed(doc)).problems] == expected


class _WidthAsText(TypedDict):
    width: str


def _width_as_text(read: _WidthAsText) -> Problems:
    return () if read["width"] else _problem("width", "empty")


class _AreaAsText(TypedDict):
    height: int
    area: str


def _height_under_area_as_text(read: _AreaAsText) -> Problems:
    return () if read["area"] else _problem("height", "empty")


class _CodecAsWritten(TypedDict):
    size: int
    codec: ZarrV3CodecDeclaration


def _size_of_codec_as_written(read: _CodecAsWritten) -> Problems:
    return () if read["codec"] else _problem("size", "empty")


@pytest.mark.parametrize(
    ("shape", "read", "steps", "name"),
    [
        (_Box, _Nothing, (Check(_WidthAsText, _width_as_text),), "width"),
        (_Box, _Nothing, (Check(_LabelAsNumber, _width_under_label_as_number),), "label"),
        (_Box, _Area, (AREA, Check(_AreaAsText, _height_under_area_as_text)), "area"),
        (_Coded, _CodedRead, (Check(_CodecAsWritten, _size_of_codec_as_written),), "codec"),
    ],
    ids=[
        "a-member",
        "a-member-the-view-does-not-require",
        "a-product",
        "a-declaration-as-the-document-writes-it",
    ],
)
def test_error_a_step_whose_view_gives_a_name_another_type_is_refused(
    shape: type, read: type, steps: tuple[Step, ...], name: str
) -> None:
    """A step's function is passed each name as it was read: a member as its TypedDict types it, and a product or a declaration as the TypedDict of what the steps give does, which is a declaration as a scope read it. A view that says otherwise would let its function read a value of another type than a type checker was told."""
    with pytest.raises(TypeError, match=f"reads '{name}' as .*; it is read as"):
        plan(shape, read, steps)


class _WidthAndMore(TypedDict):
    width: int
    breadth: NotRequired[int]


def _width_and_more(read: _WidthAndMore) -> Problems:
    return () if "breadth" not in read else _problem("width", "broad")


@pytest.mark.parametrize(
    ("read", "steps", "name"),
    [
        (_Nothing, (DEPTH,), "area"),
        (_Nothing, (Check(_WidthAndMore, _width_and_more),), "breadth"),
        (_Volume, (VOLUME, AREA), "area"),
        (_Volume, (Product(_WidthOverVolume, "area", _area_of_volume), VOLUME), "volume"),
    ],
    ids=[
        "a-name-nothing-gives",
        "a-name-nothing-gives-that-is-not-required",
        "a-product-written-after-its-reader",
        "a-circle",
    ],
)
def test_error_a_step_that_reads_a_name_nothing_before_it_gives_is_refused(
    read: type, steps: tuple[Step, ...], name: str
) -> None:
    """A step reads members of the document and what the products written before it give. Any other name would never be read, so the step would never run: a name nothing gives, a product written after the step, or products that each read what the other gives."""
    with pytest.raises(TypeError, match=rf"reads \['{name}'\], which is neither a member of _Box"):
        plan(_Box, read, steps)


class _DepthGiven(TypedDict, closed=True, total=False):
    """What the steps of a plan would give if a product could give `depth`, the name of a member."""

    depth: int


class _DepthGivenAsText(TypedDict, closed=True, total=False):
    """`_DepthGiven`, with the name given another type than the member has."""

    depth: str


class _DepthAlone(TypedDict):
    depth: int


def _depth_alone(read: _DepthAlone) -> Problems:
    return () if read["depth"] > 0 else _problem("depth", "flat")


@pytest.mark.parametrize(
    ("read", "steps"),
    [
        (_DepthGiven, (Product(_HeightOverWidth, "depth", _area),)),
        (
            _DepthGivenAsText,
            (Check(_DepthAlone, _depth_alone), Product(_HeightOverWidth, "depth", _area)),
        ),
        (_Area, (AREA, Product(_HeightOverWidth, "area", _area))),
    ],
    ids=["the-name-of-a-member", "the-name-of-a-member-a-step-reads", "a-name-given-twice"],
)
def test_error_a_product_that_gives_a_name_that_is_taken_is_refused(
    read: type, steps: tuple[Step, ...]
) -> None:
    """A product gives a name of its own, so a step that reads a name reads one value: the member, or what one product gave."""
    with pytest.raises(TypeError, match="which is a member of _Box or already given"):
        plan(_Box, read, steps)


@pytest.mark.parametrize(
    ("shape", "read", "steps"),
    [(_Box, _Nothing, (AREA,)), (_Box, _Volume, (AREA,)), (_Coded, _Nothing, ())],
    ids=["a-product-it-does-not-declare", "a-name-nothing-gives", "no-declaration"],
)
def test_error_a_read_typeddict_that_does_not_declare_what_the_steps_give_is_refused(
    shape: type, read: type, steps: tuple[Step, ...]
) -> None:
    """The TypedDict of what the steps give declares each product, and each member that holds a declaration, and nothing else, so a reader that takes a name from it takes one the steps give."""
    with pytest.raises(TypeError, match=f"{read.__name__} declares"):
        plan(shape, read, steps)
