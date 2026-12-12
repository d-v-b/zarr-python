"""Reading the members of a typed document by steps: the order is derived from what each step reads (`plan`), and a step runs when what it reads was read (`read_members`). The rule is the same for every format."""

from __future__ import annotations

from functools import partial, update_wrapper
from graphlib import CycleError
from typing import TYPE_CHECKING, Any, NotRequired, Required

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

    class _Unseen(TypedDict):
        """A view that its module does not define when it runs, as one imported for type checking only."""

        width: int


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


WIDTH = Check("width", _width)
HEIGHT = Check("height", _height)
AREA = Product("area", "height", _area)
DEPTH = Check("depth", _depth)
VOLUME = Product("volume", "depth", _volume)
LABEL = Check("label", _label)


def _names(planned: Plan[Any]) -> list[str]:
    """Each step of `planned`, in order, by a name: a member that holds declarations by its key, a product by what it gives, and a check by its rule."""
    names: list[str] = []
    for step, _ in planned.steps:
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
        # Among steps that read nothing another gives, the order the
        # TypedDict declares their members in decides, not the order they
        # are written in.
        (plan(_Box, _Nothing, (LABEL, HEIGHT, WIDTH)), ["_width", "_height", "_label"]),
        (plan(_Box, _Nothing, (WIDTH, HEIGHT, LABEL)), ["_width", "_height", "_label"]),
        # A step runs after the product it reads, wherever it is written.
        (
            plan(_Box, _Volume, (VOLUME, DEPTH, LABEL, AREA, HEIGHT, WIDTH)),
            ["_width", "area", "_height", "volume", "_depth", "_label"],
        ),
        # Two steps at one member run in the order they are written.
        (
            plan(_Box, _Area, (HEIGHT, AREA, DEPTH)),
            ["_height", "area", "_depth"],
        ),
        (
            ARRAY_PLAN_V3,
            [
                "data_type",
                "chunk_grid",
                "chunk_lengths",
                "chunk_key_encoding",
                "_fill_value",
                "codecs",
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
        "products-written-after-their-readers",
        "two-steps-at-one-member",
        "a-v3-array",
        "a-v2-array",
    ],
)
def test_a_plan_orders_the_steps_by_what_they_read_then_by_the_member_they_are_at(
    planned: Plan[Any], expected: list[str]
) -> None:
    """The steps of a plan run in a derived order: a step after each step that gives what it reads (a member that holds a declaration, once the scope read it, or a product), and otherwise in the order the TypedDict declares the members the steps are at."""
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
    planned = plan(_Box, _Volume, (VOLUME, DEPTH, LABEL, AREA, HEIGHT, WIDTH))
    typed = typed_document(members, _Box)
    read, found = read_members(typed, planned, CORE_CONTEXT)
    assert read == given
    assert [problem.loc for problem in found] == [(name,) for name in problems]


def test_a_step_runs_without_a_member_its_view_does_not_require() -> None:
    """A key that a step's view marks `NotRequired` is read when it is there, and does not stop the step when it is not: the step runs either way, and sees whether the member is there."""
    planned = plan(_Box, _Nothing, (Check("width", _width_under_label),))
    without = typed_document({"width": 0, "height": 1, "depth": 1}, _Box)
    with_label = typed_document({"width": 0, "height": 1, "depth": 1, "label": "a"}, _Box)
    assert [problem.message for problem in read_members(without, planned, CORE_CONTEXT)[1]] == [
        "no width"
    ]
    assert [problem.message for problem in read_members(with_label, planned, CORE_CONTEXT)[1]] == [
        "no room for the label"
    ]


class _Coded(TypedDict, closed=True):
    """A document that declares a length before the codec the length depends on."""

    size: int
    codec: ZarrV3CodecDeclaration


class _CodedRead(TypedDict, total=False):
    """What the steps of a plan for `_Coded` give: its codec, as a scope read it."""

    codec: ResolvedDeclaration[CodecDefinition[Any]]


class _SizeOverCodec(TypedDict):
    size: int
    codec: ResolvedDeclaration[CodecDefinition[Any]]


def _size(read: _SizeOverCodec) -> Problems:
    if isinstance(read["codec"], AcceptedDeclaration):
        return ()
    return _problem("size", "no codec in scope to size")


@pytest.mark.parametrize(
    ("codec", "kind", "problems"),
    [("bytes", AcceptedDeclaration, []), ("acme.codec", UnclaimedDeclaration, [("size",)])],
    ids=["a-codec-in-scope", "a-codec-nothing-claims"],
)
def test_a_step_reads_a_declaration_as_the_scope_read_it_wherever_it_is_declared(
    codec: str, kind: type[object], problems: list[Loc]
) -> None:
    """A step that reads a member that holds a declaration runs after the scope read that member, and reads what the scope read, even when the TypedDict declares the step's own member first."""
    planned = plan(_Coded, _CodedRead, (Check("size", _size),))
    assert _names(planned) == ["codec", "_size"]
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
    planned = plan(_Coded, _CodedRead, (Check("size", _size),))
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
        ({"size": 1, "codec": {"configuration": {}}}, ["no codec"]),
    ],
    ids=["a-codec-in-scope", "a-codec-nothing-claims", "no-codec", "a-codec-that-is-not-one"],
)
def test_a_step_reads_a_declaration_its_view_does_not_require_once_the_scope_read_it(
    doc: dict[object, object], expected: list[str]
) -> None:
    """A step whose view names a declaration without requiring it still runs after the scope read that member, and reads it as the scope read it, never as the document wrote it. It runs without the member when the member is missing or is not a declaration."""
    planned = plan(_Coded, _CodedRead, (Check("size", _size_under_codec_maybe),))
    assert _names(planned) == ["codec", "_size_under_codec_maybe"]
    _, found = read_members(typed_document(doc, _Coded), planned, CORE_CONTEXT)
    assert [problem.message for problem in found if problem.loc == ("size",)] == expected


class _CodecFirst(TypedDict, closed=True):
    """A document that declares a codec before the length that depends on it."""

    codec: ZarrV3CodecDeclaration
    size: int


class _Size(TypedDict):
    size: int


def _size_alone(read: _Size) -> Problems:
    return () if read["size"] > 0 else _problem("size", "empty")


def test_two_steps_at_one_member_that_can_both_run_run_in_the_order_written() -> None:
    """Two steps at one member run in the order they are written when both can run: here the codec is declared first, so by the time either step's member comes, the step that reads the codec can run too, though the other could have run from the start."""
    steps: tuple[Step, ...] = (Check("size", _size), Check("size", _size_alone))
    assert _names(plan(_CodecFirst, _CodedRead, steps)) == ["codec", "_size", "_size_alone"]
    assert _names(plan(_CodecFirst, _CodedRead, steps[::-1])) == ["codec", "_size_alone", "_size"]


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
        ZarrV2ArrayMetadataJSON, ArrayReadV2, (*ARRAY_STEPS_V2, Check("compressor", _compressor))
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
    planned = plan(_WithUnits, ArrayReadV3, (Check("units", _units), *ARRAY_STEPS_V3))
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
    """In either format, the problems found reading the members come member by member, in the order the TypedDict declares the members, whatever order the document writes them in: the problems of the declarations a member holds, then of its check against the members it depends on."""
    assert [problem.loc for problem in read(doc).problems] == expected
    assert [problem.loc for problem in read(_reversed(doc)).problems] == expected


def test_error_a_step_at_a_member_the_typeddict_does_not_declare_is_refused() -> None:
    """A step is at a member of the document, which sets its place: one at any other name cannot be planned."""
    with pytest.raises(TypeError, match="is at a member _Box does not declare"):
        plan(_Box, _Nothing, (Check("breadth", _width),))


@pytest.mark.parametrize(
    "step",
    [Check("depth", _width), Check("label", _width_under_label)],
    ids=["a-member-the-view-does-not-name", "a-member-the-view-does-not-require"],
)
def test_error_a_step_that_does_not_require_the_member_it_is_at_is_refused(step: Step) -> None:
    """A step's view requires the member it is at, so it does not run, and reports nothing there, when that member was not read."""
    with pytest.raises(TypeError, match="does not require the member it is at"):
        plan(_Box, _Nothing, (step,))


def test_error_a_product_that_gives_the_name_of_a_member_is_refused() -> None:
    """A product gives a name of its own, so a step that reads a member's name reads the member."""
    with pytest.raises(TypeError, match="gives a name that is a member of the document"):
        plan(_Box, _Nothing, (Product("depth", "height", _area),))


def test_error_two_products_that_give_one_name_are_refused() -> None:
    """One product gives a name, so a step that reads it reads one value."""
    with pytest.raises(TypeError, match="gives a name that is given twice"):
        plan(_Box, _Area, (AREA, Product("area", "width", _area)))


def test_error_a_step_that_reads_a_name_nothing_gives_is_refused() -> None:
    """A step reads members of the document and what products give: a name that is neither would never be read."""
    with pytest.raises(TypeError, match="reads 'area', which is neither a member of _Box"):
        plan(_Box, _Nothing, (DEPTH,))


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
        (_Box, _Nothing, (Check("width", _width_as_text),), "width"),
        (_Box, _Area, (AREA, Check("height", _height_under_area_as_text)), "area"),
        (_Coded, _CodedRead, (Check("size", _size_of_codec_as_written),), "codec"),
    ],
    ids=["a-member", "a-product", "a-declaration-as-the-document-writes-it"],
)
def test_error_a_step_that_reads_a_name_as_another_type_is_refused(
    shape: type, read: type, steps: tuple[Step, ...], name: str
) -> None:
    """A step's view gives each name the type it is read as, so a type checker holds the step's function to what it is passed: a member as its TypedDict types it, and a product or a declaration as the TypedDict of what the steps give does, which is a declaration as a scope read it."""
    with pytest.raises(TypeError, match=f"reads '{name}' as .*; it is read as"):
        plan(shape, read, steps)


@pytest.mark.parametrize(
    ("read", "steps"),
    [(_Nothing, (AREA,)), (_Volume, (AREA,))],
    ids=["a-product-it-does-not-declare", "a-name-nothing-gives"],
)
def test_error_a_read_typeddict_that_does_not_declare_what_the_steps_give_is_refused(
    read: type, steps: tuple[Step, ...]
) -> None:
    """The TypedDict of what the steps give declares each product, and each member that holds a declaration, and nothing else."""
    with pytest.raises(TypeError, match=f"{read.__name__} declares"):
        plan(_Box, read, steps)


class _AreaRequired(TypedDict, closed=True):
    area: int


class _VolumeRequired(TypedDict, closed=True, total=False):
    area: int
    volume: Required[int]


@pytest.mark.parametrize(
    ("read", "steps", "required"),
    [(_AreaRequired, (AREA,), "area"), (_VolumeRequired, (AREA, VOLUME), "volume")],
    ids=["every-key", "one-key-of-two"],
)
def test_error_a_read_typeddict_that_requires_a_key_is_refused(
    read: type, steps: tuple[Step, ...], required: str
) -> None:
    """What the steps give holds a name only when it was read, so its TypedDict requires none."""
    with pytest.raises(TypeError, match=rf"{read.__name__} requires \['{required}'\]"):
        plan(_Box, read, steps)


@pytest.mark.parametrize("named", ["shape", "read"])
def test_error_a_shape_or_a_read_that_is_not_a_typeddict_is_refused(named: str) -> None:
    """A plan is for the members of a TypedDict, and what its steps give is one."""
    types: dict[str, type] = {"shape": _Box, "read": _Nothing, named: dict}
    with pytest.raises(TypeError, match="expected a TypedDict, got <class 'dict'>"):
        plan(types["shape"], types["read"], ())


def test_error_a_step_listed_twice_is_refused() -> None:
    """A step runs once, so one listed twice is a mistake."""
    with pytest.raises(TypeError, match="a step is listed twice"):
        plan(_Box, _Nothing, (WIDTH, Check("width", _width)))


def _untyped(read: dict[str, int]) -> Problems:
    return () if read else _problem("width", "empty")


def test_error_a_step_whose_function_takes_no_typeddict_is_refused() -> None:
    """What a step reads is the keys of the TypedDict its function takes: a function that takes anything else does not say."""
    with pytest.raises(TypeError, match="annotate its parameter with a TypedDict"):
        plan(_Box, _Nothing, (Check("width", _untyped),))


def _unseen(read: _Unseen) -> Problems:
    return () if read["width"] else _problem("width", "empty")


def test_error_a_step_whose_view_does_not_resolve_in_its_module_is_refused() -> None:
    """A plan reads the keys of a step's view when it is built, so the view is defined where the module runs, not imported for type checking only."""
    with pytest.raises(TypeError, match="_unseen: name '_Unseen' is not defined"):
        plan(_Box, _Nothing, (Check("width", _unseen),))


def _width_and_more(read: _Width, more: int = 0) -> Problems:
    return () if read["width"] > more else _problem("width", "narrow")


def _width_and_named(read: _Width, *, more: int = 0) -> Problems:
    return _width_and_more(read, more)


def _width_and_others(read: _Width, *others: _Width) -> Problems:
    return _width_and_more(read, len(others))


def _width_and_keywords(read: _Width, **more: int) -> Problems:
    return _width_and_more(read, len(more))


def _no_parameter() -> Problems:
    return ()


@pytest.mark.parametrize(
    "rule",
    [_width_and_more, _width_and_named, _width_and_others, _width_and_keywords, _no_parameter],
    ids=["two-parameters", "a-keyword-only-parameter", "more-by-position", "keywords", "none"],
)
def test_error_a_step_whose_function_does_not_take_one_parameter_is_refused(
    rule: Callable[..., Problems],
) -> None:
    """A step's function is passed what it reads and nothing else, and its one parameter says what that is."""
    with pytest.raises(TypeError, match="a step's function takes one parameter"):
        plan(_Box, _Nothing, (Check("width", rule),))


def test_error_a_step_whose_function_is_not_a_plain_function_is_refused() -> None:
    """A plan reads what a step takes from its function, so the function is one a `def` makes: a `functools.partial` of one says nothing of what it takes."""
    with pytest.raises(TypeError, match="a step's function is a plain function, got functools"):
        plan(_Box, _Nothing, (Check("width", partial(_width_and_more, more=1)),))


def _forwarded(*args: _Width, **kwargs: _Width) -> Problems:
    return _width(*args, **kwargs)


WRAPPED = update_wrapper(_forwarded, _width)
"""`_width`, wrapped as `functools.wraps` wraps a function: the wrapper takes anything, and says what it wraps."""


def test_a_step_whose_function_wraps_another_reads_what_the_wrapped_function_takes() -> None:
    """A function that `functools.wraps` made of a step's function says what it takes through the function it wraps, whatever its own parameters are, and is what the step runs."""
    planned = plan(_Box, _Nothing, (Check("width", WRAPPED),))
    assert [needs for _, needs in planned.steps] == [frozenset({"width"})]
    typed = typed_document({"width": 10, "height": 1, "depth": 1}, _Box)
    found = read_members(typed, planned, CORE_CONTEXT)[1]
    assert [(problem.loc, problem.message) for problem in found] == [(("width",), "too wide")]


def test_error_steps_that_read_each_other_in_a_circle_are_refused() -> None:
    """Products that each read what another gives have no order."""
    circle: tuple[Step, ...] = (Product("area", "width", _area_of_volume), VOLUME)
    with pytest.raises(CycleError):
        plan(_Box, _Volume, circle)
