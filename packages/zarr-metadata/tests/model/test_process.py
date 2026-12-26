"""The process that every reader of an array or group document follows, stated once and held for each format and each way a document reaches a reader.

The two formats have different documents and different checks. What
they share is the process, which `docs/validation-rules.md` gives:

1. each member is checked against the type the document's TypedDict
   gives it, in the order the TypedDict declares the members;
2. each member is read, in the same order: the declarations it holds,
   then each check that reads it last. A check runs when each member it
   reads was read: it is present, has its type, and holds a declaration
   where it should. A declaration with a problem of its own is still
   read, and a check that reads it still runs; one the context refuses
   says nothing about the members it is compared with.

A reader of a v3 node of either kind reads `node_type` to tell which
TypedDict the document has, as `docs/models.md` says, and reads only
`zarr_format` besides when it cannot tell (`Route.tagged`).

This module holds that process as a model (`expected`), and a table for
each kind of document: a valid document, and the faults that give one
member a problem (`Fault`). Every set of up to three faults, one to a
member, is read through every route (`Route`), and four properties are
held, each by its own test, so that a route which breaks one says which:

- the problems do not depend on the order the document writes its keys in;
- a problem of one member is reported whatever else is wrong;
- a check runs exactly when the members it reads were read;
- the problems come in the order the process gives.

The last property implies the two before it. They are held separately
because they say what went wrong: a member blamed for another, or a
check that ran too early or not at all.

A format's table says what its checks read. Nothing else here knows a
format, so a new kind of document, or a new route to one, is a new entry
in `ROUTES`. Only public names are imported.

What the model does not see: the location of a problem below its
member, its kind and its message; the order of two problems at one
member; and keys the TypedDict does not declare. The tests of each
reader hold those by example.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, Literal

import pytest

from zarr_metadata.model import (
    read_array_metadata_v2,
    read_array_metadata_v3,
    read_consolidated_metadata_v2,
    read_consolidated_metadata_v3,
    read_group_metadata_v2,
    read_group_metadata_v3,
    read_node_metadata_v2,
    read_node_metadata_v3,
    read_openable_node_metadata_v3,
)
from zarr_metadata.v2.array import ZarrV2ArrayMetadataJSON
from zarr_metadata.v2.group import ZarrV2GroupMetadataJSON
from zarr_metadata.v3.array import ZarrV3ArrayMetadataJSON
from zarr_metadata.v3.group import ZarrV3GroupMetadataJSON

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence

Document = dict[str, Any]
Found = tuple[tuple[str | int, ...], str, str]
"""A problem as a reader reported it: its location in the document, its kind and its message."""

MISSING: Final = object()
"""The value of a fault that removes its member."""


@dataclass(frozen=True, slots=True)
class Fault:
    """One change to a valid document that gives one member a problem."""

    member: str
    """The member changed, where the problem is."""
    value: object
    """What the member holds; `MISSING` removes it."""
    stage: Literal["type", "read"]
    """The step that finds the problem: the member's type, or the member as it is read."""
    unread: bool
    """Whether the member was not read: it is missing, does not have its type, or should hold a declaration and does not. No check that reads it runs."""
    silent: bool = False
    """Whether the member holds a declaration the context refused that a check compares with another member (`compares`). It was read, and it says nothing about that member: the check finds no problem."""
    reads: frozenset[str] = frozenset()
    """For a problem that a check between members finds: the members the check reads, this one included. Empty for a problem of the member alone."""
    compares: frozenset[str] = frozenset()
    """The members of `reads` whose value decides what the check finds. A declaration among them that the context refused leaves the check nothing to find."""


def mistyped(member: str, value: object) -> Fault:
    """A member that is missing or does not have the type its TypedDict gives it."""
    return Fault(member, value, "type", unread=True)


def not_a_declaration(member: str, value: object) -> Fault:
    """A member that has its type and should hold a declaration, and holds something that is not one."""
    return Fault(member, value, "read", unread=True)


def flawed(member: str, value: object) -> Fault:
    """A member that holds a declaration with a problem of its own that takes nothing from what a check compares: a check that reads the member still runs, and finds what it would without that problem. The context may have refused the declaration, when no check compares it with another member."""
    return Fault(member, value, "read", unread=False)


def refused(member: str, value: object) -> Fault:
    """A member that holds a declaration the context refuses and a check compares with another member. The check has nothing to find."""
    return Fault(member, value, "read", unread=False, silent=True)


def unchecked(
    member: str, value: object, reads: Sequence[str], compares: Sequence[str] | None = None
) -> Fault:
    """A member that was read and fails the check that reads `reads`. The check compares the members `compares`: all it reads, unless given."""
    compared = frozenset(reads if compares is None else compares)
    return Fault(member, value, "read", unread=False, reads=frozenset(reads), compares=compared)


@dataclass(frozen=True, slots=True)
class Kind:
    """A kind of document: its TypedDict, a valid document, and the faults a member can have."""

    shape: type
    valid: Document
    faults: tuple[Fault, ...]


V3_ARRAY: Final = Kind(
    ZarrV3ArrayMetadataJSON,
    {
        "zarr_format": 3,
        "node_type": "array",
        "data_type": "uint8",
        "shape": [4],
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [2]}},
        "chunk_key_encoding": {"name": "default"},
        "fill_value": 0,
        "codecs": ["bytes"],
        "attributes": {},
        "storage_transformers": [],
        "dimension_names": ["x"],
    },
    (
        mistyped("zarr_format", 2),
        mistyped("node_type", MISSING),
        mistyped("data_type", MISSING),
        not_a_declaration("data_type", 5),
        flawed("data_type", {"name": "uint8", "configuration": {"x": 1}}),
        # The fill value below is not one of this data type either, so a
        # reader that compared it with the refused declaration would say so.
        refused("data_type", {"name": "fixed_length_utf32", "configuration": {"length_bytes": -4}}),
        mistyped("shape", MISSING),
        mistyped("shape", "x"),
        mistyped("chunk_grid", MISSING),
        not_a_declaration("chunk_grid", 5),
        flawed("chunk_grid", {"name": "regular", "configuration": {"chunk_shape": [0]}}),
        unchecked(
            "chunk_grid",
            {"name": "regular", "configuration": {"chunk_shape": [2, 2]}},
            ("chunk_grid", "shape"),
        ),
        mistyped("chunk_key_encoding", MISSING),
        not_a_declaration("chunk_key_encoding", 5),
        flawed("chunk_key_encoding", {"name": "default", "configuration": {"separator": "x"}}),
        mistyped("fill_value", MISSING),
        unchecked("fill_value", 300, ("fill_value", "data_type")),
        mistyped("codecs", MISSING),
        mistyped("codecs", 5),
        not_a_declaration("codecs", ["bytes", 5]),
        flawed("codecs", ["bytes", {"name": "gzip", "configuration": {"level": 99}}]),
        # The order of the codecs, which is read from the codecs alone.
        unchecked(
            "codecs", [{"name": "gzip", "configuration": {"level": 1}}, "bytes"], ("codecs",)
        ),
        # A transpose of two axes for a chunk of one: the codecs as a
        # pipeline, which is read from the grid's chunks over the shape
        # and the data type. What decides this problem is the number of
        # dimensions of the shape.
        unchecked(
            "codecs",
            [{"name": "transpose", "configuration": {"order": [1, 0]}}, "bytes"],
            ("codecs", "data_type", "chunk_grid", "shape"),
            ("codecs", "shape"),
        ),
        mistyped("attributes", 5),
        mistyped("storage_transformers", 5),
        flawed("storage_transformers", [{"name": "acme.t", "must_understand": False}]),
        mistyped("dimension_names", 5),
        unchecked("dimension_names", ["x", "y"], ("dimension_names", "shape")),
    ),
)

V2_ARRAY: Final = Kind(
    ZarrV2ArrayMetadataJSON,
    {
        "zarr_format": 2,
        "shape": [4],
        "chunks": [2],
        "dtype": "|u1",
        "compressor": None,
        "fill_value": 0,
        "order": "C",
        "filters": None,
        "dimension_separator": ".",
        "attributes": {},
    },
    (
        mistyped("zarr_format", 3),
        mistyped("shape", MISSING),
        mistyped("shape", "x"),
        mistyped("chunks", MISSING),
        mistyped("chunks", "x"),
        unchecked("chunks", [2, 2], ("chunks", "shape")),
        mistyped("dtype", MISSING),
        not_a_declaration("dtype", 5),
        # The fill value below is not a boolean either, so a reader that
        # compared it with the refused declaration would say so.
        refused("dtype", "|b2"),
        mistyped("compressor", MISSING),
        mistyped("compressor", 5),
        not_a_declaration("compressor", {}),
        flawed("compressor", {"id": "zlib", "level": 99}),
        mistyped("fill_value", MISSING),
        unchecked("fill_value", 300, ("fill_value", "dtype")),
        mistyped("order", "X"),
        mistyped("filters", MISSING),
        mistyped("filters", 5),
        not_a_declaration("filters", [5]),
        flawed("filters", [{"id": "zlib", "level": 99}]),
        mistyped("dimension_separator", "x"),
        mistyped("attributes", 5),
    ),
)

V3_GROUP: Final = Kind(
    ZarrV3GroupMetadataJSON,
    {"zarr_format": 3, "node_type": "group", "attributes": {}},
    (
        mistyped("zarr_format", 2),
        mistyped("zarr_format", MISSING),
        mistyped("node_type", MISSING),
        mistyped("attributes", 5),
    ),
)

V2_GROUP: Final = Kind(
    ZarrV2GroupMetadataJSON,
    {"zarr_format": 2, "attributes": {}},
    (mistyped("zarr_format", 3), mistyped("zarr_format", MISSING), mistyped("attributes", 5)),
)


def found(problems: Sequence[Any], under: tuple[str | int, ...] = ()) -> list[Found]:
    """`problems` as `Found`, each located in the document at `under` in what was read. A problem that is not under it is located at `("<outside>",)`, so that it shows as a member no document has."""
    depth = len(under)
    return [
        (
            problem.loc[depth:] if problem.loc[:depth] == under else ("<outside>",),
            problem.kind,
            problem.message,
        )
        for problem in problems
    ]


def v2_files(document: Document, kind: str) -> Document:
    """`document`, a v2 document in the merged form, as the files of its node: `kind` is `.zarray` or `.zgroup`, and the attributes are in `.zattrs`."""
    files = {kind: {key: value for key, value in document.items() if key != "attributes"}}
    if "attributes" in document:
        files[".zattrs"] = document["attributes"]
    return files


def from_files(problems: Sequence[Found], kind: str) -> list[Found]:
    """`problems`, located in the files of a v2 node, located in the merged document: a file's member is the document's, and `.zattrs` is its `attributes`."""
    merged: list[Found] = []
    for loc, said, message in problems:
        if loc[:1] == (kind,):
            merged.append((loc[1:], said, message))
        elif loc[:1] == (".zattrs",):
            merged.append((("attributes", *loc[1:]), said, message))
        else:
            merged.append((("<outside>",), said, message))
    return merged


def v3_array(document: Document) -> list[Found]:
    return found(read_array_metadata_v3(document).problems)


def v3_array_as_a_node(document: Document) -> list[Found]:
    return found(read_node_metadata_v3(document).problems)


def v3_listing(document: Document, *, broken: bool = False) -> list[Found]:
    """The problems of `document` read as the node `a` of v3 consolidated metadata; `broken` gives the listing itself a problem, which is left out."""
    listing: Document = {"kind": "inline", "must_understand": False, "metadata": {"a": document}}
    if broken:
        listing["extra"] = 1
    problems = read_consolidated_metadata_v3(listing).problems
    return found([problem for problem in problems if problem.loc != ("extra",)], ("metadata", "a"))


def v3_array_in_a_listing(document: Document) -> list[Found]:
    return v3_listing(document)


def v3_array_in_a_broken_listing(document: Document) -> list[Found]:
    return v3_listing(document, broken=True)


def v3_to_open(document: Document) -> list[Found]:
    """The problems of `document` read as a node to open, without what that reader adds once the document was read: each declaration that a reader must understand and nothing claims."""
    problems = read_openable_node_metadata_v3(document).problems
    return found([problem for problem in problems if problem.kind != "unclaimed_declaration"])


def v3_array_to_open(document: Document) -> list[Found]:
    return v3_to_open(document)


def v3_group_to_open(document: Document) -> list[Found]:
    return v3_to_open(document)


def v3_group(document: Document) -> list[Found]:
    return found(read_group_metadata_v3(document).problems)


def v3_group_as_a_node(document: Document) -> list[Found]:
    return found(read_node_metadata_v3(document).problems)


def v2_array(document: Document) -> list[Found]:
    return found(read_array_metadata_v2(document).problems)


def v2_array_as_a_node(document: Document) -> list[Found]:
    problems = read_node_metadata_v2(v2_files(document, ".zarray")).problems
    return from_files(found(problems), ".zarray")


def v2_listing(document: Document, kind: str, *, broken: bool = False) -> list[Found]:
    """The problems of `document` read as the node `a` of a v2 `.zmetadata`; `broken` gives the listing itself a problem, which is left out."""
    files = v2_files(document, kind)
    listing: Document = {
        "zarr_consolidated_format": 1,
        "metadata": {".zgroup": {"zarr_format": 2}, **{f"a/{key}": files[key] for key in files}},
    }
    if broken:
        listing["extra"] = 1
    problems = read_consolidated_metadata_v2(listing).problems
    inside = [
        (("metadata", str(problem.loc[1])[2:], *problem.loc[2:]), problem.kind, problem.message)
        for problem in problems
        if problem.loc[:1] == ("metadata",) and str(problem.loc[1]).startswith("a/")
    ]
    outside = [
        (("<outside>",), problem.kind, problem.message)
        for problem in problems
        if problem.loc != ("extra",)
        and not (problem.loc[:1] == ("metadata",) and str(problem.loc[1]).startswith("a/"))
    ]
    return [
        *from_files([(loc[1:], said, message) for loc, said, message in inside], kind),
        *outside,
    ]


def v2_array_in_a_listing(document: Document) -> list[Found]:
    return v2_listing(document, ".zarray")


def v2_array_in_a_broken_listing(document: Document) -> list[Found]:
    return v2_listing(document, ".zarray", broken=True)


def v2_group(document: Document) -> list[Found]:
    return found(read_group_metadata_v2(document).problems)


def v2_group_as_a_node(document: Document) -> list[Found]:
    problems = read_node_metadata_v2(v2_files(document, ".zgroup")).problems
    return from_files(found(problems), ".zgroup")


def v2_group_in_a_listing(document: Document) -> list[Found]:
    return v2_listing(document, ".zgroup")


def v2_group_in_a_broken_listing(document: Document) -> list[Found]:
    return v2_listing(document, ".zgroup", broken=True)


@dataclass(frozen=True, slots=True)
class Route:
    """A way a document of one kind reaches a reader."""

    kind: Kind
    read: Callable[[Document], list[Found]]
    """The problems a reader reports for the document, located in it."""
    tagged: frozenset[str] = frozenset()
    """For a route that reads a node of either kind: the members read when `node_type`, the tag that says which kind the document is, could not be read. The reader has no TypedDict to read the other members by, so it reports these and stops, as a tagged union does. Empty for a route that knows the kind."""


V3_TAGGED: Final = frozenset({"zarr_format", "node_type"})
"""What a v3 reader of a node of either kind reads when it cannot tell the kind."""

ROUTES: Final[tuple[Route, ...]] = (
    Route(V3_ARRAY, v3_array),
    Route(V3_ARRAY, v3_array_as_a_node, V3_TAGGED),
    Route(V3_ARRAY, v3_array_in_a_listing, V3_TAGGED),
    Route(V3_ARRAY, v3_array_in_a_broken_listing, V3_TAGGED),
    Route(V3_ARRAY, v3_array_to_open, V3_TAGGED),
    Route(V3_GROUP, v3_group),
    Route(V3_GROUP, v3_group_as_a_node, V3_TAGGED),
    Route(V3_GROUP, v3_group_to_open, V3_TAGGED),
    Route(V2_ARRAY, v2_array),
    Route(V2_ARRAY, v2_array_as_a_node),
    Route(V2_ARRAY, v2_array_in_a_listing),
    Route(V2_GROUP, v2_group),
    Route(V2_GROUP, v2_group_as_a_node),
    Route(V2_GROUP, v2_group_in_a_listing),
)
"""Every route held to the process."""

CHECKED: Final = tuple(
    route for route in ROUTES if any(len(fault.reads) != 0 for fault in route.kind.faults)
)
"""The routes to a document that has a check between members."""

REORDERED: Final = tuple(
    route for route in ROUTES if route.read not in (v2_group_as_a_node, v2_group_in_a_listing)
)
"""The routes on which a document can write its members in another order. The `.zgroup` of a v2 group holds one member."""

NOT_YET: Final = (
    pytest.param(
        Route(V2_ARRAY, v2_array_in_a_broken_listing),
        id="v2_array_in_a_broken_listing",
        marks=pytest.mark.xfail(
            strict=True,
            raises=AssertionError,
            reason="a v2 .zmetadata with a problem of its own is not read",
        ),
    ),
    pytest.param(
        Route(V2_GROUP, v2_group_in_a_broken_listing),
        id="v2_group_in_a_broken_listing",
        marks=pytest.mark.xfail(
            strict=True,
            raises=AssertionError,
            reason="a v2 .zmetadata with a problem of its own is not read",
        ),
    ),
)
"""Routes that do not follow the process yet, each with the reason."""


def route_id(route: Route) -> str:
    return route.read.__name__


def declared(kind: Kind) -> list[str]:
    """The members of `kind`, in the order its TypedDict declares them."""
    return list(kind.shape.__annotations__)


def combinations(route: Route) -> Iterator[tuple[Fault, ...]]:
    """Every set of up to three faults of the kind of `route`, one fault to a member. The empty set is the valid document."""
    for size in (0, 1, 2, 3):
        for faults in itertools.combinations(route.kind.faults, size):
            if len({fault.member for fault in faults}) == size:
                yield faults


def seen(route: Route, faults: Sequence[Fault]) -> tuple[Fault, ...]:
    """The faults of `faults` that `route` reads far enough to find: all of them, unless the route reads a node of either kind and `node_type` is missing."""
    if len(route.tagged) == 0 or all(fault.member != "node_type" for fault in faults):
        return tuple(faults)
    return tuple(fault for fault in faults if fault.member in route.tagged)


def faulted(kind: Kind, faults: Sequence[Fault]) -> Document:
    """The valid document of `kind` with `faults`."""
    document = dict(kind.valid)
    for fault in faults:
        if fault.value is MISSING:
            del document[fault.member]
        else:
            document[fault.member] = fault.value
    return document


def runs(fault: Fault, faults: Sequence[Fault]) -> bool:
    """Whether the step that finds `fault` finds it beside `faults`: a check runs when each member it reads was read, and finds nothing when a declaration it compares was refused."""
    stopped = {other.member for other in faults if other.unread}
    silent = {other.member for other in faults if other.silent and other is not fault}
    return fault.reads.isdisjoint(stopped) and fault.compares.isdisjoint(silent)


def expected(kind: Kind, faults: Sequence[Fault]) -> list[str]:
    """The members that have a problem in a document of `kind` with `faults`, in the order the process reports them: each member's type, then each member as it is read, both in the order the TypedDict declares the members."""
    position = declared(kind).index
    typed = sorted(
        (fault.member for fault in faults if fault.stage == "type"),
        key=position,
    )
    read = sorted(
        (fault.member for fault in faults if fault.stage == "read" and runs(fault, faults)),
        key=position,
    )
    return [*typed, *read]


def members(problems: Sequence[Found]) -> list[str]:
    """The member each of `problems` is at, in order, a run of problems at one member as one."""
    return [str(member) for member, _ in itertools.groupby(loc[0] for loc, _, _ in problems)]


def said(faults: Sequence[Fault]) -> str:
    """`faults` for a failure message."""
    return ", ".join(
        f"{fault.member}={'MISSING' if fault.value is MISSING else fault.value!r}"
        for fault in faults
    )


@pytest.mark.parametrize("route", REORDERED, ids=route_id)
def test_the_problems_do_not_depend_on_the_order_of_the_keys(route: Route) -> None:
    """A document that writes its members in another order has the same problems, in the same order."""
    for faults in combinations(route):
        document = faulted(route.kind, faults)
        assert route.read(dict(reversed(document.items()))) == route.read(document), said(faults)


@pytest.mark.parametrize("route", ROUTES, ids=route_id)
def test_a_problem_of_one_member_is_reported_whatever_else_is_wrong(route: Route) -> None:
    """A member that is missing, mistyped, not a declaration, or holds a declaration with a problem is reported beside any other problem, and no problem is reported at a member nothing is wrong with."""
    for faults in combinations(route):
        reported = set(members(route.read(faulted(route.kind, faults))))
        read = seen(route, faults)
        alone = {fault.member for fault in read if len(fault.reads) == 0}
        assert alone <= reported <= {fault.member for fault in read}, said(faults)


@pytest.mark.parametrize("route", CHECKED, ids=route_id)
def test_a_check_runs_exactly_when_the_members_it_reads_were_read(route: Route) -> None:
    """A check between members finds its problem when each member it reads was read, whatever is wrong with the members it does not read and whatever problem a declaration it reads has of its own. It does not run when a member it reads was not read, and finds nothing when a declaration it compares was refused."""
    for faults in combinations(route):
        reported = members(route.read(faulted(route.kind, faults)))
        read = seen(route, faults)
        for fault in read:
            if len(fault.reads) != 0:
                assert (fault.member in reported) == runs(fault, read), said(faults)


@pytest.mark.parametrize("route", ROUTES, ids=route_id)
def test_the_problems_come_by_type_then_by_member_as_the_typeddict_declares_them(
    route: Route,
) -> None:
    """The problems come in the order of the process: each member's type, then each member as it is read, both in the order the TypedDict declares the members."""
    for faults in combinations(route):
        reported = members(route.read(faulted(route.kind, faults)))
        assert reported == expected(route.kind, seen(route, faults)), said(faults)


@pytest.mark.parametrize("route", NOT_YET)
def test_a_route_that_does_not_follow_the_process_yet(route: Route) -> None:
    """The order of the process, for the routes that do not keep it yet. A route that starts to keep it fails here, and moves to `ROUTES`."""
    for faults in combinations(route):
        reported = members(route.read(faulted(route.kind, faults)))
        assert reported == expected(route.kind, seen(route, faults)), said(faults)
