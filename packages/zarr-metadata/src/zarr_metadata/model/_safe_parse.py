"""The `safe_parse_*` functions and the result they return.

Each function parses a document in a context and returns a `SafeParseSuccess` or a
`SafeParseFailure` instead of raising.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Generic, Literal, Protocol, TypeVar

from typing_extensions import TypeAliasType

from zarr_metadata.model._array_v2 import ZarrV2ArrayMetadata, resolve_array_document_v2
from zarr_metadata.model._array_v3 import ZarrV3ArrayMetadata, resolve_array_document_v3
from zarr_metadata.model._group_v2 import (
    ZarrV2ConsolidatedMetadata,
    ZarrV2GroupMetadata,
    ZarrV2NodeMetadata,
    resolve_consolidated_document_v2,
    resolve_group_document_v2,
    resolve_node_document_v2,
)
from zarr_metadata.model._group_v3 import (
    ZarrV3ConsolidatedMetadata,
    ZarrV3GroupMetadata,
    ZarrV3NodeMetadata,
    resolve_consolidated_document_v3,
    resolve_group_document_v3,
    resolve_node_document_v3,
    resolve_openable_node_document_v3,
)
from zarr_metadata.v2.definition import CORE_V2_CONTEXT
from zarr_metadata.v3._core import CORE_AND_EXTENSIONS_CONTEXT

# The names below are used only in annotations. They are imported at run time so
# that `typing.get_type_hints` resolves the annotations of the public functions and
# classes in this module.
from collections.abc import Mapping  # noqa: TC003  # isort: skip
from zarr_metadata._json import ValidationProblem  # noqa: TC001  # isort: skip
from zarr_metadata._typed_json import Loc  # noqa: TC001  # isort: skip
from zarr_metadata.definition._definition import ResolvedDeclaration  # noqa: TC001  # isort: skip
from zarr_metadata.v2._context import ZarrV2Context  # noqa: TC001  # isort: skip
from zarr_metadata.v3._context import ZarrV3Context  # noqa: TC001  # isort: skip

if TYPE_CHECKING:
    from collections.abc import Iterator


class _Model(Protocol):
    """A model: an object that yields the declarations of its document."""

    def iter_declarations(self) -> Iterator[tuple[Loc, ResolvedDeclaration[Any]]]: ...


ModelT = TypeVar("ModelT", bound=_Model)
"""The model class of a `SafeParseResult`."""

ModelT_co = TypeVar("ModelT_co", bound=_Model, covariant=True)
"""The model class of a `SafeParseSuccess`."""


@dataclass(frozen=True, slots=True)
class SafeParseSuccess(Generic[ModelT_co]):
    """The result of a `safe_parse_*` function for an input with no problems.

    An instance is frozen.
    """

    metadata: ModelT_co
    """The model of the input."""
    problems: tuple[()] = dataclasses.field(default=(), init=False, repr=False, compare=False)
    """An empty tuple. The constructor does not take it."""
    success: Literal[True] = dataclasses.field(default=True, init=False, repr=False, compare=False)
    """True. The constructor does not take it."""

    @property
    def declarations(self) -> tuple[tuple[Loc, ResolvedDeclaration[Any]], ...]:
        """Every declaration in the input, each with its location.

        These are the declarations that `metadata.iter_declarations()` yields.
        """
        return tuple(self.metadata.iter_declarations())


@dataclass(frozen=True, slots=True)
class SafeParseFailure:
    """The result of a `safe_parse_*` function for an input with a problem.

    An instance is frozen.
    """

    problems: tuple[ValidationProblem, ...]
    """Every problem found. It is never empty."""
    declarations: tuple[tuple[Loc, ResolvedDeclaration[Any]], ...] = ()
    """Every declaration that was resolved in the input, each with its location.

    A declaration is an `AcceptedDeclaration`, an `UnclaimedDeclaration` or a
    `RefusedDeclaration`. Each is followed by the declarations nested in it. Empty when
    the input is not an object, or is neither an array nor a group. Always empty for
    consolidated metadata.
    """
    metadata: None = dataclasses.field(default=None, init=False, repr=False, compare=False)
    """None. The constructor does not take it."""
    success: Literal[False] = dataclasses.field(
        default=False, init=False, repr=False, compare=False
    )
    """False. The constructor does not take it."""

    def __post_init__(self) -> None:
        if len(self.problems) == 0:
            raise ValueError("a SafeParseFailure needs at least one problem")


SafeParseResult = TypeAliasType(
    "SafeParseResult", SafeParseSuccess[ModelT] | SafeParseFailure, type_params=(ModelT,)
)
"""A `SafeParseSuccess` or a `SafeParseFailure`.

Each `safe_parse_*` function that does not repair returns one. A
`safe_parse_repaired_*` function returns it in a `RepairedSafeParseResult`.

Both have `success`, `metadata`, `problems` and `declarations`. `result.metadata is not None`,
`result.success is True` and `isinstance(result, SafeParseSuccess)` each narrow a result
to a `SafeParseSuccess` for a type checker. Pyright does not narrow on
`if result.success:`.
"""


class _ResolvedDocument(Protocol[ModelT_co]):
    """A document as a context resolved it: the problems, the model and the declarations."""

    @property
    def problems(self) -> tuple[ValidationProblem, ...]: ...

    @property
    def metadata(self) -> ModelT_co | None: ...

    def iter_declarations(self) -> Iterator[tuple[Loc, ResolvedDeclaration[Any]]]: ...


def as_safe_parse_result(
    resolved: _ResolvedDocument[ModelT],
) -> SafeParseSuccess[ModelT] | SafeParseFailure:
    """Return `resolved` as the result a `safe_parse_*` function returns."""
    if resolved.metadata is not None:
        return SafeParseSuccess(resolved.metadata)
    return SafeParseFailure(resolved.problems, tuple(resolved.iter_declarations()))


def safe_parse_array_metadata_v3(
    value: object, *, context: ZarrV3Context = CORE_AND_EXTENSIONS_CONTEXT
) -> SafeParseResult[ZarrV3ArrayMetadata]:
    """Parse `value` as a v3 array document in `context`, without raising for a problem.

    A document with no problems gives a `SafeParseSuccess` that holds the model. A
    document with a problem gives a `SafeParseFailure` that lists every problem. Each
    declaration is resolved in `context` as an `AcceptedDeclaration` read by the
    definition that claims its name, an `UnclaimedDeclaration`, or a
    `RefusedDeclaration`.

    To apply a policy over the declarations, for example to allow only the core spec's
    declarations, iterate over the `declarations` of the result. A value that is not an object has no declarations.

    Parameters
    ----------
    value : object
        The document to read.
    context : ZarrV3Context, optional
        The context to read the document in. Defaults to `CORE_AND_EXTENSIONS_CONTEXT`.

    Returns
    -------
    SafeParseSuccess or SafeParseFailure
        A `SafeParseSuccess` whose `metadata` is the document's model, or a
        `SafeParseFailure` with every problem.

    Raises
    ------
    TypeError
        If `context` is not a `ZarrV3Context`.

    See Also
    --------
    safe_parse_openable_node_metadata_v3 : Report unclaimed declarations as problems.

    Notes
    -----
    The read checks:

    - The structure: every required member is present, and each member has its type.
    - Each declaration, through the definition that claims its name in `context`.
      Examples of problems: a gzip `level` out of range, or a member that a codec's
      configuration does not declare.
    - The chunk grid, against the shape. Example: a regular grid with chunk lengths for
      two dimensions, over an array with three.
    - The fill value, against the data type as `context` read it. Example: an `int8`
      fill value of 300.
    - The codecs, as a pipeline, in order, each against the chunk it receives. Examples:
      a `transpose` whose `order` has a different number of axes, or a shard that its
      inner chunks do not divide. A shard's inner and index codecs are checked too.
    - The dimension names, against the shape. There is one name for each dimension.

    A name that nothing in `context` claims is not checked. Neither is a fill value of a
    data type with such a name. After a codec with such a name, the next codec receives
    a chunk with unknown shape and data type.

    The last four checks compare one member with another. They run only on a document
    that meets the conditions listed under "Checks across the document" on the docs
    page "What the readers check". Any other document reports the problems of each
    member and of each declaration on its own. Its codecs are not read as a pipeline.
    Fixing one of those problems can therefore reveal a problem between two members.

    Unknown top-level members are allowed, and the model holds them as `extra_fields`. A reader must
    understand each one that does not say `"must_understand": false`. The model reports
    these as `must_understand_fields`. It reports every declaration a reader must
    understand, at any depth, as `unclaimed_declarations`.
    """
    return as_safe_parse_result(resolve_array_document_v3(value, context=context))


def safe_parse_consolidated_metadata_v3(
    value: object, *, context: ZarrV3Context = CORE_AND_EXTENSIONS_CONTEXT
) -> SafeParseResult[ZarrV3ConsolidatedMetadata]:
    """Read `value`, a group's `consolidated_metadata` member, in `context`.

    This is the form of `ZarrV3ConsolidatedMetadata(value, context)` that returns
    problems instead of raising them.

    Parameters
    ----------
    value : object
        The member, of any type.
    context : ZarrV3Context, optional
        The context to read each document in. Defaults to
        `CORE_AND_EXTENSIONS_CONTEXT`.

    Returns
    -------
    SafeParseSuccess or SafeParseFailure
        A `SafeParseSuccess` with the model, or a `SafeParseFailure` with every problem
        the read finds. The failure holds no declarations.

    Raises
    ------
    TypeError
        If `context` is not a `ZarrV3Context`.
    """
    return as_safe_parse_result(resolve_consolidated_document_v3(value, context=context))


def safe_parse_node_metadata_v3(
    value: object, *, context: ZarrV3Context = CORE_AND_EXTENSIONS_CONTEXT
) -> SafeParseResult[ZarrV3NodeMetadata]:
    """Read `value`, a v3 `zarr.json`, in `context` as the node type it declares.

    An array is read by `safe_parse_array_metadata_v3`, and a group by
    `safe_parse_group_metadata_v3`. No caller has to read `node_type` from unvalidated JSON.

    Parameters
    ----------
    value : object
        The document, of any type.
    context : ZarrV3Context, optional
        The context to read the document in. Defaults to
        `CORE_AND_EXTENSIONS_CONTEXT`.

    Returns
    -------
    SafeParseSuccess or SafeParseFailure
        The result for the array or group. A `SafeParseFailure` with no declarations when
        the document declares neither, or `value` is not an object. Its problems
        include any problem with `zarr_format`. A document in another format is then
        reported as not v3.

    Raises
    ------
    TypeError
        If `context` is not a `ZarrV3Context`.
    """
    return as_safe_parse_result(resolve_node_document_v3(value, context=context))


def safe_parse_openable_node_metadata_v3(
    value: object, *, context: ZarrV3Context = CORE_AND_EXTENSIONS_CONTEXT
) -> SafeParseResult[ZarrV3NodeMetadata]:
    """Read `value`, a v3 `zarr.json`, and report the declarations `context` does not claim.

    `value` is read in `context` as `safe_parse_node_metadata_v3` reads it, and the problems
    of that result are kept.

    The spec requires a reader to refuse a node with a declaration it does not
    understand. `safe_parse_node_metadata_v3` accepts these as `UnclaimedDeclaration`s, to
    keep the format open. This reader reports a problem of kind `unclaimed_declaration`
    at the location of each unclaimed declaration that a reader must understand. It
    reports another for each unclaimed declaration at or inside a codec or storage
    transformer that says `"must_understand": false`. The `ctx` of that problem lists
    the locations of the declarations the caller could leave out, under `optional_at`.
    An extra field that says `"must_understand": false` is ignored whole, with every
    declaration in it. A declaration that holds a value that is not JSON must be
    understood, even when it says `"must_understand": false`. The result is a
    `SafeParseFailure` when any problem is reported.

    The caller decides what to leave out. To check the result, pass the revised document
    to this function. Locations refer to the document passed in.

    Only metadata is checked. Stored chunks are not read, and neither are the documents
    a group's `consolidated_metadata` lists.

    Parameters
    ----------
    value : object
        The v3 `zarr.json` document, of any type.
    context : ZarrV3Context, optional
        The context to read the document in. Defaults to
        `CORE_AND_EXTENSIONS_CONTEXT`.

    Returns
    -------
    SafeParseSuccess or SafeParseFailure
        The result of `safe_parse_node_metadata_v3` when no problem is added. Otherwise
        a `SafeParseFailure` with the problems of that result and the added problems.

    Raises
    ------
    TypeError
        If `context` is not a `ZarrV3Context`.
    """
    return as_safe_parse_result(resolve_openable_node_document_v3(value, context=context))


def safe_parse_group_metadata_v3(
    value: object, *, context: ZarrV3Context = CORE_AND_EXTENSIONS_CONTEXT
) -> SafeParseResult[ZarrV3GroupMetadata]:
    """Read `value`, a v3 group document, in `context`.

    This is the form of `ZarrV3GroupMetadata(value, context)` that returns problems
    instead of raising them.

    A member the spec does not define is allowed, and the model holds it in `extra_fields`. A
    reader must understand each unclaimed one that does not say
    `"must_understand": false`. The model reports these as `must_understand_fields`,
    and `safe_parse_openable_node_metadata_v3` reports each one as a problem.

    A `consolidated_metadata` member that `context` claims is checked against the
    envelope the core spec fixes. `CORE_CONTEXT` claims it. The documents it lists are
    not read. `safe_parse_consolidated_metadata_v3` reads them.

    Parameters
    ----------
    value : object
        The document, of any type.
    context : ZarrV3Context, optional
        The context to read the document in. Defaults to
        `CORE_AND_EXTENSIONS_CONTEXT`.

    Returns
    -------
    SafeParseSuccess or SafeParseFailure
        A `SafeParseSuccess` with the model, or a `SafeParseFailure` with every problem.

    Raises
    ------
    TypeError
        If `context` is not a `ZarrV3Context`.
    """
    return as_safe_parse_result(resolve_group_document_v3(value, context=context))


def safe_parse_array_metadata_v2(
    value: object, *, context: ZarrV2Context = CORE_V2_CONTEXT
) -> SafeParseResult[ZarrV2ArrayMetadata]:
    """Read a v2 array document in a context, without raising for an invalid document.

    The dtype, the compressor and each filter are resolved in `context`. Each is an `AcceptedDeclaration` read by the definition that claims the
    typestr or codec id, an `UnclaimedDeclaration`, or a `RefusedDeclaration`. A
    dtype or codec that `context` refuses is a problem. One that `context` does not
    claim is not a problem. `chunks` is checked against `shape`, and `fill_value`
    against a dtype that `context` accepts. These two checks run only on a document
    that meets the conditions listed under "Checks across the document" on the docs
    page "What the readers check".

    Parameters
    ----------
    value : object
        The document: the `.zarray` members, optionally with the attributes under
        `attributes`.
    context : ZarrV2Context, optional
        The context to read the document in. Defaults to `CORE_V2_CONTEXT`.

    Returns
    -------
    SafeParseSuccess or SafeParseFailure
        A `SafeParseSuccess` with the model, or a `SafeParseFailure` with every problem
        and the declarations.

    Raises
    ------
    TypeError
        If `context` is not a `ZarrV2Context`.
    """
    return as_safe_parse_result(resolve_array_document_v2(value, context=context))


def safe_parse_group_metadata_v2(
    value: object, *, context: ZarrV2Context = CORE_V2_CONTEXT
) -> SafeParseResult[ZarrV2GroupMetadata]:
    """Read a Zarr v2 group document, returning its problems instead of raising.

    `value` is in the merged form: the `.zgroup` members, plus an optional `attributes`
    object from `.zattrs`. Any other member is a problem.

    Parameters
    ----------
    value : object
        The document to read.
    context : ZarrV2Context, optional
        The context the model holds. Defaults to `CORE_V2_CONTEXT`. A group has no
        declarations, so `context` does not affect the result.

    Returns
    -------
    SafeParseSuccess or SafeParseFailure
        A `SafeParseSuccess` with the model, or a `SafeParseFailure` with every problem.

    Raises
    ------
    TypeError
        If `context` is not a `ZarrV2Context`.
    """
    return as_safe_parse_result(resolve_group_document_v2(value, context=context))


def safe_parse_node_metadata_v2(
    files: Mapping[str, object], *, context: ZarrV2Context = CORE_V2_CONTEXT
) -> SafeParseResult[ZarrV2NodeMetadata]:
    """Read the Zarr v2 node that `files` describe, as the node type the files declare.

    A v2 document does not name its node type. The file name does. A `.zarray` makes the
    node an array, read as `safe_parse_array_metadata_v2` reads it. A `.zgroup` makes it a
    group, read as `safe_parse_group_metadata_v2` reads it. In both cases the attributes come
    from `.zattrs`.

    Parameters
    ----------
    files : Mapping of str to object
        The decoded JSON of each of the node's files, keyed by file name: `.zarray` or
        `.zgroup`, and `.zattrs` when there is one. Any other key is ignored. The JSON
        can come from a store, or from the entries of a `.zmetadata`.
    context : ZarrV2Context, optional
        The context an array's declarations are read in. Defaults to `CORE_V2_CONTEXT`.

    Returns
    -------
    SafeParseSuccess or SafeParseFailure
        The result for the array or for the group. A `SafeParseFailure` with one
        problem and no declarations when `files` hold both a `.zarray` and a `.zgroup`, or neither.

    Raises
    ------
    TypeError
        If `context` is not a `ZarrV2Context`.

    See Also
    --------
    parse_node_metadata_from_key_value_v2 : Decode the bytes a store holds, then read them.
    safe_parse_node_metadata_v3 : The v3 counterpart, which reads one `zarr.json`.

    Notes
    -----
    A `.zarray` or `.zgroup` that holds `attributes` itself gives a
    `SafeParseFailure`. That problem comes first, followed by the problems of the
    rest of the file.

    Each problem is located in the file that holds it, such as `(".zarray", "order")` or
    `(".zattrs", "x")`. The `declarations` of a `SafeParseFailure` for an array are
    located the same way, such as `(".zarray", "dtype")`. The `iter_declarations()` of a model are located
    in the merged document instead, at `("dtype",)`.
    """
    return as_safe_parse_result(resolve_node_document_v2(files, context=context))


def safe_parse_consolidated_metadata_v2(
    value: object, *, context: ZarrV2Context = CORE_V2_CONTEXT
) -> SafeParseResult[ZarrV2ConsolidatedMetadata]:
    """Read a Zarr v2 `.zmetadata` document, returning its problems instead of raising.

    `ZarrV2ConsolidatedMetadata(value, context)` reads the same way and raises the
    problems. Problems in the document's own members and in entries that are not JSON
    are reported first. When there are none, every misnamed entry key, every invalid
    node and every break in the hierarchy is reported together.

    Parameters
    ----------
    value : object
        The document to read.
    context : ZarrV2Context, optional
        The context the nodes are read in. Defaults to `CORE_V2_CONTEXT`.

    Returns
    -------
    SafeParseSuccess or SafeParseFailure
        A `SafeParseSuccess` with the model, or a `SafeParseFailure` with every problem
        the read finds. The failure holds no declarations.

    Raises
    ------
    TypeError
        If `context` is not a `ZarrV2Context`.
    """
    return as_safe_parse_result(resolve_consolidated_document_v2(value, context=context))
