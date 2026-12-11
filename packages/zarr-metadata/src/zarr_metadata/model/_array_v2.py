"""The Zarr v2 array: its reader, its reading, and its model."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final, Literal, cast

from typing_extensions import TypedDict, Unpack

from zarr_metadata._common import JSONValue
from zarr_metadata._json import (
    MetadataValidationError,
    ValidationProblem,
    copied,
    frozen,
    is_object,
    is_tuple,
    not_an_object,
    prefixed,
    refine_json,
    with_input,
)
from zarr_metadata._sentinel import UNSET
from zarr_metadata._typed_json import typeddict_keys
from zarr_metadata.definition._context import disagreements, scoped
from zarr_metadata.definition._definition import (
    AcceptedDeclaration,
    ResolvedDeclaration,
    UnclaimedDeclaration,
    declarations_of,
    default_fill_value,
    fill_value_problems,
    held,
    resolve,
    spelled_canonically,
    typed_document,
)
from zarr_metadata.definition._scope import ScopeConflictError, claims_of
from zarr_metadata.model._json_writer import DEFAULT_JSON_WRITER, JSONWriter, JSONWriterLike
from zarr_metadata.model._keyed import Keyed
from zarr_metadata.model._shared import (
    Derived,
    StoreKey,
    canonical_members,
    created,
    dimension_lengths,
    load_store_json,
    located_conflicts,
    member_changes,
    read_declarations,
    reading_of,
    refined_document,
    simplest,
    unclaimed_declarations_of,
)

# A runtime import: `get_type_hints` resolves the public signatures.
from zarr_metadata.v2._context import ZarrV2Context  # noqa: TC001
from zarr_metadata.v2._declaration_json import ZarrV2DataTypeMetadata
from zarr_metadata.v2.array import (
    ZARR_V2_ARRAY_DEFAULT_DIMENSION_SEPARATOR,
    ZARR_V2_ARRAY_METADATA_STORE_KEY,
    ZarrV2ArrayDimensionSeparator,
    ZarrV2ArrayMetadataJSON,
    ZarrV2ArrayOrder,
)
from zarr_metadata.v2.attributes import ZARR_V2_ATTRIBUTES_STORE_KEY
from zarr_metadata.v2.codec import ZarrV2CodecMetadata
from zarr_metadata.v2.definition import (
    CORE_V2_CONTEXT,
    ZarrV2CodecDefinition,
    ZarrV2DataTypeDefinition,
)
from zarr_metadata.v2.group import ZARR_V2_GROUP_METADATA_STORE_KEY

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from zarr_metadata._typed_json import Loc
    from zarr_metadata.definition._scope import Claims
    from zarr_metadata.v2.array import ZarrV2ArrayMetadataStoreKey
    from zarr_metadata.v2.attributes import ZarrV2AttributesStoreKey


_ARRAY_METADATA_STANDARD_KEYS_V2: Final[frozenset[str]] = frozenset(
    typeddict_keys(ZarrV2ArrayMetadataJSON).members
)
"""The members the spec defines in a v2 array document, as the model merges it, with `attributes` from `.zattrs`: these are never given in `extra_fields`."""


def _is_canonical_dtype_v2(value: object) -> bool:
    """Whether a validated v2 dtype uses the tuple-backed public representation."""
    if isinstance(value, str):
        return True
    if not is_tuple(value):
        return False
    for record in value:
        if not is_tuple(record):
            return False
        fields = record
        if not _is_canonical_dtype_v2(fields[1]):
            return False
        if len(fields) == 3 and not isinstance(fields[2], tuple):
            return False
    return True


@dataclass(frozen=True, slots=True)
class ArrayMembersV2:
    """The members that hold no declaration in a v2 array document that a read found no problems with, refined as the model holds them."""

    shape: tuple[int, ...]
    chunks: tuple[int, ...]
    fill_value: JSONValue
    order: ZarrV2ArrayOrder
    dimension_separator: ZarrV2ArrayDimensionSeparator
    attributes: Mapping[str, JSONValue] | UNSET
    extra_fields: dict[str, JSONValue]
    document: dict[str, JSONValue]
    """The refined document that the model holds: each member as the read refined it, in the order the document writes them."""


@dataclass(frozen=True, slots=True)
class ZarrV2ArrayMetadataReading:
    """A v2 array document as a scope read it, whatever it holds: its dtype, compressor and filters, every problem the read found, and the model when there are no problems.

    A declaration the document does not hold is `UNSET`, and so is a
    `compressor` that is neither an object nor `null`, or a `filters`
    that is neither an array nor `null`, which holds no codec to read. A
    `compressor` or `filters` written as `null` is None. Each problem and
    each declaration is located in what was read: the document, or the
    files of a node that `read_node_metadata_v2` reads, where `at` is
    `(".zarray",)`.
    """

    dtype: ResolvedDeclaration[ZarrV2DataTypeDefinition[Any]] | UNSET = UNSET
    """The dtype, as the scope read it."""
    compressor: ResolvedDeclaration[ZarrV2CodecDefinition[Any]] | UNSET | None = UNSET
    """The compressor, as the scope read it; None when written as `null`."""
    filters: tuple[ResolvedDeclaration[ZarrV2CodecDefinition[Any]], ...] | UNSET | None = UNSET
    """The filters, each as the scope read it; None when written as `null`."""
    problems: tuple[ValidationProblem, ...] = ()
    """Every reason the read found that the document is not valid. The members are compared only once each has its type (`compare_members_v2`), so fixing a problem here can show another."""
    metadata: ZarrV2ArrayMetadata | None = None
    """The document's model, which holds these declarations, when there is no problem; None otherwise."""
    at: Loc = ()
    """Where the document's declarations are in what was read: `()` for a document read alone, `(".zarray",)` for the files of a node. A model's own reading is of its merged document, at `()`."""

    def __reduce__(self) -> str | tuple[object, ...]:
        # Same as the v3 reading: pickle through the model, when there is one.
        if self.metadata is not None:
            return (_reading_at, (self.metadata, self.at))
        return object.__reduce__(self)

    def declarations(self) -> Iterator[tuple[Loc, ResolvedDeclaration[Any]]]:
        """Each declaration in the document, as the scope read it, with its location under `at`: the dtype, followed by a struct's record types, then the compressor, then each filter at its index."""
        if self.dtype is not UNSET:
            yield from declarations_of(self.dtype, (*self.at, "dtype"))
        if self.compressor is not UNSET and self.compressor is not None:
            yield from declarations_of(self.compressor, (*self.at, "compressor"))
        if self.filters is not UNSET and self.filters is not None:
            for index, entry in enumerate(self.filters):
                yield from declarations_of(entry, (*self.at, "filters", index))


def _reading_at(model: ZarrV2ArrayMetadata, at: Loc) -> ZarrV2ArrayMetadataReading:
    """The reading that `model` holds, with its declarations at `at`. Unpickling a reading that held a model rebuilds it with this function."""
    return dataclasses.replace(cast("ZarrV2ArrayMetadataReading", reading_of(model)), at=at)


def read_array_v2(
    value: object, context: ZarrV2Context
) -> tuple[ZarrV2ArrayMetadataReading, ArrayMembersV2 | None]:
    """Read `value`, a v2 array document, once in `context`, without building its model. Return the reading and the other members, refined; the members are None when the document has a problem.

    `dtype`, `compressor` and `filters` are read in `context`. A dtype or
    codec that the scope refuses is a problem. One that the scope does
    not claim is not a problem. `compressor` and `filters` are required
    keys that may be `None`. The problems are located in the document.
    """
    if not is_object(value):
        return ZarrV2ArrayMetadataReading(problems=not_an_object(value)), None
    # The document is read in two steps, as a v3 document is. First its
    # TypedDict types each member, as its annotation says: the one
    # statement of what a member holds. Then what the annotations cannot
    # say is checked on the typed members: each declaration as the scope
    # reads it, and each member against the others.
    #
    # Unlike the group document ("Other keys MUST NOT be present",
    # https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v2/v2.0.rst#L313), the v2 array document is open: other keys "SHOULD NOT be
    # present within the metadata object and SHOULD be ignored by
    # implementations" (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v2/v2.0.rst#L91-L92), and its TypedDict says so, so a member it
    # does not declare is not a problem just for being there.
    typed = typed_document(value, ZarrV2ArrayMetadataJSON, ())
    problems: list[ValidationProblem] = list(typed.problems)
    extra_fields, found = read_extra_fields_v2(typed.extension_fields)
    problems.extend(found)
    # A typestr is read by its family's definition, a list of field records
    # as a struct, and a codec by the definition that claims its id.
    read, listed, found = read_declarations(typed, context, ())
    problems.extend(found)
    document = typed.document
    if document is not None:
        problems.extend(compare_members_v2(document, read["dtype"]))
    reading = ZarrV2ArrayMetadataReading(
        dtype=read.get("dtype", UNSET),
        compressor=_compressor_read(typed.members, read),
        filters=_filters_read(typed.members, listed),
        problems=with_input(problems, value),
    )
    if document is None or len(problems) != 0:
        return reading, None
    return reading, ArrayMembersV2(
        shape=document["shape"],
        chunks=document["chunks"],
        fill_value=document["fill_value"],
        order=document["order"],
        dimension_separator=document.get(
            "dimension_separator", ZARR_V2_ARRAY_DEFAULT_DIMENSION_SEPARATOR
        ),
        attributes=document.get("attributes", UNSET),
        extra_fields=extra_fields,
        document=refined_document(value, document, extra_fields),
    )


def compare_members_v2(
    document: ZarrV2ArrayMetadataJSON, dtype: ResolvedDeclaration[ZarrV2DataTypeDefinition[Any]]
) -> list[ValidationProblem]:
    """Check each member of `document`, a typed v2 array document, against the member it depends on. Return the problems found.

    `dtype` is the document's `dtype` as a scope read it. These checks
    compare one member with another, so they take the document as its
    TypedDict: every required member is there, with its type.
    `read_array_v2` runs them only for a document that is one
    (`TypedDocument.document` says exactly when), so a member that is
    missing or is not what its annotation says is reported on its own,
    and never blamed on, or for, another member. A dtype with a problem
    of its own does not stop them: it is compared as the scope read it,
    and a dtype that is refused or unclaimed says nothing about the fill
    value.

    The problems come in this order: those of `chunks`, then the fill
    value's.
    """
    problems: list[ValidationProblem] = []
    # "A list of integers defining the length of each dimension of a chunk
    # of the array" (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v2/v2.0.rst#L59-L60):
    # a chunk has the array's dimensions, so one length for each.
    if len(document["chunks"]) != len(document["shape"]):
        problems.append(
            ValidationProblem(
                ("chunks",), "expected the same number of dimensions as shape", "invalid_value"
            )
        )
    # The fill value is checked against the dtype the scope read. If nothing
    # in scope claims the dtype, the fill value is not checked.
    problems.extend(fill_value_problems(dtype, document["fill_value"], ("fill_value",)))
    return problems


def read_extra_fields_v2(
    fields: Mapping[str, object],
) -> tuple[dict[str, JSONValue], tuple[ValidationProblem, ...]]:
    """Read each of `fields`, the members of a v2 array document that its TypedDict does not declare, as written (`TypedDocument.extension_fields`). Return each member that is JSON, refined, and every problem, located in the document.

    A v2 document has no extension fields for a scope to read: a reader
    ignores a member the spec does not define ("SHOULD be ignored by
    implementations",
    https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v2/v2.0.rst#L91-L92).
    Ignored does not mean unchecked. The array metadata "is encoded
    using JSON"
    (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v2/v2.0.rst#L48),
    so each of its members is JSON, as the TypedDict's `extra_items`
    says.
    """
    values: dict[str, JSONValue] = {}
    problems: list[ValidationProblem] = []
    for key, value in fields.items():
        refined, found = refine_json(value, (key,))
        if len(found) == 0:
            values[key] = refined
        problems.extend(found)
    return values, tuple(problems)


def _compressor_read(
    members: Mapping[str, object], read: Mapping[str, ResolvedDeclaration[Any]]
) -> ResolvedDeclaration[ZarrV2CodecDefinition[Any]] | UNSET | None:
    """The `compressor` of a reading: the codec as the scope read it, None when the document writes `null`, and `UNSET` when the document has no `compressor`, or one that is neither an object nor `null`.

    `members` holds each member of the document that has no problem of
    its type (`TypedDocument.members`), and `read` each declaration a
    member holds directly, as the scope read it. A `compressor` that
    typed is a codec or `null`, so one that holds no codec is `null`.
    """
    if "compressor" in read:
        return read["compressor"]
    return None if "compressor" in members else UNSET


def _filters_read(
    members: Mapping[str, object], listed: Mapping[str, Sequence[ResolvedDeclaration[Any]]]
) -> tuple[ResolvedDeclaration[ZarrV2CodecDefinition[Any]], ...] | UNSET | None:
    """The `filters` of a reading: each codec as the scope read it, None when the document writes `null`, and `UNSET` when the document has no `filters`, or one that is neither an array nor `null`, which holds no filters to read.

    `members` holds each member of the document that has no problem of
    its type (`TypedDocument.members`), and `listed` the declarations of
    each member that holds a list of them, as the scope read them. "A
    list of JSON objects providing codec configurations, or null"
    (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v2/v2.0.rst#L76-L79):
    an empty list is a list.
    """
    if "filters" not in members:
        return UNSET
    if members["filters"] is None:
        return None
    return tuple(listed.get("filters", ()))


NODE_FILES_V2: Final = (
    ZARR_V2_ARRAY_METADATA_STORE_KEY,
    ZARR_V2_GROUP_METADATA_STORE_KEY,
    ZARR_V2_ATTRIBUTES_STORE_KEY,
)
"""The files that describe a v2 node: `.zarray` or `.zgroup`, and `.zattrs`."""


def decoded_node_files_v2(
    mapping: Mapping[StoreKey, bytes], keys: tuple[str, ...] = NODE_FILES_V2
) -> tuple[dict[str, object], tuple[ValidationProblem, ...]]:
    """The JSON of each of `keys` that `mapping` holds, decoded from its bytes, and the problem of each one that is not bytes of JSON. A key that `mapping` does not hold is left out."""
    stored = cast("Mapping[str, bytes]", mapping)
    files: dict[str, object] = {}
    problems: list[ValidationProblem] = []
    for key in keys:
        if key not in stored:
            continue
        try:
            files[key] = load_store_json(mapping, key)
        except MetadataValidationError as error:
            problems.extend(error.problems)
    return files, tuple(problems)


def node_document_v2(
    files: Mapping[str, object], key: str, beside_attributes: ValidationProblem
) -> tuple[object, tuple[ValidationProblem, ...]]:
    """The merged v2 document of the node whose file is `key` in `files` (each file's decoded JSON, keyed by its name): the file's JSON, with the attributes at `.zattrs` when `files` holds it.

    `files` must hold `key`. Returns the document and the problems found
    in merging, located in `files`. A file that holds `attributes` itself
    gives `beside_attributes`, at the member in that file, since
    attributes belong in `.zattrs`, and the document without that member,
    so that its reader still reports every other problem. A file that is
    not an object is returned as it is, for the document's reader to
    report.
    """
    document = files[key]
    if not is_object(document):
        return document, ()
    problems: tuple[ValidationProblem, ...] = ()
    if "attributes" in document:
        problems = prefixed(key, with_input((beside_attributes,), document))
        document = {name: value for name, value in document.items() if name != "attributes"}
    if ZARR_V2_ATTRIBUTES_STORE_KEY not in files:
        return document, problems
    return {**document, "attributes": files[ZARR_V2_ATTRIBUTES_STORE_KEY]}, problems


def read_array_node_v2(
    files: Mapping[str, object], context: ZarrV2Context
) -> ZarrV2ArrayMetadataReading:
    """Read the v2 array node whose files are `files`, which hold its `.zarray`, as `read_node_metadata_v2` reads it: each problem and each declaration located in the file that holds it."""
    document, problems = node_document_v2(
        files, ZARR_V2_ARRAY_METADATA_STORE_KEY, ARRAY_FILE_ATTRIBUTES
    )
    reading = read_array_metadata_v2(document, context=context)
    problems = (*problems, *in_files(reading.problems, ZARR_V2_ARRAY_METADATA_STORE_KEY, files))
    return dataclasses.replace(
        reading,
        problems=problems,
        metadata=reading.metadata if len(problems) == 0 else None,
        at=(ZARR_V2_ARRAY_METADATA_STORE_KEY,),
    )


def missing_store_key(key: str) -> MetadataValidationError:
    """The error of a `from_key_value` whose mapping does not hold `key`, the node's own file."""
    return MetadataValidationError((ValidationProblem((key,), "missing store key", "missing_key"),))


def in_files(
    problems: Sequence[ValidationProblem], key: str, files: Mapping[str, object]
) -> tuple[ValidationProblem, ...]:
    """`problems`, located in the merged document of a v2 node whose files are `files`, each located in the file that holds it: a problem in the attributes in `.zattrs`, when `files` holds one, and any other in `key`, the node's `.zarray` or `.zgroup`. The keys of `files` may be the entries of a `.zmetadata`, such as `a/.zarray`."""
    path, slash, _ = key.rpartition("/")
    attributes_key = f"{path}{slash}{ZARR_V2_ATTRIBUTES_STORE_KEY}"
    placed: list[ValidationProblem] = []
    for found in problems:
        if attributes_key in files and found.loc[:1] == ("attributes",):
            placed.append(dataclasses.replace(found, loc=(attributes_key, *found.loc[1:])))
        else:
            placed.append(dataclasses.replace(found, loc=(key, *found.loc)))
    return tuple(placed)


ARRAY_FILE_ATTRIBUTES: Final = ValidationProblem(
    ("attributes",),
    f"unexpected key 'attributes' in {ZARR_V2_ARRAY_METADATA_STORE_KEY}: an array's attributes "
    f"belong in {ZARR_V2_ATTRIBUTES_STORE_KEY}",
    "invalid_value",
)
"""The problem of a `.zarray` that holds `attributes`, which belong in `.zattrs`. A `.zarray` may hold members the spec does not define, so the key is not unknown, but this one is taken by the attributes."""


def read_array_metadata_v2(
    value: object, *, context: ZarrV2Context | None = None
) -> ZarrV2ArrayMetadataReading:
    """Read `value`, a v2 array document, in `context` (`CORE_V2_CONTEXT` when none is given), whatever it holds.

    The result holds everything the read finds: the dtype, the compressor
    and each filter as the scope read them (an `AcceptedDeclaration` read by
    the definition that claims the typestr or id, an `UnclaimedDeclaration`, or
    a `RefusedDeclaration`), every problem, and, when there are no problems,
    the document's model. A dtype or codec that the scope refuses is a
    problem. One that the scope does not claim is not a problem.
    Once each member has its type, `fill_value` is checked against the
    dtype the scope read, and `chunks` against `shape`
    (`compare_members_v2`).
    """
    context = scoped(context, CORE_V2_CONTEXT)
    reading, members = read_array_v2(value, context)
    if members is None:
        return reading
    model = ZarrV2ArrayMetadata._of(members.document, context, reading, members)  # pyright: ignore[reportPrivateUsage]
    return model.reading


class ZarrV2ArrayMetadataUpdate(TypedDict, total=False, closed=True):
    """The members `ZarrV2ArrayMetadata.replace` takes: each in the form a document writes it, or `UNSET` to remove a member that a document may omit.

    The members a document may omit are `attributes` (meaning no
    `.zattrs`), `dimension_separator` (read as `"."`), and any member the
    spec does not define. Those go in `extra_fields`, by key: each one
    given is set, or removed when given as `UNSET`, and the others are
    kept. A member is given by its own name only when the spec defines it,
    so a misspelled name is refused.
    """

    shape: tuple[int, ...]
    """The `shape` member: the length of each dimension."""
    dtype: ZarrV2DataTypeMetadata
    """The `dtype` member: a NumPy typestr, or a list of field records for a structured data type."""
    chunks: tuple[int, ...]
    """The `chunks` member: the length of each chunk along each dimension, one for each dimension of `shape`."""
    fill_value: JSONValue
    """The `fill_value` member: the value of an element in a chunk that was never written, or `None` for none."""
    order: ZarrV2ArrayOrder
    """The `order` member: the layout of elements within each chunk, `"C"` or `"F"`."""
    compressor: ZarrV2CodecMetadata | None
    """The `compressor` member: the configuration of the codec that compresses each chunk, or `None` for none."""
    filters: tuple[ZarrV2CodecMetadata, ...] | None
    """The `filters` member: the configuration of each codec applied to each chunk before the compressor, in order, or `None` for none."""
    dimension_separator: ZarrV2ArrayDimensionSeparator | UNSET
    """The `dimension_separator` member: the separator between a chunk's grid coordinates in its key, `"."` or `"/"`.

    `UNSET` removes it, which means `"."`.
    """
    attributes: Mapping[str, JSONValue] | UNSET
    """The `attributes` member: user attributes, which a store holds in `.zattrs`.

    `UNSET` removes it, so the array has no `.zattrs`.
    """
    extra_fields: Mapping[str, JSONValue | UNSET]
    """The members the spec does not define, by key: each one given is set, or removed when its value is `UNSET`, and any other is kept.

    A key the spec defines, or that `replace` takes by name, raises `TypeError`.
    """


class ZarrV2ArrayMetadata(Keyed):
    """A v2 array document, and the scope it was read in.

    Like the v3 models, this model is a pair. `to_json` returns the merged
    document (the `.zarray` members, plus `attributes` when a `.zattrs`
    holds them) as written, refined. A `.zarray` that omits
    `dimension_separator` means `"."` by the v2 convention
    (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v2/v2.0.rst#L81-L86):
    the `dimension_separator` property returns `"."`, and the model compares
    equal to one whose document writes `"."`, but `to_json` writes the
    document without the key. `dtype`, `compressor` and
    each filter are views of the reading: an `AcceptedDeclaration` read by the
    definition in scope that claims the typestr or id, or an
    `UnclaimedDeclaration`. `attributes` is empty when no `.zattrs` exists, as
    in a v3 model. The document still tells the two apart: `to_json` and
    `to_key_value` write `attributes` and `.zattrs` only when a `.zattrs`
    exists, even an empty one. A member the spec does not define is kept
    in `extra_fields`. A model is only built by reading:
    the constructor reads `document` in `context` and raises
    `MetadataValidationError` with every problem, so no model is invalid.
    Two models are equal when their documents mean the same thing in
    their scopes, as the model key defines. `replace` reads new members
    in the model's own scope. `with_context` and `refined_in` read the
    document in another scope. A model pickles as its pair.
    """

    __slots__ = ("_context", "_document", "_members", "_reading", "_shown")

    zarr_format: Final[Literal[2]] = 2  # noqa: PYI064 - a bare Final does not narrow a union of models
    """The Zarr format version, `2`. A class constant: comparing it narrows a union of models."""
    node_type: Final[Literal["array"]] = "array"  # noqa: PYI064 - as above
    """The kind of node, `"array"`. A class constant: comparing it narrows a union of models.

    A v2 document does not write this member: its `.zarray` key says the node is an array.
    """

    def __init__(self, document: object, context: ZarrV2Context | None = None) -> None:
        context = scoped(context, CORE_V2_CONTEXT)
        reading, members = read_array_v2(document, context)
        if members is None:
            raise MetadataValidationError(reading.problems)
        self._adopt(members.document, context, reading, members)

    @classmethod
    def _of(
        cls,
        document: dict[str, JSONValue],
        context: ZarrV2Context,
        reading: ZarrV2ArrayMetadataReading,
        members: ArrayMembersV2,
    ) -> ZarrV2ArrayMetadata:
        """Build a model of a document that a read found no problems with, holding that reading, without reading it again. The readers in this package build models through this method; pyright reports these calls as private use."""
        model = object.__new__(cls)
        model._adopt(document, context, reading, members)
        return model

    def _adopt(
        self,
        document: dict[str, JSONValue],
        context: ZarrV2Context,
        reading: ZarrV2ArrayMetadataReading,
        members: ArrayMembersV2,
    ) -> None:
        self._document = document
        self._context = context
        self._reading = dataclasses.replace(reading, metadata=self)
        self._members = members
        # The members the model exposes, read-only at every level.
        self._shown = (
            frozen(members.fill_value),
            frozen({} if members.attributes is UNSET else members.attributes),
            frozen(members.extra_fields),
        )

    # --- the pair ---------------------------------------------------------

    @property
    def context(self) -> ZarrV2Context:
        """The scope the document was read in. `replace` reads new members in this scope."""
        return self._context

    @property
    def reading(self) -> ZarrV2ArrayMetadataReading:
        """The document as the scope read it: the dtype, the compressor, and each filter."""
        return self._reading

    def to_json(self) -> ZarrV2ArrayMetadataJSON:
        """The merged document as written, refined. The result shares no objects with the model. Each JSON array is a tuple, as the package's JSON types spell an array, and each object a new `dict`: `json.dumps` writes the result, but it does not compare equal to what `json.loads` returns. To compare a model with a document, compare models: `from_json(document) == model`.

        `attributes` is included when set, even empty. This is not the
        on-disk `.zarray`, which excludes them: `to_key_value` splits the
        document as a store holds it
        (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v2/v2.0.rst#L323-L330).
        """
        return cast("ZarrV2ArrayMetadataJSON", copied(self._document))

    def to_key_value(
        self, writer: JSONWriterLike = DEFAULT_JSON_WRITER
    ) -> Mapping[ZarrV2ArrayMetadataStoreKey | ZarrV2AttributesStoreKey, bytes]:
        """The document as a store holds it, spelled by `writer`, a `JSONWriter` or a mapping of its settings: `.zarray` without the attributes, and `.zattrs` with the attributes when they are set, even if empty."""
        writes = JSONWriter.from_dict(writer)
        zarray = {key: value for key, value in self._document.items() if key != "attributes"}
        out: dict[ZarrV2ArrayMetadataStoreKey | ZarrV2AttributesStoreKey, bytes] = {
            ZARR_V2_ARRAY_METADATA_STORE_KEY: writes.encode(zarray)
        }
        if "attributes" in self._document:
            out[ZARR_V2_ATTRIBUTES_STORE_KEY] = writes.encode(self._document["attributes"])
        return out

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self._document!r}, context={self._context!r})"

    def _canonical_document(self) -> Mapping[str, JSONValue]:
        """The document in its simplest equivalent spelling. This is the one place that decides what a v2 array document means: the model's key is this document as JSON text."""
        compressor, filters = self.compressor, self.filters
        spelled: dict[str, JSONValue] = {
            "dtype": simplest(self.dtype),
            "fill_value": spelled_canonically(self.dtype, self._members.fill_value),
            "compressor": None if compressor is None else simplest(compressor),
            "filters": None if filters is None else tuple(simplest(entry) for entry in filters),
        }
        return canonical_members(
            self._document,
            spelled,
            empty=("attributes",),
            defaults={"dimension_separator": ZARR_V2_ARRAY_DEFAULT_DIMENSION_SEPARATOR},
        )

    def _claims(self) -> Claims:
        """The claims the scope made for each name the document uses."""
        return claims_of(self._reading.declarations())

    def __reduce__(self) -> tuple[type[ZarrV2ArrayMetadata], tuple[object, ZarrV2Context]]:
        return type(self), (self._document, self._context)

    # --- typed views ------------------------------------------------------

    @property
    def shape(self) -> tuple[int, ...]:
        """The array's shape."""
        return self._members.shape

    @property
    def chunks(self) -> tuple[int, ...]:
        """The shape of each chunk."""
        return self._members.chunks

    @property
    def fill_value(self) -> JSONValue:
        """The fill value as written, refined; read-only at every level."""
        return self._shown[0]

    @property
    def order(self) -> ZarrV2ArrayOrder:
        """The in-chunk layout, `"C"` or `"F"`."""
        return self._members.order

    @property
    def dimension_separator(self) -> ZarrV2ArrayDimensionSeparator:
        """The separator between chunk indices in a chunk key: `"."` when the document writes none."""
        return self._members.dimension_separator

    @property
    def unclaimed_declarations(self) -> dict[Loc, UnclaimedDeclaration]:
        """Every declaration nothing in scope claims, its dtype or a codec, located as `reading.declarations()` locates it: at its place in the document, where a struct dtype's field types are at their record and position, as their problems are.

        This answers whether a reader can open the array: a reader cannot
        decode data with a dtype or a codec it does not understand, and the
        scope is what the reader understands. The model only reports these
        declarations; refusing to open is up to the reader.
        """
        return unclaimed_declarations_of(self._reading.declarations(), ())

    @property
    def attributes(self) -> Mapping[str, JSONValue]:
        """The user attributes a `.zattrs` holds, read-only at every level; empty when there is no `.zattrs`."""
        return self._shown[1]

    @property
    def extra_fields(self) -> Mapping[str, JSONValue]:
        """Every member the spec does not define, as written, read-only at every level."""
        return self._shown[2]

    @property
    def dtype(self) -> AcceptedDeclaration[ZarrV2DataTypeDefinition[Any]] | UnclaimedDeclaration:
        """The dtype as the scope read it: read by its family's definition, or unclaimed."""
        return held(self._reading.dtype)

    @property
    def compressor(
        self,
    ) -> AcceptedDeclaration[ZarrV2CodecDefinition[Any]] | UnclaimedDeclaration | None:
        """The compressor as the scope read it; None when written as `null`."""
        compressor = self._reading.compressor
        return None if compressor is None else held(compressor)

    @property
    def filters(
        self,
    ) -> tuple[AcceptedDeclaration[ZarrV2CodecDefinition[Any]] | UnclaimedDeclaration, ...] | None:
        """The filters, each as the scope read it; None when written as `null`."""
        filters = self._reading.filters
        if filters is None:
            return None
        if filters is UNSET:
            msg = "expected filters a read found nothing wrong with, got UNSET"
            raise TypeError(msg)
        return tuple(held(entry) for entry in filters)

    # --- changing ---------------------------------------------------------

    def replace(self, **members: Unpack[ZarrV2ArrayMetadataUpdate]) -> ZarrV2ArrayMetadata:
        """Return this model with `members` (as JSON) replacing the document's members, read in this model's own scope. A member set to `UNSET` is removed.

        Raises `MetadataValidationError` when the resulting document has a
        problem. So members that depend on each other must be passed
        together, for example a `dtype` with a fill value of that dtype.
        """
        changes = member_changes(
            members, ZarrV2ArrayMetadataUpdate, _ARRAY_METADATA_STANDARD_KEYS_V2
        )
        document: dict[str, object] = {**self._document, **changes}
        for key, value in changes.items():
            if value is UNSET:
                del document[key]
        return type(self)(document, context=self._context)

    def __replace__(self, /, **members: Unpack[ZarrV2ArrayMetadataUpdate]) -> ZarrV2ArrayMetadata:
        """Return `self.replace(**members)`, which `copy.replace(model, **members)` (Python 3.13) calls. It calls `replace` rather than being it, so a subclass that overrides `replace` changes what `copy.replace` does too."""
        return self.replace(**members)

    def canonicalize(self) -> ZarrV2ArrayMetadata:
        """Return this model with its document in its simplest equivalent spelling, read in this model's own scope.

        The result equals this model. Every model equal to this one, in
        this scope, gives the same document: `to_json` of each result is
        the same JSON, apart from the order of the members of an object,
        which `to_key_value` sorts with `JSONWriter(sort_keys=True)`. So
        the bytes that writer writes are the same for equal models, and
        are a key for what the document means.

        The dtype, the compressor and each filter are written as
        `canonical_of` writes them, and the fill value as
        `canonical_fill_value` writes it for the dtype. A
        `dimension_separator` of `"."` is left out, and so are empty
        `attributes`, because a document without them means the same.
        Everything else is kept as written: `shape`, `chunks`, `order`,
        the attributes, and whatever nothing in scope claims.
        """
        return type(self)(self._normal_form, context=self._context)

    def with_context(self, context: ZarrV2Context | None = None) -> ZarrV2ArrayMetadata:
        """Return this document read in `context`, whatever that changes: a gain, a loss, or a conflict.

        Raises `MetadataValidationError` when the document has a problem
        in `context`. The existing reading is reused when `context` reads
        every claim identically.
        """
        context = scoped(context, CORE_V2_CONTEXT)
        if disagreements(context, self._model_claims).agrees:
            return self._carried_to(self._of(self._document, context, self._reading, self._members))
        return type(self)(self._document, context=context)

    def refined_in(self, context: ZarrV2Context | None = None) -> ZarrV2ArrayMetadata:
        """Return this document read in `context`. `context` may claim names this scope left unclaimed, but must not contradict any claim.

        Raises `ScopeConflictError` when `context` reads a typestr or id
        with a different definition, or with no definition, where this
        scope read it with one. The error names each one and its location
        in the document. Raises `MetadataValidationError` when a definition
        that `context` claims rejects what was written.
        """
        context = scoped(context, CORE_V2_CONTEXT)
        found = disagreements(context, self._model_claims)
        if len(found.conflicts) != 0:
            raise ScopeConflictError(
                located_conflicts(self._reading.declarations(), found.conflicts)
            )
        return self.with_context(context)

    def refines(self, other: ZarrV2ArrayMetadata) -> bool:
        """Whether this model holds everything `other` holds: its scope read every name that `other`'s scope read, with the same definition, and `other`'s document, read in this model's scope, is this model. So the fill value is compared in the spelling of this model's dtype. If `other`'s document has a problem in this scope, as when this model's dtype rejects its fill value, this is not a refinement. False when `other` is not a v2 array."""
        return self._refines(other, lambda: other.with_context(self._context))

    # --- constructors -----------------------------------------------------

    @classmethod
    def create_default(
        cls, *, context: ZarrV2Context | None = None, **overrides: Unpack[ZarrV2ArrayMetadataUpdate]
    ) -> ZarrV2ArrayMetadata:
        """Return a scalar `|u1` array, with any document members in `overrides` applied, read in `context`. `overrides` takes what `replace` takes, including `UNSET` to drop a member.

        A member that depends on another is derived from it when that
        member is given and it is not:

        - `chunks`, from `shape`: one chunk covering the array, with a
          length of 1 for a dimension of length 0, as for a v3 regular
          grid. One chunk is the simplest that fits, not a recommendation:
          a large array wants smaller chunks.
        - `fill_value`, from `dtype`: the dtype's default, from its
          `fill_value_default`, such as `0`, `false` or `""`, and `null`,
          which means no fill value, for a dtype that has none (such as
          `|O`) or that nothing in `context` claims.

        A member given with a problem derives nothing, so the members
        derived from it keep their defaults, and the problem is the only
        one reported.

        Raises `MetadataValidationError` when the resulting document has a
        problem, with a note naming each member that was not given and
        its value. So `chunks` given without `shape` must have no
        dimensions, as the default shape has none.
        """
        context = scoped(context, CORE_V2_CONTEXT)
        given = member_changes(
            overrides, ZarrV2ArrayMetadataUpdate, _ARRAY_METADATA_STANDARD_KEYS_V2
        )
        return created(
            cls,
            context,
            fixed={"zarr_format": 2},
            defaults=_DEFAULT_MEMBERS,
            derived=_DERIVED_MEMBERS,
            given=given,
        )

    @classmethod
    def from_json(
        cls, data: object, *, context: ZarrV2Context | None = None
    ) -> ZarrV2ArrayMetadata:
        """Return the model of `data`, a v2 array document with its attributes under `attributes`, read in `context`.

        Raises `MetadataValidationError` with every problem the read finds.
        `read_array_metadata_v2` returns the reading this model is built
        from, and the problems of a document that has any.
        """
        return cls(data, context=context)

    @classmethod
    def from_key_value(
        cls, mapping: Mapping[StoreKey, bytes], *, context: ZarrV2Context | None = None
    ) -> ZarrV2ArrayMetadata:
        """Return the model of the array at `.zarray` in `mapping`, with the attributes at `.zattrs` when that key exists, read in `context`.

        Raises `MetadataValidationError` when `.zarray` is missing, bytes
        are not JSON, `.zarray` holds `attributes`, or the document is not
        valid, with every problem the read finds. Raises `TypeError` for a
        scope of another format before any bytes are decoded.
        """
        context = scoped(context, CORE_V2_CONTEXT)
        files, problems = decoded_node_files_v2(
            mapping, (ZARR_V2_ARRAY_METADATA_STORE_KEY, ZARR_V2_ATTRIBUTES_STORE_KEY)
        )
        if len(problems) != 0:
            raise MetadataValidationError(problems)
        if ZARR_V2_ARRAY_METADATA_STORE_KEY not in files:
            raise missing_store_key(ZARR_V2_ARRAY_METADATA_STORE_KEY)
        reading = read_array_node_v2(files, context)
        if reading.metadata is None:
            raise MetadataValidationError(reading.problems)
        return reading.metadata


_DEFAULT_MEMBERS: Final[Mapping[str, object]] = MappingProxyType(
    {
        "shape": (),
        "chunks": (),
        "dtype": "|u1",
        "fill_value": 0,
        "order": "C",
        "compressor": None,
        "filters": None,
        "dimension_separator": ZARR_V2_ARRAY_DEFAULT_DIMENSION_SEPARATOR,
    }
)
"""The document of `ZarrV2ArrayMetadata.create_default` given nothing: a scalar `|u1` array, without its `zarr_format`."""


def _derived_chunks(document: Mapping[str, object], context: ZarrV2Context) -> object:
    """One chunk covering an array of the document's `shape`, with a length of 1 for a dimension of length 0. The chunks as they are when the shape has a problem, which the read reports."""
    lengths, _ = dimension_lengths(document, "shape")
    if lengths is None:
        return document["chunks"]
    return tuple(max(length, 1) for length in lengths)


def _derived_fill_value(document: Mapping[str, object], context: ZarrV2Context) -> object:
    """The default fill value of the document's `dtype` in `context`, and `null` (no fill value) when it has none or nothing in scope claims it. The fill value as it is when the dtype has a problem, which the read reports."""
    dtype, problems = resolve(document["dtype"], ZarrV2DataTypeDefinition, context)
    if len(problems) != 0:
        return document["fill_value"]
    found = default_fill_value(dtype)
    return None if found is UNSET else found


_DERIVED_MEMBERS: Final[tuple[Derived[ZarrV2Context], ...]] = (
    Derived("chunks", "shape", _derived_chunks),
    Derived("fill_value", "dtype", _derived_fill_value),
)
"""The members of `ZarrV2ArrayMetadata.create_default` derived from a member given."""
