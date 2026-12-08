"""Optional pydantic (v2) integration: field types over the core models.

Importing this module requires pydantic; the core package deliberately does
not depend on it, so this module is never imported by `zarr_metadata` itself.

Each exported name is an `Annotated` field type over the corresponding core
model class — the instances ARE the core classes, so values interoperate
freely with non-pydantic code (equality, isinstance, nesting). Validation
delegates to the library: a raw document routes through `from_json` (the
single source of truth for validation and normalization, so pydantic's
field-level coercion can never bypass it). A field type reads the declarations
of its document in the scope given by pydantic's validation context
(pydantic passes this context to every validator). The scope is chosen
as follows:

- If the context is a `Context`, every field type of that format reads
  in it. A field type of the other format raises `TypeError`.
- If the context is a mapping, the v3 field types read in its
  `"zarr_metadata_context"` item and the v2 field types read in its
  `"zarr_metadata_context_v2"` item. This lets a model with fields of
  both formats give a scope for each format.
- If no scope is given for a format, its field types read in the default
  scope for that format, `CORE_AND_EXTENSIONS_CONTEXT` or `CORE_V2_CONTEXT`.

A mapping key that starts like these keys but is not one of them raises
`TypeError`, so a misspelled key is not read as no scope. To fix a field's
scope whatever the validation context holds, annotate the model class
with `InScope`: `Annotated[ZarrV3ArrayMetadata, InScope(CONTEXT)]`.

For example:

```python
TypeAdapter(zmp.ZarrV3ArrayMetadataField).validate_python(document, context=CONTEXT)
ArrayManifest.model_validate(data, context={"zarr_metadata_context": CONTEXT})
Mixed.model_validate(data, context={"zarr_metadata_context": V3, "zarr_metadata_context_v2": V2})
```

An existing model instance passes through unchanged when no scope is
given. When one is, the instance is read again in it with `refined_in`, so
an instance that scope reads differently is refused. Serialization writes
what `to_json` returns, and pydantic writes it by the document type of
the field's own scope. A value read in another scope, one the validation
context gave or an instance passed through, can hold a member that type
does not describe, and pydantic then writes the member by the field's
type: it can leave out a key, or warn. Bind a field to the scope its
values are read in with `InScope`, which writes by that scope's type. A failed parse
raises a pydantic `ValidationError` with one line error per problem, in
the same format pydantic uses for its own errors. Each line error has the
problem's `kind` as its `type`, the problem's `loc` under the field's
`loc`, the `input` found there, and the problem's `ctx`. If the message
contains a ctx placeholder, the message is passed in the ctx as
`message`. Annotate a field with these types, or with a core class and
`InScope`, not with a bare core class, because pydantic cannot build a
schema for the core classes.

A number in a document may be `NaN`, `Infinity` or `-Infinity` (except
as a float fill value), which the models read and write as zarr-python
does. Pydantic writes JSON by its own rules, and by default writes such a
number as `null`, which changes the document, and which a member typed as
a number refuses when it is read back. To keep these
numbers, a `BaseModel` with one of these fields needs
`ser_json_inf_nan="constants"` in its `model_config`. A `TypeAdapter`
over a field type takes no `config`, so write its value with the model's
`to_key_value` instead.

Pydantic's own JSON code paths limit nesting to less than the 256 levels
the readers support: `validate_json` rejects a document nested about 200
levels deep, and `dump_json` rejects one nested about 255 levels deep,
each with its own error. For a document that deep, call
`validate_python` on the parsed JSON, and write it with the model's
`to_key_value`.

Usage:

```python
import zarr_metadata.pydantic as zmp

class ArrayManifest(BaseModel):
    path: str
    metadata: zmp.ZarrV3ArrayMetadataField
```

Static type checkers see each field type as its core model class, so
`manifest.metadata` is a `zarr_metadata.model.ZarrV3ArrayMetadata`.

pydantic writes a field's JSON Schema from the public TypedDict of its
document, such as `ZarrV3ArrayMetadataJSON`, the type the package's
readers check a node document by. A v3 field also holds each extra
field its scope claims with the package's configuration,
`ZarrV3ConsolidatedMetadataEnvelopeJSON`, as `CORE_CONTEXT` and
`CORE_AND_EXTENSIONS_CONTEXT` claim a group's `consolidated_metadata`,
whatever key the scope claims it under. An extra field that a
scope claims with a configuration of the user's own is not typed in the
schema: it is any JSON value there, as a member no definition claims is.
The schema is of the field's own scope, `InScope`'s or the default,
whatever scope the validation context gives. An entry of a v2 `.zmetadata` document's
`metadata` is any JSON value in the schema, as it is to the reader, which
keeps an entry that names no node's file. The schema does not hold the
configuration of each definition in scope, because pydantic cannot embed
the schemas that `zarr_metadata.json_schema` writes. For those, use
`node_metadata_json_schema_v3`.
"""

from __future__ import annotations

import functools
import types
from collections.abc import Mapping
from dataclasses import dataclass
from typing import (
    TYPE_CHECKING,
    Annotated,
    Any,
    Final,
    Literal,
    LiteralString,
    Protocol,
    TypeGuard,
    TypeVar,
    Union,
    cast,
    get_args,
    get_origin,
)

from pydantic import (
    BeforeValidator,
    GetCoreSchemaHandler,
    InstanceOf,
    PlainSerializer,
    ValidationInfo,
)
from pydantic_core import (
    CoreSchema,
    InitErrorDetails,
    PydanticCustomError,
    ValidationError,
    core_schema,
)
from typing_extensions import TypedDict, is_typeddict

from zarr_metadata import model as _model
from zarr_metadata._common import JSONValue
from zarr_metadata._json import MetadataValidationError, ValidationProblem, is_object, value_at
from zarr_metadata._sentinel import UNSET
from zarr_metadata._typed_json import alias_value, is_alias, typeddict_keys
from zarr_metadata.definition._context import scoped
from zarr_metadata.definition._definition import Context
from zarr_metadata.definition._scope import ScopeConflictError
from zarr_metadata.v2.array import ZarrV2ArrayMetadataJSON
from zarr_metadata.v2.consolidated import ZarrV2ConsolidatedMetadataJSON
from zarr_metadata.v2.definition import CORE_V2_CONTEXT, ZarrV2Context
from zarr_metadata.v2.group import ZarrV2GroupMetadataJSON
from zarr_metadata.v3.array import ZarrV3ArrayMetadataJSON
from zarr_metadata.v3.consolidated import (
    ZarrV3ConsolidatedMetadataEnvelopeJSON,
    ZarrV3ConsolidatedMetadataJSON,
)
from zarr_metadata.v3.definition import CORE_AND_EXTENSIONS_CONTEXT, ZarrV3Context
from zarr_metadata.v3.group import ZarrV3GroupMetadataJSON

if TYPE_CHECKING:
    from collections.abc import Callable

    from zarr_metadata.v3.definition import ExtraFieldDefinition


class _Written(Protocol):
    """A model, which writes its document."""

    def to_json(self) -> object: ...


_M = TypeVar("_M", bound=_Written)


def _as_pydantic_raises(cls: type[_M], value: object, read: Callable[[], _M]) -> _M:
    """Return the result of `read` for `value`, or convert the `MetadataValidationError` it raises into a `pydantic_core.ValidationError`: one line error per problem, with the problem's kind as its type, at the problem's loc, with its input and ctx.

    For a missing key, the line error reports the object that lacks the
    key, as pydantic's own `missing` error does. For a problem with no
    `input` (because the value found was not JSON a reader can walk), the
    line error reports the value at the problem's loc.
    """
    try:
        return read()
    except MetadataValidationError as error:
        raise _validation_error(cls, error, value) from error


def _validation_error(
    cls: type[object], error: MetadataValidationError, value: object
) -> ValidationError:
    """The `pydantic_core.ValidationError` for `error`, raised while reading `value` as `cls`: one line error per problem, located in `value`."""
    line_errors = [_line_error(problem, value) for problem in error.problems]
    return ValidationError.from_exception_data(cls.__name__, line_errors)


def _line_error(problem: ValidationProblem, value: object) -> InitErrorDetails:
    """Convert `problem` to a `ValidationError` line error: the problem's kind as its type, at its loc, with its input and ctx, and its message as `msg`.

    pydantic treats a message as a template over its ctx. It replaces each
    `{key}` that the ctx holds, one key at a time in ctx order, and has no
    way to escape a placeholder. A problem message can contain such a
    placeholder, for example when it shows a document value written as
    `{expected}`. In that case the whole message is put in the ctx as
    `message`, as the last item, so no later key is substituted into it,
    and the template becomes `{message}`. This way `msg` is always the
    problem's message, whatever it contains. An existing ctx item named
    `message` is replaced.
    """
    template, ctx = problem.message, dict(problem.ctx)
    if any(f"{{{key}}}" in template for key in ctx):
        ctx.pop("message", None)
        template, ctx = "{message}", {**ctx, "message": problem.message}
    return InitErrorDetails(
        type=PydanticCustomError(problem.kind, cast("LiteralString", template), ctx),
        loc=problem.loc,
        input=_input_of(problem, value),
    )


def _input_of(problem: ValidationProblem, value: object) -> object:
    """The input a line error reports. This is the problem's `input` if it has one. For a missing key, it is the value in `value` at the parent loc, as pydantic's own `missing` error reports the object. For a problem whose value was not JSON a reader can walk (so the problem could not hold it), it is the value at the problem's loc. If nothing is found there either, it is `value` itself."""
    if problem.input is not UNSET:
        return problem.input
    if problem.kind == "missing_key":
        above = value_at(value, problem.loc[:-1]) if len(problem.loc) != 0 else UNSET
        return value if above is UNSET else above
    there = value_at(value, problem.loc)
    return value if there is UNSET else there


CONTEXT_KEY: Final = "zarr_metadata_context"
"""The key in a mapping validation context that holds the scope for the v3 field types."""
CONTEXT_KEY_V2: Final = "zarr_metadata_context_v2"
"""The key in a mapping validation context that holds the scope for the v2 field types."""


_Read_co = TypeVar("_Read_co", covariant=True)


_Context_contra = TypeVar("_Context_contra", bound=Context, contravariant=True)
_C = TypeVar("_C", bound=Context)


class _Reads(Protocol[_Read_co, _Context_contra]):
    def __call__(self, data: object, /, *, context: _Context_contra) -> _Read_co: ...


def _read_in_context(
    cls: type[_M], read: _Reads[_M, _C], refine: Callable[[_M, _C], _M], default: _C, key: str
) -> Callable[[object, ValidationInfo], _M]:
    """A validator that reads a value in the `Context` stored in the validation context under `key`, or in `default` if there is none. An instance of `cls` is read again in a scope the validation context gives, with `refine` (its `refined_in`), and passes through unchanged when none is given."""

    def coerce(value: object, info: ValidationInfo) -> _M:
        given = _context_of(info.context, default, key)
        if isinstance(value, cls):
            return value if given is None else _refined(cls, value, refine, given)
        context = default if given is None else given
        return _as_pydantic_raises(cls, value, lambda: read(value, context=context))

    return coerce


def _read_in(
    cls: type[_M], read: _Reads[_M, _C], refine: Callable[[_M, _C], _M], context: _C
) -> Callable[[object], _M]:
    """A validator that reads a value in `context`, and an instance of `cls` again in `context`, with `refine` (its `refined_in`)."""

    def coerce(value: object) -> _M:
        if isinstance(value, cls):
            return _refined(cls, value, refine, context)
        return _as_pydantic_raises(cls, value, lambda: read(value, context=context))

    return coerce


def _refined(cls: type[_M], value: _M, refine: Callable[[_M, _C], _M], context: _C) -> _M:
    """`value`, an instance of `cls`, read again in `context` with `refine` (its `refined_in`), or a `pydantic_core.ValidationError` with one line error for each problem the scope finds, as for a document, and one `scope_conflict` line error for each conflict or lost meaning, at the declaration it is in."""
    try:
        return refine(value, context)
    except MetadataValidationError as error:
        # `to_json` copies the document, so it is built only to report an error.
        raise _validation_error(cls, error, value.to_json()) from error
    except ScopeConflictError as error:
        document = value.to_json()
        line_errors = [
            InitErrorDetails(
                type=PydanticCustomError("scope_conflict", "{message}", {"message": str(conflict)}),
                loc=() if conflict.loc is None else conflict.loc,
                input=document if conflict.loc is None else _found_at(document, conflict.loc),
            )
            for conflict in error.conflicts
        ]
        raise ValidationError.from_exception_data(cls.__name__, line_errors) from error


def _found_at(document: object, loc: tuple[str | int, ...]) -> object:
    """The value at `loc` in `document`, or `document` itself when nothing is there."""
    found = value_at(document, loc)
    return document if found is UNSET else found


def _is_context(value: object) -> TypeGuard[ZarrV3Context | ZarrV2Context]:
    """Whether `value` is a scope of either format."""
    return isinstance(value, (ZarrV3Context, ZarrV2Context))


def _context_of(validation_context: object, default: _C, key: str) -> _C | None:
    """The `Context` a pydantic validation context gives for one format, of `default`'s class. If the validation context is a `Context`, it is the context for every field type of its format. If it is a mapping with a `key` item, that item is the context for this format. Otherwise it gives none.

    A bare `Context` of the other format raises `TypeError`, as it does in
    every reader. A model with fields of both formats must give each
    format's context under its own key. A mapping key that starts like
    this module's keys but is not one of them raises `TypeError` too, so a
    misspelled key is not read as no scope at all.
    """
    if _is_context(validation_context):
        return scoped(validation_context, default)
    if not is_object(validation_context):
        return None
    unknown = [
        name
        for name in validation_context
        if isinstance(name, str)
        and name.startswith("zarr_metadata")
        and name not in (CONTEXT_KEY, CONTEXT_KEY_V2)
    ]
    if len(unknown) != 0:
        msg = (
            f"the validation context gives a scope under {CONTEXT_KEY!r} or "
            f"{CONTEXT_KEY_V2!r}, got {', '.join(map(repr, unknown))}"
        )
        raise TypeError(msg)
    if key not in validation_context:
        return None
    context = validation_context[key]
    if not _is_context(context):
        msg = (
            f"{key}: the context to read in is a ZarrV3Context or a ZarrV2Context, got {context!r}"
        )
        raise TypeError(msg)
    return scoped(context, default)


# --- the document types pydantic writes a JSON Schema from -----------------
#
# pydantic writes a field's JSON Schema from a Python type. A field type
# here gives it the public TypedDict of its document, which says what the
# readers accept of the document outside its declarations. A v3 scope also
# claims extra fields, as `CORE_CONTEXT` claims a group's
# `consolidated_metadata`, and a claimed member holds what its definition's
# configuration declares. So a v3 document's type is built from the public
# TypedDict and the scope: the TypedDict's members, and a member for each
# extra field the scope claims with one of the package's own configurations
# (`_TYPED_CONFIGURATIONS`). `zarr_metadata.v3._json_schema` writes the
# members a scope claims into the package's own schema of the scope.
#
# pydantic warns about a TypedDict with a `ReadOnly` item, which it does not
# keep from being changed. The warning does not apply to a field type of
# this module: the package's reader validates the document, and the field's
# value is a model, not a dict of the type. So pydantic is given each type
# with its items' qualifiers gone, and does not warn. Its warning is not
# filtered: a filter is shared by every thread, and would also hide the
# warning for a type of the user's own.

_ANNOTATED: Final[Any] = Annotated
"""`Annotated`, to annotate a type that is built when the module runs, which a type checker does not read."""
_UNION: Final[Any] = Union
"""`Union`, to write a union of types that are built when the module runs."""


@functools.lru_cache(maxsize=64)
def _for_schema(document: type) -> type:
    """`document`, a document's TypedDict, as a field gives it to pydantic: with no `ReadOnly` item in it or in a type it holds. Kept for each document, so two fields of one document share a type, and what it returns it returns unchanged when given it."""
    return cast("type", _without_qualifiers(document, {}))


def _without_qualifiers(annotation: object, done: dict[object, object]) -> object:
    """`annotation`, a type, with each TypedDict in it that has a `ReadOnly` item replaced by one that holds the same keys and no such item.

    A type that holds a replaced type is replaced too, and any other is
    kept, as `JSONValue` is. `done` holds each TypedDict and alias
    already read, with what it became, so a type that occurs twice is
    replaced once. A type that refers to itself keeps that reference as
    it was written.
    """
    if isinstance(annotation, type) and is_typeddict(annotation):
        if annotation not in done:
            done[annotation] = annotation
            done[annotation] = _typed_dict_without_qualifiers(annotation, done)
        return done[annotation]
    if is_alias(annotation):
        if annotation not in done:
            done[annotation] = annotation
            value = alias_value(annotation)
            replaced = _without_qualifiers(value, done)
            if replaced is not value:
                # The class of the alias, since `typing` and
                # `typing_extensions` each have one on some Pythons.
                alias: Any = type(annotation)
                done[annotation] = alias(annotation.__name__, replaced)
        return done[annotation]
    origin = get_origin(annotation)
    if origin is None or origin is Literal:
        return annotation
    arguments = get_args(annotation)
    if origin is Annotated:
        inner = _without_qualifiers(arguments[0], done)
        return annotation if inner is arguments[0] else _ANNOTATED[(inner, *arguments[1:])]
    replaced = tuple(
        argument if argument is Ellipsis else _without_qualifiers(argument, done)
        for argument in arguments
    )
    if all(new is old for new, old in zip(replaced, arguments, strict=True)):
        return annotation
    if origin in (Union, types.UnionType):
        return _UNION[replaced]
    return types.GenericAlias(origin, replaced)


def _typed_dict_without_qualifiers(typeddict: type, done: dict[object, object]) -> type:
    """A TypedDict like `typeddict` whose items are not `ReadOnly`, each of the type `_without_qualifiers` gives for it; `typeddict` itself when that changes nothing."""
    keys = typeddict_keys(typeddict)
    members = {
        key: (_without_qualifiers(annotation, done), needed)
        for key, (annotation, needed) in keys.members.items()
    }
    kept = all(members[key][0] is annotation for key, (annotation, _) in keys.members.items())
    if kept and len(keys.read_only) == 0:
        return typeddict
    required = {key: annotation for key, (annotation, needed) in members.items() if needed}
    optional = {key: annotation for key, (annotation, needed) in members.items() if not needed}
    return _typed_dict(typeddict, required, optional)


def _annotate(like: type, annotations: dict[str, object], namespace: dict[str, object]) -> None:
    """Fill the namespace of a class that `_typed_dict` builds: the module and docstring of `like`, and its own annotations."""
    namespace["__module__"] = like.__module__
    namespace["__doc__"] = like.__doc__
    namespace["__annotations__"] = annotations


def _typed_dict(like: type, required: Mapping[str, object], optional: Mapping[str, object]) -> type:
    """A TypedDict with the name, module and docstring of `like`, a TypedDict, that takes other keys as `like` does, and holds the keys of `required`, each required, and the keys of `optional`, each optional. No item of it is `ReadOnly`.

    It is two classes, because a class says once whether the keys it
    declares are required. Each says what other keys it takes, because
    the runtime records that on the class that says it.
    """
    keys = typeddict_keys(like)
    others: dict[str, object] = (
        {"closed": True} if keys.closed else {} if keys.open else {"extra_items": keys.extra_items}
    )
    base = types.new_class(
        like.__name__, (TypedDict,), others, functools.partial(_annotate, like, dict(required))
    )
    return types.new_class(
        like.__name__,
        (base,),
        {**others, "total": False},
        functools.partial(_annotate, like, dict(optional)),
    )


_TYPED_CONFIGURATIONS: Final[tuple[type, ...]] = (ZarrV3ConsolidatedMetadataEnvelopeJSON,)
"""The configurations of extra fields that a field gives pydantic as the type of the member a definition claims with one: the package's own.

pydantic also writes a document by the type it is given, and it does not
read a TypedDict as the package does: it writes a key a TypedDict does
not declare only when the type says what other keys hold, and it writes
an integer held where the type says a number as a float. pydantic reads
each type here, and each type it holds, as taking other keys when the
package's reader does, and the tests hold each to that. None holds a
number that is not also typed as an integer: check that of a type
before adding it here. A configuration of the user's
own is not given to pydantic, so a field whose scope claims a member
with one writes the member as it was read, as any other member the
document's type does not declare. A definition is told by its
configuration alone, and by identity, so nothing of the user's is
compared.
"""


def _claiming(document: type, extra_fields: Mapping[str, ExtraFieldDefinition[Any]]) -> type:
    """`document`, the TypedDict of a v3 node document, with a member for each extra field in `extra_fields` whose configuration is one of `_TYPED_CONFIGURATIONS`: optional, and holding what the configuration declares. `document` itself when there is none."""
    claimed = tuple(
        (key, extra_fields[key].configuration)
        for key in sorted(extra_fields)
        if any(extra_fields[key].configuration is typed for typed in _TYPED_CONFIGURATIONS)
    )
    if len(claimed) == 0:
        return document
    return _with_members(document, claimed)


@functools.lru_cache(maxsize=64)
def _with_members(document: type, claimed: tuple[tuple[str, object], ...]) -> type:
    """`document`, a TypedDict, with each key in `claimed` as an optional member of the type beside it.

    The result is kept for each set of members, so two fields read in
    scopes that give the document the same members share one type. A
    model that also holds a field read in a scope that gives it others,
    as `ZarrV3Context()` gives a group none, then names two types for the
    document in its schema, not one for each field.
    """
    members = typeddict_keys(document).members
    required = {key: annotation for key, (annotation, needed) in members.items() if needed}
    optional = {key: annotation for key, (annotation, needed) in members.items() if not needed}
    return _typed_dict(document, required, {**optional, **dict(claimed)})


def _v3_array_document(context: ZarrV3Context) -> type:
    """The type of a v3 array document as `context` reads it outside its declarations, as pydantic takes it."""
    return _for_schema(_claiming(ZarrV3ArrayMetadataJSON, context.array_extra_fields))


def _v3_group_document(context: ZarrV3Context) -> type:
    """The type of a v3 group document as `context` reads it outside its declarations, as pydantic takes it."""
    return _for_schema(_claiming(ZarrV3GroupMetadataJSON, context.group_extra_fields))


def _v3_consolidated_document(context: ZarrV3Context) -> type:
    """The type of a group's `consolidated_metadata` member with each document it lists typed as `context` reads it, so a field of it and a field of a node share the node's type."""
    return _listing(_v3_array_document(context), _v3_group_document(context))


@functools.lru_cache(maxsize=64)
def _listing(array: type, group: type) -> type:
    """`ZarrV3ConsolidatedMetadataJSON` with each document it lists typed as `array` or `group`, kept for each pair as `_with_members` keeps its result."""
    listed = types.GenericAlias(Mapping, (str, array | group))
    return _holding(ZarrV3ConsolidatedMetadataJSON, "metadata", listed)


def _holding(document: type, key: str, held: object) -> type:
    """`document`, a TypedDict, with `held` as the type of its member `key`."""
    members = typeddict_keys(document).members
    typed = {name: held if name == key else annotation for name, (annotation, _) in members.items()}
    required = {name: annotation for name, annotation in typed.items() if members[name][1]}
    optional = {name: annotation for name, annotation in typed.items() if not members[name][1]}
    return _typed_dict(document, required, optional)


_V3_ARRAY: Final = _v3_array_document(CORE_AND_EXTENSIONS_CONTEXT)
"""The document type of `ZarrV3ArrayMetadataField`, which reads in `CORE_AND_EXTENSIONS_CONTEXT` when no scope is given."""
_V3_GROUP: Final = _v3_group_document(CORE_AND_EXTENSIONS_CONTEXT)
"""The document type of `ZarrV3GroupMetadataField`, which reads in `CORE_AND_EXTENSIONS_CONTEXT` when no scope is given."""
_V3_CONSOLIDATED: Final = _v3_consolidated_document(CORE_AND_EXTENSIONS_CONTEXT)
"""The document type of `ZarrV3ConsolidatedMetadataField`, which reads in `CORE_AND_EXTENSIONS_CONTEXT` when no scope is given."""
_V2_ARRAY: Final = _for_schema(ZarrV2ArrayMetadataJSON)
"""The document type of `ZarrV2ArrayMetadataField`."""
_V2_GROUP: Final = _for_schema(ZarrV2GroupMetadataJSON)
"""The document type of `ZarrV2GroupMetadataField`."""
_V2_CONSOLIDATED: Final = _for_schema(
    _holding(ZarrV2ConsolidatedMetadataJSON, "metadata", Mapping[str, JSONValue])
)
"""The document type of `ZarrV2ConsolidatedMetadataField`: `ZarrV2ConsolidatedMetadataJSON` with any JSON value for an entry of `metadata`, as the reader takes one. It reads the entries that name a node's files, and keeps every other."""


def _document_type(cls: type[object], context: ZarrV3Context | ZarrV2Context) -> type:
    """The type of the document a field of model class `cls` reads in `context`, a scope of its format. Raises `TypeError` for a class that is not a model class of `zarr_metadata.model`."""
    if isinstance(context, ZarrV3Context):
        build = _V3_DOCUMENTS.get(cls)
        if build is not None:
            return build(context)
    elif cls in _V2_DOCUMENTS:
        return _V2_DOCUMENTS[cls]
    msg = f"InScope annotates a model class of zarr_metadata.model, got {cls!r}"
    raise TypeError(msg)


ZarrV3ArrayMetadataField = Annotated[
    InstanceOf[_model.ZarrV3ArrayMetadata],
    BeforeValidator(
        _read_in_context(
            _model.ZarrV3ArrayMetadata,
            _model.ZarrV3ArrayMetadata.from_json,
            _model.ZarrV3ArrayMetadata.refined_in,
            CORE_AND_EXTENSIONS_CONTEXT,
            CONTEXT_KEY,
        ),
        json_schema_input_type=_V3_ARRAY,
    ),
    PlainSerializer(_model.ZarrV3ArrayMetadata.to_json, return_type=_V3_ARRAY),
]
"""Field type for a v3 array metadata document (`zarr.json` content)."""

ZarrV2ArrayMetadataField = Annotated[
    InstanceOf[_model.ZarrV2ArrayMetadata],
    BeforeValidator(
        _read_in_context(
            _model.ZarrV2ArrayMetadata,
            _model.ZarrV2ArrayMetadata.from_json,
            _model.ZarrV2ArrayMetadata.refined_in,
            CORE_V2_CONTEXT,
            CONTEXT_KEY_V2,
        ),
        json_schema_input_type=_V2_ARRAY,
    ),
    PlainSerializer(_model.ZarrV2ArrayMetadata.to_json, return_type=_V2_ARRAY),
]
"""Field type for a v2 array metadata document (merged `.zarray` + `.zattrs` form)."""

ZarrV3GroupMetadataField = Annotated[
    InstanceOf[_model.ZarrV3GroupMetadata],
    BeforeValidator(
        _read_in_context(
            _model.ZarrV3GroupMetadata,
            _model.ZarrV3GroupMetadata.from_json,
            _model.ZarrV3GroupMetadata.refined_in,
            CORE_AND_EXTENSIONS_CONTEXT,
            CONTEXT_KEY,
        ),
        json_schema_input_type=_V3_GROUP,
    ),
    PlainSerializer(_model.ZarrV3GroupMetadata.to_json, return_type=_V3_GROUP),
]
"""Field type for a v3 group metadata document (`zarr.json` content)."""

ZarrV2GroupMetadataField = Annotated[
    InstanceOf[_model.ZarrV2GroupMetadata],
    BeforeValidator(
        _read_in_context(
            _model.ZarrV2GroupMetadata,
            _model.ZarrV2GroupMetadata.from_json,
            _model.ZarrV2GroupMetadata.refined_in,
            CORE_V2_CONTEXT,
            CONTEXT_KEY_V2,
        ),
        json_schema_input_type=_V2_GROUP,
    ),
    PlainSerializer(_model.ZarrV2GroupMetadata.to_json, return_type=_V2_GROUP),
]
"""Field type for a v2 group metadata document (merged `.zgroup` + `.zattrs` form)."""

ZarrV3ConsolidatedMetadataField = Annotated[
    InstanceOf[_model.ZarrV3ConsolidatedMetadata],
    BeforeValidator(
        _read_in_context(
            _model.ZarrV3ConsolidatedMetadata,
            _model.ZarrV3ConsolidatedMetadata.from_json,
            _model.ZarrV3ConsolidatedMetadata.refined_in,
            CORE_AND_EXTENSIONS_CONTEXT,
            CONTEXT_KEY,
        ),
        json_schema_input_type=_V3_CONSOLIDATED,
    ),
    PlainSerializer(
        _model.ZarrV3ConsolidatedMetadata.to_json,
        return_type=_V3_CONSOLIDATED,
    ),
]
"""Field type for v3 inline consolidated metadata."""

ZarrV2ConsolidatedMetadataField = Annotated[
    InstanceOf[_model.ZarrV2ConsolidatedMetadata],
    BeforeValidator(
        _read_in_context(
            _model.ZarrV2ConsolidatedMetadata,
            _model.ZarrV2ConsolidatedMetadata.from_json,
            _model.ZarrV2ConsolidatedMetadata.refined_in,
            CORE_V2_CONTEXT,
            CONTEXT_KEY_V2,
        ),
        json_schema_input_type=_V2_CONSOLIDATED,
    ),
    PlainSerializer(
        _model.ZarrV2ConsolidatedMetadata.to_json,
        return_type=_V2_CONSOLIDATED,
    ),
]
"""Field type for a v2 `.zmetadata` document."""

_V3_DOCUMENTS: Final[Mapping[type[object], Callable[[ZarrV3Context], type]]] = (
    types.MappingProxyType(
        {
            _model.ZarrV3ArrayMetadata: _v3_array_document,
            _model.ZarrV3GroupMetadata: _v3_group_document,
            _model.ZarrV3ConsolidatedMetadata: _v3_consolidated_document,
        }
    )
)
"""For each v3 model class, the type of its document as a scope reads it."""

_V2_DOCUMENTS: Final[Mapping[type[object], type]] = types.MappingProxyType(
    {
        _model.ZarrV2ArrayMetadata: _V2_ARRAY,
        _model.ZarrV2GroupMetadata: _V2_GROUP,
        _model.ZarrV2ConsolidatedMetadata: _V2_CONSOLIDATED,
    }
)
"""For each v2 model class, the type of its document as the reader takes it. A v2 scope claims no members of a document."""

_DEFAULT_SCOPES: Final[Mapping[type[object], ZarrV3Context | ZarrV2Context]] = (
    types.MappingProxyType(
        {
            **dict.fromkeys(_V3_DOCUMENTS, CORE_AND_EXTENSIONS_CONTEXT),
            **dict.fromkeys(_V2_DOCUMENTS, CORE_V2_CONTEXT),
        }
    )
)
"""For each model class, the default scope of its format."""


@dataclass(frozen=True, slots=True)
class InScope:
    """A field type's scope, fixed: `Annotated[ZarrV3ArrayMetadata, InScope(CONTEXT)]` is a field of that model class read in `CONTEXT`, whatever the validation context holds.

    A document is read in `context`, and a model instance is read again
    in it with `refined_in`, so an instance that `context` reads
    differently is refused rather than passed through in its own scope.
    The field writes the document as written, and a type checker sees the
    model class. A scope of the other format raises `TypeError` when
    pydantic builds the schema. `InScope` builds the field's whole schema,
    as pydantic's `PlainValidator` does, so `Annotated` metadata before it
    is not applied: put a validator of your own after it.
    """

    context: ZarrV3Context | ZarrV2Context
    """The scope the field is read in, in place of any scope the validation context holds."""

    def __post_init__(self) -> None:
        if not _is_context(self.context):
            msg = f"InScope takes a ZarrV3Context or a ZarrV2Context, got {self.context!r}"
            raise TypeError(msg)

    def __get_pydantic_core_schema__(
        self,
        source: Any,  # noqa: ANN401 - pydantic passes the annotated class
        handler: GetCoreSchemaHandler,
    ) -> CoreSchema:
        default = _DEFAULT_SCOPES.get(source)
        if default is None:
            msg = f"InScope annotates a model class of zarr_metadata.model, got {source!r}"
            raise TypeError(msg)
        cls: type[Any] = source
        context = scoped(self.context, default)
        document = handler.generate_schema(_document_type(cls, context))
        return core_schema.no_info_before_validator_function(
            _read_in(cls, cls.from_json, cls.refined_in, context),
            core_schema.is_instance_schema(cls),
            json_schema_input_schema=document,
            serialization=core_schema.plain_serializer_function_ser_schema(
                cls.to_json, return_schema=document
            ),
        )


__all__ = [
    "CONTEXT_KEY",
    "CONTEXT_KEY_V2",
    "InScope",
    "ZarrV2ArrayMetadataField",
    "ZarrV2ConsolidatedMetadataField",
    "ZarrV2GroupMetadataField",
    "ZarrV3ArrayMetadataField",
    "ZarrV3ConsolidatedMetadataField",
    "ZarrV3GroupMetadataField",
]
