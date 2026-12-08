"""
JSON types that the shared reading code needs.

`JSONValue` is the type of any JSON value. `ZarrV3NamedConfigJSON` is the
`{name, configuration, must_understand}` envelope of a v3 declaration,
`ZarrV3ExtensionName` is the name it holds, and `ZarrV3DeclarationJSON`
is a declaration: a name or an envelope. They are v3's,
but they live here because the shared declaration reader in
`zarr_metadata.definition` uses the envelope as its default.
`EmptyConfiguration` is the configuration of an extension of either
format that has nothing to configure, so the types of both formats'
extensions import it. Public homes: `zarr_metadata.typed_json` for
`JSONValue`, `zarr_metadata.v3` for the envelope and the name, and
`zarr_metadata.definition` for `EmptyConfiguration`.
"""

from collections.abc import Mapping
from typing import Annotated, Final, Literal, NotRequired, TypeAlias

from typing_extensions import ReadOnly, TypeAliasType, TypedDict

from zarr_metadata._pattern import Pattern

JSONValue = TypeAliasType(
    "JSONValue",
    int
    | float
    | bool
    | str
    | list["JSONValue"]
    | tuple["JSONValue", ...]
    | Mapping[str, "JSONValue"]
    | None,
)
"""A recursive type alias for JSON-encodable values.

Defined via `TypeAliasType` (rather than a plain `TypeAlias`) so the
self-reference is a named recursion point that pydantic can resolve when
building a `TypeAdapter`; a bare recursive `TypeAlias` raises
`PydanticUserError`/`RecursionError` at validation time.

A number may be `NaN`, `Infinity` or `-Infinity`, which Python's `json`
module reads and writes: whether a document may hold them is left to the
routines that read and write its text.
"""

_REGISTERED_NAME: Final = r"[a-z][a-z0-9_.-]+"
"""A registered extension name: the spec's `^[a-z][a-z0-9-_.]+$`, with the hyphen moved last so no regex engine reads it as a range."""

_URI: Final = r"[A-Za-z][A-Za-z0-9+.-]*:[A-Za-z0-9._~:/?#\[\]@!$&'()*+,;=%-]+"
"""A URI, to the extent this package checks names. It matches an RFC 3986 scheme, a colon, and one or more characters from the URI unreserved and reserved sets plus the `%` of percent-encoding (https://www.rfc-editor.org/rfc/rfc3986#section-2). Earlier versions of the spec required names of this form.

The characters are listed explicitly instead of written as `\\S`.
Python's `re` and ECMA-262 (the regex dialect of a JSON Schema
`pattern`) disagree on what `\\S` matches: `\\x1c`-`\\x1f` and `\\x85` are
whitespace in one, and `\\ufeff` is whitespace in the other. With `\\S`, a
schema validator could accept a name that this package's reader rejects, or the
reverse.
"""

_EXTENSION_NAME_PATTERN: Final = rf"^({_REGISTERED_NAME}|{_URI})(?![\s\S])"
r"""The regular expression an extension name matches: either form, as the whole string. It ends in `(?![\s\S])` instead of `$`, because `$` also matches before a final newline."""

ZarrV3ExtensionName = Annotated[
    str,
    Pattern(
        _EXTENSION_NAME_PATTERN,
        "an extension name -- lower-case letters, digits, '-', '_' and '.', starting with a "
        "letter -- or a URI",
    ),
]
"""The name of a v3 extension, as the spec defines it.

A registered name "MUST start with one lower case letter a-z and then
be followed by only lower case letters a-z, numerals 0-9, underscores,
dots and dashes", regex `^[a-z][a-z0-9-_.]+$`
(https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/core/index.rst#L1603-L1606);
a URI, which earlier versions of the spec required, is "still
permitted"
(https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/core/index.rst#L1614-L1618).

A type checker reads it as `str`. The readers, the JSON Schema writers
and pydantic's JSON Schema all take the pattern from this type, so they
accept the same names.
"""


class ZarrV3NamedConfigJSON(TypedDict, closed=True):
    """
    Externally-tagged union member for a declaration.

    The optional `configuration` mapping holds arbitrary JSON-encodable
    values. `must_understand` is implicitly true when absent, and may only
    be written as `true`.

    The type says what the readers accept of a declaration's envelope, and
    they check the envelope by it: a `name` that is an extension name, a
    `configuration` that is an object, a `must_understand` of `true`, and
    no other member.

    `name` and `configuration` are `ReadOnly` (PEP 705) so that concrete
    entity types — `BloscCodecObject`, `RegularChunkGridObject`, and the
    rest — are assignable to this type, and therefore to
    `ZarrV3DeclarationJSON`. Without `ReadOnly` both items are invariant,
    so a concrete `name: Literal["blosc"]` does not satisfy `name: str`, and
    a required `configuration` does not satisfy a `NotRequired` one. That
    made the package's own codec types unusable in the very fields they
    describe (`codecs`, `data_type`, `chunk_grid`, ...), and made
    `TypeIs`-based codec classification impossible to declare, since `TypeIs`
    requires the narrowed type to be assignable to the input type.

    `must_understand` stays writable: nothing needs to narrow it, and
    keeping it mutable lets writers set it on an already-constructed declaration.
    A writable item is invariant, so a concrete entity type declares it
    the same way, as `NotRequired[Literal[True]]`.

    The type is `closed` (PEP 728): the spec's named-configuration envelope
    has exactly these three members, and closing it is also what makes this
    type — and every concrete entity type embedding it, e.g. the
    `sharding_indexed` configuration's inner `codecs` list — assignable to
    `Mapping[str, JSONValue]` (i.e. usable as a `JSONValue`).
    """

    name: ReadOnly[ZarrV3ExtensionName]
    """The extension's name."""
    configuration: NotRequired[ReadOnly[Mapping[str, JSONValue]]]
    """The extension's parameters. May be absent."""
    must_understand: NotRequired[Literal[True]]
    """Whether a reader that does not recognize this extension must refuse the document: always `true`.

    Absent means `true`. The spec does not permit `false` for a data type, chunk
    grid or chunk key encoding
    (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v3/core/index.rst#L1571-L1581),
    and the readers refuse it for a codec and a storage transformer too,
    because a reader cannot skip either one.

    pydantic reads a `Literal` by equality, so a pydantic `TypeAdapter`
    over this type also takes `1`, which equals `True`. The package's
    readers, `check` and the JSON Schemas take `true` only.
    """


ZarrV3DeclarationJSON: TypeAlias = ZarrV3ExtensionName | ZarrV3NamedConfigJSON
"""The JSON shape of any v3 metadata extension-point entry: either a bare
short-hand name string or a `{name, configuration, must_understand}` envelope.

The readers check the envelope of a declaration by this type: a bare name
is an extension name, as the `name` of an object is.

Used for `data_type`, `chunk_grid`, `chunk_key_encoding`, individual
codec entries, and `storage_transformers` in v3 array metadata, and for
the inner `codecs` / `index_codecs` lists of the `sharding_indexed`
codec.
"""


class EmptyConfiguration(TypedDict, closed=True):
    """The configuration of a definition with nothing to configure. Its declaration is written with its name only."""
