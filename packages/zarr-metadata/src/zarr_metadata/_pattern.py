"""`Pattern`, the constraint on a string that the checker reads beside the annotated-types constraints.

It lives in its own module, which imports nothing from the package when
it is imported, so that a module of types (`zarr_metadata._common`) and
the checker (`zarr_metadata._typed_json`) can both import it. Its public
home is `zarr_metadata.typed_json`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, cast

if TYPE_CHECKING:
    from collections.abc import Mapping

    from pydantic_core import CoreSchema


class _WritesJSONSchema(Protocol):
    """pydantic's `GetJsonSchemaHandler`, to the extent `Pattern` uses it: called with a core schema, it returns the JSON Schema of the annotated type."""

    def __call__(self, core_schema: object, /) -> dict[str, object]: ...


class _BuildsCoreSchema(Protocol):
    """pydantic's `GetCoreSchemaHandler`, to the extent `Pattern` uses it: called with a type, it returns the type's core schema."""

    def __call__(self, source: object, /) -> CoreSchema: ...


@dataclass(frozen=True, slots=True)
class Pattern:
    """A constraint on a string: `Annotated[str, Pattern("^[a-z]+$")]` is a string that the regular expression matches.

    annotated-types has no such constraint, and pydantic's (`Field` and
    `StringConstraints`) need pydantic, so this package has its own. It
    means what `pattern` means in JSON Schema and in pydantic: the
    expression is searched for anywhere in the string, so an expression
    for the whole string starts with `^` and ends with `$`. The checker
    matches it with Python's `re`, and a JSON Schema carries it unchanged,
    where a validator reads it as ECMA-262. Write an expression both read
    the same way:

    - `$` also matches before a final newline in `re`. To match only the
      end of the string, write `(?![\\s\\S])`.
    - `\\s`, `\\d`, `\\w` and `\\b` cover different characters in the two.
      List the characters instead.
    - An inline flag such as `(?i)`, and `\\A` and `\\Z`, are Python's
      only. A validator of the schema does not read them.

    A type may carry several patterns, and its strings match each one.
    So `Annotated[ZarrV3ExtensionName, Pattern("^numcodecs[.]")]` is an
    extension name that starts with `numcodecs.`.

    `expected` is what a message says it expected in place of the
    expression, as zod's `regex` takes a message: with
    `Pattern("^[a-z]+$", "lower-case letters")` a problem reads 'expected
    lower-case letters, got "A"', and without it 'expected a string that
    matches the pattern ^[a-z]+$, got "A"'. The problem's `ctx` holds the
    expression as `pattern`, the name pydantic uses.

    Raises `TypeError` for an expression that is not a string or that
    `re` does not compile, and for an `expected` that is not a string.
    """

    pattern: str
    """The regular expression, searched for anywhere in the string."""
    expected: str | None = None
    """What a message says it expected, such as "an extension name"; None for the expression itself."""

    def __post_init__(self) -> None:
        pattern = cast("object", self.pattern)
        if not isinstance(pattern, str):
            msg = f"a pattern is a regular expression as a string, got {pattern!r}"
            raise TypeError(msg)
        try:
            re.compile(pattern)
        except (re.error, OverflowError, RecursionError) as error:
            msg = f"a pattern is a regular expression, and {pattern!r} is not one: {error}"
            raise TypeError(msg) from error
        expected = cast("object", self.expected)
        if expected is not None and not isinstance(expected, str):
            msg = f"what a pattern's message expected is a string, got {expected!r}"
            raise TypeError(msg)

    def __get_pydantic_core_schema__(
        self, source: object, handler: _BuildsCoreSchema
    ) -> CoreSchema:
        """Have pydantic hold a string of the annotated type to the pattern, as the checker does.

        pydantic calls this method, and `__get_pydantic_json_schema__`, on
        each item of a type's `Annotated` metadata, by name. So a pydantic
        `TypeAdapter` holds a string to the pattern its type carries, as
        `check` does, and the package does not need pydantic to define
        the type: `pydantic_core` is imported here, when pydantic calls.
        The string is matched after pydantic has read it, with Python's
        `re`, because pydantic's own engine does not take every
        expression `re` does (a look-ahead, for one).

        Raises `TypeError` for a type that is not a string, as the
        checker does when it reads the type.
        """
        from pydantic_core import core_schema

        from zarr_metadata._typed_json import describe, shape_of

        if shape_of(source) != "str":
            msg = f"{self!r}: a pattern is on a string, and {describe(source)} is not one"
            raise TypeError(msg)
        return core_schema.no_info_after_validator_function(self._matching, handler(source))

    def _matching(self, value: str) -> str:
        """`value`, a string pydantic has read, when it matches the pattern; pydantic's own error for a string that does not match one otherwise."""
        from pydantic_core import PydanticCustomError

        if re.search(self.pattern, value) is None:
            raise PydanticCustomError(
                "string_pattern_mismatch",
                "String should match pattern '{pattern}'",
                {"pattern": self.pattern},
            )
        return value

    def __get_pydantic_json_schema__(
        self, core_schema: object, handler: _WritesJSONSchema
    ) -> dict[str, object]:
        """Write the expression into the JSON Schema pydantic generates for the annotated type, as `pattern`."""
        return with_pattern(handler(core_schema), self.pattern)


def with_pattern(schema: Mapping[str, object], pattern: str) -> dict[str, object]:
    """`schema`, a JSON Schema, with `pattern` as a regular expression its strings also match.

    A schema takes one `pattern`. One that already has another, as the
    schema of a `NewType` of a string with a pattern does, keeps both: it
    becomes `allOf` the schema and the second pattern.
    """
    held = schema.get("pattern")
    if held is None or held == pattern:
        return {**schema, "pattern": pattern}
    return {"allOf": [schema, {"pattern": pattern}]}


__all__ = ["Pattern", "with_pattern"]
