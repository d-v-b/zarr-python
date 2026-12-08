"""The default declaration envelope: how a declaration is written as a name or as an object with `name`, `configuration` and `must_understand`, and which names are valid extension names.

This is the envelope Zarr v3 uses. `Definition` uses it by default, and a
kind of another format (the v2 kinds) overrides each method that uses it.
Its type, `ZarrV3DeclarationJSON`, says everything this module checks:
each check here is that type's checker, or the checker of a part of it.
"""

import functools
from collections.abc import Mapping
from typing import Final

from zarr_metadata._common import (
    JSONValue,
    ZarrV3DeclarationJSON,
    ZarrV3ExtensionName,
    ZarrV3NamedConfigJSON,
)
from zarr_metadata._json import ValidationProblem, is_object, shown, within
from zarr_metadata._typed_json import (
    Loc,
    Parsed,
    Parser,
    no_leaf,
    parser,
    problem,
    typeddict_keys,
)

ENVELOPE_KEYS: frozenset[str] = frozenset(typeddict_keys(ZarrV3NamedConfigJSON).members)
"""The keys a declaration's envelope declares. Any other key is an unknown key."""

_NAME: Final[Parser] = parser(ZarrV3ExtensionName, no_leaf)
"""The checker of an extension name, compiled from its annotation."""


def well_named(name: str) -> bool:
    """Whether `name` is a valid extension name under the spec, as `ZarrV3ExtensionName` defines one.

    The answer for a plain string is kept, because a document uses few
    names and a reader checks each one many times. A string of a subclass
    is checked each time: it may equal a string that it is not, as a
    case-insensitive string does, and a kept answer is found by equality.
    """
    return _well_named(name) if type(name) is str else len(_NAME(name, ())[1]) == 0


@functools.lru_cache(maxsize=4096)
def _well_named(name: str) -> bool:
    """`well_named` for a plain string, with each answer kept."""
    return len(_NAME(name, ())[1]) == 0


def name_problem(name: str, at: tuple[str | int, ...]) -> ValidationProblem | None:
    """The problem to report at `at` when `name` is not a valid extension name under the spec; None when it is valid, as decided by `well_named`."""
    if well_named(name):
        return None
    return _NAME(name, at)[1][0]


def _opaque(annotation: object) -> Parser | None:
    """The leaf the envelope's checker uses: the configuration, once found to be an object, is passed on unread. Whoever reads the configuration checks its keys and values (its definition, or the kind's check of an unread one), so the envelope check walks only the envelope and reports nothing twice."""
    if annotation == Mapping[str, JSONValue]:
        return _an_object
    return None


def _an_object(value: object, loc: Loc) -> Parsed:
    if is_object(value):
        return value, ()
    return value, problem(loc, f"expected an object, got {shown(value)}")


_ENVELOPE: Final[Parser] = parser(ZarrV3DeclarationJSON, _opaque)
"""The checker of a v3 declaration's envelope, compiled from its annotation: an extension name, or an object with `name`, `configuration` and `must_understand`, and nothing else."""


def envelope_problems(value: object, loc: Loc = ()) -> tuple[ValidationProblem, ...]:
    """Every reason `value` is not a valid v3 declaration envelope. The contents of the configuration are not checked.

    The envelope's type, `ZarrV3DeclarationJSON`, says what it holds: an
    extension name, or a `ZarrV3NamedConfigJSON`, which is an object with
    a `name` that is an extension name, an object `configuration`, a
    `must_understand` of `true`, and no other keys. `loc` is where the
    declaration is, from the root, so depth is counted from there; each
    problem is located in the declaration.
    """
    return within(_ENVELOPE(value, loc)[1], loc)


__all__ = [
    "ENVELOPE_KEYS",
    "envelope_problems",
    "name_problem",
    "well_named",
]
