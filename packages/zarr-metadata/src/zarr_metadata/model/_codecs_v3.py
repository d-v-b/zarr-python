"""Replacing codecs of a Zarr v3 codec pipeline."""

from __future__ import annotations

from typing import TYPE_CHECKING

from typing_extensions import TypedDict, Unpack

from zarr_metadata._json import MetadataValidationError, ValidationProblem, shown, with_input
from zarr_metadata._typed_json import check
from zarr_metadata.definition._context import scoped
from zarr_metadata.definition._definition import resolve
from zarr_metadata.model._shared import member_changes

# Runtime imports: `get_type_hints` resolves the public signatures.
from zarr_metadata.v3._common import ZarrV3CodecDeclaration
from zarr_metadata.v3._context import ZarrV3Context  # noqa: TC001
from zarr_metadata.v3._core import CORE_AND_EXTENSIONS_CONTEXT
from zarr_metadata.v3._definition import CodecDefinition
from zarr_metadata.v3._pipeline import SPOKEN_KINDS, encoder_positions, order_problems

if TYPE_CHECKING:
    from collections.abc import Iterator

    from zarr_metadata._typed_json import Loc
    from zarr_metadata.v3._definition import CodecKind


class ZarrV3CodecsUpdate(TypedDict, total=False, closed=True):
    """The codecs `replace_codecs_v3` replaces, by what each does."""

    array_array: tuple[ZarrV3CodecDeclaration, ...]
    """The array -> array codecs, in order."""
    array_bytes: ZarrV3CodecDeclaration
    """The array -> bytes codec."""
    bytes_bytes: tuple[ZarrV3CodecDeclaration, ...]
    """The bytes -> bytes codecs, in order."""


class _Pipeline(TypedDict, closed=True):
    codecs: tuple[ZarrV3CodecDeclaration, ...]


def replace_codecs_v3(
    codecs: tuple[ZarrV3CodecDeclaration, ...],
    *,
    context: ZarrV3Context | None = None,
    **replacements: Unpack[ZarrV3CodecsUpdate],
) -> tuple[ZarrV3CodecDeclaration, ...]:
    """
    Create a copy of a codec pipeline with some of its codecs replaced.

    The pipeline is the `codecs` of an array metadata document, or the `codecs` or
    `index_codecs` of a `sharding_indexed` codec. Only the JSON type, kind and order of
    the codecs are checked. Arrays are returned as tuples.

    Parameters
    ----------
    codecs : tuple[ZarrV3CodecDeclaration, ...]
        The codecs of the pipeline, in order.
    context : ZarrV3Context | None, optional
        The context in which the codecs are defined.
        The default value of `None` uses the `CORE_AND_EXTENSIONS_CONTEXT`.
    **replacements : Unpack[ZarrV3CodecsUpdate]
        The new `array_array`, `array_bytes` or `bytes_bytes` codecs. Codecs that are
        not given are kept. An empty `array_array` or `bytes_bytes` removes them.

    Returns
    -------
    tuple[ZarrV3CodecDeclaration, ...]

    Raises
    ------
    MetadataValidationError
        If a codec does not have its JSON type, if `codecs` are not in a valid order, or
        if `context` defines a new codec as another kind than it is given as.
    ValueError
        If `context` does not define enough of `codecs` to tell which one is the
        array -> bytes codec.
    TypeError
        If an argument is unknown, a given codec is a declaration object of a model and
        not its JSON, or `context` is not a `ZarrV3Context`.
    """
    context = scoped(context, CORE_AND_EXTENSIONS_CONTEXT)
    pipeline, found = check(member_changes({"codecs": codecs}, _Pipeline, frozenset()), _Pipeline)
    given, more = check(
        member_changes(replacements, ZarrV3CodecsUpdate, frozenset()), ZarrV3CodecsUpdate
    )
    problems = (*found, *more)
    if pipeline is None or given is None or len(problems) != 0:
        raise MetadataValidationError(problems)
    current = pipeline["codecs"]
    read = [resolve(codec, CodecDefinition, context)[0] for codec in current]
    problems = (*order_problems(read, ("codecs",)), *_kind_problems(given, context))
    if len(problems) != 0:
        raise MetadataValidationError(with_input(problems, {"codecs": current, **given}))
    positions = encoder_positions(read)
    if len(positions) != 1:
        msg = (
            "expected one codec that can be the array -> bytes codec, got "
            f"{', '.join(shown(current[index]) for index in positions)}; "
            "give a context that defines them"
        )
        raise ValueError(msg)
    encoder = positions[0]
    # `current` is in a valid order, and each new codec has its kind if the
    # context knows it, so the result is in a valid order too.
    return (
        *given.get("array_array", current[:encoder]),
        given.get("array_bytes", current[encoder]),
        *given.get("bytes_bytes", current[encoder + 1 :]),
    )


def _kind_problems(
    given: ZarrV3CodecsUpdate, context: ZarrV3Context
) -> Iterator[ValidationProblem]:
    placed: list[tuple[CodecKind, Loc, ZarrV3CodecDeclaration]] = [
        ("array_array", ("array_array", index), codec)
        for index, codec in enumerate(given.get("array_array", ()))
    ]
    if "array_bytes" in given:
        placed.append(("array_bytes", ("array_bytes",), given["array_bytes"]))
    placed.extend(
        ("bytes_bytes", ("bytes_bytes", index), codec)
        for index, codec in enumerate(given.get("bytes_bytes", ()))
    )
    for kind, loc, codec in placed:
        definition = resolve(codec, CodecDefinition, context)[0].definition
        # A codec that `context` does not define may be of any kind.
        if definition is not None and definition.kind != kind:
            msg = (
                f"expected a codec of kind {SPOKEN_KINDS[kind]}, got {definition.name!r} "
                f"of kind {SPOKEN_KINDS[definition.kind]}"
            )
            yield ValidationProblem(loc, msg, "invalid_value")


__all__ = ["ZarrV3CodecsUpdate", "replace_codecs_v3"]
