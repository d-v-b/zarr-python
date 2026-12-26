"""Replace codecs in a Zarr v3 codec pipeline."""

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
from zarr_metadata.v3._pipeline import CODEC_KIND_LABELS, array_bytes_candidates, order_problems

if TYPE_CHECKING:
    from collections.abc import Iterator

    from zarr_metadata._typed_json import Loc
    from zarr_metadata.v3._definition import CodecKind


class ZarrV3CodecsUpdate(TypedDict, total=False, closed=True):
    """The new codecs for `replace_codecs_v3`, grouped by kind."""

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
    Copy a codec pipeline and replace some of its codecs.

    This works on the `codecs` field of an array metadata document, and on the `codecs`
    and `index_codecs` fields of a `sharding_indexed` codec. It checks only the JSON
    type, kind and order of the codecs. JSON arrays in the result are tuples.

    Parameters
    ----------
    codecs : tuple[ZarrV3CodecDeclaration, ...]
        The codecs of the pipeline, in order.
    context : ZarrV3Context | None, optional
        The context that defines the codecs.
        The default value of `None` uses the `CORE_AND_EXTENSIONS_CONTEXT`.
    **replacements : Unpack[ZarrV3CodecsUpdate]
        The new `array_array`, `array_bytes` and `bytes_bytes` codecs. If you omit a
        kind, its codecs are kept. An empty `array_array` or `bytes_bytes` removes all
        codecs of that kind.

    Returns
    -------
    tuple[ZarrV3CodecDeclaration, ...]
        The codecs of the new pipeline, in order.

    Raises
    ------
    MetadataValidationError
        If a codec has the wrong JSON type, `codecs` has an invalid order, or a new
        codec has the wrong kind.
    ValueError
        If more than one codec in `codecs` could be the array -> bytes codec, because
        `context` does not define them.
    TypeError
        If a keyword is unknown, a codec is a declaration object instead of JSON, or
        `context` is not a `ZarrV3Context`.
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
    candidates = array_bytes_candidates(read)
    if len(candidates) != 1:
        msg = (
            "more than one codec could be the array -> bytes codec: "
            f"{', '.join(shown(current[index]) for index in candidates)}; "
            "pass a context that defines them"
        )
        raise ValueError(msg)
    array_bytes_index = candidates[0]
    # The old codecs are in a valid order, and no new codec is known to have
    # the wrong kind, so the result is in a valid order too.
    return (
        *given.get("array_array", current[:array_bytes_index]),
        given.get("array_bytes", current[array_bytes_index]),
        *given.get("bytes_bytes", current[array_bytes_index + 1 :]),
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
        # The kind of a codec is unknown if `context` does not define it.
        if definition is not None and definition.kind != kind:
            msg = (
                f"expected a codec of kind {CODEC_KIND_LABELS[kind]}, got {definition.name!r} "
                f"of kind {CODEC_KIND_LABELS[definition.kind]}"
            )
            yield ValidationProblem(loc, msg, "invalid_value")


__all__ = ["ZarrV3CodecsUpdate", "replace_codecs_v3"]
