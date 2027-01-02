"""Read and write the JSON representation of an extension declaration.

An envelope specifies where to find the extension name and configuration.
For example, a v2 codec stores its parameters alongside `id` in
`{"id": "gzip", "level": 6}`. A v3 codec stores them under `configuration`
in `{"name": "gzip", "configuration": {"level": 6}}`.

Each declaration kind defines its own envelope. The extension definition
validates the configuration parameters.
"""

import dataclasses
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence

from zarr_metadata._common import JSONValue
from zarr_metadata._json import Problems, ValidationProblem, refine_json, said, shown
from zarr_metadata._sentinel import UNSET
from zarr_metadata._typed_json import Loc


class Envelope(ABC):
    """Interface for parsing, validating, and serializing a declaration's structure.

    Each kind uses one envelope to locate the name and configuration and to
    map validation errors back to the input document.
    """

    __slots__ = ()

    @abstractmethod
    def validate_name(self, name: str, at: Loc) -> ValidationProblem | None:
        """Return None for a valid name or an error at the given path."""

    def decode_name(self, name: str) -> tuple[str | None, dict[str, JSONValue] | None]:
        """Return the definition lookup key and any parameters encoded in `name`.

        For example, the v3 data type `r16` maps to `("r*", {"bits": 16})`.
        The key is None if `name` can only identify a definition internally.
        The parameters are None if the name encodes no configuration.
        """
        return name, None

    @abstractmethod
    def split_declaration(
        self, value: object
    ) -> tuple[str | None, Mapping[str, object] | None, Problems]:
        """Extract the name, configuration, and any parsing errors from `value`.

        Use None for any component that cannot be extracted. The caller
        validates the name separately.
        """

    @abstractmethod
    def validate_structure(self, value: object, loc: Loc = ()) -> Problems:
        """Return structural errors with paths relative to the declaration."""

    def reader_must_understand(self, json: JSONValue | UNSET) -> bool:
        """Return whether a reader must understand this declaration."""
        return True

    def mark_as_ignorable(self, written: JSONValue) -> JSONValue:
        """Preserve `"must_understand": false` in the serialized declaration.

        The default implementation returns `written` unchanged. Named v3
        declarations add `"must_understand": false` to the output object.
        """
        return written

    @abstractmethod
    def encode_declaration(self, name: str, configuration: Mapping[str, JSONValue]) -> JSONValue:
        """Serialize the name and configuration in the format's compact form."""

    def encode_unclaimed_declaration(
        self, json: JSONValue, name: str, configuration: Mapping[str, JSONValue]
    ) -> JSONValue:
        """Serialize a declaration that has no matching definition."""
        return self.encode_declaration(name, configuration)

    @abstractmethod
    def refine_json(
        self, data: object, loc: Loc, *, claimed: bool
    ) -> tuple[JSONValue | UNSET, Problems]:
        """Convert `data` to JSON and report errors that prevent further validation.

        Return `UNSET` if conversion fails. If the error list is empty, the
        caller can still validate the original input. `claimed` indicates
        whether the context found a matching definition.
        """

    def get_input_value(self, data: object) -> object:
        """Return the original value at the declaration's path for error reporting."""
        return data

    def validate_json(self, data: object, loc: Loc) -> Problems:
        """Return JSON validation errors for `data` at `loc`."""
        return refine_json(data, loc)[1]

    @abstractmethod
    def validate_configuration_without_definition(
        self, data: object, json: JSONValue | UNSET, loc: Loc
    ) -> Problems:
        """Check the configuration when no definition is available.

        The caller checks the envelope separately. For example, a v3 codec
        configuration must contain valid JSON even if the codec is unknown.
        """

    def format_undeclared_parameters_error(
        self, family: str, name: str, keys: Sequence[str]
    ) -> str:
        """Describe the parameters encoded in `name` that `family` does not support."""
        return (
            f"expected a name that {family!r} reads, got {shown(name)}, which encodes "
            f"{said(keys)} that it does not declare"
        )

    @abstractmethod
    def map_configuration_path(self, loc: Loc, place: Loc) -> Loc:
        """Map a configuration path to its location in the document.

        `loc` points to the declaration. An empty `place` refers to the
        entire configuration.
        """

    @abstractmethod
    def locate_name(self, loc: Loc) -> Loc:
        """Return the path to the name of an object declaration at `loc`."""


def may_name(envelope: Envelope, name: str) -> bool:
    """Return whether `envelope` allows `name` in a declaration."""
    return envelope.validate_name(name, ()) is None


def placed_in_document(
    envelope: Envelope, loc: Loc, problems: Sequence[ValidationProblem], *, written: bool
) -> Problems:
    """Translate configuration error paths to paths in the input document.

    `written` indicates whether the input includes a configuration. If a v3
    declaration omits `configuration`, report missing keys at `configuration`
    and errors for the entire configuration at the declaration itself.
    """
    at = envelope.map_configuration_path(loc, ())
    # `written` says whether the document writes a configuration. A declaration that
    # writes none, in an envelope whose configuration has a location of its own (a v3
    # codec written as its name alone), has an empty configuration that the document
    # does not hold. A member found missing from it is reported as the configuration
    # itself, missing, and a problem with the configuration as a whole is located at
    # the declaration.
    absent = not written and at != loc
    placed: list[ValidationProblem] = []
    for found in problems:
        place = found.loc[len(at) :]
        if not absent:
            there = envelope.map_configuration_path(loc, place)
        else:
            there = loc if len(place) == 0 else at
        placed.append(dataclasses.replace(found, loc=there))
    return tuple(placed)


__all__ = ["Envelope", "may_name", "placed_in_document"]
