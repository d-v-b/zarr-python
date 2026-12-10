"""Tests for `zarr_metadata.pydantic`, the optional pydantic field-type module.

The hand-rolled recipes in `test_pydantic.py` document how the integration
works; this module ships it. Instances are the CORE model classes (no
parallel hierarchy), so values interoperate freely with non-pydantic code.
"""

import json
import math
import sys
import warnings
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Annotated, Any, NotRequired

import pytest
from jsonschema import Draft202012Validator
from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError
from pydantic.json_schema import JsonSchemaMode
from typing_extensions import ReadOnly, TypedDict

import zarr_metadata.pydantic as zmp
from zarr_metadata._typed_json import typeddict_keys
from zarr_metadata.definition import AcceptedDeclaration, UnclaimedDeclaration
from zarr_metadata.json_schema import json_schema, node_metadata_json_schema_v3
from zarr_metadata.model import (
    ZarrV2ArrayMetadata,
    ZarrV2ConsolidatedMetadata,
    ZarrV2GroupMetadata,
    ZarrV3ArrayMetadata,
    ZarrV3ConsolidatedMetadata,
    ZarrV3GroupMetadata,
    read_node_metadata_v3,
)
from zarr_metadata.problems import ValidationProblem
from zarr_metadata.typed_json import JSONValue
from zarr_metadata.v2.array import ZarrV2ArrayMetadataJSON
from zarr_metadata.v2.definition import CORE_V2_CONTEXT, ZarrV2Context
from zarr_metadata.v2.group import ZarrV2GroupMetadataJSON
from zarr_metadata.v3 import ZarrV3NamedConfigJSON
from zarr_metadata.v3.codec.gzip import GZIP_CODEC
from zarr_metadata.v3.consolidated import (
    ZarrV3ConsolidatedMetadataEnvelopeJSON,
    ZarrV3ConsolidatedMetadataJSON,
)
from zarr_metadata.v3.definition import (
    CORE_AND_EXTENSIONS_CONTEXT,
    CORE_CONTEXT,
    ArrayExtraFieldDefinition,
    GroupExtraFieldDefinition,
    ZarrV3Context,
)

V3_ARRAY_DOC = dict(ZarrV3ArrayMetadata.create_default(shape=(4,)).to_json())
V2_ARRAY_DOC = dict(ZarrV2ArrayMetadata.create_default(shape=(4,), chunks=(2,)).to_json())
V3_GROUP_DOC = {"zarr_format": 3, "node_type": "group", "attributes": {"a": 1}}
V2_GROUP_DOC = {"zarr_format": 2, "attributes": {"a": 1}}
V3_CONSOLIDATED_DOC = {
    "kind": "inline",
    "must_understand": False,
    "metadata": {"a": dict(V3_ARRAY_DOC)},
}
V2_CONSOLIDATED_DOC = {
    "zarr_consolidated_format": 1,
    "metadata": {".zgroup": {"zarr_format": 2}},
}

FIELD_CASES = [
    pytest.param(zmp.ZarrV3ArrayMetadataField, ZarrV3ArrayMetadata, V3_ARRAY_DOC, id="array-v3"),
    pytest.param(zmp.ZarrV2ArrayMetadataField, ZarrV2ArrayMetadata, V2_ARRAY_DOC, id="array-v2"),
    pytest.param(zmp.ZarrV3GroupMetadataField, ZarrV3GroupMetadata, V3_GROUP_DOC, id="group-v3"),
    pytest.param(zmp.ZarrV2GroupMetadataField, ZarrV2GroupMetadata, V2_GROUP_DOC, id="group-v2"),
    pytest.param(
        zmp.ZarrV3ConsolidatedMetadataField,
        ZarrV3ConsolidatedMetadata,
        V3_CONSOLIDATED_DOC,
        id="consolidated-v3",
    ),
    pytest.param(
        zmp.ZarrV2ConsolidatedMetadataField,
        ZarrV2ConsolidatedMetadata,
        V2_CONSOLIDATED_DOC,
        id="consolidated-v2",
    ),
]


@pytest.mark.parametrize(("field_type", "model_cls", "doc"), FIELD_CASES)
def test_field_type_validates_and_dumps_canonically(
    field_type: object, model_cls: type, doc: dict[str, object]
) -> None:
    """Each field type parses its raw document into the CORE model class,
    passes existing instances through unchanged, and dumps the canonical
    document via to_json."""
    adapter = TypeAdapter(field_type)
    model = adapter.validate_python(doc)
    assert type(model) is model_cls
    assert adapter.validate_python(model) is model
    assert adapter.dump_python(model) == model.to_json()


def test_core_instances_interoperate() -> None:
    """A core model instance (e.g. returned by zarr-python) drops straight
    into a pydantic field — the reason the module ships Annotated aliases over
    the core classes rather than pydantic-aware subclasses."""

    class Manifest(BaseModel):
        metadata: zmp.ZarrV3ArrayMetadataField

    core = ZarrV3ArrayMetadata.from_json(V3_ARRAY_DOC)
    manifest = Manifest(metadata=core)
    assert manifest.metadata is core


def test_validation_error_carries_problems() -> None:
    """A defective document fails with the library's loc-annotated messages."""

    class Manifest(BaseModel):
        metadata: zmp.ZarrV3ArrayMetadataField

    doc = dict(V3_ARRAY_DOC)
    del doc["chunk_key_encoding"]
    with pytest.raises(ValidationError) as raised:
        Manifest.model_validate({"metadata": doc})
    (error,) = raised.value.errors()
    assert (error["type"], error["loc"], error["msg"]) == (
        "missing_key",
        ("metadata", "chunk_key_encoding"),
        "missing required key 'chunk_key_encoding'",
    )
    # For a missing key, the input is the object that lacks the key, as in pydantic's own errors.
    assert error["input"] == doc


def test_json_schema_generation() -> None:
    """model_json_schema works, describing the document form each field accepts."""

    class Manifest(BaseModel):
        metadata: zmp.ZarrV3ArrayMetadataField

    schema = Manifest.model_json_schema()
    metadata_schema = schema["$defs"]["ZarrV3ArrayMetadataJSON"]
    assert schema["properties"]["metadata"]["$ref"] == "#/$defs/ZarrV3ArrayMetadataJSON"
    assert metadata_schema["required"] == [
        "zarr_format",
        "node_type",
        "data_type",
        "shape",
        "chunk_grid",
        "chunk_key_encoding",
        "fill_value",
        "codecs",
    ]
    assert metadata_schema["properties"]["zarr_format"] == {
        "const": 3,
        "title": "Zarr Format",
        "type": "integer",
    }


def test_json_schema_generation_emits_no_warnings() -> None:
    """Consumers can generate every public integration schema without warning filters."""
    field_types = (
        zmp.ZarrV3ArrayMetadataField,
        zmp.ZarrV2ArrayMetadataField,
        zmp.ZarrV3GroupMetadataField,
        zmp.ZarrV2GroupMetadataField,
        zmp.ZarrV3ConsolidatedMetadataField,
        zmp.ZarrV2ConsolidatedMetadataField,
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for field_type in field_types:
            TypeAdapter(field_type).json_schema()


def test_v2_recursive_structured_dtype_is_in_pydantic_schema() -> None:
    """The schema accepts nested structured dtypes supported by the v2 specification."""
    doc = json.loads(json.dumps(V2_ARRAY_DOC))
    doc["dtype"] = [["outer", [["inner", "<i4"]]]]
    doc["fill_value"] = None
    adapter = TypeAdapter(zmp.ZarrV2ArrayMetadataField)

    assert adapter.validate_python(doc).dtype.to_json() == (("outer", (("inner", "<i4"),)),)
    assert Draft202012Validator(adapter.json_schema()).is_valid(doc)


def _assert_runtime_and_schema_reject(
    field_type: object, document: Mapping[str, JSONValue]
) -> None:
    adapter = TypeAdapter(field_type)
    with pytest.raises(ValidationError):
        adapter.validate_python(document)
    assert list(Draft202012Validator(adapter.json_schema()).iter_errors(document))


def test_v3_array_schema_rejects_empty_codecs() -> None:
    """The generated schema mirrors the runtime non-empty codec pipeline rule."""
    doc = json.loads(json.dumps(V3_ARRAY_DOC))
    doc["codecs"] = []

    _assert_runtime_and_schema_reject(zmp.ZarrV3ArrayMetadataField, doc)


def test_array_schemas_reject_negative_dimensions() -> None:
    """Both array schemas mirror the runtime non-negative dimension rule."""
    for field_type, source in (
        (zmp.ZarrV3ArrayMetadataField, V3_ARRAY_DOC),
        (zmp.ZarrV2ArrayMetadataField, V2_ARRAY_DOC),
    ):
        doc = json.loads(json.dumps(source))
        doc["shape"] = [-1]
        _assert_runtime_and_schema_reject(field_type, doc)


def test_v2_array_schema_allows_empty_filters() -> None:
    """The v2 schema, like the runtime, accepts an empty list, because the spec says "a list ... or null" (https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v2/v2.0.rst#L76-L79)."""
    doc = json.loads(json.dumps(V2_ARRAY_DOC))
    doc["filters"] = []
    adapter = TypeAdapter(zmp.ZarrV2ArrayMetadataField)

    assert adapter.validate_python(doc).filters == ()
    assert Draft202012Validator(adapter.json_schema()).is_valid(doc)


@pytest.mark.parametrize(
    "field", ["data_type", "chunk_grid", "chunk_key_encoding", "codecs", "storage_transformers"]
)
def test_v3_array_schema_rejects_false_at_every_extension_point(field: str) -> None:
    """No extension point of an array document can set `must_understand` to false, in the schema or at runtime."""
    doc = json.loads(json.dumps(V3_ARRAY_DOC))
    entry = {"name": "example", "must_understand": False}
    doc[field] = [entry] if field in ("codecs", "storage_transformers") else entry

    _assert_runtime_and_schema_reject(zmp.ZarrV3ArrayMetadataField, doc)


def test_declaration_schema_rejects_unknown_members() -> None:
    """Named-configuration envelopes are closed in both runtime and schema validation."""
    doc = json.loads(json.dumps(V3_ARRAY_DOC))
    doc["codecs"] = [{"name": "bytes", "unexpected": 1}]

    _assert_runtime_and_schema_reject(zmp.ZarrV3ArrayMetadataField, doc)


@pytest.mark.parametrize(
    ("field_type", "source"),
    [
        (zmp.ZarrV2GroupMetadataField, V2_GROUP_DOC),
        (zmp.ZarrV2ConsolidatedMetadataField, V2_CONSOLIDATED_DOC),
    ],
)
def test_v2_schema_rejects_unknown_document_members(
    field_type: object, source: dict[str, object]
) -> None:
    """Closed v2 merged documents expose their runtime boundary in JSON Schema."""
    doc = json.loads(json.dumps(source))
    doc["unexpected"] = 1

    _assert_runtime_and_schema_reject(field_type, doc)


def test_v2_array_schema_allows_unknown_document_members() -> None:
    """The v2 array document is open ("SHOULD be ignored", https://github.com/zarr-developers/zarr-specs/blob/fc7dd9c9beb5a50b87f9b08b00bf50fc0048482f/docs/v2/v2.0.rst#L91-L92) in both runtime and schema validation. An unknown member is kept as written."""
    doc = json.loads(json.dumps(V2_ARRAY_DOC))
    doc["unexpected"] = 1
    adapter = TypeAdapter(zmp.ZarrV2ArrayMetadataField)

    assert adapter.validate_python(doc).to_json()["unexpected"] == 1
    assert Draft202012Validator(adapter.json_schema()).is_valid(doc)


def test_v3_array_schema_allows_unknown_extension_fields() -> None:
    """Schema constraints do not close the v3 top-level extension namespace."""
    doc = json.loads(json.dumps(V3_ARRAY_DOC))
    doc["vendor_extension"] = {"anything": [1, 2]}
    adapter = TypeAdapter(zmp.ZarrV3ArrayMetadataField)

    held = adapter.validate_python(doc).extra_fields["vendor_extension"]
    assert held.to_json() == {"vendor_extension": {"anything": (1, 2)}}
    assert Draft202012Validator(adapter.json_schema()).is_valid(doc)


def test_json_roundtrip() -> None:
    """model_dump_json output re-validates to an equal pydantic model."""

    class Manifest(BaseModel):
        metadata: zmp.ZarrV3ArrayMetadataField

    manifest = Manifest.model_validate({"metadata": V3_ARRAY_DOC})
    assert Manifest.model_validate_json(manifest.model_dump_json()) == manifest


def test_core_package_does_not_import_pydantic() -> None:
    """Importing zarr_metadata (in a fresh interpreter) must not import
    pydantic: the integration is opt-in via zarr_metadata.pydantic."""
    import subprocess
    import sys

    code = "import sys, zarr_metadata; assert 'pydantic' not in sys.modules, 'leaked'"
    subprocess.run([sys.executable, "-c", code], check=True)


def test_a_non_finite_attribute_is_kept_by_constants_serialization() -> None:
    """Pydantic writes a non-finite number as `null` unless the enclosing
    model writes it the way the store does. The module docstring explains how."""

    class Manifest(BaseModel):
        model_config = ConfigDict(ser_json_inf_nan="constants")
        metadata: zmp.ZarrV3GroupMetadataField

    document = b'{"metadata": {"zarr_format": 3, "node_type": "group", "attributes": {"x": NaN}}}'
    written = Manifest.model_validate_json(document).model_dump_json()
    held = Manifest.model_validate_json(written).metadata.attributes["x"]
    assert isinstance(held, float)
    assert math.isnan(held)


# --- the scope a v3 field type reads in --------------------------------------

_WITH_ZSTD = ZarrV3ArrayMetadata.create_default(
    shape=(4,),
    codecs=({"name": "bytes"}, {"name": "zstd", "configuration": {"level": 3, "checksum": False}}),
).to_json()


@pytest.mark.parametrize(
    ("context", "read"),
    [
        (None, True),
        (CORE_CONTEXT, False),
        ({zmp.CONTEXT_KEY: CORE_CONTEXT}, False),
        ({"another validator's": 1}, True),
    ],
    ids=["none", "a-scope", "a-mapping-holding-one", "a-mapping-holding-none"],
)
def test_a_v3_field_type_reads_in_the_scope_the_validation_context_holds(
    context: object, read: bool
) -> None:
    """The field type reads in the scope from the validation context, which pydantic passes to every validator. `zstd` is an extension, so `CORE_CONTEXT` leaves it unclaimed."""
    model = TypeAdapter(zmp.ZarrV3ArrayMetadataField).validate_python(_WITH_ZSTD, context=context)
    assert isinstance(model.codecs[1], AcceptedDeclaration) is read


class _Bound(BaseModel):
    """A model whose field is read in `CORE_CONTEXT`, whatever the validation context holds."""

    metadata: Annotated[ZarrV3ArrayMetadata, zmp.InScope(CORE_CONTEXT)]


def test_a_field_bound_to_a_scope_reads_in_that_scope() -> None:
    """`Annotated[ZarrV3ArrayMetadata, InScope(CORE_CONTEXT)]` reads a document in `CORE_CONTEXT`, whatever the validation context holds, and reads an instance again in `CORE_CONTEXT`: an instance read in `CORE_CONTEXT` with `zstd` unclaimed stays as it is. The field writes the document as written, and a type checker sees the model class."""
    for context in (
        None,
        CORE_AND_EXTENSIONS_CONTEXT,
        {zmp.CONTEXT_KEY: CORE_AND_EXTENSIONS_CONTEXT},
    ):
        read = _Bound.model_validate({"metadata": _WITH_ZSTD}, context=context).metadata
        assert read.context == CORE_CONTEXT
        assert isinstance(read.codecs[1], UnclaimedDeclaration)
    held = ZarrV3ArrayMetadata(_WITH_ZSTD, context=CORE_CONTEXT)
    assert _Bound(metadata=held).metadata == held
    assert _Bound(metadata=held).model_dump()["metadata"] == held.to_json()


@pytest.mark.parametrize("mode", ["validation", "serialization"])
@pytest.mark.parametrize(
    ("bound", "field_type"),
    [
        (Annotated[ZarrV3ArrayMetadata, zmp.InScope(CORE_CONTEXT)], zmp.ZarrV3ArrayMetadataField),
        (Annotated[ZarrV3GroupMetadata, zmp.InScope(CORE_CONTEXT)], zmp.ZarrV3GroupMetadataField),
        (
            Annotated[ZarrV3ConsolidatedMetadata, zmp.InScope(CORE_CONTEXT)],
            zmp.ZarrV3ConsolidatedMetadataField,
        ),
        (
            Annotated[ZarrV2ArrayMetadata, zmp.InScope(CORE_V2_CONTEXT)],
            zmp.ZarrV2ArrayMetadataField,
        ),
        (
            Annotated[ZarrV2GroupMetadata, zmp.InScope(CORE_V2_CONTEXT)],
            zmp.ZarrV2GroupMetadataField,
        ),
        (
            Annotated[ZarrV2ConsolidatedMetadata, zmp.InScope(CORE_V2_CONTEXT)],
            zmp.ZarrV2ConsolidatedMetadataField,
        ),
    ],
    ids=[
        "array-v3",
        "group-v3",
        "consolidated-v3",
        "array-v2",
        "group-v2",
        "consolidated-v2",
    ],
)
def test_a_field_bound_to_a_scope_has_the_schema_of_its_field_type(
    bound: object,
    field_type: object,
    mode: JsonSchemaMode,
) -> None:
    """A field bound to a scope reads and writes the same documents as the field type of its model class, so its JSON Schema is the field type's, for validation and for serialization."""
    assert TypeAdapter(bound).json_schema(mode=mode) == TypeAdapter(field_type).json_schema(
        mode=mode
    )


def test_error_a_field_bound_to_a_scope_refuses_an_instance_it_reads_differently() -> None:
    """An instance read where `zstd` is claimed would lose that meaning in `CORE_CONTEXT`, so a field bound to `CORE_CONTEXT` refuses it with a `ValidationError`, rather than passing it through in its own scope."""
    with pytest.raises(ValidationError):
        _Bound(metadata=ZarrV3ArrayMetadata(_WITH_ZSTD, context=CORE_AND_EXTENSIONS_CONTEXT))


def test_error_a_field_bound_to_a_scope_of_the_other_format() -> None:
    """A field of a v3 model bound to a v2 scope is refused when pydantic builds its schema, as every v3 reader refuses a v2 scope."""
    with pytest.raises(TypeError, match="v3 document is read in a scope of that format"):
        TypeAdapter(Annotated[ZarrV3ArrayMetadata, zmp.InScope(CORE_V2_CONTEXT)])


def test_error_a_scope_given_to_validation_reads_an_instance_in_it() -> None:
    """A scope given in the validation context reads an instance again in that scope, as a bound field does, so an instance that would lose a meaning there is refused. With no scope given, an instance passes through unchanged."""
    adapter = TypeAdapter(zmp.ZarrV3ArrayMetadataField)
    instance = ZarrV3ArrayMetadata(_WITH_ZSTD, context=CORE_AND_EXTENSIONS_CONTEXT)
    assert adapter.validate_python(instance) is instance
    with pytest.raises(ValidationError):
        adapter.validate_python(instance, context=CORE_CONTEXT)


_READ_IN_SCOPE = [
    pytest.param(
        lambda value, context: TypeAdapter(zmp.ZarrV3ArrayMetadataField).validate_python(
            value, context=context
        ),
        id="validation-context",
    ),
    pytest.param(
        lambda value, context: TypeAdapter(
            Annotated[ZarrV3ArrayMetadata, zmp.InScope(context)]
        ).validate_python(value),
        id="in-scope",
    ),
]


@pytest.mark.parametrize("validate", _READ_IN_SCOPE)
def test_error_an_instance_a_scope_finds_problems_in_reports_each_one(validate: Any) -> None:  # noqa: ANN401 - a validating function
    """An instance read again in a scope that claims more can show problems its own scope did not check. pydantic gets one line error per problem, with the problem's kind as its type, at its location, and the value found there as its input, as for a document."""
    document: dict[str, Any] = dict(ZarrV3ArrayMetadata.create_default(shape=(4,)).to_json())
    document["codecs"] = (
        *document["codecs"],
        {"name": "gzip", "configuration": {"level": 99}},
        {"name": "zstd", "configuration": {"level": "x", "checksum": False}},
    )
    instance = ZarrV3ArrayMetadata(document, context=ZarrV3Context())
    with pytest.raises(ValidationError) as raised:
        validate(instance, CORE_AND_EXTENSIONS_CONTEXT)
    assert [(line["type"], line["loc"], line["input"]) for line in raised.value.errors()] == [
        ("invalid_value", ("codecs", 1, "configuration", "level"), 99),
        ("invalid_type", ("codecs", 2, "configuration", "level"), "x"),
    ]


@pytest.mark.parametrize("validate", _READ_IN_SCOPE)
def test_error_an_instance_a_scope_reads_differently_reports_each_conflict(validate: Any) -> None:  # noqa: ANN401 - a validating function
    """An instance read where `zstd` is claimed would lose that meaning in `CORE_CONTEXT`. pydantic gets one `scope_conflict` line error per conflict, at the declaration it is in, with that declaration as written as its input, and a message that names the codec."""
    instance = ZarrV3ArrayMetadata(_WITH_ZSTD, context=CORE_AND_EXTENSIONS_CONTEXT)
    with pytest.raises(ValidationError) as raised:
        validate(instance, CORE_CONTEXT)
    (line,) = raised.value.errors()
    assert (line["type"], line["loc"]) == ("scope_conflict", ("codecs", 1))
    assert line["input"] == instance.to_json()["codecs"][1]
    assert "zstd" in line["msg"]


_ZLIB_V2 = {"id": "zlib", "level": 1}


_V3_LISTING_WITH_ZSTD = ZarrV3ConsolidatedMetadata(
    {**V3_CONSOLIDATED_DOC, "metadata": {"a": _WITH_ZSTD}}, context=CORE_AND_EXTENSIONS_CONTEXT
)
_V2_LISTING_WITH_ZLIB = ZarrV2ConsolidatedMetadata(
    {
        "zarr_consolidated_format": 1,
        "metadata": {
            ".zgroup": {"zarr_format": 2},
            "a/.zarray": {**V2_ARRAY_DOC, "compressor": _ZLIB_V2},
        },
    },
    context=CORE_V2_CONTEXT,
)
_V2_WITHOUT_CODECS = ZarrV2Context(data_types=CORE_V2_CONTEXT.data_types.values())


@pytest.mark.parametrize(
    ("validate", "instance", "loc", "found", "named"),
    [
        pytest.param(
            lambda value: TypeAdapter(zmp.ZarrV3ConsolidatedMetadataField).validate_python(
                value, context=CORE_CONTEXT
            ),
            _V3_LISTING_WITH_ZSTD,
            ("metadata", "a", "codecs", 1),
            _WITH_ZSTD["codecs"][1],
            "zstd",
            id="v3-validation-context",
        ),
        pytest.param(
            lambda value: TypeAdapter(
                Annotated[ZarrV3ConsolidatedMetadata, zmp.InScope(CORE_CONTEXT)]
            ).validate_python(value),
            _V3_LISTING_WITH_ZSTD,
            ("metadata", "a", "codecs", 1),
            _WITH_ZSTD["codecs"][1],
            "zstd",
            id="v3-in-scope",
        ),
        pytest.param(
            lambda value: TypeAdapter(zmp.ZarrV2ConsolidatedMetadataField).validate_python(
                value, context={zmp.CONTEXT_KEY_V2: _V2_WITHOUT_CODECS}
            ),
            _V2_LISTING_WITH_ZLIB,
            ("metadata", "a/.zarray", "compressor"),
            _ZLIB_V2,
            "zlib",
            id="v2-validation-context",
        ),
        pytest.param(
            lambda value: TypeAdapter(
                Annotated[ZarrV2ConsolidatedMetadata, zmp.InScope(_V2_WITHOUT_CODECS)]
            ).validate_python(value),
            _V2_LISTING_WITH_ZLIB,
            ("metadata", "a/.zarray", "compressor"),
            _ZLIB_V2,
            "zlib",
            id="v2-in-scope",
        ),
    ],
)
def test_error_a_consolidated_instance_a_scope_reads_differently_reports_each_conflict(
    validate: Callable[[object], object],
    instance: object,
    loc: tuple[str | int, ...],
    found: object,
    named: str,
) -> None:
    """A consolidated instance read again in a scope that claims less would lose the meaning of a listed node's declaration, through a validation context or a field bound with `InScope`. pydantic gets one `scope_conflict` line error, located at the declaration inside the listed node, a node's path for v3 and its file for v2, with that declaration as written as its input, and a message that names the codec."""
    with pytest.raises(ValidationError) as raised:
        validate(instance)
    (line,) = raised.value.errors()
    assert (line["type"], line["loc"]) == ("scope_conflict", loc)
    assert line["input"] == found
    assert named in line["msg"]


@pytest.mark.parametrize(
    "annotation",
    [
        Annotated[ZarrV3ArrayMetadata | None, zmp.InScope(CORE_CONTEXT)],
        Annotated[dict[str, Any], zmp.InScope(CORE_CONTEXT)],
    ],
    ids=["an-optional-model", "a-dict"],
)
def test_error_in_scope_annotates_a_model_class(annotation: object) -> None:
    """`InScope` reads a document as one model class of this package, so annotating anything else, such as an optional model or a `dict`, is a `TypeError` when pydantic builds the schema."""
    with pytest.raises(TypeError, match="InScope annotates a model class of zarr_metadata.model"):
        TypeAdapter(annotation)


def test_error_in_scope_takes_a_scope() -> None:
    """`InScope` fixes a scope, so `None`, which elsewhere means the default scope, is a `TypeError` when it is built."""
    with pytest.raises(TypeError, match="InScope takes a ZarrV3Context or a ZarrV2Context"):
        zmp.InScope(None)  # pyright: ignore[reportArgumentType]


def test_error_a_validation_context_names_a_key_of_this_package_it_does_not_have() -> None:
    """A mapping validation context with a key that starts like this package's keys, but is not one of them, is a `TypeError`, so a misspelled key is not read as no scope at all."""
    with pytest.raises(TypeError, match="zarr_metadata_contxt"):
        TypeAdapter(zmp.ZarrV3ArrayMetadataField).validate_python(
            _WITH_ZSTD, context={"zarr_metadata_contxt": CORE_CONTEXT}
        )


def test_error_a_validation_context_holds_a_scope_that_is_not_one() -> None:
    with pytest.raises(TypeError, match=zmp.CONTEXT_KEY):
        TypeAdapter(zmp.ZarrV3ArrayMetadataField).validate_python(
            _WITH_ZSTD, context={zmp.CONTEXT_KEY: "CORE_CONTEXT"}
        )


def test_each_problem_is_a_line_error_of_pydantic_s() -> None:
    # Problems are reported the way pydantic reports its own errors: one line
    # error per problem, with the problem's kind as its type, at the problem's
    # loc under the field's loc, with the input found there and the expected
    # values. A message that contains JSON is kept unchanged.
    class Manifest(BaseModel):
        metadata: zmp.ZarrV3ArrayMetadataField

    doc = {
        **V3_ARRAY_DOC,
        "fill_value": {"a": 1},
        "codecs": [
            {"name": "bytes", "configuration": {"endian": "little"}},
            {"name": "gzip", "configuration": {"level": 12}},
        ],
    }
    with pytest.raises(ValidationError) as raised:
        Manifest.model_validate({"metadata": doc})
    errors = raised.value.errors()
    assert [(e["type"], e["loc"], e["input"]) for e in errors] == [
        ("invalid_value", ("metadata", "codecs", 1, "configuration", "level"), 12),
        ("invalid_type", ("metadata", "fill_value"), {"a": 1}),
    ]
    assert errors[1]["msg"] == 'expected an integer, got {"a": 1}'
    assert errors[0].get("ctx") == {"ge": 0, "le": 9}


def test_a_message_holding_a_ctx_placeholder_is_reported_as_it_is() -> None:
    # pydantic renders a message as a template over its ctx, with no way to
    # escape a placeholder. A document value written as `{expected}` would be
    # shown as the ctx's `expected`. So such a message is passed whole in the
    # ctx instead.
    doc = {**V3_ARRAY_DOC, "zarr_format": "{expected}"}
    with pytest.raises(ValidationError) as raised:
        TypeAdapter(zmp.ZarrV3ArrayMetadataField).validate_python(doc)
    (error,) = raised.value.errors()
    assert (error["type"], error["loc"], error["msg"]) == (
        "invalid_type",
        ("zarr_format",),
        'expected 3, got "{expected}"',
    )
    assert error.get("ctx") == {"expected": (3,), "message": 'expected 3, got "{expected}"'}


def test_a_ctx_key_named_message_yields_to_a_message_holding_a_placeholder() -> None:
    # The `message` key that carries the message goes last in the ctx, so no
    # ctx key after it is substituted into the carried text. When no message
    # needs to be carried, a ctx key named `message` is kept.
    ctx = {"message": "theirs", "expected": 3}
    problem = ValidationProblem(("a",), 'got "{expected}"', "invalid_value", ctx=ctx)
    error = ValidationError.from_exception_data("T", [zmp._line_error(problem, {"a": 1})]).errors()[
        0
    ]
    assert error["msg"] == 'got "{expected}"'
    assert error.get("ctx") == {"expected": 3, "message": 'got "{expected}"'}
    assert list(error.get("ctx", {})) == ["expected", "message"]
    plain = ValidationProblem(("a",), "got 1", "invalid_value", ctx=ctx)
    error = ValidationError.from_exception_data("T", [zmp._line_error(plain, {"a": 1})]).errors()[0]
    assert (error["msg"], error.get("ctx")) == ("got 1", ctx)


def test_a_line_error_for_what_a_problem_could_not_hold_reports_what_sits_there() -> None:
    # A problem holds no input when the value is not JSON that a reader walks
    # (here, an `AcceptedDeclaration` built by hand and placed among the codecs). The
    # line error then reports that object. For a missing key, the line error
    # reports the object that lacks the key.
    smuggled = AcceptedDeclaration(
        json="gzip", name="gzip", definition=GZIP_CODEC, configuration={"level": 1}
    )
    doc = {
        **V3_ARRAY_DOC,
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}, smuggled],
    }
    with pytest.raises(ValidationError) as raised:
        TypeAdapter(zmp.ZarrV3ArrayMetadataField).validate_python(doc)
    (error,) = raised.value.errors()
    assert (error["type"], error["loc"]) == ("invalid_type", ("codecs", 1))
    assert error["input"] is smuggled


def test_the_pydantic_schema_refuses_a_null_consolidated_metadata_as_the_reader_does() -> None:
    # The schema and the reader give the same result for `null` here: both refuse it.
    schema = TypeAdapter(zmp.ZarrV3GroupMetadataField).json_schema()
    document = {"zarr_format": 3, "node_type": "group", "consolidated_metadata": None}
    assert not Draft202012Validator(schema).is_valid(document)
    with pytest.raises(ValidationError):
        TypeAdapter(zmp.ZarrV3GroupMetadataField).validate_python(document)


def _no_problems(configuration: object, nested: object) -> Iterator[ValidationProblem]:
    """The rules of a definition of the test's own, which find no problem."""
    return iter(())


def test_the_pydantic_schema_types_an_extra_field_as_its_scope_claims_it() -> None:
    """A field's JSON Schema holds a member for each extra field its scope claims with a configuration of the package's own, typed as that configuration. So the schema of a group read in the default scope, or in `CORE_CONTEXT`, takes a `consolidated_metadata` that is the envelope the core spec fixes, and so does the schema of a group read in a scope whose own definition claims the member with that envelope. The schema of a group read in a scope that claims nothing takes any JSON there, as that scope's reader does."""
    null: dict[str, Any] = {"zarr_format": 3, "node_type": "group", "consolidated_metadata": None}
    inline = {**null, "consolidated_metadata": {"kind": "inline", "must_understand": False}}
    whole = {**null, "consolidated_metadata": {**inline["consolidated_metadata"], "metadata": {}}}
    mine = ZarrV3Context(
        group_extra_fields=[
            GroupExtraFieldDefinition(
                name="consolidated_metadata",
                configuration=ZarrV3ConsolidatedMetadataEnvelopeJSON,
                rules=_no_problems,
            )
        ]
    )
    scopes: dict[str, tuple[object, ZarrV3Context]] = {
        "default": (zmp.ZarrV3GroupMetadataField, CORE_AND_EXTENSIONS_CONTEXT),
        "core": (Annotated[ZarrV3GroupMetadata, zmp.InScope(CORE_CONTEXT)], CORE_CONTEXT),
        "mine": (Annotated[ZarrV3GroupMetadata, zmp.InScope(mine)], mine),
        "empty": (Annotated[ZarrV3GroupMetadata, zmp.InScope(ZarrV3Context())], ZarrV3Context()),
    }
    for name, (field_type, context) in scopes.items():
        validator = Draft202012Validator(TypeAdapter(field_type).json_schema())
        for document in (null, inline, whole):
            read = len(read_node_metadata_v3(document, context=context).problems) == 0
            assert validator.is_valid(document) is read, (name, document)
            assert read is (name == "empty" or document is whole)
    # A listed group is typed the same way inside consolidated metadata.
    listing = {"kind": "inline", "must_understand": False, "metadata": {"g": null}}
    listed = Draft202012Validator(TypeAdapter(zmp.ZarrV3ConsolidatedMetadataField).json_schema())
    assert not listed.is_valid(listing)
    assert listed.is_valid({**listing, "metadata": {"g": whole}})


class _OpenTool(TypedDict, closed=False):
    """An extra field's configuration that takes any other key."""

    must_understand: NotRequired[bool]
    tool: str


class _Scaled(TypedDict, closed=True):
    """An extra field's configuration that holds a number."""

    must_understand: NotRequired[bool]
    scale: float


class _CountsBase(TypedDict, extra_items=int):
    must_understand: NotRequired[bool]


class _Counts(_CountsBase):
    """An extra field's configuration whose base says what other keys it takes."""

    x: NotRequired[int]


class _Point(TypedDict, closed=True):
    x: ReadOnly[int]


class _Points(TypedDict, extra_items=ReadOnly[_Point]):
    """An extra field's configuration with `ReadOnly` on what other keys hold, and inside it."""

    must_understand: NotRequired[bool]


def _groups_holding(key: str, configuration: type) -> ZarrV3Context:
    """A scope whose groups hold `key`, an extra field of `configuration`, and no other."""
    claimed = GroupExtraFieldDefinition(name=key, configuration=configuration)
    return ZarrV3Context(group_extra_fields=[claimed])


_GROUP: dict[str, Any] = {"zarr_format": 3, "node_type": "group"}

_ARRAY: dict[str, Any] = json.loads(json.dumps(V3_ARRAY_DOC))
"""An array document as JSON holds it, with a list where the model holds a tuple."""

_OWN_TOOL: dict[str, Any] = {"tool": "x", "version": 2, "options": {"a": [1, 2]}}

_OWN_EXTRA_FIELDS = [
    pytest.param(
        ZarrV3GroupMetadata,
        _groups_holding("acme.tool", _OpenTool),
        {**_GROUP, "acme.tool": _OWN_TOOL},
        {**_GROUP, "acme.tool": {"tool": 5}},
        id="another-key-of-an-open-configuration",
    ),
    pytest.param(
        ZarrV3GroupMetadata,
        _groups_holding("acme.tool", _Scaled),
        {**_GROUP, "acme.tool": {"scale": 2}},
        {**_GROUP, "acme.tool": {"scale": "big"}},
        id="an-integer-where-a-number-is-held",
    ),
    pytest.param(
        ZarrV3GroupMetadata,
        _groups_holding("acme.tool", _Scaled),
        {**_GROUP, "acme.tool": {"scale": 2**70 + 1}},
        {**_GROUP, "acme.tool": {}},
        id="an-integer-past-a-float",
    ),
    pytest.param(
        ZarrV3GroupMetadata,
        _groups_holding("acme.tool", _Counts),
        {**_GROUP, "acme.tool": {"x": 1, "other": 5}},
        {**_GROUP, "acme.tool": {"other": "five"}},
        id="another-key-a-base-types",
    ),
    pytest.param(
        ZarrV3GroupMetadata,
        _groups_holding("acme.tool", _Points),
        {**_GROUP, "acme.tool": {"here": {"x": 1}}},
        {**_GROUP, "acme.tool": {"here": {"x": "one"}}},
        id="read-only-on-what-other-keys-hold",
    ),
    pytest.param(
        ZarrV3GroupMetadata,
        _groups_holding("consolidated_metadata", _OpenTool),
        {**_GROUP, "consolidated_metadata": _OWN_TOOL},
        {**_GROUP, "consolidated_metadata": {"tool": 5}},
        id="a-key-the-package-also-has-a-configuration-for",
    ),
    pytest.param(
        ZarrV3ArrayMetadata,
        CORE_CONTEXT.union(
            ZarrV3Context(
                array_extra_fields=[
                    ArrayExtraFieldDefinition(name="acme.tool", configuration=_OpenTool)
                ]
            )
        ),
        {**_ARRAY, "acme.tool": _OWN_TOOL},
        {**_ARRAY, "acme.tool": {"tool": 5}},
        id="an-extra-field-of-an-array",
    ),
]
"""A model class, a scope that claims an extra field with a configuration of the test's own, a document the scope reads, and one it refuses for what the extra field holds."""


@pytest.mark.parametrize(("cls", "scope", "document", "refused"), _OWN_EXTRA_FIELDS)
def test_a_field_writes_an_extra_field_of_the_user_s_own_as_it_was_read(
    cls: type[Any], scope: ZarrV3Context, document: dict[str, Any], refused: dict[str, Any]
) -> None:
    """A field read in a scope that claims an extra field with a configuration of the user's own reads the member by that definition, and writes it as it was read: every way of writing the field gives what `to_json` gives, so no key is dropped and no number is changed. pydantic is not given the configuration, which it does not read as the package does, whatever key the definition claims. So it builds the field without a warning, and the field's JSON Schema takes the document."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        adapter = TypeAdapter(Annotated[cls, zmp.InScope(scope)])
        model = adapter.validate_python(document)
        written = json.loads(json.dumps(model.to_json()))
        assert written == document
        # The model holds an array as a tuple, which JSON writes as a list.
        assert adapter.dump_python(model) == model.to_json()
        assert adapter.dump_python(model, mode="json") == written
        # The text is compared, since `2.0` equals `2` once it is read.
        assert adapter.dump_json(model) == json.dumps(written, separators=(",", ":")).encode()
        for mode in ("validation", "serialization"):
            assert Draft202012Validator(adapter.json_schema(mode=mode)).is_valid(document)


@pytest.mark.parametrize(("cls", "scope", "document", "refused"), _OWN_EXTRA_FIELDS)
def test_error_a_field_refuses_an_extra_field_of_the_user_s_own_by_its_definition(
    cls: type[Any], scope: ZarrV3Context, document: dict[str, Any], refused: dict[str, Any]
) -> None:
    """A field read in a scope that claims an extra field with a configuration of the user's own refuses a member the definition refuses. The field's JSON Schema does not hold the configuration, so the schema takes the document the field refuses."""
    adapter = TypeAdapter(Annotated[cls, zmp.InScope(scope)])
    with pytest.raises(ValidationError):
        adapter.validate_python(refused)
    for mode in ("validation", "serialization"):
        assert Draft202012Validator(adapter.json_schema(mode=mode)).is_valid(refused)


def _typed_dict_schemas(node: object, found: list[Mapping[str, Any]]) -> None:
    """Add to `found` each schema of a TypedDict in `node`, a pydantic core schema or a part of one."""
    if isinstance(node, Mapping):
        if node.get("type") == "typed-dict":
            found.append(node)
        for held in node.values():
            _typed_dict_schemas(held, found)
    elif isinstance(node, (list, tuple)):
        for held in node:
            _typed_dict_schemas(held, found)


_LISTING_SCOPES: dict[str, tuple[type[Any], ZarrV3Context, dict[str, Any]]] = {
    "a-group-under-another-key": (
        ZarrV3GroupMetadata,
        _groups_holding("acme.listing", ZarrV3ConsolidatedMetadataEnvelopeJSON),
        _GROUP,
    ),
    "an-array": (
        ZarrV3ArrayMetadata,
        CORE_CONTEXT.union(
            ZarrV3Context(
                array_extra_fields=[
                    ArrayExtraFieldDefinition(
                        name="acme.listing", configuration=ZarrV3ConsolidatedMetadataEnvelopeJSON
                    )
                ]
            )
        ),
        _ARRAY,
    ),
}
"""A model class, a scope that claims `acme.listing` with the package's configuration, and a document of the class that does not hold the member."""


@pytest.mark.parametrize(
    "given",
    [
        zmp.ZarrV3ArrayMetadataField,
        zmp.ZarrV3GroupMetadataField,
        zmp.ZarrV3ConsolidatedMetadataField,
        zmp.ZarrV2ArrayMetadataField,
        zmp.ZarrV2GroupMetadataField,
        zmp.ZarrV2ConsolidatedMetadataField,
        *(Annotated[cls, zmp.InScope(scope)] for cls, scope, _ in _LISTING_SCOPES.values()),
        *(zmp._for_schema(configuration) for configuration in zmp._TYPED_CONFIGURATIONS),
    ],
    ids=[
        "v3-array",
        "v3-group",
        "v3-consolidated",
        "v2-array",
        "v2-group",
        "v2-consolidated",
        *_LISTING_SCOPES,
        *(configuration.__name__ for configuration in zmp._TYPED_CONFIGURATIONS),
    ],
)
def test_pydantic_reads_each_typeddict_a_field_gives_it_as_the_package_does(given: object) -> None:
    """pydantic writes a document by the type a field gives it, and writes a key a TypedDict does not declare only when it reads the TypedDict as taking other keys. So in the schema pydantic builds for each field type, and for each configuration a field types a claimed member by, every TypedDict takes other keys when the public type of its name does, and forbids them when that type is closed. A public type that is open, which pydantic reads as ignoring other keys, fails here."""
    found: list[Mapping[str, Any]] = []
    _typed_dict_schemas(TypeAdapter(given).core_schema, found)
    assert len(found) != 0
    read = {(each["cls"].__name__, each["extra_behavior"]) for each in found}
    public = {getattr(sys.modules[each["cls"].__module__], each["cls"].__name__) for each in found}
    assert read == {
        (each.__name__, "forbid" if typeddict_keys(each).closed else "allow") for each in public
    }


@pytest.mark.parametrize(
    ("cls", "scope", "document"), _LISTING_SCOPES.values(), ids=_LISTING_SCOPES
)
def test_the_pydantic_schema_types_a_member_claimed_with_the_package_s_configuration(
    cls: type[Any], scope: ZarrV3Context, document: dict[str, Any]
) -> None:
    """A field's JSON Schema types a member by the package's configuration wherever a scope claims one with it: under a key other than `consolidated_metadata`, and in an array. The schema takes the member the field takes, and the field writes it, and a member no definition claims beside it, as they were read."""
    adapter = TypeAdapter(Annotated[cls, zmp.InScope(scope)])
    listing = {"kind": "inline", "must_understand": False, "metadata": {}}
    whole = {**document, "acme.listing": listing, "acme.other": {"must_understand": False, "a": 1}}
    model = adapter.validate_python(whole)
    assert adapter.dump_python(model, mode="json") == whole
    assert json.loads(adapter.dump_json(model)) == whole
    for mode in ("validation", "serialization"):
        assert Draft202012Validator(adapter.json_schema(mode=mode)).is_valid(whole)


@pytest.mark.parametrize(
    ("cls", "scope", "document"), _LISTING_SCOPES.values(), ids=_LISTING_SCOPES
)
def test_error_the_pydantic_schema_refuses_a_member_the_package_s_configuration_refuses(
    cls: type[Any], scope: ZarrV3Context, document: dict[str, Any]
) -> None:
    """A member a scope claims with the package's configuration is typed in the field's JSON Schema, so the schema refuses a member the field refuses: here one with no `metadata`."""
    adapter = TypeAdapter(Annotated[cls, zmp.InScope(scope)])
    short = {**document, "acme.listing": {"kind": "inline", "must_understand": False}}
    with pytest.raises(ValidationError):
        adapter.validate_python(short)
    for mode in ("validation", "serialization"):
        assert not Draft202012Validator(adapter.json_schema(mode=mode)).is_valid(short)


def test_fields_read_in_one_scope_share_the_types_of_their_documents() -> None:
    """Fields whose scopes claim the same extra fields give pydantic one type for a document, so a model that holds several of them writes each document's schema once, under the name of its TypedDict. A field read in a scope that gives the document other members, as `ZarrV3Context()` gives a group no `consolidated_metadata`, has a type of its own, and the model then names two types for the document, however many fields it holds. A scope that claims an extra field with a configuration of the user's own gives the document no member, so its fields share the type too."""

    class Manifest(BaseModel):
        array: zmp.ZarrV3ArrayMetadataField
        group: zmp.ZarrV3GroupMetadataField
        listing: zmp.ZarrV3ConsolidatedMetadataField
        core: Annotated[ZarrV3GroupMetadata, zmp.InScope(CORE_CONTEXT)]

    schema = Manifest.model_json_schema()
    assert {name for name in schema["$defs"] if "Metadata" in name} == {
        "ZarrV3ArrayMetadataJSON",
        "ZarrV3GroupMetadataJSON",
        "ZarrV3ConsolidatedMetadataJSON",
        "ZarrV3ConsolidatedMetadataEnvelopeJSON",
    }
    assert schema["properties"]["group"]["$ref"] == schema["properties"]["core"]["$ref"]

    class Mixed(Manifest):
        bare: Annotated[ZarrV3GroupMetadata, zmp.InScope(ZarrV3Context())]
        tool: Annotated[
            ZarrV3GroupMetadata,
            zmp.InScope(CORE_CONTEXT.union(_groups_holding("acme.tool", _OpenTool))),
        ]

    mixed = Mixed.model_json_schema()
    groups = {name for name in mixed["$defs"] if "ZarrV3GroupMetadataJSON" in name}
    assert len(groups) == 2
    listed = mixed["$defs"]["ZarrV3ConsolidatedMetadataJSON"]["properties"]["metadata"]
    refs = {each["$ref"] for each in listed["additionalProperties"]["anyOf"]}
    assert mixed["properties"]["group"]["$ref"] in refs
    assert mixed["properties"]["group"]["$ref"] == mixed["properties"]["core"]["$ref"]
    assert mixed["properties"]["group"]["$ref"] == mixed["properties"]["tool"]["$ref"]
    assert mixed["properties"]["bare"]["$ref"] != mixed["properties"]["group"]["$ref"]


@pytest.mark.parametrize(
    "field_type",
    [
        zmp.ZarrV3ArrayMetadataField,
        zmp.ZarrV3GroupMetadataField,
        zmp.ZarrV3ConsolidatedMetadataField,
        zmp.ZarrV2ArrayMetadataField,
        zmp.ZarrV2GroupMetadataField,
        zmp.ZarrV2ConsolidatedMetadataField,
        Annotated[ZarrV3ArrayMetadata, zmp.InScope(CORE_CONTEXT)],
    ],
    ids=[
        "v3-array",
        "v3-group",
        "v3-consolidated",
        "v2-array",
        "v2-group",
        "v2-consolidated",
        "in-scope",
    ],
)
def test_a_field_type_builds_its_schema_without_a_warning(field_type: object) -> None:
    """pydantic warns that it does not keep a `ReadOnly` item of a TypedDict from being changed, and the public document types have such items. A field type reads every document with the package's reader, and gives pydantic the document's type, with no `ReadOnly` item, to write a JSON Schema from and to write a document by. So building a field's schema raises no warning."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        adapter = TypeAdapter(field_type)
        adapter.json_schema(mode="validation")
        adapter.json_schema(mode="serialization")


def test_a_field_type_leaves_pydantic_s_warning_for_a_type_of_the_user_s_own() -> None:
    """A field type does not filter pydantic's warning about a `ReadOnly` item. A model that holds a field type, and after it a field of a TypedDict with such an item, is still warned about that field."""
    with pytest.warns(UserWarning, match="using the `ReadOnly` qualifier"):

        class Manifest(BaseModel):
            array: zmp.ZarrV3ArrayMetadataField
            mine: ZarrV3NamedConfigJSON

    assert set(Manifest.model_fields) == {"array", "mine"}


def test_a_line_error_for_a_document_past_the_cap_renders() -> None:
    # The depth problem holds no input. The line error reports the subtree
    # at its loc. pydantic renders it like any other input: truncated in
    # `str` and whole in `json`.
    deep: dict[str, object] = {}
    for _ in range(2_000):
        deep = {"a": deep}
    with pytest.raises(ValidationError) as raised:
        TypeAdapter(zmp.ZarrV3ArrayMetadataField).validate_python(
            {**V3_ARRAY_DOC, "attributes": deep}
        )
    (error,) = raised.value.errors()
    assert (error["type"], len(error["loc"])) == ("invalid_value", 256)
    assert "nested deeper" in str(raised.value)
    assert json.loads(raised.value.json())[0]["type"] == "invalid_value"


@pytest.mark.parametrize("declaration", ["Foo/bar", "", "r*", {"name": "Int8"}])
def test_the_pydantic_schema_names_an_extension_as_the_reader_does(declaration: object) -> None:
    # The schema that pydantic generates checks a name the same way the reader does.
    schema = TypeAdapter(zmp.ZarrV3ArrayMetadataField).json_schema()
    # Use arrays as lists, as JSON parses them, because `jsonschema` does not accept a tuple.
    document: dict[str, Any] = json.loads(json.dumps(V3_ARRAY_DOC))
    assert Draft202012Validator(schema).is_valid(document)
    named: dict[str, Any] = {**document, "data_type": declaration}
    assert not Draft202012Validator(schema).is_valid(named)
    with pytest.raises(ValidationError):
        TypeAdapter(zmp.ZarrV3ArrayMetadataField).validate_python(named)


def test_v2_field_types_read_in_the_validation_contexts_scope() -> None:
    """The v2 declaration types read a document in the scope that the validation context holds. The context is either a `Context` itself or holds one in its `zarr_metadata_context_v2` item. When it holds none, they read in `CORE_V2_CONTEXT`. The v3 declaration types work the same way."""
    from zarr_metadata.definition import UnclaimedDeclaration
    from zarr_metadata.v2.data_type.scalar import UINT_DATA_TYPE_V2
    from zarr_metadata.v2.definition import CORE_V2_CONTEXT, ZarrV2Context

    adapter = TypeAdapter(zmp.ZarrV2ArrayMetadataField)
    doc = json.loads(json.dumps(V2_ARRAY_DOC))
    assert adapter.validate_python(doc).context is CORE_V2_CONTEXT
    small = ZarrV2Context(data_types=[UINT_DATA_TYPE_V2])
    read = adapter.validate_python({**doc, "compressor": {"id": "zlib"}}, context=small)
    assert read.context is small
    assert isinstance(read.compressor, UnclaimedDeclaration)
    held = adapter.validate_python(doc, context={"zarr_metadata_context_v2": small})
    assert held.context is small
    group = TypeAdapter(zmp.ZarrV2GroupMetadataField).validate_python(V2_GROUP_DOC, context=small)
    assert group.context is small


def test_each_format_reads_in_its_own_context_key() -> None:
    """A mapping context gives each format's scope under its own key: `zarr_metadata_context` for v3 and `zarr_metadata_context_v2` for v2. So a v3 scope given for the v3 declarations leaves the v2 declarations in `CORE_V2_CONTEXT`. A bare `Context` is the scope for every declaration type."""
    from zarr_metadata.definition import UnclaimedDeclaration
    from zarr_metadata.v2.data_type.scalar import UINT_DATA_TYPE_V2
    from zarr_metadata.v2.definition import CORE_V2_CONTEXT, ZarrV2Context
    from zarr_metadata.v3.definition import CORE_AND_EXTENSIONS_CONTEXT

    adapter = TypeAdapter(zmp.ZarrV2ArrayMetadataField)
    doc = json.loads(json.dumps(V2_ARRAY_DOC))
    small = ZarrV2Context(data_types=[UINT_DATA_TYPE_V2])
    v3_only = adapter.validate_python(
        doc, context={"zarr_metadata_context": CORE_AND_EXTENSIONS_CONTEXT}
    )
    assert v3_only.context is CORE_V2_CONTEXT
    with pytest.raises(ValidationError):
        adapter.validate_python(
            {**doc, "fill_value": "garbage"},
            context={"zarr_metadata_context": CORE_AND_EXTENSIONS_CONTEXT},
        )
    own = adapter.validate_python(doc, context={"zarr_metadata_context_v2": small})
    assert own.context is small
    bare = adapter.validate_python({**doc, "compressor": {"id": "zlib"}}, context=small)
    assert bare.context is small
    assert isinstance(bare.compressor, UnclaimedDeclaration)
    assert zmp.CONTEXT_KEY_V2 == "zarr_metadata_context_v2"


_TESTS = Path(__file__).parent.parent
_NODE_SCHEMA_V3 = node_metadata_json_schema_v3(context=ZarrV3Context())
_SCHEMA_PAIRS: dict[str, tuple[object, Mapping[str, Any], str]] = {
    "v3-array": (zmp.ZarrV3ArrayMetadataField, _NODE_SCHEMA_V3, "v3/array"),
    "v3-group": (zmp.ZarrV3GroupMetadataField, _NODE_SCHEMA_V3, "v3/group"),
    "v3-consolidated": (
        zmp.ZarrV3ConsolidatedMetadataField,
        json_schema(ZarrV3ConsolidatedMetadataJSON),
        "v3/consolidated",
    ),
    "v2-array": (zmp.ZarrV2ArrayMetadataField, json_schema(ZarrV2ArrayMetadataJSON), "v2/array"),
    "v2-group": (zmp.ZarrV2GroupMetadataField, json_schema(ZarrV2GroupMetadataJSON), "v2/group"),
}


def _variants(document: dict[str, Any]) -> Iterator[dict[str, Any]]:
    """The document, and copies of it that break one rule each."""
    yield document
    for key in ("data_type", "chunk_grid", "chunk_key_encoding"):
        if isinstance(document.get(key), dict):
            yield {**document, key: {**document[key], "name": "Not A Name"}}
            yield {**document, key: {**document[key], "must_understand": False}}
            yield {**document, key: {**document[key], "must_understand": True}}
            yield {**document, key: {**document[key], "extra": 1}}
            yield {**document, key: "Not A Name"}
    for key in ("codecs", "storage_transformers"):
        held = document.get(key, [])
        yield {**document, key: [*held, "Not A Name"]}
        yield {**document, key: [*held, {"name": "acme", "must_understand": False}]}
        yield {**document, key: [*held, {"name": "acme", "configuration": 5}]}
        yield {**document, key: [*held, {"name": "acme", "configuration": {}}]}
    if "codecs" in document:
        yield {**document, "codecs": []}
    if "metadata" in document:
        yield {**document, "metadata": {**document["metadata"], "more": 5}}
        yield {**document, "metadata": 5}
    yield {**document, "extra": 1}
    for key in ("shape", "chunks"):
        if key in document:
            yield {**document, key: [-1] * len(document[key])}
    yield {**document, "zarr_format": 7}


_V2_LISTINGS = sorted((_TESTS / "v2" / "consolidated").glob("*.json"))


@pytest.mark.parametrize(
    ("key", "entry"),
    [
        ("README", "text"),
        ("more", 5),
        ("more", None),
        ("a/.zmetadata", [1, 2]),
        ("orphan/.zattrs", None),
        ("orphan/.zattrs", {"a": 1}),
    ],
    ids=["text", "a-number", "null", "an-array", "an-orphan-null", "orphan-attributes"],
)
@pytest.mark.parametrize("mode", ["validation", "serialization"])
def test_the_pydantic_schema_of_a_v2_listing_takes_each_entry_the_reader_keeps(
    key: str, entry: JSONValue, mode: JsonSchemaMode
) -> None:
    """The reader of a `.zmetadata` document keeps an entry of `metadata` that names no node's file, whatever JSON it holds, and an attributes entry with no node beside it. The field's schema takes any JSON value for an entry, so it accepts each such document, which the field accepts, and the document the field writes, which it writes without a warning."""
    adapter = TypeAdapter(zmp.ZarrV2ConsolidatedMetadataField)
    schema = Draft202012Validator(adapter.json_schema(mode=mode))
    assert _V2_LISTINGS != []
    for path in _V2_LISTINGS:
        document = json.loads(path.read_text())
        changed: dict[str, Any] = {**document, "metadata": {**document["metadata"], key: entry}}
        model = adapter.validate_python(changed)
        assert schema.is_valid(changed), path.name
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            written = adapter.dump_python(model, mode="json")
        assert written == changed
        assert schema.is_valid(written), path.name


@pytest.mark.parametrize(
    "change",
    [{"extra": 1}, {"metadata": 5}, {"zarr_consolidated_format": 2}],
    ids=["another-key", "metadata-that-is-not-an-object", "another-format"],
)
def test_the_pydantic_schema_of_a_v2_listing_refuses_what_the_reader_refuses(
    change: dict[str, Any],
) -> None:
    """The field's schema of a `.zmetadata` document is closed, holds an object as `metadata` and names format `1`, as the reader requires: a document that breaks one of these is refused by the field and by its schema."""
    adapter = TypeAdapter(zmp.ZarrV2ConsolidatedMetadataField)
    schema = Draft202012Validator(adapter.json_schema())
    for path in _V2_LISTINGS:
        changed = {**json.loads(path.read_text()), **change}
        assert not schema.is_valid(changed), path.name
        with pytest.raises(ValidationError):
            adapter.validate_python(changed)


@pytest.mark.parametrize(
    ("field_type", "schema", "corpus"), list(_SCHEMA_PAIRS.values()), ids=list(_SCHEMA_PAIRS)
)
def test_the_pydantic_schema_agrees_with_the_package_schema(
    field_type: object, schema: Mapping[str, Any], corpus: str
) -> None:
    """Pydantic writes a field type's JSON Schema from the public TypedDict of its document, the type the package's own schema is written from. Each fixture document, and each copy of it that breaks one rule, is accepted by the pydantic field type's schema exactly when `zarr_metadata.json_schema` accepts it, so pydantic reads the types as the package does."""
    ours = Draft202012Validator(schema)
    theirs = Draft202012Validator(TypeAdapter(field_type).json_schema())
    documents = sorted((_TESTS / corpus).glob("*.json"))
    assert documents != []
    for path in documents:
        for document in _variants(json.loads(path.read_text())):
            assert theirs.is_valid(document) == ours.is_valid(document), (path.name, document)
