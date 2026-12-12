"""Unit tests for CreateIndexRequest and ConfigureIndexRequest (2026-07)."""

from __future__ import annotations

import msgspec
import pytest

from pinecone.errors import PineconeError, PineconeTypeError, PineconeValueError
from pinecone.models.indexes.requests import (
    ConfigureIndexRequest,
    CreateIndexRequest,
)
from pinecone.models.indexes.schema import (
    DenseVectorField,
    FullTextSearchConfig,
    IndexSchema,
    StringField,
)

_SCHEMA = {"fields": {"vec": {"type": "dense_vector", "dimension": 1536, "metric": "cosine"}}}


def test_create_request_with_schema_only() -> None:
    req = CreateIndexRequest(schema=_SCHEMA)
    assert req.name is None
    assert req.deployment is None
    assert req.read_capacity is None
    assert req.deletion_protection is None
    assert req.tags is None


def test_create_request_full() -> None:
    req = CreateIndexRequest(
        schema=_SCHEMA,
        name="my-index",
        deployment={"deployment_type": "managed", "cloud": "aws", "region": "us-east-1"},
        read_capacity={"mode": "OnDemand"},
        deletion_protection="enabled",
        tags={"env": "prod"},
        cmek_id="arn:aws:kms:us-east-1:123456789012:key/mrk-abc123",
    )
    result = msgspec.to_builtins(req)
    assert result["name"] == "my-index"
    assert result["deletion_protection"] == "enabled"
    assert result["tags"] == {"env": "prod"}
    assert result["deployment"]["deployment_type"] == "managed"
    assert result["deployment"]["cloud"] == "aws"
    assert result["deployment"]["region"] == "us-east-1"
    assert result["read_capacity"] == {"mode": "OnDemand"}
    assert result["cmek_id"] == "arn:aws:kms:us-east-1:123456789012:key/mrk-abc123"


def test_create_request_serialization_omits_none() -> None:
    req = CreateIndexRequest(schema=_SCHEMA, name="idx")
    result = msgspec.to_builtins(req)
    assert set(result.keys()) == {"schema", "name"}


def test_create_request_accepts_typed_schema() -> None:
    schema = IndexSchema(
        fields={
            "vec": DenseVectorField(dimension=1536, metric="cosine"),
            "text": StringField(full_text_search=FullTextSearchConfig()),
        }
    )
    req = CreateIndexRequest(schema=schema)
    result = msgspec.to_builtins(req)
    assert result["schema"]["fields"]["vec"]["type"] == "dense_vector"
    assert result["schema"]["fields"]["text"]["type"] == "string"


def test_create_request_source_fields_serialized() -> None:
    req = CreateIndexRequest(
        schema=_SCHEMA,
        source_collection="movie-embeddings",
    )
    result = msgspec.to_builtins(req)
    assert result["source_collection"] == "movie-embeddings"
    assert "source_backup_id" not in result


def test_configure_request_all_optional() -> None:
    req = ConfigureIndexRequest()
    result = msgspec.to_builtins(req)
    assert result == {}


def test_configure_request_partial_tags_only() -> None:
    req = ConfigureIndexRequest(tags={"env": "staging"})
    result = msgspec.to_builtins(req)
    assert result == {"tags": {"env": "staging"}}


def test_configure_request_empty_string_tag_passthrough_for_deletion() -> None:
    req = ConfigureIndexRequest(tags={"env": "", "team": "ml"})
    result = msgspec.to_builtins(req)
    assert result == {"tags": {"env": "", "team": "ml"}}
    assert msgspec.json.encode(req) == b'{"tags":{"env":"","team":"ml"}}'


def test_configure_request_deployment_partial_update() -> None:
    req = ConfigureIndexRequest(deployment={"replicas": 3, "pod_type": "p2.x1"})
    result = msgspec.to_builtins(req)
    assert set(result.keys()) == {"deployment"}
    assert result["deployment"] == {"replicas": 3, "pod_type": "p2.x1"}


def test_configure_request_read_capacity_only_stays_sparse() -> None:
    req = ConfigureIndexRequest(
        read_capacity={
            "mode": "Dedicated",
            "dedicated": {"node_type": "t1", "scaling": "Manual", "manual": {"shards": 2}},
        }
    )
    result = msgspec.to_builtins(req)
    assert set(result.keys()) == {"read_capacity"}


class TestCreateRequestValidation:
    def test_empty_field_name_rejected(self) -> None:
        with pytest.raises(PineconeValueError, match="1-64 bytes") as exc_info:
            CreateIndexRequest(schema={"fields": {"": {"type": "dense_vector"}}})
        assert type(exc_info.value) is PineconeValueError

    def test_leading_underscore_accepted(self) -> None:
        req = CreateIndexRequest(
            schema={"fields": {"_values": {"type": "dense_vector", "dimension": 8}}}
        )
        assert "_values" in req.schema["fields"]  # type: ignore[index]

    def test_leading_dollar_accepted(self) -> None:
        req = CreateIndexRequest(schema={"fields": {"$and": {"type": "dense_vector"}}})
        assert "$and" in req.schema["fields"]  # type: ignore[index]

    def test_encoded_body_preserves_underscore_prefixed_name(self) -> None:
        req = CreateIndexRequest(
            schema={"fields": {"_values": {"type": "dense_vector", "dimension": 8}}}
        )
        result = msgspec.to_builtins(req)
        assert result["schema"]["fields"] == {"_values": {"type": "dense_vector", "dimension": 8}}

    def test_non_str_field_key_raises_pinecone_value_error(self) -> None:
        with pytest.raises(PineconeValueError, match="expected a str key") as exc_info:
            CreateIndexRequest(schema={"fields": {123: {"type": "dense_vector"}}})
        message = str(exc_info.value)
        assert "123" in message
        assert "int" in message
        assert type(exc_info.value) is PineconeValueError

    def test_over_64_chars_rejected(self) -> None:
        long_name = "f" * 65
        with pytest.raises(PineconeValueError, match="exceeds") as exc_info:
            CreateIndexRequest(schema={"fields": {long_name: {"type": "dense_vector"}}})
        assert type(exc_info.value) is PineconeValueError

    def test_64_chars_accepted(self) -> None:
        ok_name = "f" * 64
        req = CreateIndexRequest(
            schema={"fields": {ok_name: {"type": "dense_vector", "dimension": 3}}}
        )
        assert ok_name in req.schema["fields"]  # type: ignore[index]

    def test_multibyte_name_under_64_chars_but_over_64_bytes_rejected(self) -> None:
        name = "文" * 40
        with pytest.raises(PineconeValueError, match="exceeds") as exc_info:
            CreateIndexRequest(schema={"fields": {name: {"type": "dense_vector"}}})
        message = str(exc_info.value)
        assert "120 UTF-8 bytes" in message
        assert type(exc_info.value) is PineconeValueError

    def test_multibyte_name_over_64_bytes_rejected_on_typed_schema_path(self) -> None:
        name = "文" * 40
        schema = IndexSchema(fields={name: DenseVectorField(dimension=3, metric="cosine")})
        with pytest.raises(PineconeValueError, match="exceeds"):
            CreateIndexRequest(schema=schema)

    def test_multibyte_name_within_64_bytes_accepted(self) -> None:
        ok_name = "文" * 21
        req = CreateIndexRequest(
            schema={"fields": {ok_name: {"type": "dense_vector", "dimension": 3}}}
        )
        assert ok_name in req.schema["fields"]  # type: ignore[index]

    def test_surrogate_field_name_rejected_with_pinecone_value_error(self) -> None:
        name = "vec\ud800"
        with pytest.raises(PineconeValueError, match="surrogate") as exc_info:
            CreateIndexRequest(schema={"fields": {name: {"type": "dense_vector"}}})
        assert repr(name) in str(exc_info.value)
        assert type(exc_info.value) is PineconeValueError

    def test_error_message_names_field_and_value(self) -> None:
        with pytest.raises(PineconeValueError) as exc_info:
            CreateIndexRequest(schema={"fields": {"f" * 65: {"type": "dense_vector"}}})
        message = str(exc_info.value)
        assert "f" * 65 in message
        assert "Shorten" in message

    @pytest.mark.parametrize(
        "field_name",
        ["", "f" * 65],
        ids=["empty", "over-64-chars"],
    )
    def test_schema_field_name_raises_pinecone_value_error(self, field_name: str) -> None:
        """A rejected schema field name must be catchable as the documented type.

        ``create()`` documents ``PineconeValueError`` for a malformed schema
        dict, so ``except PineconeValueError`` has to catch this. The exact-type
        assertion is what fails if the raise reverts to a bare ``ValueError`` --
        ``pytest.raises(ValueError)`` alone passes either way, because
        ``PineconeValueError`` subclasses ``ValueError``.
        """
        with pytest.raises(PineconeValueError) as exc_info:
            CreateIndexRequest(schema={"fields": {field_name: {"type": "dense_vector"}}})
        assert type(exc_info.value) is PineconeValueError
        assert isinstance(exc_info.value, ValueError)

    @pytest.mark.parametrize(
        "field_name",
        ["", "f" * 65],
        ids=["empty", "over-64-chars"],
    )
    def test_schema_field_name_caught_as_pinecone_error(self, field_name: str) -> None:
        with pytest.raises(PineconeError):
            CreateIndexRequest(schema={"fields": {field_name: {"type": "dense_vector"}}})

    @pytest.mark.parametrize("deployment_type", ["MANAGED", "Pod", "serverless", "edge"])
    def test_an_unknown_deployment_type_is_kept_for_the_server(self, deployment_type: str) -> None:
        req = CreateIndexRequest(
            schema=_SCHEMA, deployment={"deployment_type": deployment_type, "cloud": "aws"}
        )

        sent = msgspec.to_builtins(req)["deployment"]
        assert sent == {"deployment_type": deployment_type, "cloud": "aws"}

    def test_a_deployment_type_that_is_not_a_string_raises_a_type_error(self) -> None:
        with pytest.raises(PineconeTypeError, match="deployment_type must be a string"):
            CreateIndexRequest(schema=_SCHEMA, deployment={"deployment_type": 5})

    def test_valid_deployment_types_accepted(self) -> None:
        for deployment_type in ("managed", "pod", "byoc"):
            CreateIndexRequest(schema=_SCHEMA, deployment={"deployment_type": deployment_type})

    def test_dotted_and_unicode_names_accepted(self) -> None:
        CreateIndexRequest(
            schema={
                "fields": {
                    "my.field": {"type": "dense_vector", "dimension": 3},
                    "résumé": {"type": "string", "full_text_search": {}},
                }
            }
        )
