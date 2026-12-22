"""ApiError.reason, details, code and typed_details (API version 2026-10).

``CAPTURES`` replays error responses recorded from two control planes. The
``with-reason`` server sends ``reason`` and ``details`` at 2026-10; the
``without-reason`` server sends the 2026-07 body shape at both versions. Each
entry is named ``<case>--<server>--<api version>``.
"""

from __future__ import annotations

import http
import pickle
import warnings
from typing import Any

import httpx
import pytest
import respx

import pinecone
import pinecone.errors
from pinecone._internal.backups_helpers import annotate_plan_gated_forbidden
from pinecone._internal.bulk.classify import is_retryable
from pinecone._internal.config import PineconeConfig
from pinecone._internal.constants import CONTROL_PLANE_API_VERSION
from pinecone._internal.http_client import AsyncHTTPClient, HTTPClient, _raise_for_status
from pinecone.errors.exceptions import (
    ApiError,
    ConflictError,
    ErrorDetails,
    ErrorReason,
    FailedPreconditionError,
    ForbiddenError,
    NotFoundError,
    PayloadTooLargeError,
    PaymentRequiredError,
    PineconeValueError,
    RateLimitError,
    ServiceError,
    UnauthorizedError,
)

BASE_URL = "https://api.pinecone.io"

CAPTURES: list[tuple[str, int, dict[str, Any]]] = [
    (
        "configure-drn-auto-min-gt-max--with-reason--2026-07",
        400,
        {
            "error": {
                "code": "INVALID_ARGUMENT",
                "message": "Replica autoscaling ('scaling': 'Auto') can't be configured with API "
                "version 2026-07. To configure it, upgrade to a Pinecone SDK that "
                "supports API version 2026-10 or later. If you call the API directly, "
                "set the X-Pinecone-Api-Version header to 2026-10 or later.",
            },
            "status": 400,
        },
    ),
    (
        "configure-drn-auto-min-gt-max--with-reason--2026-10",
        400,
        {
            "error": {
                "code": "INVALID_ARGUMENT",
                "details": {
                    "actual_value": 2,
                    "field_path": "read_capacity.dedicated.auto.max_replicas",
                    "related_field_path": "read_capacity.dedicated.auto.min_replicas",
                    "related_value": 5,
                    "relation": "greater_than",
                },
                "message": "'dedicated.auto.max_replicas' (2) must be greater than "
                "'dedicated.auto.min_replicas' (5). Raise 'max_replicas' above 5, or "
                "lower 'min_replicas'.",
                "reason": "FIELD_VALUES_CONFLICT",
            },
            "status": 400,
        },
    ),
    (
        "configure-drn-auto-min-gt-max--without-reason--2026-07",
        400,
        {
            "error": {
                "code": "INVALID_ARGUMENT",
                "message": "Replica autoscaling ('scaling': 'Auto') can't be configured with API "
                "version 2026-07. To configure it, upgrade to a Pinecone SDK that "
                "supports API version 2026-10 or later. If you call the API directly, "
                "set the X-Pinecone-Api-Version header to 2026-10 or later.",
            },
            "status": 400,
        },
    ),
    (
        "configure-drn-auto-min-gt-max--without-reason--2026-10",
        400,
        {
            "error": {
                "code": "INVALID_ARGUMENT",
                "message": "max_replicas must be >= min_replicas",
            },
            "status": 400,
        },
    ),
    (
        "configure-tag-value-number--with-reason--2026-07",
        400,
        {
            "error": {
                "code": "INVALID_ARGUMENT",
                "message": 'Tags validation error: Value for key "team" is not a string',
            },
            "status": 400,
        },
    ),
    (
        "configure-tag-value-number--with-reason--2026-10",
        400,
        {
            "error": {
                "code": "INVALID_ARGUMENT",
                "details": {
                    "actual_type": "integer",
                    "expected_type": "string",
                    "field_path": "tags.team",
                },
                "message": "'tags.team' must be a string, but got a number. Send the tag value as "
                "a string, or null to remove the tag.",
                "reason": "INVALID_FIELD_TYPE",
            },
            "status": 400,
        },
    ),
    (
        "configure-tag-value-number--without-reason--2026-07",
        400,
        {
            "error": {
                "code": "INVALID_ARGUMENT",
                "message": 'Tags validation error: Value for key "team" is not a string',
            },
            "status": 400,
        },
    ),
    (
        "configure-tag-value-number--without-reason--2026-10",
        400,
        {
            "error": {
                "code": "INVALID_ARGUMENT",
                "message": 'Tags validation error: Value for key "team" is not a string',
            },
            "status": 400,
        },
    ),
    (
        "create-dense-dimension-0--with-reason--2026-07",
        400,
        {
            "error": {
                "code": "INVALID_ARGUMENT",
                "message": "Dimension is required and must be greater than 0 for dense vector "
                "index",
            },
            "status": 400,
        },
    ),
    (
        "create-dense-dimension-0--with-reason--2026-10",
        400,
        {
            "error": {
                "code": "INVALID_ARGUMENT",
                "details": {
                    "actual_value": 0,
                    "field_path": "schema.fields.embedding.dimension",
                    "minimum": 1,
                },
                "message": "Schema field 'embedding' sets 'dimension' to 0, but a dense_vector "
                "field needs at least 1 dimension. Set 'dimension' to the length of "
                "the vectors you will upsert, for example 1024.",
                "reason": "FIELD_VALUE_OUT_OF_RANGE",
            },
            "status": 400,
        },
    ),
    (
        "create-dense-dimension-0--without-reason--2026-07",
        400,
        {
            "error": {
                "code": "INVALID_ARGUMENT",
                "message": "Dimension is required and must be greater than 0 for dense vector "
                "index",
            },
            "status": 400,
        },
    ),
    (
        "create-dense-dimension-0--without-reason--2026-10",
        400,
        {
            "error": {
                "code": "INVALID_ARGUMENT",
                "message": "Dimension is required and must be greater than 0 for dense vector "
                "index",
            },
            "status": 400,
        },
    ),
    (
        "create-ngram-min-gram-0--with-reason--2026-07",
        400,
        {
            "error": {"code": "INVALID_ARGUMENT", "message": "ngram min_gram must be at least 1"},
            "status": 400,
        },
    ),
    (
        "create-ngram-min-gram-0--with-reason--2026-10",
        400,
        {
            "error": {
                "code": "INVALID_ARGUMENT",
                "details": {
                    "actual_value": 0,
                    "field_path": "schema.fields.body.full_text_search.ngram.min_gram",
                    "maximum": 10,
                    "minimum": 1,
                },
                "message": "Schema field 'body' sets 'full_text_search.ngram.min_gram' to 0, but "
                "it must be at least 1. Send a gram length of 1 or more, for example "
                "'ngram': {'min_gram': 2, 'max_gram': 3}.",
                "reason": "FIELD_VALUE_OUT_OF_RANGE",
            },
            "status": 400,
        },
    ),
    (
        "create-ngram-min-gram-0--without-reason--2026-07",
        400,
        {
            "error": {"code": "INVALID_ARGUMENT", "message": "ngram min_gram must be at least 1"},
            "status": 400,
        },
    ),
    (
        "create-ngram-min-gram-0--without-reason--2026-10",
        400,
        {
            "error": {"code": "INVALID_ARGUMENT", "message": "ngram min_gram must be at least 1"},
            "status": 400,
        },
    ),
    (
        "create-tags-as-list--with-reason--2026-07",
        400,
        {
            "error": {"code": "INVALID_ARGUMENT", "message": "Tags validation error: Invalid JSON"},
            "status": 400,
        },
    ),
    (
        "create-tags-as-list--with-reason--2026-10",
        400,
        {
            "error": {
                "code": "INVALID_ARGUMENT",
                "details": {
                    "actual_type": "array",
                    "expected_type": "object",
                    "field_path": "tags",
                },
                "message": "'tags' must be an object of string values, but got a list. Send tags "
                "as key-value pairs, for example 'tags': {'env': 'prod'}.",
                "reason": "INVALID_FIELD_TYPE",
            },
            "status": 400,
        },
    ),
    (
        "create-tags-as-list--without-reason--2026-07",
        400,
        {
            "error": {"code": "INVALID_ARGUMENT", "message": "Tags validation error: Invalid JSON"},
            "status": 400,
        },
    ),
    (
        "create-tags-as-list--without-reason--2026-10",
        400,
        {
            "error": {"code": "INVALID_ARGUMENT", "message": "Tags validation error: Invalid JSON"},
            "status": 400,
        },
    ),
]


def _raise(
    status: int,
    body: Any = None,
    *,
    content: bytes | None = None,
    request_id: str | None = None,
) -> ApiError:
    headers = {"x-request-id": request_id} if request_id else None
    if content is not None:
        response = httpx.Response(status, content=content, headers=headers)
    else:
        response = httpx.Response(status, json=body, headers=headers)
    with pytest.raises(ApiError) as exc:
        _raise_for_status(response)
    return exc.value


def _body(**error: Any) -> dict[str, Any]:
    return {"error": {"code": "INVALID_ARGUMENT", "message": "bad", **error}, "status": 400}


INCOMPATIBLE_BODY: dict[str, Any] = {
    "error": {
        "code": "FAILED_PRECONDITION",
        "reason": "RESOURCE_INCOMPATIBLE_WITH_API_VERSION",
        "message": "Index 'movie-recommendations' uses features API version 2026-10 can't represent.",
        "details": {
            "api_version": "2026-10",  # sdk-lint: allow api-version-literal - server error detail fixture
            "minimum_api_version": "2027-04",
            "preview_api_version": "2027-01-alpha",
        },
    },
    "status": 412,
}


class TestCaptureCorpus:
    @pytest.mark.parametrize(("name", "status", "body"), CAPTURES, ids=[c[0] for c in CAPTURES])
    def test_capture_maps_reason_and_details(
        self, name: str, status: int, body: dict[str, Any]
    ) -> None:
        exc = _raise(status, body)
        error = body["error"]
        assert type(exc) is ApiError
        assert exc.status_code == status
        assert exc.code == error["code"]
        assert exc.message == error["message"]
        assert exc.reason == error.get("reason")
        assert exc.details == error.get("details")

    def test_corpus_has_both_body_shapes(self) -> None:
        with_reason = [c for c in CAPTURES if "reason" in c[2]["error"]]
        without_reason = [c for c in CAPTURES if "reason" not in c[2]["error"]]
        assert {c[0] for c in with_reason} == {
            c[0] for c in CAPTURES if c[0].endswith("--with-reason--2026-10")
        }
        assert len(with_reason) == 5
        assert len(without_reason) == 15

    def test_reasons_are_not_documented_keys(self) -> None:
        exc = _raise(
            400,
            next(
                c[2] for c in CAPTURES if c[0] == "create-dense-dimension-0--with-reason--2026-10"
            ),
        )
        assert exc.reason == "FIELD_VALUE_OUT_OF_RANGE"
        assert exc.typed_details == ErrorDetails()
        assert exc.details is not None
        assert exc.details["field_path"] == "schema.fields.embedding.dimension"


class TestAbsentFieldsReadAsNone:
    @pytest.mark.parametrize(
        "body",
        [
            _body(),
            {"message": "flat body"},
            {"error": "not an object"},
            [1, 2],
            None,
        ],
    )
    def test_json_without_reason_or_details(self, body: Any) -> None:
        exc = _raise(400, body)
        assert exc.reason is None
        assert exc.details is None
        assert exc.typed_details is None

    def test_plain_text_body(self) -> None:
        exc = _raise(400, content=b"upstream connect error")
        assert exc.reason is None
        assert exc.details is None

    def test_empty_body(self) -> None:
        exc = _raise(502, content=b"")
        assert isinstance(exc, ServiceError)
        assert exc.reason is None
        assert exc.details is None

    @pytest.mark.parametrize("reason", ["", 7, None, ["TOO_MANY_DOCUMENTS"]])
    def test_reason_not_a_nonempty_string(self, reason: Any) -> None:
        assert _raise(400, _body(reason=reason)).reason is None

    @pytest.mark.parametrize(
        "details", ["text", [1], [{"field": "a"}, {"field": "b"}], 3, True, None]
    )
    def test_details_not_an_object_stays_in_body(self, details: Any) -> None:
        exc = _raise(400, _body(reason="TOO_MANY_DOCUMENTS", details=details))
        assert exc.reason == "TOO_MANY_DOCUMENTS"
        assert exc.details is None
        assert exc.typed_details is None
        assert exc.body is not None
        assert exc.body["error"]["details"] == details

    def test_empty_message_keeps_code(self) -> None:
        exc = _raise(
            400,
            _body(message="", reason="FIELD_REQUIRED", details={"field_path": "x"}),
        )
        assert exc.code == "INVALID_ARGUMENT"
        assert exc.error_code == "INVALID_ARGUMENT"
        assert exc.reason == "FIELD_REQUIRED"
        assert exc.details == {"field_path": "x"}
        assert str(exc).startswith("[400 INVALID_ARGUMENT] ")

    def test_missing_message_keeps_code(self) -> None:
        exc = _raise(400, {"error": {"code": "INVALID_ARGUMENT"}})
        assert exc.code == "INVALID_ARGUMENT"

    def test_constructed_without_new_kwargs(self) -> None:
        exc = ApiError("bad", 400, code="INVALID_ARGUMENT")
        assert exc.reason is None
        assert exc.details is None
        assert exc.typed_details is None

    def test_reason_read_even_without_message(self) -> None:
        exc = _raise(400, {"error": {"code": "INVALID_ARGUMENT", "reason": "TOO_MANY_DOCUMENTS"}})
        assert exc.reason == "TOO_MANY_DOCUMENTS"


class TestEveryStatusClass:
    @pytest.mark.parametrize(
        ("status", "cls"),
        [
            (400, ApiError),
            (401, UnauthorizedError),
            (402, PaymentRequiredError),
            (403, ForbiddenError),
            (404, NotFoundError),
            (409, ConflictError),
            (412, FailedPreconditionError),
            (413, PayloadTooLargeError),
            (422, ApiError),
            (429, RateLimitError),
            (500, ServiceError),
            (503, ServiceError),
        ],
    )
    def test_status_carries_reason_and_details(self, status: int, cls: type[ApiError]) -> None:
        body = {
            "error": {"code": "X", "message": "m", "reason": "R", "details": {"k": 1}},
            "status": status,
        }
        exc = _raise(status, body)
        assert type(exc) is cls
        assert exc.reason == "R"
        assert exc.details == {"k": 1}

    @pytest.mark.parametrize(
        "cls",
        [
            NotFoundError,
            ConflictError,
            UnauthorizedError,
            ForbiddenError,
            PaymentRequiredError,
            FailedPreconditionError,
            PayloadTooLargeError,
            RateLimitError,
            ServiceError,
        ],
    )
    def test_subclass_constructor_accepts_new_kwargs(self, cls: Any) -> None:
        exc = cls(reason="R", details={"k": "v"})
        assert exc.reason == "R"
        assert exc.details == {"k": "v"}


class TestCodeAndLegacyName:
    def test_code_and_error_code_read_the_same_value(self) -> None:
        exc = _raise(400, _body())
        assert exc.code == "INVALID_ARGUMENT"
        assert exc.error_code == "INVALID_ARGUMENT"

    @pytest.mark.parametrize("kwarg", ["code", "error_code"])
    def test_constructor_accepts_either_name(self, kwarg: str) -> None:
        kwargs: dict[str, Any] = {kwarg: "NOT_FOUND"}
        exc = NotFoundError("gone", **kwargs)
        assert exc.code == "NOT_FOUND"
        assert exc.error_code == "NOT_FOUND"

    def test_both_names_with_the_same_value(self) -> None:
        exc = ApiError("m", 400, code="X", error_code="X")
        assert exc.code == "X"

    def test_both_names_disagreeing_raise(self) -> None:
        with pytest.raises(PineconeValueError, match="code='A' and error_code='B' disagree"):
            ApiError("m", 400, code="A", error_code="B")

    def test_assigning_error_code_sets_code(self) -> None:
        exc = ApiError("m", 400, code="X")
        exc.error_code = "Y"
        assert exc.code == "Y"
        assert exc.error_code == "Y"
        assert str(exc) == "[400 Y] m"

    def test_error_code_emits_no_deprecation_warning(self) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            exc = ApiError("m", 400, error_code="X")
            assert exc.error_code == "X"
            exc.error_code = "Z"

    def test_reason_is_no_longer_the_http_phrase(self) -> None:
        exc = _raise(400, {"error": {"code": "INVALID_ARGUMENT", "message": "bad"}})
        assert exc.reason is None
        assert http.HTTPStatus(exc.status_code).phrase == "Bad Request"


class TestTypedDetails:
    def test_resource_incompatible(self) -> None:
        exc = _raise(412, INCOMPATIBLE_BODY)
        assert isinstance(exc, FailedPreconditionError)
        assert exc.reason == ErrorReason.RESOURCE_INCOMPATIBLE_WITH_API_VERSION
        assert (
            exc.typed_details
            == ErrorDetails(
                api_version="2026-10",  # sdk-lint: allow api-version-literal - server error detail fixture
                minimum_api_version="2027-04",
                preview_api_version="2027-01-alpha",
            )
        )

    def test_too_many_documents(self) -> None:
        exc = _raise(
            400,
            _body(
                reason="TOO_MANY_DOCUMENTS",
                details={"limit_documents": 1000, "actual_documents": 1001.0},
            ),
        )
        details = exc.typed_details
        assert details is not None
        assert details.limit_documents == 1000
        assert details.actual_documents == 1001
        assert isinstance(details.actual_documents, int)

    def test_embedding_limit(self) -> None:
        exc = _raise(
            429,
            {
                "error": {
                    "code": "RESOURCE_EXHAUSTED",
                    "message": "slow down",
                    "reason": "RATE_LIMIT_EXCEEDED",
                    "details": {"field": "body", "model": "llama-text-embed-v2"},
                },
                "status": 429,
            },
        )
        assert isinstance(exc, RateLimitError)
        assert exc.typed_details == ErrorDetails(field="body", model="llama-text-embed-v2")

    @pytest.mark.parametrize(
        "value", [True, "1e3", "", 1.5, float("inf"), float("nan"), 2.0**60, None, [1]]
    )
    def test_non_integer_counts_read_as_none(self, value: Any) -> None:
        exc = ApiError("m", 400, details={"limit_documents": value})
        assert exc.typed_details == ErrorDetails()

    @pytest.mark.parametrize("value", [1, True, None, {"v": CONTROL_PLANE_API_VERSION}])
    def test_non_string_versions_read_as_none(self, value: Any) -> None:
        exc = ApiError("m", 412, details={"minimum_api_version": value, "field": value})
        assert exc.typed_details == ErrorDetails()

    def test_unknown_keys_are_kept_in_details(self) -> None:
        exc = ApiError(
            "m", 412, details={"api_version": "2026-10", "new_key": 3}
        )  # sdk-lint: allow api-version-literal - server error detail fixture
        assert exc.typed_details == ErrorDetails(
            api_version="2026-10"
        )  # sdk-lint: allow api-version-literal - server error detail fixture
        assert exc.details == {
            "api_version": "2026-10",
            "new_key": 3,
        }  # sdk-lint: allow api-version-literal - server error detail fixture

    def test_equality_and_repr(self) -> None:
        assert ErrorDetails(field="body") == ErrorDetails(field="body")
        assert ErrorDetails(field="body") != ErrorDetails(model="body")
        assert ErrorDetails(field="body") != {"field": "body"}
        assert repr(ErrorDetails(limit_documents=5, field="b")) == (
            "ErrorDetails(field='b', limit_documents=5)"
        )
        assert repr(ErrorDetails()) == "ErrorDetails()"


class TestConstantsAndExports:
    def test_constant_values(self) -> None:
        assert ErrorReason.RESOURCE_INCOMPATIBLE_WITH_API_VERSION == (
            "RESOURCE_INCOMPATIBLE_WITH_API_VERSION"
        )
        assert ErrorReason.TOO_MANY_DOCUMENTS == "TOO_MANY_DOCUMENTS"
        assert ErrorReason.RATE_LIMIT_EXCEEDED == "RATE_LIMIT_EXCEEDED"
        assert ErrorReason.MONTHLY_LIMIT_EXCEEDED == "MONTHLY_LIMIT_EXCEEDED"
        assert ErrorReason.NAME_IN_USE_BY_ALIAS == "NAME_IN_USE_BY_ALIAS"
        assert ErrorReason.NAMESPACE_TARGETED_BY_ALIAS == "NAMESPACE_TARGETED_BY_ALIAS"
        assert ErrorReason.NAMESPACE_OPERATION_ON_ALIAS == "NAMESPACE_OPERATION_ON_ALIAS"
        assert ErrorReason.WRITE_TO_ALIAS == "WRITE_TO_ALIAS"

    def test_reason_stays_a_plain_string(self) -> None:
        known = _raise(400, _body(reason="TOO_MANY_DOCUMENTS"))
        assert type(known.reason) is str
        assert known.reason == ErrorReason.TOO_MANY_DOCUMENTS
        unknown = _raise(400, _body(reason="A_REASON_ADDED_LATER"))
        assert unknown.reason == "A_REASON_ADDED_LATER"

    @pytest.mark.parametrize(
        "name",
        ["ErrorDetails", "ErrorReason"],
    )
    def test_exported_from_root_and_errors(self, name: str) -> None:
        import pinecone.errors.exceptions as exceptions

        assert getattr(pinecone, name) is getattr(exceptions, name)
        assert getattr(pinecone.errors, name) is getattr(exceptions, name)
        assert name in pinecone.__all__
        assert name in pinecone.errors.__all__


class TestRenderingAndPickling:
    def test_str_and_repr_carry_reason_and_details(self) -> None:
        exc = _raise(412, INCOMPATIBLE_BODY)
        error = INCOMPATIBLE_BODY["error"]
        assert str(exc) == (
            f"[412 FAILED_PRECONDITION] {error['message']} "
            f"(reason: RESOURCE_INCOMPATIBLE_WITH_API_VERSION, details: {error['details']!r})"
        )
        text = repr(exc)
        assert "code='FAILED_PRECONDITION'" in text
        assert "reason='RESOURCE_INCOMPATIBLE_WITH_API_VERSION'" in text
        assert f"details={error['details']!r}" in text

    def test_str_and_repr_for_a_2026_07_body(self) -> None:
        body = {"error": {"code": "INVALID_ARGUMENT", "message": "dimension must be positive"}}
        exc = _raise(400, body, request_id="req-7")
        assert str(exc) == "[400 INVALID_ARGUMENT] dimension must be positive (request_id: req-7)"
        text = repr(exc)
        assert "code='INVALID_ARGUMENT'" in text
        assert "reason=" not in text
        assert "details=" not in text

    def test_repr_without_reason(self) -> None:
        text = repr(ApiError("m", 400))
        assert "reason" not in text
        assert "details" not in text
        assert ", code=" not in text

    def test_pickle_round_trip(self) -> None:
        exc = _raise(412, INCOMPATIBLE_BODY)
        restored = pickle.loads(pickle.dumps(exc))  # noqa: S301
        assert type(restored) is FailedPreconditionError
        assert restored.code == exc.code == "FAILED_PRECONDITION"
        assert restored.code == "FAILED_PRECONDITION"
        assert restored.reason == exc.reason
        assert restored.details == exc.details
        assert restored.typed_details == exc.typed_details
        assert str(restored) == str(exc)

    def test_pickle_round_trip_for_a_2026_07_body(self) -> None:
        exc = _raise(404, {"error": {"code": "NOT_FOUND", "message": "gone"}})
        restored = pickle.loads(pickle.dumps(exc))  # noqa: S301
        assert type(restored) is NotFoundError
        assert restored.code == "NOT_FOUND"
        assert restored.reason is None
        assert restored.details is None

    def test_plan_gate_hint_keeps_reason_and_details(self) -> None:
        exc = ForbiddenError(
            "Backup schedules need a higher plan",
            reason="R",
            details={"k": "v"},
        )
        annotated = annotate_plan_gated_forbidden(exc)
        assert annotated is not exc
        assert annotated.reason == "R"
        assert annotated.details == {"k": "v"}


def _sync_client() -> HTTPClient:
    return HTTPClient(
        PineconeConfig(api_key="test-key", host=BASE_URL), api_version=CONTROL_PLANE_API_VERSION
    )


def _async_client() -> AsyncHTTPClient:
    return AsyncHTTPClient(
        PineconeConfig(api_key="test-key", host=BASE_URL), api_version=CONTROL_PLANE_API_VERSION
    )


class TestThroughClients:
    @respx.mock
    def test_sync_client(self) -> None:
        respx.get(f"{BASE_URL}/indexes/movie-recommendations").mock(
            return_value=httpx.Response(412, json=INCOMPATIBLE_BODY)
        )
        client = _sync_client()
        try:
            with pytest.raises(FailedPreconditionError) as exc:
                client.get("/indexes/movie-recommendations")
        finally:
            client.close()
        assert exc.value.reason == ErrorReason.RESOURCE_INCOMPATIBLE_WITH_API_VERSION
        assert exc.value.details == INCOMPATIBLE_BODY["error"]["details"]

    @respx.mock
    @pytest.mark.asyncio
    async def test_async_client(self) -> None:
        respx.get(f"{BASE_URL}/indexes/movie-recommendations").mock(
            return_value=httpx.Response(412, json=INCOMPATIBLE_BODY)
        )
        client = _async_client()
        try:
            with pytest.raises(FailedPreconditionError) as exc:
                await client.get("/indexes/movie-recommendations")
        finally:
            await client.close()
        assert exc.value.reason == ErrorReason.RESOURCE_INCOMPATIBLE_WITH_API_VERSION
        assert exc.value.details == INCOMPATIBLE_BODY["error"]["details"]


# Data-plane REST errors are google.rpc.Status JSON: a top-level integer ``code``,
# a ``message`` and a ``details`` list. These two are recorded from a 2026-10
# data plane.
RPC_STATUS_ALIAS_TARGETED: dict[str, Any] = {
    "code": 9,
    "message": (
        "Cannot delete namespace 'movies' on index movie-recommendations: it is the target "
        "of namespace aliases 'films'. Repoint or delete those aliases first."
    ),
    "details": [
        {
            "@type": "type.googleapis.com/google.rpc.ErrorInfo",
            "reason": "NAMESPACE_TARGETED_BY_ALIAS",
            "domain": "pinecone.io",
            "metadata": {
                "alias_count": "1",
                "namespace": "movies",
                "aliases": "films",
            },
        }
    ],
}
RPC_STATUS_DUPLICATE: dict[str, Any] = {
    "code": 6,
    "message": "Namespace 'movies' already exists on index 'movie-recommendations'",
    "details": [],
}


RPC_STATUS_NO_MESSAGE: dict[str, Any] = {
    "code": 3,
    "details": [
        {
            "@type": "type.googleapis.com/google.rpc.ErrorInfo",
            "reason": "FIELD_REQUIRED",
            "domain": "pinecone.io",
            "metadata": {"field": "x"},
        }
    ],
}
RPC_STATUS_EMPTY_MESSAGE: dict[str, Any] = {**RPC_STATUS_NO_MESSAGE, "message": ""}


class TestRpcStatusBodies:
    def test_error_info_supplies_reason_and_details(self) -> None:
        exc = _raise(400, RPC_STATUS_ALIAS_TARGETED)
        assert type(exc) is FailedPreconditionError
        assert exc.status_code == 400
        assert exc.code == "FAILED_PRECONDITION"
        assert exc.reason == ErrorReason.NAMESPACE_TARGETED_BY_ALIAS
        assert exc.details == RPC_STATUS_ALIAS_TARGETED["details"][0]["metadata"]
        assert exc.message == RPC_STATUS_ALIAS_TARGETED["message"]

    @pytest.mark.parametrize(
        "body",
        [
            {"code": 3, "message": "m", "details": []},
            {"code": True, "message": "m", "details": []},
            {"code": 9.0, "message": "m", "details": []},
            {"error": {"code": "FAILED_PRECONDITION", "message": "m"}},
        ],
        ids=["other-code", "bool", "float", "error-object"],
    )
    def test_bodies_without_a_failed_precondition_status_code_keep_the_plain_class(
        self, body: dict[str, Any]
    ) -> None:
        assert type(_raise(400, body)) is ApiError

    def test_no_error_info_leaves_reason_and_details_none(self) -> None:
        exc = _raise(409, RPC_STATUS_DUPLICATE)
        assert type(exc) is ConflictError
        assert exc.code == "ALREADY_EXISTS"
        assert exc.reason is None
        assert exc.details is None
        assert str(exc) == f"[409 ALREADY_EXISTS] {RPC_STATUS_DUPLICATE['message']}"

    def test_first_error_info_wins_over_other_detail_types(self) -> None:
        body = {
            "code": 8,
            "message": "slow down",
            "details": [
                {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "1s"},
                "not a detail",
                {
                    "@type": "type.googleapis.com/google.rpc.ErrorInfo",
                    "reason": "RATE_LIMIT_EXCEEDED",
                    "metadata": {"model": "m"},
                },
                {
                    "@type": "type.googleapis.com/google.rpc.ErrorInfo",
                    "reason": "SECOND",
                    "metadata": {},
                },
            ],
        }
        exc = _raise(429, body)
        assert isinstance(exc, RateLimitError)
        assert exc.code == "RESOURCE_EXHAUSTED"
        assert exc.reason == ErrorReason.RATE_LIMIT_EXCEEDED
        assert exc.details == {"model": "m"}

    def test_error_info_without_metadata_gives_reason_only(self) -> None:
        body = {
            "code": 3,
            "message": "bad",
            "details": [{"@type": "type.googleapis.com/google.rpc.ErrorInfo", "reason": "R"}],
        }
        exc = _raise(400, body)
        assert exc.reason == "R"
        assert exc.details is None

    @pytest.mark.parametrize(
        ("status", "code", "retryable"),
        [(409, 10, True), (499, 1, True), (409, 6, False), (400, 9, False)],
        ids=["ABORTED", "CANCELLED", "ALREADY_EXISTS", "FAILED_PRECONDITION"],
    )
    def test_bulk_retryable_follows_the_rpc_status_code(
        self, status: int, code: int, retryable: bool
    ) -> None:
        exc = _raise(status, {"code": code, "message": "m", "details": []})
        assert is_retryable(exc) is retryable

    @pytest.mark.parametrize(
        ("code", "expected"),
        [
            (0, "OK"),
            (16, "UNAUTHENTICATED"),
            (17, "UNKNOWN"),
            (99, "UNKNOWN"),
            (-1, "UNKNOWN"),
            (1.5, "UNKNOWN"),
            (3.0, "UNKNOWN"),
            (True, None),
            (None, None),
        ],
        ids=[
            "zero",
            "last",
            "past-the-end",
            "large",
            "negative",
            "fraction",
            "float",
            "bool",
            "null",
        ],
    )
    def test_numeric_code_maps_to_its_grpc_name(self, code: Any, expected: str | None) -> None:
        exc = _raise(400, {"code": code, "message": "m", "details": []})
        assert type(exc) is ApiError
        assert exc.code == expected

    @pytest.mark.parametrize(
        "body",
        [RPC_STATUS_EMPTY_MESSAGE, RPC_STATUS_NO_MESSAGE],
        ids=["empty-message", "no-message"],
    )
    def test_code_is_kept_without_a_message(self, body: dict[str, Any]) -> None:
        exc = _raise(400, body)
        assert type(exc) is ApiError
        assert exc.code == "INVALID_ARGUMENT"
        assert exc.reason == "FIELD_REQUIRED"
        assert exc.details == {"field": "x"}
        assert str(exc).startswith("[400 INVALID_ARGUMENT] ")

    @respx.mock
    def test_sync_client_reads_an_unknown_code_as_unknown(self) -> None:
        respx.post(f"{BASE_URL}/query").mock(
            return_value=httpx.Response(400, json={"code": 17, "message": "m", "details": []})
        )
        client = _sync_client()
        try:
            with pytest.raises(ApiError) as exc:
                client.post("/query", json={})
        finally:
            client.close()
        assert exc.value.code == "UNKNOWN"
        assert exc.value.body == {"code": 17, "message": "m", "details": []}

    @respx.mock
    @pytest.mark.asyncio
    async def test_async_client_reads_an_unknown_code_as_unknown(self) -> None:
        respx.post(f"{BASE_URL}/query").mock(
            return_value=httpx.Response(400, json={"code": 17, "message": "m", "details": []})
        )
        client = _async_client()
        try:
            with pytest.raises(ApiError) as exc:
                await client.post("/query", json={})
        finally:
            await client.close()
        assert exc.value.code == "UNKNOWN"
        assert exc.value.body == {"code": 17, "message": "m", "details": []}

    def test_error_object_body_ignores_top_level_details(self) -> None:
        body = {
            "error": {"code": "INVALID_ARGUMENT", "message": "bad"},
            "details": RPC_STATUS_ALIAS_TARGETED["details"],
        }
        exc = _raise(400, body)
        assert exc.reason is None
        assert exc.details is None

    @respx.mock
    def test_sync_data_plane_client(self) -> None:
        respx.delete(f"{BASE_URL}/namespaces/movies").mock(
            return_value=httpx.Response(400, json=RPC_STATUS_ALIAS_TARGETED)
        )
        client = _sync_client()
        try:
            with pytest.raises(FailedPreconditionError) as exc:
                client.delete("/namespaces/movies")
        finally:
            client.close()
        assert exc.value.status_code == 400
        assert exc.value.code == "FAILED_PRECONDITION"
        assert exc.value.reason == "NAMESPACE_TARGETED_BY_ALIAS"
        assert exc.value.details == RPC_STATUS_ALIAS_TARGETED["details"][0]["metadata"]

    @respx.mock
    @pytest.mark.asyncio
    async def test_async_data_plane_client(self) -> None:
        respx.delete(f"{BASE_URL}/namespaces/movies").mock(
            return_value=httpx.Response(400, json=RPC_STATUS_ALIAS_TARGETED)
        )
        client = _async_client()
        try:
            with pytest.raises(FailedPreconditionError) as exc:
                await client.delete("/namespaces/movies")
        finally:
            await client.close()
        assert exc.value.status_code == 400
        assert exc.value.code == "FAILED_PRECONDITION"
        assert exc.value.reason == "NAMESPACE_TARGETED_BY_ALIAS"
        assert exc.value.details == RPC_STATUS_ALIAS_TARGETED["details"][0]["metadata"]

    @respx.mock
    def test_sync_data_plane_client_keeps_code_without_a_message(self) -> None:
        respx.get(f"{BASE_URL}/namespaces/movies").mock(
            return_value=httpx.Response(400, json=RPC_STATUS_EMPTY_MESSAGE)
        )
        client = _sync_client()
        try:
            with pytest.raises(ApiError) as exc:
                client.get("/namespaces/movies")
        finally:
            client.close()
        assert exc.value.code == "INVALID_ARGUMENT"
        assert exc.value.reason == "FIELD_REQUIRED"

    @respx.mock
    @pytest.mark.asyncio
    async def test_async_data_plane_client_keeps_code_without_a_message(self) -> None:
        respx.get(f"{BASE_URL}/namespaces/movies").mock(
            return_value=httpx.Response(400, json=RPC_STATUS_EMPTY_MESSAGE)
        )
        client = _async_client()
        try:
            with pytest.raises(ApiError) as exc:
                await client.get("/namespaces/movies")
        finally:
            await client.close()
        assert exc.value.code == "INVALID_ARGUMENT"
        assert exc.value.reason == "FIELD_REQUIRED"


class TestTypedDetailsFromErrorInfo:
    """A ``google.rpc.ErrorInfo`` carries every metadata value as a string."""

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("96", 96),
            ("-3", -3),
            ("1001", 1001),
            ("", None),
            ("--3", None),
            ("3.5", None),
            (str(2**53), 2**53),
            (str(2**53 + 1), None),
            ("9" * 5000, None),
        ],
    )
    def test_integer_keys_read_decimal_strings(self, raw: str, expected: int | None) -> None:
        details = ErrorDetails._from_mapping({"limit_documents": raw})
        assert details.limit_documents == expected

    def test_error_info_metadata_reaches_typed_details(self) -> None:
        info = {
            "@type": "type.googleapis.com/google.rpc.ErrorInfo",
            "reason": "TOO_MANY_DOCUMENTS",
            "domain": "pinecone.io",
            "metadata": {"limit_documents": "1000", "actual_documents": "1001"},
        }
        response = httpx.Response(400, json={"code": 3, "message": "m", "details": [info]})
        with pytest.raises(ApiError) as excinfo:
            _raise_for_status(response)
        assert excinfo.value.typed_details == ErrorDetails(
            limit_documents=1000, actual_documents=1001
        )
