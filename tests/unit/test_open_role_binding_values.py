"""Role binding values the SDK does not list reach the wire as given.

The spec's request enums are open, so the server, not the SDK, decides whether
a role, resource type or principal type it added after this release is valid.
Blank values are still refused before any request.
"""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
import respx

from pinecone._internal.config import PineconeConfig
from pinecone._internal.constants import ADMIN_API_VERSION
from pinecone._internal.http_client import HTTPClient
from pinecone.admin.invites import Invites
from pinecone.admin.role_bindings import RoleBindings
from pinecone.admin.service_accounts import ServiceAccounts
from pinecone.errors.exceptions import PineconeTypeError, PineconeValueError
from pinecone.models.admin.role_binding import RoleBindingInput

BASE_URL = "https://api.test.pinecone.io"
PRINCIPAL_ID = "f8a3b2c1-4d5e-6f7a-8b9c-0d1e2f3a4b5c"
PROJECT_ID = "a2f7dddb-1597-4eff-9f71-535fde243f58"


def _binding(**overrides: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "id": "rb-1",
        "principal_type": "service_account",
        "principal_id": PRINCIPAL_ID,
        "resource_type": "project",
        "resource_id": PROJECT_ID,
        "role": "DataPlaneEditor",
        "created_at": "2026-04-10T15:23:00Z",
    }
    body.update(overrides)
    return body


def _admin_http() -> HTTPClient:
    return HTTPClient(PineconeConfig(api_key="test-key", host=BASE_URL), ADMIN_API_VERSION)


@respx.mock
def test_role_binding_create_sends_unknown_values() -> None:
    route = respx.post(f"{BASE_URL}/admin/role-bindings").mock(
        return_value=httpx.Response(
            200,
            json=_binding(principal_type="robot", resource_type="workspace", role="Auditor"),
        )
    )

    binding = RoleBindings(http=_admin_http()).create(
        principal_type="robot",
        principal_id=PRINCIPAL_ID,
        resource_type="workspace",
        resource_id="ws-1",
        role="Auditor",
    )

    body = json.loads(route.calls.last.request.content)
    assert body["principal_type"] == "robot"
    assert body["resource_type"] == "workspace"
    assert body["role"] == "Auditor"
    assert binding.role == "Auditor"


@respx.mock
def test_role_binding_list_sends_unknown_filters() -> None:
    route = respx.get(f"{BASE_URL}/admin/role-bindings").mock(
        return_value=httpx.Response(200, json={"data": [], "pagination": None})
    )

    RoleBindings(http=_admin_http()).list(
        principal_type="robot",
        principal_id="r-1",
        role="Auditor",
        resource_type="workspace",
        resource_id="ws-1",
    ).to_list()

    params = route.calls.last.request.url.params
    assert params["principal_type"] == "robot"
    assert params["role"] == "Auditor"
    assert params["resource_type"] == "workspace"


@pytest.mark.parametrize("field", ["principal_type", "resource_type", "role"])
def test_role_binding_create_refuses_a_blank_value(field: str) -> None:
    kwargs: dict[str, Any] = {
        "principal_type": "service_account",
        "principal_id": PRINCIPAL_ID,
        "resource_type": "organization",
        "role": "OrgMember",
    }
    kwargs[field] = " "
    with respx.mock:
        route = respx.post(f"{BASE_URL}/admin/role-bindings")
        with pytest.raises(PineconeValueError, match=field):
            RoleBindings(http=_admin_http()).create(**kwargs)
        assert route.call_count == 0


def test_role_binding_input_keeps_an_unknown_role() -> None:
    entry = RoleBindingInput(resource_type="organization", role="Auditor")
    assert entry.role == "Auditor"


@respx.mock
def test_invite_create_sends_an_unknown_role() -> None:
    route = respx.post(f"{BASE_URL}/admin/invites").mock(
        return_value=httpx.Response(
            200,
            json={
                "id": "inv-1",
                "email": "newhire@acme.com",
                "status": "pending",
                "expires_at": None,
                "processed_at": None,
                "created_at": "2026-04-14T20:00:00Z",
            },
        )
    )

    Invites(http=_admin_http()).create(
        email="newhire@acme.com",
        role_bindings=[{"resource_type": "organization", "role": "Auditor"}],
    )

    body = json.loads(route.calls.last.request.content)
    assert body["role_bindings"][0]["role"] == "Auditor"


@pytest.mark.parametrize("field", ["principal_type", "resource_type", "role"])
def test_role_binding_create_refuses_a_non_string_value(field: str) -> None:
    kwargs: dict[str, Any] = {
        "principal_type": "service_account",
        "principal_id": PRINCIPAL_ID,
        "resource_type": "organization",
        "role": "OrgMember",
    }
    kwargs[field] = 5
    with respx.mock:
        route = respx.post(f"{BASE_URL}/admin/role-bindings")
        with pytest.raises(PineconeTypeError, match=f"{field} must be a string, got int"):
            RoleBindings(http=_admin_http()).create(**kwargs)
        assert route.call_count == 0


@pytest.mark.parametrize("field", ["principal_type", "resource_type", "role"])
def test_role_binding_list_refuses_a_non_string_filter(field: str) -> None:
    kwargs: dict[str, Any] = {field: 5}
    with respx.mock:
        route = respx.get(f"{BASE_URL}/admin/role-bindings")
        with pytest.raises(PineconeTypeError, match=f"{field} must be a string, got int"):
            RoleBindings(http=_admin_http()).list(**kwargs).to_list()
        assert route.call_count == 0


def test_role_binding_input_refuses_a_non_string_role() -> None:
    with pytest.raises(PineconeTypeError, match="role must be a string, got int"):
        RoleBindingInput(resource_type="organization", role=5)  # type: ignore[arg-type]


def test_invite_create_refuses_a_non_string_role() -> None:
    with respx.mock:
        route = respx.post(f"{BASE_URL}/admin/invites")
        with pytest.raises(PineconeTypeError, match="role must be a string, got int"):
            Invites(http=_admin_http()).create(
                email="newhire@acme.com",
                role_bindings=[{"resource_type": "organization", "role": 5}],
            )
        assert route.call_count == 0


@respx.mock
def test_service_account_create_sends_an_unknown_role() -> None:
    route = respx.post(f"{BASE_URL}/admin/service-accounts").mock(
        return_value=httpx.Response(
            201,
            json={
                "service_account": {
                    "id": PRINCIPAL_ID,
                    "name": "ci-prod",
                    "client_id": "client-1",
                    "created_at": "2026-04-10T15:23:00Z",
                    "updated_at": "2026-04-10T15:23:00Z",
                },
                "client_secret": "secret-1",
            },
        )
    )

    ServiceAccounts(http=_admin_http()).create(
        name="ci-prod",
        role_bindings=[{"resource_type": "organization", "role": "Auditor"}],
    )

    body = json.loads(route.calls.last.request.content)
    assert body["role_bindings"][0]["role"] == "Auditor"
