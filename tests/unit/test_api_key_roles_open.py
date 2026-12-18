"""An API key role this SDK version does not know decodes as a plain str (C6, D56)."""

from __future__ import annotations

from pinecone import APIKeyModel, APIKeyRole
from pinecone._internal.adapters.admin_adapter import AdminAdapter
from tests.unit.json_reference import reference_dumps

KEY = {"id": "key-1", "name": "k", "project_id": "proj-1", "roles": ["ProjectEditor"]}


def test_known_roles_stay_enum_members() -> None:
    key = AdminAdapter.to_api_key(reference_dumps(KEY))

    assert key.roles == [APIKeyRole.PROJECT_EDITOR]
    assert isinstance(key.roles[0], APIKeyRole)
    assert key.role is APIKeyRole.PROJECT_EDITOR


def test_an_unknown_role_is_kept_as_the_string_the_api_sent() -> None:
    key = AdminAdapter.to_api_key(reference_dumps({**KEY, "roles": ["ProjectEditor", "Auditor"]}))

    assert key.roles == [APIKeyRole.PROJECT_EDITOR, "Auditor"]
    assert type(key.roles[1]) is str
    assert key.to_dict()["roles"] == [APIKeyRole.PROJECT_EDITOR, "Auditor"]


def test_one_unknown_role_does_not_fail_a_key_list() -> None:
    other = {**KEY, "id": "key-2", "roles": ["Auditor"]}

    keys = AdminAdapter.to_api_key_list(reference_dumps({"data": [KEY, other]}))

    assert [k.id for k in keys] == ["key-1", "key-2"]
    assert keys[1].role == "Auditor"


def test_constructing_with_role_names_normalises_them_to_members() -> None:
    key = APIKeyModel(id="k", project_id="p", roles=["DataPlaneViewer", "Auditor"])

    assert key.roles == [APIKeyRole.DATA_PLANE_VIEWER, "Auditor"]
    assert key.roles[0] is APIKeyRole.DATA_PLANE_VIEWER
