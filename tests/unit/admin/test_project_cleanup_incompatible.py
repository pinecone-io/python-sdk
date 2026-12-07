"""delete_with_cleanup deletes resources API version 2026-10 can't describe.

At 2026-10 the control plane leaves such resources out of each listing and names them
under ``incompatible_indexes``, ``incompatible_collections`` and ``incompatible_data``.
The project delete still counts them, so cleanup has to delete them too. These tests
run the real client the cleanup builds against a stateful fake of the wire.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any
from unittest.mock import MagicMock, patch

import httpx
import pytest
import respx

from pinecone._internal.config import PineconeConfig
from pinecone._internal.constants import ADMIN_API_VERSION, DEFAULT_BASE_URL
from pinecone._internal.http_client import HTTPClient
from pinecone.admin.projects import Projects
from pinecone.errors.exceptions import (
    FailedPreconditionError,
    ForbiddenError,
    IncompatibleResourceWarning,
)

CONTROL = DEFAULT_BASE_URL.rstrip("/")
ADMIN = "https://api.test.pinecone.io"
PROJECT_ID = "proj-123"


def _index(name: str) -> dict[str, Any]:
    return {
        "name": name,
        "host": f"{name}-abc.svc.pinecone.io",
        "status": {"ready": True, "state": "Ready"},
        "deletion_protection": "disabled",
        "schema": {"fields": {"e": {"type": "dense_vector", "dimension": 4, "metric": "cosine"}}},
        "deployment": {"deployment_type": "managed", "cloud": "aws", "region": "us-east-1"},
    }


def _backup(backup_id: str) -> dict[str, Any]:
    return {
        "backup_id": backup_id,
        "source_index_name": "movies",
        "source_index_id": "idx-1",
        "status": "Ready",
        "cloud": "aws",
        "region": "us-east-1",
        "created_at": "2026-10-01T00:00:00Z",
    }


def _hidden(
    key: str, value: str, *, preview_only: bool = False, no_version: bool = False
) -> dict[str, Any]:
    if no_version:
        return {
            key: value,
            "minimum_api_version": None,
            "preview_api_version": None,
            "message": "It uses features that aren't available in any public API version yet.",
        }
    if preview_only:
        return {
            key: value,
            "minimum_api_version": None,
            "preview_api_version": "2026-01.alpha",
            "message": "It is only available on the early-access API version 2026-01.alpha.",
        }
    return {
        key: value,
        "minimum_api_version": "2027-04",
        "message": "Uses features that API version 2026-10 can't represent.",
    }


def _error(status: int, code: str, message: str) -> httpx.Response:
    return httpx.Response(
        status, json={"error": {"code": code, "message": message}, "status": status}
    )


@dataclass
class FakeProject:
    indexes: set[str] = field(default_factory=set)
    hidden_indexes: set[str] = field(default_factory=set)
    protected: set[str] = field(default_factory=set)
    preview_only: set[str] = field(default_factory=set)
    no_version: set[str] = field(default_factory=set)
    collections: set[str] = field(default_factory=set)
    hidden_collections: set[str] = field(default_factory=set)
    backup_pages: list[tuple[list[str], list[str]]] = field(default_factory=list)
    deleted_backups: set[str] = field(default_factory=set)
    deletes: list[str] = field(default_factory=list)

    def remaining(self) -> list[str]:
        backups = {b for visible, hidden in self.backup_pages for b in visible + hidden}
        return sorted(
            self.indexes
            | self.hidden_indexes
            | self.collections
            | self.hidden_collections
            | (backups - self.deleted_backups)
        )

    def install(self, router: respx.MockRouter) -> respx.Route:
        router.get(f"{CONTROL}/indexes").mock(side_effect=self._list_indexes)
        router.route(method="DELETE", url__regex=rf"{CONTROL}/indexes/[^/]+$").mock(
            side_effect=self._delete_index
        )
        router.route(method="GET", url__regex=rf"{CONTROL}/indexes/[^/]+$").mock(
            side_effect=self._describe_index
        )
        router.get(f"{CONTROL}/collections").mock(side_effect=self._list_collections)
        router.route(method="DELETE", url__regex=rf"{CONTROL}/collections/[^/]+$").mock(
            side_effect=self._delete_collection
        )
        router.get(f"{CONTROL}/assistant/assistants").mock(
            return_value=httpx.Response(200, json={"assistants": []})
        )
        router.get(f"{CONTROL}/backups").mock(side_effect=self._list_backups)
        router.route(method="DELETE", url__regex=rf"{CONTROL}/backups/[^/]+$").mock(
            side_effect=self._delete_backup
        )
        return router.delete(f"{ADMIN}/admin/projects/{PROJECT_ID}").mock(
            side_effect=self._delete_project
        )

    @staticmethod
    def _name(request: httpx.Request) -> str:
        return request.url.path.rsplit("/", 1)[-1]

    def _list_indexes(self, _request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "indexes": [_index(n) for n in sorted(self.indexes)],
                "incompatible_indexes": [
                    _hidden(
                        "name",
                        n,
                        preview_only=n in self.preview_only,
                        no_version=n in self.no_version,
                    )
                    for n in sorted(self.hidden_indexes)
                ],
            },
        )

    def _delete_index(self, request: httpx.Request) -> httpx.Response:
        name = self._name(request)
        if name in self.protected:
            return _error(403, "FORBIDDEN", f"Deletion protection is enabled for index '{name}'.")
        if name not in self.indexes | self.hidden_indexes:
            return _error(404, "NOT_FOUND", f"Index '{name}' not found.")
        self.indexes.discard(name)
        self.hidden_indexes.discard(name)
        self.deletes.append(f"index:{name}")
        return httpx.Response(202)

    def _describe_index(self, request: httpx.Request) -> httpx.Response:
        name = self._name(request)
        if name in self.indexes:
            return httpx.Response(200, json=_index(name))
        if name in self.hidden_indexes:
            return _error(412, "FAILED_PRECONDITION", f"Index '{name}' is incompatible.")
        return _error(404, "NOT_FOUND", f"Index '{name}' not found.")

    def _list_collections(self, _request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "collections": [
                    {"name": n, "status": "Ready", "environment": "us-east1-gcp"}
                    for n in sorted(self.collections)
                ],
                "incompatible_collections": [
                    _hidden("name", n) for n in sorted(self.hidden_collections)
                ],
            },
        )

    def _delete_collection(self, request: httpx.Request) -> httpx.Response:
        name = self._name(request)
        if name not in self.collections | self.hidden_collections:
            return _error(404, "NOT_FOUND", f"Collection '{name}' not found.")
        self.collections.discard(name)
        self.hidden_collections.discard(name)
        self.deletes.append(f"collection:{name}")
        return httpx.Response(202)

    def _list_backups(self, request: httpx.Request) -> httpx.Response:
        token = request.url.params.get("paginationToken") or request.url.params.get(
            "pagination_token"
        )
        number = int(token.removeprefix("page-")) if token else 0
        visible, hidden = self.backup_pages[number] if self.backup_pages else ([], [])
        body: dict[str, Any] = {
            "data": [_backup(b) for b in visible if b not in self.deleted_backups],
            "incompatible_data": [
                _hidden("backup_id", b) for b in hidden if b not in self.deleted_backups
            ],
        }
        if number + 1 < len(self.backup_pages):
            body["pagination"] = {"next": f"page-{number + 1}"}
        return httpx.Response(200, json=body)

    def _delete_backup(self, request: httpx.Request) -> httpx.Response:
        backup_id = self._name(request)
        self.deleted_backups.add(backup_id)
        self.deletes.append(f"backup:{backup_id}")
        return httpx.Response(202)

    def _delete_project(self, _request: httpx.Request) -> httpx.Response:
        left = self.remaining()
        if left:
            return _error(
                412,
                "FAILED_PRECONDITION",
                f"Project still holds {left}. Please delete them before deleting the project.",
            )
        return httpx.Response(202)


@pytest.fixture
def admin() -> MagicMock:
    admin = MagicMock()
    temp_key = MagicMock()
    temp_key.key.id = "tmpkey-001"
    temp_key.value = "pcsk_secret"
    admin.api_keys.create.return_value = temp_key
    return admin


@pytest.fixture
def projects(admin: MagicMock) -> Projects:
    http = HTTPClient(PineconeConfig(api_key="admin-token", host=ADMIN), ADMIN_API_VERSION)
    return Projects(http=http, admin=admin)


@pytest.fixture
def router() -> Any:
    with respx.mock(assert_all_called=False) as mock:
        yield mock


def _run(projects: Projects, **kwargs: Any) -> list[warnings.WarningMessage]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with patch("pinecone.admin.projects.time.sleep"):
            projects.delete_with_cleanup(project_id=PROJECT_ID, **kwargs)
    return caught


def test_deletes_an_index_2026_10_cannot_describe(
    projects: Projects, router: respx.MockRouter
) -> None:
    fake = FakeProject(indexes={"visible"}, hidden_indexes={"hidden"})
    fake.install(router)

    _run(projects, max_attempts=1)

    assert sorted(fake.deletes) == ["index:hidden", "index:visible"]
    assert fake.remaining() == []


def test_deletes_a_collection_2026_10_cannot_describe(
    projects: Projects, router: respx.MockRouter
) -> None:
    fake = FakeProject(collections={"snap"}, hidden_collections={"snap-v2"})
    fake.install(router)

    _run(projects, max_attempts=1)

    assert sorted(fake.deletes) == ["collection:snap", "collection:snap-v2"]
    assert fake.remaining() == []


def test_deletes_backups_2026_10_cannot_describe_on_every_page(
    projects: Projects, router: respx.MockRouter
) -> None:
    fake = FakeProject(
        backup_pages=[(["bk-1"], ["bk-hidden-1"]), ([], ["bk-hidden-2"]), (["bk-3"], [])]
    )
    fake.install(router)

    _run(projects, max_attempts=1)

    assert sorted(fake.deletes) == [
        "backup:bk-1",
        "backup:bk-3",
        "backup:bk-hidden-1",
        "backup:bk-hidden-2",
    ]
    assert fake.remaining() == []


def test_cleanup_does_not_warn_about_resources_it_deletes(
    projects: Projects, router: respx.MockRouter
) -> None:
    fake = FakeProject(
        hidden_indexes={"hidden"},
        hidden_collections={"snap-v2"},
        backup_pages=[([], ["bk-hidden"])],
    )
    fake.install(router)

    caught = _run(projects, max_attempts=1)

    assert fake.remaining() == []
    assert not [w for w in caught if issubclass(w.category, IncompatibleResourceWarning)]


def test_protected_hidden_index_error_names_the_index_and_the_api_version(
    projects: Projects, admin: MagicMock, router: respx.MockRouter
) -> None:
    fake = FakeProject(hidden_indexes={"locked"}, protected={"locked"})
    project_route = fake.install(router)

    with pytest.raises(ForbiddenError) as excinfo:
        _run(projects, max_attempts=2)

    assert project_route.call_count == 0
    message = excinfo.value.message
    assert "'locked'" in message
    assert "API version 2027-04 or later" in message
    assert "deletion protection" in message
    assert excinfo.value.status_code == 403
    assert fake.remaining() == ["locked"]
    admin.api_keys.delete.assert_called_once_with(api_key_id="tmpkey-001")


def test_protected_preview_only_index_error_names_only_the_early_access_version(
    projects: Projects, admin: MagicMock, router: respx.MockRouter
) -> None:
    fake = FakeProject(hidden_indexes={"locked"}, protected={"locked"}, preview_only={"locked"})
    fake.install(router)

    with pytest.raises(ForbiddenError) as excinfo:
        _run(projects, max_attempts=2)

    message = excinfo.value.message
    assert "Turn deletion protection off with the early-access API version 2026-01.alpha," in (
        message
    )
    assert "or later" not in message
    assert fake.remaining() == ["locked"]


def test_protected_index_no_public_version_can_describe_points_to_support(
    projects: Projects, admin: MagicMock, router: respx.MockRouter
) -> None:
    fake = FakeProject(hidden_indexes={"locked"}, protected={"locked"}, no_version={"locked"})
    fake.install(router)

    with pytest.raises(ForbiddenError) as excinfo:
        _run(projects, max_attempts=2)

    message = excinfo.value.message
    assert "No public API version can describe this index yet" in message
    assert "Contact Pinecone support to turn it off, then call delete_with_cleanup again." in (
        message
    )
    assert "Turn deletion protection off with" not in message
    assert "can describe it," not in message
    assert fake.remaining() == ["locked"]


def test_protected_hidden_index_raises_after_one_pass_without_retrying(
    projects: Projects, admin: MagicMock, router: respx.MockRouter
) -> None:
    fake = FakeProject(hidden_indexes={"locked"}, protected={"locked"})
    fake.install(router)
    cleanup = Projects._cleanup_project_resources

    with (
        patch.object(
            Projects, "_cleanup_project_resources", autospec=True, side_effect=cleanup
        ) as spy,
        patch("pinecone.admin.projects.time.sleep") as sleep,
        pytest.raises(ForbiddenError, match="locked"),
    ):
        projects.delete_with_cleanup(project_id=PROJECT_ID, max_attempts=5)

    assert spy.call_count == 1
    sleep.assert_not_called()
    admin.api_keys.delete.assert_called_once_with(api_key_id="tmpkey-001")


def test_project_that_stays_blocked_raises_from_the_project_delete(
    projects: Projects, admin: MagicMock, router: respx.MockRouter
) -> None:
    """Guard: the fake's project delete really refuses while a hidden resource is left."""
    fake = FakeProject(hidden_indexes={"hidden"})
    project_route = fake.install(router)

    with patch.object(Projects, "_cleanup_project_resources"):
        with pytest.raises(FailedPreconditionError, match="hidden"):
            _run(projects, max_attempts=2)

    assert project_route.call_count == 1
    admin.api_keys.delete.assert_called_once_with(api_key_id="tmpkey-001")
