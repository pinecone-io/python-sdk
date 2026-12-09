"""Namespace alias operations on the gRPC lane, against a mocked channel.

The wire half (the rpc invoked, its metadata, the prost encoding, and the
timestamp rendering) is covered on a real channel by
``tests/unit/conformance/test_db_data_namespace_aliases_grpc_2026_10.py``. This module covers what
``GrpcIndex`` does around the channel: the arguments it hands over, the model it
builds from the channel's dict, the pagination walk, and that it rejects the
same inputs as the REST lanes, with the same words, before any rpc is sent.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from typing_extensions import assert_type

from pinecone.errors.exceptions import ResponseParsingError
from pinecone.grpc import GrpcIndex
from pinecone.grpc.namespace_aliases import GrpcNamespaceAliases
from pinecone.index import Index
from pinecone.models.namespaces.models import (
    ListNamespaceAliasesResponse,
    NamespaceAliasDescription,
)
from pinecone.models.vectors.responses import Pagination
from tests.unit.test_namespace_aliases import _REJECTIONS

_CHANNEL_METHODS = {
    "create": "create_namespace_alias",
    "describe": "describe_namespace_alias",
    "update": "repoint_namespace_alias",
    "delete": "delete_namespace_alias",
    "list_paginated": "list_namespace_aliases",
}

ALIAS: dict[str, Any] = {
    "name": "films",
    "target_namespace": "films-2026-09",
    "created_at": "2026-09-01T12:00:00Z",
    "updated_at": "2026-09-01T12:00:00Z",
}


@pytest.fixture
def channel() -> MagicMock:
    mock = MagicMock()
    mock.create_namespace_alias.return_value = dict(ALIAS)
    mock.describe_namespace_alias.return_value = dict(ALIAS)
    mock.repoint_namespace_alias.return_value = {**ALIAS, "target_namespace": "films-2026-10"}
    mock.delete_namespace_alias.return_value = None
    mock.list_namespace_aliases.return_value = {"namespace_aliases": [], "total_count": 0}
    return mock


@pytest.fixture
def index(channel: MagicMock) -> GrpcIndex:
    module = MagicMock()
    module.GrpcChannel.return_value = channel
    with patch.dict("sys.modules", {"pinecone._grpc": module}):
        return GrpcIndex(host="films-abc123.svc.pinecone.io", api_key="test-api-key")


def test_create_hands_name_and_target_to_the_channel(index: GrpcIndex, channel: MagicMock) -> None:
    alias = index.namespace_aliases.create(
        name="films", target_namespace="films-2026-09", timeout=3
    )

    channel.create_namespace_alias.assert_called_once_with("films", "films-2026-09", timeout_s=3)
    assert alias == NamespaceAliasDescription(**ALIAS)


def test_describe(index: GrpcIndex, channel: MagicMock) -> None:
    alias = index.namespace_aliases.describe(name="films")

    channel.describe_namespace_alias.assert_called_once_with("films", timeout_s=None)
    assert alias.created_at == "2026-09-01T12:00:00Z"


def test_repoint(index: GrpcIndex, channel: MagicMock) -> None:
    alias = index.namespace_aliases.update(name="films", target_namespace="films-2026-10")

    channel.repoint_namespace_alias.assert_called_once_with(
        "films", "films-2026-10", timeout_s=None
    )
    assert alias.target_namespace == "films-2026-10"


def test_delete_returns_none(index: GrpcIndex, channel: MagicMock) -> None:
    assert assert_type(index.namespace_aliases.delete(name="films", timeout=1.5), None) is None
    channel.delete_namespace_alias.assert_called_once_with("films", timeout_s=1.5)


def test_list_page_passes_every_filter(index: GrpcIndex, channel: MagicMock) -> None:
    channel.list_namespace_aliases.return_value = {
        "namespace_aliases": [dict(ALIAS)],
        "pagination": {"next": "tok-2"},
        "total_count": 4,
    }

    page = index.namespace_aliases.list_paginated(
        prefix="films", target_namespace="films-2026-09", limit=1, pagination_token="tok-1"
    )

    channel.list_namespace_aliases.assert_called_once_with(
        pagination_token="tok-1",
        limit=1,
        prefix="films",
        target_namespace="films-2026-09",
        timeout_s=None,
    )
    assert page == ListNamespaceAliasesResponse(
        namespace_aliases=[NamespaceAliasDescription(**ALIAS)],
        pagination=Pagination(next="tok-2"),
        total_count=4,
    )


@pytest.mark.parametrize("limit", [0, 101, 2**32 - 1])
def test_list_page_leaves_the_page_size_range_to_the_server(
    index: GrpcIndex, channel: MagicMock, limit: int
) -> None:
    index.namespace_aliases.list_paginated(limit=limit)

    assert channel.list_namespace_aliases.call_args.kwargs["limit"] == limit


def test_list_page_without_pagination(index: GrpcIndex, channel: MagicMock) -> None:
    channel.list_namespace_aliases.return_value = {"namespace_aliases": [], "total_count": 0}

    page = index.namespace_aliases.list_paginated()

    assert page.pagination is None
    assert page.total_count == 0


def test_list_page_without_total_count_is_a_parsing_error(
    index: GrpcIndex, channel: MagicMock
) -> None:
    channel.list_namespace_aliases.return_value = {"namespace_aliases": []}

    with pytest.raises(ResponseParsingError, match="total_count"):
        index.namespace_aliases.list_paginated()


def test_list_walks_pages_and_skips_empty_ones(index: GrpcIndex, channel: MagicMock) -> None:
    channel.list_namespace_aliases.side_effect = [
        {
            "namespace_aliases": [{**ALIAS, "name": "films-a"}],
            "pagination": {"next": "tok-2"},
            "total_count": 2,
        },
        {"namespace_aliases": [], "pagination": {"next": "tok-3"}, "total_count": 2},
        {"namespace_aliases": [{**ALIAS, "name": "films-b"}], "total_count": 2},
    ]

    names = [[a.name for a in page] for page in index.namespace_aliases.list(prefix="films")]

    assert names == [["films-a"], ["films-b"]]
    tokens = [call.kwargs["pagination_token"] for call in channel.list_namespace_aliases.mock_calls]
    assert tokens == [None, "tok-2", "tok-3"]


def test_list_empty_next_token_ends_the_walk(index: GrpcIndex, channel: MagicMock) -> None:
    channel.list_namespace_aliases.return_value = {
        "namespace_aliases": [dict(ALIAS)],
        "pagination": {"next": ""},
        "total_count": 1,
    }

    assert len(list(index.namespace_aliases.list())) == 1
    assert channel.list_namespace_aliases.call_count == 1


@pytest.mark.parametrize(("method", "kwargs", "exc", "param"), _REJECTIONS)
def test_rejections_match_rest(
    index: GrpcIndex,
    channel: MagicMock,
    method: str,
    kwargs: dict[str, Any],
    exc: type[Exception],
    param: str,
) -> None:
    rest = Index(host="films-abc123.svc.pinecone.io", api_key="test-api-key")
    with pytest.raises(exc) as rest_err:
        getattr(rest.namespace_aliases, method)(**kwargs)
    rest.close()

    with pytest.raises(exc) as grpc_err:
        getattr(index.namespace_aliases, method)(**kwargs)

    assert str(grpc_err.value) == str(rest_err.value)
    assert param in str(grpc_err.value)
    assert getattr(channel, _CHANNEL_METHODS[method]).call_count == 0


def test_grpc_index_returns_one_cached_resource(index: GrpcIndex) -> None:
    resource = index.namespace_aliases
    assert isinstance(resource, GrpcNamespaceAliases)
    assert index.namespace_aliases is resource
