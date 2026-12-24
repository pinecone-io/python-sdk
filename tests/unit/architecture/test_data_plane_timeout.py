"""Every data-plane method accepts ``timeout=``, so a caller can bound any request.

The check covers the index clients and the resources their properties return, and expects
a keyword-only ``timeout: float | None = None`` on every public method. A method that sends
nothing, such as ``close``, or that keeps its 9.x positional order is listed in ``EXEMPT``.
"""

from __future__ import annotations

import inspect
from collections.abc import Iterable, Iterator
from pathlib import Path

from pinecone import AsyncIndex, Index
from pinecone.grpc import GrpcIndex
from tests.unit.architecture._exemptions import without_listed
from tests.unit.architecture._rules import RULES, enforce, where
from tests.unit.architecture._subjects import client_classes, family_name, public_methods

RULE = RULES["8"]

EXEMPT = {
    "Index.close": "releases the connections and sends no request",
    "Index.upsert_from_dataframe": "keeps its 9.x positional order, which includes timeout",
}


def data_plane_classes() -> list[type]:
    """The index clients, then each resource class one of their properties returns."""
    clients = [Index, AsyncIndex, GrpcIndex]
    by_name = {cls.__name__: cls for cls in client_classes()}
    returned = [
        inspect.signature(member.fget).return_annotation
        for client in clients
        for _, member in inspect.getmembers(client, lambda m: isinstance(m, property))
        if member.fget is not None
    ]
    return list(dict.fromkeys([*clients, *(by_name[r] for r in returned if r in by_name)]))


def without_timeout(classes: Iterable[type]) -> Iterator[tuple[str, str]]:
    for cls in classes:
        for name, function in public_methods(cls).items():
            parameter = inspect.signature(function).parameters.get("timeout")
            if parameter is None:
                problem = "takes no timeout"
            elif parameter.default is not None:
                problem = "takes a timeout whose default is not None"
            elif parameter.kind is not inspect.Parameter.KEYWORD_ONLY:
                problem = "takes a timeout that is not keyword-only"
            else:
                continue
            yield family_name(function), f"{where(function)}  {cls.__name__}.{name} {problem}"


def test_every_data_plane_method_accepts_timeout() -> None:
    violations, stale = without_listed(
        Path(__file__),
        EXEMPT,
        without_timeout(data_plane_classes()),
    )
    enforce(
        RULE,
        violations,
        change="add `timeout: float | None = None` to the method, after the `*` that makes it "
        "keyword-only, and pass it to the request, the way Index.fetch does",
        exemption="add the method and a reason to EXEMPT in this file, if it sends no request "
        "or keeps its 9.x positional order",
        stale=stale,
    )


def test_the_classes_include_every_index_resource() -> None:
    assert {cls.__name__ for cls in data_plane_classes()} >= {
        "Index",
        "AsyncIndex",
        "GrpcIndex",
        "Documents",
        "AsyncDocuments",
        "Namespaces",
        "AsyncNamespaces",
        "GrpcNamespaces",
        "NamespaceAliases",
        "AsyncNamespaceAliases",
        "GrpcNamespaceAliases",
    }


class _Things:
    def bounded(self, *, timeout: float | None = None) -> None: ...

    def unbounded(self) -> None: ...

    def fixed(self, *, timeout: float | None = 30.0) -> None: ...

    def positional(self, timeout: float | None = None) -> None: ...


def test_check_flags_a_missing_a_fixed_and_a_positional_timeout() -> None:
    assert [text.split("  ")[1] for _, text in without_timeout([_Things])] == [
        "_Things.fixed takes a timeout whose default is not None",
        "_Things.positional takes a timeout that is not keyword-only",
        "_Things.unbounded takes no timeout",
    ]
