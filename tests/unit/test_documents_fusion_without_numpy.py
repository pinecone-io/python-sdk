"""Rank fusion and document search build their requests with numpy unimportable.

numpy is a development dependency only. The fusion and clause classes accept numpy
values through stdlib ABCs and ``.item()``/``.tolist()`` hooks, so the SDK must import
and build a fused search body in a process where ``import numpy`` fails.
"""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap

_SCRIPT = textwrap.dedent(
    """
    import json
    import sys

    sys.modules["numpy"] = None
    try:
        import numpy  # noqa: F401
    except ImportError:
        pass
    else:
        raise SystemExit("numpy is still importable")

    import pinecone
    import pinecone.async_client.documents
    import pinecone.client.documents
    from pinecone import EmbedQuery, FusionClause, RrfFusion, TextQuery
    from pinecone._internal.documents_helpers import _build_search_documents_body

    typed = _build_search_documents_body(
        score_by=[
            TextQuery(query="roman aqueduct", fields=["body"], alias="lexical"),
            EmbedQuery(field="body", query="how did Rome move water", alias="semantic"),
        ],
        top_k=10,
        include_fields=None,
        filter=None,
        fusion=RrfFusion(
            rank_constant=60,
            clauses={
                "lexical": FusionClause(weight=2, window=50),
                "semantic": FusionClause(weight=1.5, window=300),
            },
        ),
    )
    plain = _build_search_documents_body(
        score_by=[
            {"type": "text", "fields": ["body"], "query": "roman aqueduct", "alias": "lexical"},
            {"type": "embed", "field": "body", "query": "how did Rome move water", "alias": "semantic"},
        ],
        top_k=10,
        include_fields=None,
        filter=None,
        fusion={"type": "rrf", "clauses": {"lexical": {"weight": 2}, "semantic": {"weight": 1}}},
    )
    loaded = sorted(
        name for name, module in sys.modules.items()
        if module is not None and name.split(".")[0] == "numpy"
    )
    print(json.dumps({"typed": typed, "plain": plain, "numpy_modules": loaded}))
    """
)


def test_fused_search_bodies_build_without_numpy() -> None:
    result = subprocess.run(  # noqa: S603 — fixed argv, sys.executable is trusted
        [sys.executable, "-c", _SCRIPT], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
    out = json.loads(result.stdout)
    assert out["numpy_modules"] == []
    assert out["typed"]["fusion"] == {
        "type": "rrf",
        "rank_constant": 60,
        "clauses": {
            "lexical": {"weight": 2, "window": 50},
            "semantic": {"weight": 1.5, "window": 300},
        },
    }
    assert [clause["alias"] for clause in out["typed"]["score_by"]] == ["lexical", "semantic"]
    assert out["plain"]["fusion"] == {
        "type": "rrf",
        "clauses": {"lexical": {"weight": 2}, "semantic": {"weight": 1}},
    }
