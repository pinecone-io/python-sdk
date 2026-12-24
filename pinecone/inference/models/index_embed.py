"""Backwards-compatibility shim for :mod:`pinecone.models.indexes.index_embed`.

Re-exports a class that used to live at :mod:`pinecone.inference.models.index_embed`.
Preserved to keep pre-rewrite callers and pickled objects working. New code should
import from :mod:`pinecone`.

:meta private:
"""

from __future__ import annotations

from pinecone.models.indexes.index_embed import IndexEmbed

__all__ = ["IndexEmbed"]
