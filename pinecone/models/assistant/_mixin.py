"""Backwards-compatibility re-export of :mod:`pinecone.models._mixin`.

The :class:`StructDictMixin` class lives at :mod:`pinecone.models._mixin`.
This module re-exports it (and its legacy ``DictMixin`` alias) for old callers.
Code in this package imports from :mod:`pinecone.models._mixin`.
"""

from __future__ import annotations

from pinecone.models._mixin import (
    DictLikeStruct,
    DictMixin,
    StructDictMixin,
    _struct_to_dict_recursive,
)

__all__ = ["DictLikeStruct", "DictMixin", "StructDictMixin", "_struct_to_dict_recursive"]
