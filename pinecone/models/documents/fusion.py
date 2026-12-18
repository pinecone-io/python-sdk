"""Rank-fusion settings for ``index.documents.search(fusion=...)``.

The classes check value types only; the server checks the values.
"""

from __future__ import annotations

import numbers
from typing import Any

from msgspec import Struct

from pinecone._internal.type_checks import as_integer, is_bool, type_error_message
from pinecone.errors.exceptions import PineconeTypeError

__all__ = ["FusionClause", "RrfFusion"]


def _as_int(owner: str, name: str, value: Any) -> int | None:
    return None if value is None else as_integer(f"{owner} '{name}'", value)


def _recheck(fusion: RrfFusion) -> None:
    """Re-run the type checks on *fusion* and its clauses before it is sent.

    The classes check their values on construction, but their attributes can be
    reassigned afterwards, as can the entries of ``clauses``.
    """
    fusion.__post_init__()
    for clause in (fusion.clauses or {}).values():
        clause.__post_init__()


class FusionClause(Struct, kw_only=True, omit_defaults=True, forbid_unknown_fields=True):
    """Fusion settings for one ``score_by`` clause, keyed by its ``alias``.

    Used as a value in :attr:`RrfFusion.clauses`. Set an option on every clause or on
    none: the server rejects a partial set with a ``400`` naming the clause that lacks it.

    Attributes:
        weight: This clause's weight relative to the others, a positive number such as
            ``2``. Unset on every clause weights them equally.
        window: How many of this clause's top-ranked documents take part, e.g. ``50``; at
            least the search's ``top_k``. Unset falls back to :attr:`RrfFusion.window`,
            then a server default that depends on ``top_k``.

    Raises:
        PineconeTypeError: If ``weight`` is not a number or ``window`` is not an integer;
            bools are rejected for both. A value assigned after construction is checked
            again when the search is sent.

    Examples:
        >>> from pinecone import FusionClause
        >>> FusionClause(weight=2, window=50)
        FusionClause(weight=2, window=50)
    """

    weight: float | None = None
    window: int | None = None

    def __post_init__(self) -> None:
        weight = self.weight
        if weight is not None:
            if is_bool(weight) or not isinstance(weight, numbers.Real):
                raise PineconeTypeError(
                    type_error_message("FusionClause 'weight'", "a number", weight)
                )
            if type(weight) not in (int, float):
                item = getattr(weight, "item", None)
                self.weight = item() if callable(item) else float(weight)
        self.window = _as_int("FusionClause", "window", self.window)


class RrfFusion(
    Struct,
    tag="rrf",
    tag_field="type",
    kw_only=True,
    omit_defaults=True,
    forbid_unknown_fields=True,
):
    """Merge the rankings of several ``score_by`` clauses with reciprocal rank fusion.

    Pass as ``fusion=`` to ``index.documents.search``; ``RrfFusion()`` alone fuses the
    clauses with equal weights. A document's fused score is the sum, over the clauses that
    ranked it, of ``weight / (rank_constant + rank)``: it orders results but is not
    comparable to a cosine or BM25 score. By default, fusion takes up to 5 clauses on an
    On-Demand index and up to 10 on a Dedicated index. When any clause has an ``alias``,
    every clause needs one, each different, and a weight or window set on one clause must
    be set on all.

    Attributes:
        window: How many top-ranked documents each clause contributes, e.g. ``200``; at
            least the search's ``top_k``. Unset uses a server default that depends on
            ``top_k``, so changing ``top_k`` can change the fused ranking. For different
            windows per clause, set them in ``clauses`` instead; the server rejects both.
        rank_constant: The ``rank_constant`` in the formula above, a positive integer.
            A larger value flattens the gap between top and lower ranks. Unset uses the
            server default, ``60``.
        clauses: Per-clause settings, a dict from a clause's ``alias`` to a
            :class:`FusionClause`, e.g. ``{"lexical": FusionClause(weight=2)}``. Unset
            gives every clause the defaults, and then no clause needs an alias.

    Raises:
        PineconeTypeError: If ``window`` or ``rank_constant`` is not an integer, or
            ``clauses`` is not a dict from ``str`` to :class:`FusionClause`. A value
            assigned after construction, including an entry of ``clauses``, is checked
            again when the search is sent.

    Examples:
        >>> from pinecone import FusionClause, RrfFusion
        >>> fusion = RrfFusion(
        ...     clauses={
        ...         "lexical": FusionClause(weight=2, window=50),
        ...         "semantic": FusionClause(weight=1, window=300),
        ...     },
        ... )
        >>> fusion.clauses["lexical"]
        FusionClause(weight=2, window=50)
    """

    window: int | None = None
    rank_constant: int | None = None
    clauses: dict[str, FusionClause] | None = None

    def __post_init__(self) -> None:
        self.window = _as_int("RrfFusion", "window", self.window)
        self.rank_constant = _as_int("RrfFusion", "rank_constant", self.rank_constant)
        if self.clauses is None:
            return
        if not isinstance(self.clauses, dict):
            raise PineconeTypeError(
                "RrfFusion 'clauses' must be a dict from a score_by clause's alias to a "
                f"FusionClause, not {type(self.clauses).__name__}."
            )
        for alias, clause in self.clauses.items():
            if not isinstance(alias, str):
                raise PineconeTypeError(
                    "RrfFusion 'clauses' keys must be score_by clause aliases (str), not "
                    f"{type(alias).__name__} ({alias!r})."
                )
            if not isinstance(clause, FusionClause):
                raise PineconeTypeError(
                    f"RrfFusion 'clauses[{alias!r}]' must be a FusionClause, not "
                    f"{type(clause).__name__}; write FusionClause(weight=..., window=...), "
                    "or pass the whole fusion as a plain dict."
                )
