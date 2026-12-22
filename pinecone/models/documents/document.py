"""The document you write, the update you patch with, and the document you read back.

Documents are open-schema: apart from the reserved keys, a document is whatever fields
you put in it. So these models wrap a plain ``dict`` rather than declaring a fixed field
set, and a field the SDK has never heard of survives a decode and a ``to_dict()``
unchanged.

Two conventions run through the whole package, and they are easy to conflate:

* **On the wire and in the dicts you pass in**, the reserved keys are spelled with a
  leading underscore: ``_id``, ``_score``, ``_remove_fields``. They sit in the same dict
  as your own fields but they are directives, not fields: ``_id`` names the document,
  ``_score`` is how well it matched, ``_remove_fields`` lists fields to delete.
* **On the Python objects you read**, use the plain properties ``doc.id`` and ``doc.score``.
  ``doc._id`` and ``doc._score`` exist as aliases so wire-shaped code keeps working, but
  ``doc.id`` is the spelling to write.
"""

from __future__ import annotations

import difflib
import re
from typing import Any

from pinecone._internal.json_codec import RECURSION_LIMIT, dumps
from pinecone._internal.json_errors import TOO_DEEP_REASON, locate_unencodable
from pinecone.errors.exceptions import PineconeTypeError, PineconeValueError

__all__ = ["Document", "DocumentRecord", "UpdateDocumentRecord"]

_MAX_ID_LENGTH = 512
_ID_PATTERN = re.compile(r"^[\x01-\x7F]+$")


def _validate_document_id(value: Any) -> str:
    """Check a document ``_id`` and return it, or raise naming the rule it broke.

    An ID must be a string of 1 to 512 ASCII characters matching
    ``^[\\x01-\\x7F]+$``: no NUL byte and no non-ASCII characters.

    Raises:
        PineconeValueError: If *value* is not a string, is empty, is too long, or contains a
            character outside that range. The message names the constraint violated.
    """
    if not isinstance(value, str):
        raise PineconeValueError(
            "Document '_id' is required and must be a string of 1-512 ASCII characters."
        )
    if len(value) == 0:
        raise PineconeValueError(
            "Document '_id' must not be empty (1-512 ASCII characters required)."
        )
    if len(value) > _MAX_ID_LENGTH:
        raise PineconeValueError(
            f"Document '_id' exceeds the maximum length of {_MAX_ID_LENGTH} characters "
            f"(got {len(value)})."
        )
    if not _ID_PATTERN.fullmatch(value):
        raise PineconeValueError(
            f"Document '_id' {value!r} is invalid: IDs must contain only ASCII "
            "characters in the range \\x01-\\x7F (no NUL byte, no non-ASCII characters)."
        )
    return value


def _to_json(data: dict[str, Any]) -> str:
    """Write *data* as compact JSON, raising a ``PineconeTypeError`` that names a bad field."""
    try:
        return dumps(data).decode()
    except TypeError as exc:
        if str(exc) == RECURSION_LIMIT:
            raise PineconeTypeError(f"Cannot be written as JSON: {TOO_DEEP_REASON}") from exc
        path, reason = locate_unencodable(data) or (None, str(exc))
        raise PineconeTypeError(f"Cannot be written as JSON: {reason}", path) from exc


class Document:
    """One document a search or fetch returned: its ID, its score, and your own fields.

    **Read the identifier as ``doc.id``.** ``doc._id`` returns the same string and is kept
    so that code written against the wire shape keeps working, but ``doc.id`` is the
    canonical spelling in this SDK and the one every example uses.

    The same holds for ``doc.score`` over ``doc._score``. The underscore forms belong to
    the JSON, not to your Python.

    Your own fields are reachable as attributes (``doc.title``), by key
    (``doc["title"]``) and through :meth:`get`; ``"title" in doc`` tells you whether one
    is present. Which of them are present depends on the ``include_fields`` the
    operation asked for. An absent field raises :exc:`AttributeError` on attribute
    access and :exc:`KeyError` by key, so use :meth:`get` when a field is optional.

    Seven attributes always win over a document field of the same name: the properties
    ``id``, ``_id``, ``score`` and ``_score``, and the methods ``get``, ``to_dict`` and
    ``to_json``. Python resolves a field through attribute access only when nothing else
    has that name, so ``doc.get`` on a document with a ``get`` field is the method, not
    your value. Read such a field with ``doc["name"]``, ``doc.get("name")`` or
    ``doc.to_dict()["name"]``, for example ``doc["_score"]`` for a field called ``_score``.

    Attributes:
        id (str): The document's identifier, the value the document was upserted under.
        _id (str): Alias for :attr:`id`, matching the JSON key. Prefer :attr:`id`.
        score (float | None): How well the document matched, or ``None`` when the response
            carried no score. A fetch returns documents without scores, so ``None`` there
            is normal rather than a sign anything went wrong.
        _score (float | None): Alias for :attr:`score`, matching the JSON key. Prefer
            :attr:`score`.

    Examples:
        >>> from pinecone import Document
        >>> doc = Document({"_id": "article-42", "_score": 0.891, "title": "Rome"})
        >>> doc.id, doc.score
        ('article-42', 0.891)
        >>> doc.title, doc["title"]
        ('Rome', 'Rome')
        >>> "subtitle" in doc, doc.get("subtitle", "n/a")
        (False, 'n/a')
        >>> doc
        Document(id='article-42', score=0.891, fields=['title'])

        A fetched document has no score:

        >>> Document({"_id": "article-42", "title": "Rome"}).score is None
        True
    """

    __slots__ = ("_data",)
    _data: dict[str, Any]

    def __init__(self, data: dict[str, Any]) -> None:
        object.__setattr__(self, "_data", data)

    @property
    def id(self) -> str:
        value = self._data.get("_id")
        if not value:
            raise AttributeError("Document has no '_id' field")
        return str(value)

    @property
    def _id(self) -> str:
        return self.id

    @property
    def score(self) -> float | None:
        raw = self._data.get("_score")
        if raw is None:
            return None
        return float(raw)

    @property
    def _score(self) -> float | None:
        return self.score

    def get(self, key: str, default: Any = None) -> Any:
        """Read a field without risking :exc:`AttributeError` if it is absent.

        Behaves like :meth:`dict.get` over the document. Reserved keys are readable here
        under their JSON names, ``get("_id")`` and ``get("_score")``, which is also the
        only way to reach a field of your own that happens to be named ``_score``.

        Args:
            key (str): Field name to read, e.g. ``"title"``.
            default (Any): What to return when the field is absent. Defaults to ``None``.

        Returns:
            The field's value, or *default*.

        Examples:
            >>> from pinecone import Document
            >>> doc = Document({"_id": "article-42", "title": "Rome"})
            >>> doc.get("title"), doc.get("subtitle", "n/a")
            ('Rome', 'n/a')
        """
        return self._data.get(key, default)

    def to_dict(self) -> dict[str, Any]:
        """Return the document as a plain dict, back in its JSON shape.

        A shallow copy, so mutating it does not touch the document. The reserved keys come
        back under their JSON names, ``_id`` and ``_score``, alongside your own fields,
        which makes this the form to re-serialize or to feed to a
        :class:`DocumentRecord`, which drops ``_score``.

        Returns:
            A ``dict`` of every key the document carries.
        """
        return dict(self._data)

    def to_json(self) -> str:
        """Return the document as a compact JSON string, already decoded to ``str``.

        A ``NaN`` or infinite number becomes ``null``, because JSON cannot write one.

        Raises:
            PineconeTypeError: If a value cannot be written as JSON, such as a ``set``
                or an integer past 64 bits. ``path`` names the field. Also raised, with
                ``path`` set to ``None``, if the dicts and lists nest more than 254
                levels deep.
        """
        return _to_json(self._data)

    def __getattr__(self, name: str) -> Any:
        # __slots__ attributes are resolved before __getattr__, so _data is safe.
        # Properties (id, _id, score) are descriptors on the class and normally
        # take precedence over __getattr__. But when a property raises
        # AttributeError, Python falls back to __getattr__; block those reserved
        # names here so a user-defined `id`/`_id`/`score` field cannot leak
        # through the typed property's failure path.
        if name in ("id", "_id", "score"):
            raise AttributeError(f"{type(self).__name__!r} has no attribute {name!r}")
        data = object.__getattribute__(self, "_data")
        if name in data:
            return data[name]
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(f"{type(self).__name__!r} has no attribute {name!r}")
        raise AttributeError(_missing_field_message(name, data, by_key=False))

    def __getitem__(self, key: str) -> Any:
        try:
            return self._data[key]
        except KeyError:
            raise KeyError(_missing_field_message(key, self._data, by_key=True)) from None

    def __contains__(self, key: object) -> bool:
        return key in self._data

    # With __getitem__ alone, iter(doc) would probe doc[0], doc[1], ... and fail with a
    # KeyError. A Document is not a sequence, so make iteration a plain TypeError.
    __iter__ = None

    def __dir__(self) -> list[str]:
        return sorted(set(super().__dir__()) | set(_field_names(self._data)))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Document):
            return NotImplemented
        return self._data == other._data

    def __repr__(self) -> str:
        _id = self._data.get("_id", "")
        score = self._data.get("_score")
        return f"Document(id={_id!r}, score={score!r}, fields={_field_names(self._data)!r})"


def _field_names(data: dict[str, Any]) -> list[str]:
    return [key for key in data if key not in ("_id", "_score")]


_RESERVED_READS = {"id": "the document ID", "score": "the match score"}


def _missing_field_message(name: Any, data: dict[str, Any], *, by_key: bool) -> str:
    # No trailing period: CPython appends ". Did you mean: ...?" to an uncaught
    # AttributeError when dir() has a close match.
    if name in _RESERVED_READS:
        return (
            f"'Document' has no field {name!r}; {_RESERVED_READS[name]} is not a field. "
            f"Read it as doc.{name}"
        )
    fields = _field_names(data)
    is_search_match = "_score" in data
    if not fields:
        if is_search_match:
            return (
                f"'Document' has no field {name!r}: this search match carries only its ID "
                f"and score. Pass include_fields=[{name!r}] (or ['*']) to search() to return it"
            )
        return (
            f"'Document' has no field {name!r}: this document carries only its ID. "
            f"It does not store {name!r}, or the fetch's include_fields left it out"
        )
    readable = next((f for f in fields if f.isidentifier() and not hasattr(Document, f)), None)
    how = f"doc.{readable} or doc.get({readable!r})" if readable else f"doc.get({fields[0]!r})"
    message = f"'Document' has no field {name!r}. This document has: {fields!r}; read one as {how}"
    close = difflib.get_close_matches(name, fields, n=1) if isinstance(name, str) else []
    if close:
        # CPython suggests the close match itself for an AttributeError, not a KeyError.
        return f"{message}. Did you mean {close[0]!r}?" if by_key else message
    if is_search_match:
        return (
            f"{message}. A search returns only the fields named in include_fields: "
            f"add {name!r} there if the document stores it"
        )
    return (
        f"{message}. This document does not store {name!r}, "
        "or the fetch's include_fields left it out"
    )


class DocumentRecord:
    """A document you are about to upsert, checked before it can reach the wire.

    A record is one reserved key, ``_id``, plus fields of your own. ``_id`` sits in the
    same dict as those fields but it is not one of them: it names the document rather
    than storing anything, and the leading underscore is what marks it as reserved.
    Passing keyword arguments instead of a dict makes the split plain, since ``_id=``
    reads as the argument it is.

    Your field values are the same shapes metadata takes: a string, a number, a boolean,
    or a list of strings. Pinecone stores numbers as 64-bit floats, so an integer above
    2**53 in magnitude is stored rounded; to keep one exact, store it as a string.

    A field the index schema declares as ``dense_vector`` takes a list of floats, and one
    declared ``sparse_vector`` takes sparse values. Field values are checked against the
    index schema server-side, so a type mismatch surfaces on upsert rather than here.

    The index schema also decides which fields every record must carry; read it with
    ``pc.indexes.describe(name).schema``. Each ``dense_vector`` field is required, and so
    is each ``string`` field declared with ``embed``, whose text Pinecone embeds on write.
    ``sparse_vector`` fields, ``string`` fields with only ``sparse_embed`` or full-text
    search, and metadata are optional.

    A record needs at least one searchable schema field: a vector field, or a ``string``
    field with full-text search, ``embed`` or ``sparse_embed``. A missing required field
    is likewise reported by the server on upsert, as a 400 naming the field.

    Only the ``_id`` is validated on construction, as a non-empty ASCII string within the
    ID length limit, so a bad ID is reported at the line that wrote it. A ``_score`` key
    is dropped, so the ``to_dict()`` of a search match can be upserted as it stands.

    Args:
        data (dict[str, Any] | None): The record as a dict, positional-only. Must carry
            ``_id``. Merged with, and overridden by, any keyword fields.
        **fields (Any): Fields given as keyword arguments, including ``_id``.

    Raises:
        PineconeValueError: If ``_id`` is missing, is not a string, is empty, is too long, or
            contains a non-ASCII character or NUL.

    Examples:
        Building from keyword arguments keeps the reserved ``_id`` visually distinct from
        the fields you are storing:

        >>> from pinecone import DocumentRecord
        >>> DocumentRecord(_id="article-42", title="Rome", lang="en").to_dict()
        {'_id': 'article-42', 'title': 'Rome', 'lang': 'en'}

        A dict works too, which is the form to use when your documents already arrive as
        JSON. Here ``_id`` is the reserved key naming the document and ``title`` is a
        field being stored, even though they sit side by side:

        >>> DocumentRecord({"_id": "article-42", "title": "Rome"})
        DocumentRecord(_id='article-42', fields=1)

    .. seealso::
       :class:`UpdateDocumentRecord`: for changing fields on a document that already
       exists, rather than replacing it wholesale.
    """

    __slots__ = ("_data",)
    _data: dict[str, Any]

    def __init__(self, data: dict[str, Any] | None = None, /, **fields: Any) -> None:
        merged: dict[str, Any] = {**(data or {}), **fields}
        _validate_document_id(merged.get("_id"))
        merged.pop("_score", None)
        object.__setattr__(self, "_data", merged)

    @property
    def id(self) -> str:
        """The identifier this record will be stored under. The spelling to prefer."""
        value: str = self._data["_id"]
        return value

    @property
    def _id(self) -> str:
        """Alias for :attr:`id`, matching the JSON key. Prefer :attr:`id`."""
        return self.id

    def get(self, key: str, default: Any = None) -> Any:
        """Read a field, or the reserved ``_id``, without raising when it is absent.

        Args:
            key (str): Field name to read, e.g. ``"title"``.
            default (Any): What to return when the field is absent. Defaults to ``None``.

        Returns:
            The field's value, or *default*.
        """
        return self._data.get(key, default)

    def to_dict(self) -> dict[str, Any]:
        """Return the record as a plain dict in JSON shape, with ``_id`` among the fields.

        A shallow copy, so mutating it does not touch the record.
        """
        return dict(self._data)

    def to_json(self) -> str:
        """Return the record as a compact JSON string, already decoded to ``str``.

        A ``NaN`` or infinite number becomes ``null``, because JSON cannot write one.

        Raises:
            PineconeTypeError: If a value cannot be written as JSON, such as a ``set``
                or an integer past 64 bits. ``path`` names the field. Also raised, with
                ``path`` set to ``None``, if the dicts and lists nest more than 254
                levels deep.
        """
        return _to_json(self._data)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, DocumentRecord):
            return NotImplemented
        return self._data == other._data

    def __repr__(self) -> str:
        extras = sum(1 for k in self._data if k != "_id")
        return f"DocumentRecord(_id={self._data['_id']!r}, fields={extras})"


class UpdateDocumentRecord:
    """A patch to one existing document: the fields to change, and the fields to drop.

    This is a partial update, so fields you do not mention are left exactly as they are.
    That is the difference from :class:`DocumentRecord`, which replaces the document.

    Two reserved keys shape the patch, and neither one stores a value: ``_id`` says which
    document to patch, and ``_remove_fields`` lists field names to delete from it. Every
    *other* key is a field being set to a new value.

    So in a patch dict the underscore keys are instructions and the plain keys are data,
    even though they appear in the same dict at the same level. Keyword arguments make
    that split easier to read.

    A field cannot be both set and removed in one patch; asking for both is rejected here
    rather than resolved silently in one direction.

    Args:
        data (dict[str, Any] | None): The patch as a dict, positional-only. Must carry
            ``_id``. Merged with, and overridden by, any keyword fields.
        **fields (Any): Fields to set, given as keyword arguments; ``_id`` and
            ``_remove_fields`` may be passed this way too.

    Raises:
        PineconeValueError: If ``_id`` is missing or invalid, if ``_remove_fields`` is not a list
            of strings, or if a field appears both as a new value and in
            ``_remove_fields``. The message names the overlapping fields.

    Examples:
        Set two fields and leave the rest of the document alone:

        >>> from pinecone import UpdateDocumentRecord
        >>> UpdateDocumentRecord(_id="article-42", title="Rome", lang="en").remove_fields is None
        True

        Set one field and delete another in the same patch. ``_id`` and ``_remove_fields``
        are the two reserved keys here; ``title`` is the only field being written:

        >>> UpdateDocumentRecord(
        ...     {"_id": "article-42", "title": "Rome", "_remove_fields": ["draft_notes"]}
        ... )
        UpdateDocumentRecord(_id='article-42', set=1, remove=1)

    .. seealso::
       :class:`DocumentRecord`: for writing a whole document, where unmentioned fields do
       not survive.
    """

    __slots__ = ("_data",)
    _data: dict[str, Any]

    def __init__(self, data: dict[str, Any] | None = None, /, **fields: Any) -> None:
        merged: dict[str, Any] = {**(data or {}), **fields}
        _validate_document_id(merged.get("_id"))
        remove_fields = merged.get("_remove_fields")
        if remove_fields is not None:
            if not isinstance(remove_fields, list) or not all(
                isinstance(name, str) for name in remove_fields
            ):
                raise PineconeValueError(
                    "'_remove_fields' must be a list of field names (strings)."
                )
            overlap = sorted(
                set(remove_fields) & {k for k in merged if k not in ("_id", "_remove_fields")}
            )
            if overlap:
                raise PineconeValueError(
                    f"Fields cannot be both set and removed in the same update: {overlap!r}. "
                    "Remove each name from '_remove_fields' or drop its new value."
                )
        object.__setattr__(self, "_data", merged)

    @property
    def id(self) -> str:
        """The identifier of the document this patch applies to. The spelling to prefer."""
        value: str = self._data["_id"]
        return value

    @property
    def _id(self) -> str:
        """Alias for :attr:`id`, matching the JSON key. Prefer :attr:`id`."""
        return self.id

    @property
    def remove_fields(self) -> list[str] | None:
        """Field names this patch deletes, or ``None`` when it only sets values."""
        value: list[str] | None = self._data.get("_remove_fields")
        return value

    def get(self, key: str, default: Any = None) -> Any:
        """Read one entry of the patch, reserved keys included, without raising.

        Args:
            key (str): Name to read: a field being set, or ``"_id"`` or
                ``"_remove_fields"``.
            default (Any): What to return when it is absent. Defaults to ``None``.

        Returns:
            The value, or *default*.
        """
        return self._data.get(key, default)

    def to_dict(self) -> dict[str, Any]:
        """Return the patch as a plain dict in JSON shape, reserved keys included.

        A shallow copy, so mutating it does not touch the record.
        """
        return dict(self._data)

    def to_json(self) -> str:
        """Return the patch as a compact JSON string, already decoded to ``str``.

        A ``NaN`` or infinite number becomes ``null``, because JSON cannot write one.

        Raises:
            PineconeTypeError: If a value cannot be written as JSON, such as a ``set``
                or an integer past 64 bits. ``path`` names the field. Also raised, with
                ``path`` set to ``None``, if the dicts and lists nest more than 254
                levels deep.
        """
        return _to_json(self._data)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, UpdateDocumentRecord):
            return NotImplemented
        return self._data == other._data

    def __repr__(self) -> str:
        removes = len(self._data.get("_remove_fields") or [])
        sets = sum(1 for k in self._data if k not in ("_id", "_remove_fields"))
        return f"UpdateDocumentRecord(_id={self._data['_id']!r}, set={sets}, remove={removes})"
