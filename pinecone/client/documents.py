"""Documents namespace: document data-plane operations."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from pinecone._internal.adapters.documents_adapter import DocumentsAdapter
from pinecone._internal.bulk import bulk_execute_sync
from pinecone._internal.constants import DEFAULT_MAX_CONCURRENCY
from pinecone._internal.documents_helpers import (
    _build_delete_documents_body,
    _build_fetch_documents_body,
    _build_list_documents_body,
    _build_search_documents_body,
    _build_update_documents_body,
    _encode_document_namespace,
    _validate_documents,
)
from pinecone._internal.keyword_only import keyword_only_methods
from pinecone._internal.validation import require_in_range, validate_request_timeout
from pinecone.errors.exceptions import PineconeValueError
from pinecone.models.batch import BatchResult
from pinecone.models.documents.document import DocumentRecord, UpdateDocumentRecord
from pinecone.models.documents.fusion import RrfFusion
from pinecone.models.documents.responses import (
    DeleteDocumentsResponse,
    FetchDocumentsResponse,
    ListedDocumentRecord,
    SearchDocumentsResponse,
    UpdateDocumentsResponse,
    UpsertDocumentsResponse,
)
from pinecone.models.documents.score_by import DocumentScoringMethod
from pinecone.models.pagination import Page, Paginator

if TYPE_CHECKING:
    from pinecone._internal.http_client import HTTPClient

logger = logging.getLogger(__name__)


@keyword_only_methods(raises=PineconeValueError)
class Documents:
    """Document data-plane operations for a schema-based index.

    A schema-based index stores JSON documents instead of raw vectors. Every
    document carries the reserved ``_id`` key; every other key is a field of
    your own, either declared in the index schema or free-form metadata.

    Accessed via :attr:`~pinecone.index.Index.documents`. Not constructed
    directly; the parent :class:`~pinecone.index.Index` builds and caches
    its own instance on first access.

    On a vector-based index, use the vector methods on
    :class:`~pinecone.index.Index` itself
    (:meth:`~pinecone.index.Index.upsert`,
    :meth:`~pinecone.index.Index.query`) rather than this namespace.
    Every method here is keyword-only. A positional argument raises
    :exc:`PineconeValueError` listing the accepted keywords, and a misspelled
    keyword raises :exc:`TypeError` suggesting the one you meant.

    Examples:
        On an index whose schema declares ``embedding`` as a 1536-dimension
        ``dense_vector`` and ``title`` as a full-text ``string``:

        .. code-block:: python

            from pinecone import Pinecone

            pc = Pinecone(api_key="your-api-key")
            with pc.index(name="articles-en") as idx:
                idx.documents.upsert(
                    namespace="published",
                    documents=[
                        {
                            "_id": "article-101",
                            "embedding": [0.1] * 1536,
                            "title": "Intro to vectors",
                        }
                    ],
                )

    .. seealso::
       `Error handling <https://sdk.pinecone.io/python/guides/error-handling.html>`__:
       the exceptions any of these methods can raise, and which ones are
       worth retrying.
    """

    def __init__(
        self,
        *,
        http: HTTPClient,
        host: str,
    ) -> None:
        self._http = http
        self._host = host

    def __repr__(self) -> str:
        return "Documents()"

    def upsert(
        self,
        *,
        namespace: str,
        documents: Sequence[Mapping[str, Any] | DocumentRecord],
        timeout: float | None = None,
    ) -> UpsertDocumentsResponse:
        """Upsert documents into a namespace.

        Each document must include an ``_id`` field (a unique, non-empty
        ASCII string). If a document with the same ``_id`` already exists in
        the namespace, it is overwritten.

        The index schema decides which other fields a document must carry;
        read it with ``pc.indexes.describe(name).schema``. Every
        ``dense_vector`` field is required, and so is every ``string`` field
        declared with ``embed``, because Pinecone embeds its text on write.
        ``sparse_vector`` fields, ``string`` fields with only ``sparse_embed``
        or full-text search, and metadata are optional.

        Each document also needs at least one searchable schema field: a
        vector field, or a ``string`` field with full-text search, ``embed``
        or ``sparse_embed``. The server rejects a document that breaks either
        rule with a 400 that names the document and the fields it needs.

        Pinecone applies the upsert asynchronously, so documents may not be
        immediately visible to :meth:`search` or :meth:`fetch`.

        Pinecone stores document numbers as 64-bit floats, which hold integers
        exactly only up to 2**53 in magnitude. A larger integer, such as a
        snowflake ID or a nanosecond timestamp, is stored and returned rounded,
        and a filter on it may also match documents whose values round to the
        same float. To keep it exact, store it as a string.

        New index schemas have no numeric field types. On an older index, a
        field declared as ``integer`` or ``float`` rejects a string with a 400.
        An ``integer`` field also rejects a value above 2**63 - 1 with a 400
        instead of rounding it.

        :meth:`fetch` and :meth:`search` return every number as a float, so
        ``5`` comes back as ``5.0``.

        Args:
            namespace (str): Target namespace (required, non-empty).
            documents: The documents to upsert. Each element is a dict with an
                ``_id`` key or a
                :class:`~pinecone.models.documents.document.DocumentRecord`.
                The server limits a request by document count and by
                encoded size. The count limit is lower on an index with an
                ``embed`` or ``sparse_embed`` field. Documents that carry large
                fields, such as high-dimensional dense vectors, fit fewer per
                request. For large lists, or documents of unknown size, use
                :meth:`batch_upsert`, which handles the size limit.
            timeout (float | None): Per-request timeout in seconds. Overrides
                the client-level default for this call only. Must be greater
                than zero.

        Returns:
            :class:`UpsertDocumentsResponse` with the count of documents
            accepted for upsert. ``usage.embed_total_tokens`` counts the tokens
            Pinecone embedded for ``embed`` and ``sparse_embed`` fields;
            ``usage`` is ``None`` when the upsert embedded no text.

        Raises:
            :exc:`PineconeValueError`: If ``namespace`` is empty, ``documents``
                is empty or longer than one request accepts, or any document has
                a missing, empty, non-string, non-ASCII, overlong, or duplicate
                ``_id``; the message names the offending document's position.
                Also raised if ``timeout`` is zero, negative or NaN.
                Also raised if a document holds NaN or infinity, or a dict or list
                that contains itself or nests too deeply to encode; nothing is
                sent.
            :exc:`PineconeTypeError`: If ``timeout`` is not a number or
                ``documents`` is not a list, such as a lone
                :class:`~pinecone.models.documents.document.DocumentRecord`.
                Also raised if a document holds a value JSON cannot encode, such as
                a numpy value, a ``Decimal`` or ``bytes``; nothing is sent, and the
                message names the value's field where it can.
            :exc:`ApiError`: If a document lacks a field its schema requires
                (400).
            :exc:`~pinecone.errors.exceptions.PayloadTooLargeError`: If one
                request exceeds the server's cap on encoded request size, which
                a request within the document-count limit can still do. Send
                fewer documents per request, or use :meth:`batch_upsert`.

        Warns:
            UserWarning: If a document holds an integer above 2**53 in
                magnitude. The message names the first such path, such as
                ``documents[0].snowflake``, and the request is still sent.

        Examples:
            On an index whose schema declares ``embedding`` as a
            1536-dimension ``dense_vector`` and ``title`` as a full-text
            ``string``, every document carries ``embedding`` and ``title`` is
            optional:

            >>> from pinecone import Pinecone
            >>> pc = Pinecone(api_key="your-api-key")
            >>> idx = pc.index(name="articles-en")
            >>> response = idx.documents.upsert(
            ...     namespace="published",
            ...     documents=[
            ...         {"_id": "article-101", "embedding": [0.1] * 1536, "title": "Vector basics"},
            ...         {"_id": "article-102", "embedding": [0.2] * 1536},
            ...     ],
            ... )
            >>> response.upserted_count
            2

        .. seealso::
           - :meth:`batch_upsert`: for upserting large document lists in
             parallel batches.
           - :meth:`~pinecone.index.Index.upsert`: for indexes where you
             provide your own vectors.
        """
        validate_request_timeout(timeout)
        segment = _encode_document_namespace(namespace)
        normalized = _validate_documents(documents)
        logger.info("Upserting %d documents into namespace %r", len(normalized), namespace)
        response = self._http.post(
            f"/namespaces/{segment}/documents/upsert",
            timeout=timeout,
            json={"documents": normalized},
        )
        return DocumentsAdapter.to_upsert_response(response)

    def batch_upsert(
        self,
        *,
        namespace: str,
        documents: Sequence[Mapping[str, Any] | DocumentRecord],
        batch_size: int = 50,
        max_concurrency: int | None = None,
        show_progress: bool = True,
        timeout: float | None = None,
        total_timeout: float | None = None,
    ) -> BatchResult:
        """Upsert a large list of documents in parallel batches.

        Splits *documents* into chunks of *batch_size* and submits them
        through the host's admission gate. Concurrency is bounded by
        *max_concurrency* and by the host's adaptive concurrency limit,
        whichever is lower. So when the index throttles writes or returns
        retryable errors, the SDK sends fewer batches at once instead of
        handing it every batch together.

        Per-batch HTTP failures are captured in the returned
        :class:`~pinecone.models.batch.BatchResult` rather than raised, so one
        failed batch does not abort the rest; retry only the failures by
        passing ``result.failed_items`` back in.

        Requests are limited by encoded size as well as document count. The
        server rejects a batch over the size limit with a
        :exc:`~pinecone.errors.exceptions.PayloadTooLargeError`, or, on an
        index that embeds text, with a 400 saying the request size exceeds the
        limit. That request size counts the vectors derived from the text.

        When the server rejects a batch as too large, the batch is halved and
        each half resent, recursively, so documents of any size are sent
        without choosing a *batch_size* by trial and error. A single document
        that is itself over the limit cannot be split: it is reported in
        ``result.failed_items`` with ``retryable=False``. A split batch can
        land in part: ``failed_items`` lists only the pieces that were
        rejected, and several ``result.errors`` rows can share one
        ``batch_index``.

        Args:
            namespace (str): Target namespace (required, non-empty).
            documents: Documents to upsert. Each element is a dict with an
                ``_id`` key or a :class:`~pinecone.models.documents.document.DocumentRecord`;
                IDs must be unique across the whole list. Each document must
                also carry every ``dense_vector`` field and every ``string``
                field declared with ``embed``. ``sparse_vector`` fields,
                ``sparse_embed``-only or full-text-only ``string`` fields, and
                metadata are optional. Each document needs at least one
                searchable schema field (see :meth:`upsert`). One document that
                breaks these rules fails its whole batch with a 400, recorded
                in ``result.errors`` with ``retryable=False``; fix the
                documents before resending.
            batch_size (int): Maximum documents per request. Defaults to 50.
                On an index with an ``embed`` or ``sparse_embed`` field, the
                server accepts fewer documents per request. A batch over that
                count fails with a 400 instead of being split; the default fits
                within it. A batch the server rejects as too large by encoded
                size is halved and resent. On any other index, a *batch_size*
                above what fits by size is therefore safe, at the cost of the
                rejected requests.
            max_concurrency (int | None): Upper bound on concurrent requests.
                ``None`` (default) means 8. The admission gate's adaptive
                limit for the host applies on top of whatever is passed.
            show_progress (bool): Display a progress bar when ``tqdm`` is
                installed. Defaults to ``True``.
            timeout (float | None): Per-request timeout in seconds applied to
                each batch's request, not to the whole call. Must be greater
                than zero.
            total_timeout (float | None): Deadline in seconds for the **whole
                batched upsert**, as opposed to *timeout*, which bounds a
                single attempt of a single batch. On expiry no further batches
                are submitted, and the un-submitted ones are reported in
                ``result.failed_items`` so they can be retried. ``None``
                (default) means no deadline. See the note below for what
                ``result.timed_out`` does and does not tell you.

        Returns:
            :class:`~pinecone.models.batch.BatchResult` with aggregated
            success and failure counts. Per-batch server rejections are not
            raised: each is recorded in ``result.errors`` and the affected
            documents in ``result.failed_items``. A
            :exc:`~pinecone.errors.exceptions.PayloadTooLargeError` in
            ``result.errors`` belongs to a single document over the server's
            size cap; resending it or lowering *batch_size* fails the same
            way, so shrink that document instead. A document holding a value
            JSON cannot encode (see the matching entries under :meth:`upsert`)
            fails its whole batch without sending it: the batch's row in
            ``result.errors`` carries the
            :exc:`~pinecone.errors.exceptions.PineconeTypeError` or
            :exc:`~pinecone.errors.exceptions.PineconeValueError`, with
            ``retryable=False``.

        Raises:
            :exc:`PineconeValueError`: If ``namespace`` is empty, ``documents``
                is empty or contains an invalid or duplicate ``_id``, or
                ``batch_size`` or ``max_concurrency`` is outside its accepted
                range.
                Also raised if ``timeout`` is zero, negative or NaN, or
                ``total_timeout`` is zero or negative. A bad ``timeout`` raises
                before any batch is sent.
            :exc:`PineconeTypeError`: If ``timeout`` is not a number or
                ``documents`` is not a list, such as a lone
                :class:`~pinecone.models.documents.document.DocumentRecord`.

        Examples:
            On an index whose schema declares ``embedding`` as a
            ``dense_vector`` and ``title`` as a full-text ``string``, where
            ``vectors`` holds one embedding per article:

            .. code-block:: python

                documents = [
                    {"_id": f"article-{i}", "embedding": vector, "title": f"Article {i}"}
                    for i, vector in enumerate(vectors)
                ]
                result = idx.documents.batch_upsert(
                    namespace="published",
                    documents=documents,
                    batch_size=100,
                    max_concurrency=8,
                    total_timeout=60.0,
                )
                print(result.successful_item_count, result.failed_item_count)
                if result.timed_out:
                    result = idx.documents.batch_upsert(
                        namespace="published",
                        documents=result.failed_items,
                        batch_size=100,
                    )

        .. note::
           Batches already in flight when *total_timeout* expires are awaited
           and never cancelled, because dropping one client-side would not
           stop the host from applying it. So ``result.timed_out`` is ``True``
           only when something was actually left unsent; if the in-flight
           batches were the last ones and all landed, the upsert succeeded
           late rather than failing. Time spent waiting for the host's
           admission gate counts against the budget, so a throttled host can
           consume it without a request being sent.

        .. seealso::
           - :meth:`upsert`: for a document list that fits in one request.
           - `How bulk ingest behaves <https://sdk.pinecone.io/python/guides/bulk-ingest.html>`__:
             choosing a batch size and concurrency, and reading the gate
             counters on the result.
        """
        validate_request_timeout(timeout)
        effective_max_concurrency = (
            DEFAULT_MAX_CONCURRENCY if max_concurrency is None else max_concurrency
        )
        require_in_range(
            "batch_size", batch_size, 1, 1000
        )  # sdk-lint: allow value-list - an SDK option
        require_in_range(
            "max_concurrency", effective_max_concurrency, 1, 64
        )  # sdk-lint: allow value-list - an SDK option
        segment = _encode_document_namespace(namespace)
        normalized = _validate_documents(documents, max_documents=None)

        def _operation(chunk: list[dict[str, Any]]) -> UpsertDocumentsResponse:
            response = self._http.post(
                f"/namespaces/{segment}/documents/upsert",
                timeout=timeout,
                json={"documents": chunk},
            )
            return DocumentsAdapter.to_upsert_response(response)

        return bulk_execute_sync(
            items=normalized,
            operation=_operation,
            batch_size=batch_size,
            max_concurrency=effective_max_concurrency,
            show_progress=show_progress,
            desc="Upserting documents",
            host=self._host,
            total_timeout=total_timeout,
            split_on_payload_too_large=True,
        )

    def search(
        self,
        *,
        namespace: str,
        score_by: Sequence[DocumentScoringMethod | Mapping[str, Any]],
        top_k: int,
        include_fields: Sequence[str] | None = None,
        filter: Mapping[str, Any] | None = None,
        fusion: RrfFusion | Mapping[str, Any] | None = None,
        timeout: float | None = None,
    ) -> SearchDocumentsResponse:
        """Search documents in a namespace using one or more scoring methods.

        Ranks documents by the clauses in ``score_by`` and returns the
        ``top_k`` best. A clause scores by dense or sparse vector similarity,
        BM25 text relevance, a Lucene query string, or similarity to query
        text that Pinecone embeds with the model of a field declared with
        ``embed`` or ``sparse_embed``. Pass ``fusion`` to merge the rankings
        of several clauses into one, such as a keyword clause and a semantic
        clause in a hybrid search.

        Args:
            namespace (str): Namespace to search (required, non-empty).
            score_by: Clauses to rank documents by, as a list; wrap one
                clause as ``[clause]``. Each is a typed clause
                (:class:`~pinecone.models.documents.score_by.TextQuery`,
                :class:`~pinecone.models.documents.score_by.QueryStringQuery`,
                :class:`~pinecone.models.documents.score_by.DenseVectorQuery`,
                :class:`~pinecone.models.documents.score_by.SparseVectorQuery`,
                :class:`~pinecone.models.documents.score_by.EmbedQuery`,
                :class:`~pinecone.models.documents.score_by.SparseEmbedQuery`)
                or a dict with a ``type`` key, which is sent as given. A
                numpy array or scalar in a dict clause is sent as a list or
                number, and a ``Decimal`` as an int when it is a whole
                number and as a float otherwise. A ``dense_vector``,
                ``sparse_vector``, ``embed`` or ``sparse_embed`` clause
                combines with other clauses only through ``fusion``. Without
                ``fusion``, combined clauses are OR'd, not AND'd: a document
                that matches any clause is returned, and one that matches
                several scores the sum of the scores from each clause it
                matches. A ``text`` clause naming
                several ``fields`` works the same way across those fields.
                Repeating a clause or naming a field twice scores it once, so
                repeating a clause does not up-weight it. Writing one query as
                both a ``text`` and a ``query_string`` clause is not a repeat:
                a document matching both scores the sum of the two. To weight a
                term, give it a ``^N`` boost in a
                :class:`~pinecone.models.documents.score_by.QueryStringQuery`,
                such as ``title:entropy^5``; a ``text`` clause has no boost. To
                require several terms together, use ``AND`` inside one
                ``QueryStringQuery``. With ``fusion``, every clause is its own
                ranked list, so a clause given twice counts twice; weight a
                clause through ``fusion`` instead.
            top_k (int): Number of top-ranked documents to return.
            include_fields: Document fields to include in each match.
                Omitting it (the default) or passing ``[]`` returns only
                ``_id`` and ``_score``; ``["*"]`` returns every field, even
                alongside other names. :meth:`fetch` is the opposite: there,
                omitting the argument returns every field. Naming a field
                declared with ``store_text: false`` is rejected by the server
                with a ``400``, since its text is not stored; ``["*"]`` leaves
                it out.
            filter: Filter expression restricting the documents searched, or
                ``None``.
                Which operators a predicate may use depends on the field it names:

                - A data field is one the schema declares to be searched: a vector field,
                  or a string declared with ``full_text_search``, ``embed`` or
                  ``sparse_embed``. It rejects comparison operators such as ``$eq`` with
                  a ``400``.
                - A string whose text is stored and searchable takes the text-match
                  operators: one declared with ``full_text_search``, or with ``embed`` or
                  ``sparse_embed`` and the default ``store_text`` (the server turns
                  full-text search on for it). A ``store_text=False`` string does not,
                  and neither does a vector field.
                - A metadata field is one the schema does not declare or declares only
                  for filtering: an integer, float, boolean, string list, or a string
                  with no search configuration. It takes the comparison, set and logical
                  operators (``$eq``, ``$in``, ``$gte`` and so on). A text-match operator
                  on it is rejected with a ``400``.

                Data fields and metadata fields combine under ``$and``. The text-match
                operators are ``$match_phrase`` (the words as a contiguous, ordered phrase),
                ``$match_all`` (every word, in any order) and ``$match_any`` (at least
                one word).
            fusion: Rank each ``score_by`` clause on its own and merge the
                rankings, as an
                :class:`~pinecone.models.documents.fusion.RrfFusion` or a dict
                such as ``{"type": "rrf"}`` (sent as given). Needed to combine a
                vector or embed clause with another clause, as in a hybrid
                search. To weight one clause over another, give every clause an
                ``alias``, each different, and set a
                :class:`~pinecone.models.documents.fusion.FusionClause` for each
                alias in :attr:`RrfFusion.clauses
                <pinecone.models.documents.fusion.RrfFusion.clauses>`. A fused
                match's ``score`` orders the results but is not a similarity.
            timeout (float | None): Per-request timeout in seconds. Overrides
                the client-level default for this call only. Must be greater
                than zero.

        Returns:
            :class:`SearchDocumentsResponse` with ``matches`` (highest
            ``score`` first), ``namespace``, and ``usage``, whose
            ``embed_total_tokens`` counts the query tokens Pinecone embedded
            when the server reports it. Each match
            is a :class:`~pinecone.models.documents.document.Document`,
            reached as ``doc.id``, ``doc.score``, and ``doc.<field>`` for the
            fields ``include_fields`` asked for.

        Raises:
            :exc:`PineconeValueError`: If ``namespace`` is empty, ``score_by``
                is empty or has more clauses than one request accepts, or
                ``top_k`` is outside its accepted range. Also raised if a
                typed ``DenseVectorQuery``, ``SparseVectorQuery``,
                ``EmbedQuery`` or ``SparseEmbedQuery`` is combined with another
                clause without ``fusion``. A dict clause is sent as written,
                and the server rejects that case with ``INVALID_ARGUMENT``.
                Also raised if ``timeout`` is zero, negative or NaN.
                Also raised if the request holds NaN or infinity (including a
                ``Decimal`` in ``score_by`` or ``fusion`` too large for a float),
                or a dict or list that contains itself or nests too deeply to
                encode; nothing is sent.
            :exc:`PineconeTypeError`: If ``top_k`` is not an integer (a bool is
                not accepted), or ``score_by`` is not a list of clauses (wrap a
                single clause as ``[clause]``).
                Also raised if ``score_by`` holds an item that is neither a
                dict nor one of the six clause types, such as a
                :class:`~pinecone.models.vectors.search.SearchQuery`.
                Also raised if ``filter`` is not a dict (call ``.to_dict()`` on a
                filter-builder :class:`~pinecone.utils.filter_builder.Condition`),
                ``fusion`` is neither a dict nor an
                :class:`~pinecone.models.documents.fusion.RrfFusion`, or
                ``include_fields`` is a bare ``str`` rather than a list.
                Also raised if ``timeout`` is not a number.
                Also raised if ``filter`` holds a value JSON cannot encode, such as
                a numpy value, a ``Decimal`` or ``bytes``; nothing is sent, and the
                message names the value's field.
            :exc:`~pinecone.errors.exceptions.ApiError`: With error code
                ``INVALID_ARGUMENT`` when the server rejects the search. Causes
                include a ``fusion`` key matching no clause's ``alias``, an
                ``alias`` on several clauses without ``fusion``, a dict vector
                or embed clause combined with another clause without
                ``fusion``, or a misspelled dict-clause key. The message
                names the problem.
            :exc:`~pinecone.errors.exceptions.FailedPreconditionError`: With
                error code ``FAILED_PRECONDITION``, for one of two reasons that
                only its ``message`` tells apart. If the message says rank
                fusion is not enabled, ``fusion`` was set where rank fusion is
                off, and retrying does not help: remove ``fusion`` and every
                clause ``alias``, then search with one clause, or with only
                ``text`` and ``query_string`` clauses. A Dedicated index scaling
                up from zero replicas also raises it; retry once describing the
                index reports ``read_capacity.status.state`` as ``"Ready"``.
                At zero replicas the search fails with an ``ApiError`` until
                the index is scaled up.

        Examples:
            >>> from pinecone import Pinecone, TextQuery
            >>> pc = Pinecone(api_key="your-api-key")
            >>> idx = pc.index(name="articles-en")
            >>> response = idx.documents.search(
            ...     namespace="published",
            ...     top_k=5,
            ...     score_by=[TextQuery(query="machine learning", fields=["content"])],
            ...     include_fields=["title", "content"],
            ...     filter={"category": {"$eq": "tech"}},
            ... )
            >>> for doc in response.matches:
            ...     print(doc.id, doc.score, doc.title)
            article-101 0.92 Intro to vectors
            article-102 0.74 Advanced retrieval

            Filter on a schema field with a text-match operator (here ``title``
            is a string field declared with ``full_text_search``):

            >>> response = idx.documents.search(
            ...     namespace="published",
            ...     top_k=5,
            ...     score_by=[TextQuery(query="machine learning", fields=["content"])],
            ...     filter={"title": {"$match_phrase": "machine learning"}},
            ... )
            >>> for doc in response.matches:
            ...     print(doc.id, doc.score)
            article-101 0.92
            article-102 0.74

            Hybrid search: rank by keywords and by meaning, then merge the two
            rankings with reciprocal rank fusion, counting the keyword ranking
            twice as much (here ``content`` is a string field declared with
            ``full_text_search`` and ``embed``):

            >>> from pinecone import EmbedQuery, FusionClause, RrfFusion
            >>> response = idx.documents.search(
            ...     namespace="published",
            ...     top_k=5,
            ...     score_by=[
            ...         TextQuery(query="machine learning", fields=["content"], alias="lexical"),
            ...         EmbedQuery(field="content", query="how computers learn", alias="semantic"),
            ...     ],
            ...     fusion=RrfFusion(
            ...         clauses={
            ...             "lexical": FusionClause(weight=2),
            ...             "semantic": FusionClause(weight=1),
            ...         },
            ...     ),
            ...     include_fields=["title"],
            ... )
            >>> for doc in response.matches:
            ...     print(doc.id, doc.score, doc.title)
            article-101 0.0492 Intro to vectors
            article-102 0.0323 Advanced retrieval

        .. seealso::
           - :meth:`~pinecone.index.Index.search`: record search for
             legacy integrated indexes, through the legacy Records API.
           - :meth:`~pinecone.index.Index.query`: nearest-neighbor search
             over vectors you provide.
        """
        validate_request_timeout(timeout)
        segment = _encode_document_namespace(namespace)
        body = _build_search_documents_body(
            score_by=score_by,
            top_k=top_k,
            include_fields=include_fields,
            filter=filter,
            fusion=fusion,
        )
        logger.info("Searching documents in namespace %r with top_k=%d", namespace, top_k)
        response = self._http.post(
            f"/namespaces/{segment}/documents/search",
            timeout=timeout,
            json=body,
        )
        return DocumentsAdapter.to_search_response(response)

    def fetch(
        self,
        *,
        namespace: str,
        ids: Sequence[str] | None = None,
        filter: Mapping[str, Any] | None = None,
        include_fields: Sequence[str] | None = None,
        pagination_token: str | None = None,
        limit: int | None = None,
        timeout: float | None = None,
    ) -> FetchDocumentsResponse:
        """Fetch documents from a namespace by ID or by metadata filter.

        Exactly one of ``ids`` or ``filter`` must be provided. A filtered
        fetch returns matching documents a page at a time, with
        ``response.pagination`` carrying the token for the next page.

        Args:
            namespace (str): Namespace to fetch from (required, non-empty).
            ids: Document IDs to fetch. IDs that do not exist are omitted from
                the result rather than raising. Mutually exclusive with
                ``filter``.
            filter: Non-empty filter expression selecting the documents to
                fetch. Mutually exclusive with ``ids``.
                Which operators a predicate may use depends on the field it names:

                - A data field is one the schema declares to be searched: a vector field,
                  or a string declared with ``full_text_search``, ``embed`` or
                  ``sparse_embed``. It rejects comparison operators such as ``$eq`` with
                  a ``400``.
                - A string whose text is stored and searchable takes the text-match
                  operators: one declared with ``full_text_search``, or with ``embed`` or
                  ``sparse_embed`` and the default ``store_text`` (the server turns
                  full-text search on for it). A ``store_text=False`` string does not,
                  and neither does a vector field.
                - A metadata field is one the schema does not declare or declares only
                  for filtering: an integer, float, boolean, string list, or a string
                  with no search configuration. It takes the comparison, set and logical
                  operators (``$eq``, ``$in``, ``$gte`` and so on). A text-match operator
                  on it is rejected with a ``400``.

                Data fields and metadata fields combine under ``$and``. The text-match
                operators are ``$match_phrase`` (the words as a contiguous, ordered phrase),
                ``$match_all`` (every word, in any order) and ``$match_any`` (at least
                one word).
            include_fields: Document fields to include in each document.
                Omitting it (the default), ``[]``, or ``["*"]`` each return
                every field; a list of names returns just those.
                :meth:`search` is the opposite: there, omitting the argument
                returns only ``_id`` and ``_score``. Every field means every
                field the index stores: a field declared with ``store_text:
                false`` is left out, and naming one is rejected by the server
                with a ``400``.
            pagination_token: Token from a previous filtered fetch response
                to retrieve the next page. Only valid together with
                ``filter``.
            limit: Maximum number of documents per page of a filtered fetch.
                Omitting it uses the server's default page size. A fetch by
                ``ids`` ignores it.
            timeout (float | None): Per-request timeout in seconds. Overrides
                the client-level default for this call only. Must be greater
                than zero.

        Returns:
            :class:`FetchDocumentsResponse` with ``documents`` (document ID
            mapped to a :class:`~pinecone.models.documents.document.Document`,
            reached as ``doc.<field>``), ``namespace``, ``usage``, and
            ``pagination``, which carries the next-page token when a filtered
            fetch has more results and is ``None`` otherwise.

        Raises:
            :exc:`PineconeValueError`: If ``namespace`` is empty, both or
                neither of ``ids`` and ``filter`` are provided, ``filter`` is
                an empty dict, ``ids`` holds more IDs than one request
                accepts, ``pagination_token`` is passed without ``filter``, or
                ``limit`` is outside its accepted range.
                Also raised if ``timeout`` is zero, negative or NaN.
                Also raised if ``filter`` holds NaN or infinity, or a dict or list
                that contains itself or nests too deeply to encode; nothing is
                sent.
            :exc:`PineconeTypeError`: If ``limit`` is not an integer (a bool is
                not accepted), ``filter`` is not a dict (call
                ``.to_dict()`` on a filter-builder
                :class:`~pinecone.utils.filter_builder.Condition`), or
                ``ids`` or ``include_fields`` is a bare ``str`` rather than
                a list.
                Also raised if ``timeout`` is not a number.
                Also raised if the request holds a value JSON cannot encode, such as
                a numpy array of ``ids``, a ``Decimal`` or ``bytes``; nothing is
                sent, and the message names the value's field where it can.

        Examples:
            Fetch specific documents by ID. IDs that do not exist are absent
            from ``response.documents`` rather than raising:

            >>> from pinecone import Pinecone
            >>> pc = Pinecone(api_key="your-api-key")
            >>> idx = pc.index(name="articles-en")
            >>> response = idx.documents.fetch(
            ...     namespace="published",
            ...     ids=["article-101", "article-102"],
            ... )
            >>> for doc_id, doc in response.documents.items():
            ...     print(doc_id, doc.title)
            article-101 Intro to vectors
            article-102 Advanced retrieval

            Fetch by filter instead. A filtered fetch is paginated, so read
            each page's documents before asking for the next one; the loop
            below is the whole retrieval, not just the token bookkeeping:

            >>> pagination_token = None
            >>> while True:
            ...     response = idx.documents.fetch(
            ...         namespace="published",
            ...         filter={"category": {"$eq": "tech"}},
            ...         pagination_token=pagination_token,
            ...     )
            ...     for doc_id, doc in response.documents.items():
            ...         print(doc_id, doc.title)
            ...     if response.pagination is None:
            ...         break
            ...     pagination_token = response.pagination.next
            article-101 Intro to vectors
            article-102 Advanced retrieval

            A filter can use a text-match operator on a schema field, here
            ``title``, a string field declared with ``full_text_search``,
            instead of a comparison on a metadata field:

            >>> response = idx.documents.fetch(
            ...     namespace="published",
            ...     filter={"title": {"$match_any": "vectors retrieval"}},
            ... )
            >>> for doc_id, doc in response.documents.items():
            ...     print(doc_id, doc.title)
            article-101 Intro to vectors
            article-102 Advanced retrieval

        .. seealso::
           - :meth:`search`: when you want the best-matching documents
             rather than every document that satisfies a filter.
           - :meth:`~pinecone.index.Index.fetch`: for indexes where you
             provide your own vectors.
           - `Pagination <https://sdk.pinecone.io/python/guides/pagination.html>`__:
             the pagination shapes the SDK uses and when each applies.
        """
        validate_request_timeout(timeout)
        segment = _encode_document_namespace(namespace)
        body = _build_fetch_documents_body(
            ids=ids,
            filter=filter,
            include_fields=include_fields,
            pagination_token=pagination_token,
            limit=limit,
        )
        logger.info("Fetching documents from namespace %r", namespace)
        response = self._http.post(
            f"/namespaces/{segment}/documents/fetch",
            timeout=timeout,
            json=body,
        )
        return DocumentsAdapter.to_fetch_response(response)

    def delete(
        self,
        *,
        namespace: str,
        ids: Sequence[str] | None = None,
        filter: Mapping[str, Any] | None = None,
        delete_all: bool = False,
        timeout: float | None = None,
    ) -> DeleteDocumentsResponse:
        """Delete documents from a namespace by ID, filter, or delete-all flag.

        Exactly one of ``ids``, ``filter``, or ``delete_all`` must be
        provided. Deleting IDs that do not exist does not raise an error, but
        a namespace that has never been written raises :exc:`NotFoundError`.

        Pinecone applies the delete asynchronously. For a filtered delete,
        ``response.matched_records`` is the point-in-time count of matching
        documents when the delete was accepted, not a guarantee of the number
        ultimately deleted.

        Args:
            namespace (str): Namespace to delete from (required, non-empty).
            ids: Document IDs to delete. Mutually exclusive with ``filter``
                and ``delete_all``.
            filter: Non-empty metadata filter expression selecting the
                documents to delete. Text-match operators (``$match_phrase``,
                ``$match_all``, ``$match_any``) are not supported here.
                Mutually exclusive with ``ids`` and ``delete_all``. Pass a
                dict; for a filter-builder
                :class:`~pinecone.utils.filter_builder.Condition`, pass
                ``condition.to_dict()``.
            delete_all (bool): If ``True``, delete all documents in the
                namespace. Mutually exclusive with ``ids`` and ``filter``.
            timeout (float | None): Per-request timeout in seconds. Overrides
                the client-level default for this call only. Must be greater
                than zero.

        Returns:
            :class:`DeleteDocumentsResponse`. ``matched_records`` is
            populated only for filtered deletes (``None`` for by-ID and
            delete-all paths, and when the count could not be read in time).

        Raises:
            :exc:`PineconeValueError`: If ``namespace`` is empty, zero or more
                than one of ``ids``/``filter``/``delete_all`` is provided,
                ``filter`` is an empty dict, or ``ids`` holds more IDs than one
                request accepts.
                Also raised if ``timeout`` is zero, negative or NaN.
                Also raised if ``filter`` holds NaN or infinity, or a dict or list
                that contains itself or nests too deeply to encode; nothing is
                sent.
            :exc:`PineconeTypeError`: If ``filter`` is not a dict (call
                ``.to_dict()`` on a filter-builder
                :class:`~pinecone.utils.filter_builder.Condition`), or
                ``ids`` is a bare ``str`` rather than a list.
                Also raised if ``timeout`` is not a number.
                Also raised if the request holds a value JSON cannot encode, such as
                a numpy value, a ``Decimal`` or ``bytes``; nothing is sent, and the
                message names the value's field where it can.
            :exc:`NotFoundError`: If ``namespace`` does not exist in the index.

        Examples:
            Delete specific documents by ID:

            .. code-block:: python

                idx.documents.delete(namespace="published", ids=["article-101"])

            Delete every document matching a filter:

            >>> from pinecone import Pinecone
            >>> pc = Pinecone(api_key="your-api-key")
            >>> idx = pc.index(name="articles-en")
            >>> response = idx.documents.delete(
            ...     namespace="published",
            ...     filter={"category": {"$eq": "obsolete"}},
            ... )
            >>> response.matched_records
            2

            Or empty a namespace outright. ``delete_all`` removes every
            document in the namespace named; it takes no ``ids`` or
            ``filter`` to narrow it. A namespace that was never written
            raises :exc:`NotFoundError`, so catch it when the namespace may
            not exist:

            .. code-block:: python

                from pinecone import NotFoundError

                try:
                    idx.documents.delete(namespace="drafts", delete_all=True)
                except NotFoundError:
                    pass

        .. seealso::
           - :meth:`Index.namespaces.delete()
             <pinecone.client.namespaces.Namespaces.delete>`: to remove the
             namespace itself, rather than emptying it with ``delete_all``.
           - :meth:`~pinecone.index.Index.delete`: for indexes where you
             provide your own vectors.
        """
        validate_request_timeout(timeout)
        segment = _encode_document_namespace(namespace)
        body = _build_delete_documents_body(ids=ids, filter=filter, delete_all=delete_all)
        logger.info("Deleting documents from namespace %r", namespace)
        response = self._http.post(
            f"/namespaces/{segment}/documents/delete",
            timeout=timeout,
            json=body,
        )
        return DocumentsAdapter.to_delete_response(response)

    def update(
        self,
        *,
        namespace: str,
        documents: Sequence[Mapping[str, Any] | UpdateDocumentRecord] | None = None,
        filter: Mapping[str, Any] | None = None,
        set_fields: Mapping[str, Any] | None = None,
        remove_fields: Sequence[str] | None = None,
        timeout: float | None = None,
    ) -> UpdateDocumentsResponse:
        """Apply partial updates to documents in a namespace.

        Documents are selected either per ID with ``documents``, or in bulk
        with ``filter`` plus ``set_fields`` and/or ``remove_fields``. The two
        shapes are mutually exclusive.

        Fields that are not mentioned are left unchanged, and an update naming
        a document that does not exist is accepted as a no-op rather than
        raising. An update in a namespace that has never been written raises
        :exc:`NotFoundError`.

        Pinecone applies the update asynchronously. For a filtered update,
        ``response.matched_records`` is the point-in-time count of matching
        documents when the update was accepted, not a guarantee of the number
        ultimately patched.

        Args:
            namespace (str): Namespace to update in (required, non-empty).
            documents: Per-document patches. Each element is a dict with an
                ``_id`` key or an
                :class:`~pinecone.models.documents.document.UpdateDocumentRecord`.
                Any key other than ``_id`` and ``_remove_fields`` sets a new
                value for that field; the names in ``_remove_fields`` are
                removed from the document. ``_id`` values must be unique
                within the request. Mutually exclusive with ``filter``,
                ``set_fields``, and ``remove_fields``.
            filter: Non-empty metadata filter expression selecting the
                documents to patch. Text-match operators (``$match_phrase``,
                ``$match_all``, ``$match_any``) are not supported here.
                Mutually exclusive with ``documents``. Pass a dict; for a
                filter-builder
                :class:`~pinecone.utils.filter_builder.Condition`, pass
                ``condition.to_dict()``.
            set_fields: Fields to set on every document matching ``filter``,
                and the values to set them to. Only valid with ``filter``.
            remove_fields: Names of the fields to remove from every document
                matching ``filter``. Only valid with ``filter``.
            timeout (float | None): Per-request timeout in seconds. Overrides
                the client-level default for this call only. Must be greater
                than zero.

        Returns:
            :class:`UpdateDocumentsResponse`. ``matched_records`` is
            populated only for filtered updates (``None`` for per-ID updates,
            and when the count could not be read in time).
            ``usage.embed_total_tokens`` counts the tokens Pinecone embedded
            for ``embed`` and ``sparse_embed`` fields; ``usage`` is ``None``
            when the update embedded no text.

        Raises:
            :exc:`PineconeValueError`: If ``namespace`` is empty,
                ``documents`` is combined with any by-filter field, or neither
                ``documents`` nor ``filter`` is given.
                Also raised if ``set_fields`` or ``remove_fields`` is passed
                without ``filter``, or ``filter`` is an empty dict or carries no
                patch.
                Also raised if ``documents`` is empty or longer than one request
                accepts, or a patch is malformed; the message names the
                offending position.
                Also raised if ``timeout`` is zero, negative or NaN.
                Also raised if the request holds NaN or infinity, or a dict or list
                that contains itself or nests too deeply to encode; nothing is
                sent.
            :exc:`ApiError`: If a field value is ``None``, which the server
                rejects; use ``_remove_fields`` (per-ID) or ``remove_fields``
                (by-filter) to remove a field instead.
            :exc:`PineconeTypeError`: If ``filter`` is not a dict (call
                ``.to_dict()`` on a filter-builder
                :class:`~pinecone.utils.filter_builder.Condition`), or
                ``remove_fields`` is a bare ``str`` rather than a list.
                Also raised if ``timeout`` is not a number or ``documents`` is
                not a list, such as a lone
                :class:`~pinecone.models.documents.document.UpdateDocumentRecord`.
                Also raised if the request holds a value JSON cannot encode, such as
                a numpy value, a ``Decimal`` or ``bytes``; nothing is sent, and the
                message names the value's field where it can.
            :exc:`NotFoundError`: If ``namespace`` does not exist in the index.

        Warns:
            UserWarning: If a patch or ``set_fields`` holds an integer above
                2**53 in magnitude, which Pinecone stores as a 64-bit float and
                so rounds; see :meth:`upsert` for when a string keeps it exact.
                The message names the first such path, and the request is still
                sent.

        Examples:
            Patch documents by ID. Each key other than the reserved ``_id`` and
            ``_remove_fields`` sets that field's value; fields the patch does
            not name keep the values they already have, so ``article-101`` here
            gets a new ``title`` and is otherwise untouched:

            .. code-block:: python

                idx.documents.update(
                    namespace="published",
                    documents=[
                        {"_id": "article-101", "title": "An introduction to vector search"},
                        {"_id": "article-102", "_remove_fields": ["draft_notes"]},
                    ],
                )

            ``article-102`` keeps every field it has except ``draft_notes``:
            ``_remove_fields`` names fields to delete rather than setting a
            field called ``_remove_fields``.

            Patch every document matching a filter instead, setting one field
            and removing another across all of them:

            .. code-block:: python

                response = idx.documents.update(
                    namespace="published",
                    filter={"category": {"$eq": "news"}},
                    set_fields={"review_status": "archived"},
                    remove_fields=["draft_notes"],
                )
                print(response.matched_records)

        .. seealso::
           - :meth:`upsert`: to replace a document outright; an upsert of an
             existing ``_id`` drops the fields it does not mention, where this
             method keeps them.
           - :meth:`~pinecone.index.Index.update`: for indexes where you
             provide your own vectors.
        """
        validate_request_timeout(timeout)
        segment = _encode_document_namespace(namespace)
        body = _build_update_documents_body(
            documents=documents,
            filter=filter,
            set_fields=set_fields,
            remove_fields=remove_fields,
        )
        logger.info("Updating documents in namespace %r", namespace)
        response = self._http.post(
            f"/namespaces/{segment}/documents/update",
            timeout=timeout,
            json=body,
        )
        return DocumentsAdapter.to_update_response(response)

    def list(
        self,
        *,
        namespace: str,
        prefix: str | None = None,
        limit: int | None = None,
        pagination_token: str | None = None,
        timeout: float | None = None,
    ) -> Paginator[ListedDocumentRecord]:
        """List the documents in a namespace, following pagination lazily.

        Returns a :class:`~pinecone.models.pagination.Paginator` that fetches
        pages on demand and stops when the server returns no ``pagination``
        token. Documents come back in sorted order by ID, carrying only their
        ``_id``.

        Args:
            namespace (str): Namespace to list from (required, non-empty).
            prefix (str | None): Return only documents whose IDs begin with
                this prefix, such as ``"article-"``. Must be ASCII. ``None``
                lists every document.
            limit (int | None): Maximum number of documents the server returns
                **per page**. This tunes the page size, not the total: the
                paginator follows every page. ``None`` (default) lets the
                server choose the page size. To stop early, break out of the
                loop.
            pagination_token (str | None): Token from a previous list response
                to resume from, rather than starting at the first page.
            timeout (float | None): Per-request timeout in seconds, applied to
                each page request. Overrides the client-level default. Must be
                greater than zero.

        Returns:
            :class:`~pinecone.models.pagination.Paginator` over
            :class:`ListedDocumentRecord` objects. Supports ``for`` loops,
            :meth:`~pinecone.models.pagination.Paginator.to_list`, and
            :meth:`~pinecone.models.pagination.Paginator.pages`. Each page from
            :meth:`~pinecone.models.pagination.Paginator.pages` carries what its
            request cost as ``page.usage``, a
            :class:`~pinecone.models.documents.responses.DocumentListUsage`.

        Raises:
            :exc:`PineconeTypeError`: If ``limit`` is not an integer (a bool is
                not accepted).
                Also raised if ``timeout`` is not a number, or if ``prefix`` is
                a ``str`` subclass JSON cannot encode, such as ``numpy.str_``;
                nothing is sent.
            :exc:`PineconeValueError`: If ``namespace`` is empty, ``prefix``
                is too long or not ASCII, or ``limit`` is outside its accepted
                range.
                Raised by this call, before the paginator is returned.
                Also raised if ``timeout`` is zero, negative or NaN.

        Examples:
            Iterate every document ID in the namespace, letting the paginator
            cross page boundaries for you:

            >>> from pinecone import Pinecone
            >>> pc = Pinecone(api_key="your-api-key")
            >>> idx = pc.index(name="articles-en")
            >>> for doc in idx.documents.list(namespace="published", prefix="article-1"):
            ...     print(doc.id)
            article-101
            article-102

            Or take the pages themselves, when you want to checkpoint a long
            walk on the token each page carries:

            >>> for page in idx.documents.list(namespace="published", limit=20).pages():
            ...     print(len(page.items), page.pagination_token)
            2 None

            Each page also reports what its request cost:

            >>> for page in idx.documents.list(namespace="published").pages():
            ...     print(page.usage.read_units, page.usage.egress_bytes)
            1 64

        .. versionchanged:: 11.0
           Pages from :meth:`~pinecone.models.pagination.Paginator.pages`
           carry ``usage``.

        .. seealso::
           - :meth:`fetch`: to read the fields of the documents, not just
             their IDs.
           - :meth:`~pinecone.index.Index.list`: for indexes where you
             provide your own vectors.
           - `Pagination <https://sdk.pinecone.io/python/guides/pagination.html>`__:
             the pagination shapes the SDK uses and when each applies.
        """
        validate_request_timeout(timeout)
        segment = _encode_document_namespace(namespace)
        base = _build_list_documents_body(prefix=prefix, limit=limit, pagination_token=None)

        def fetch_page(token: str | None) -> Page[ListedDocumentRecord]:
            body = dict(base)
            if token is not None:
                body["pagination_token"] = token
            logger.info("Listing documents in namespace %r", namespace)
            response = self._http.post(
                f"/namespaces/{segment}/documents/list",
                timeout=timeout,
                json=body,
            )
            result = DocumentsAdapter.to_list_response(response)
            next_token = result.pagination.next if result.pagination is not None else None
            return Page(items=result.documents, pagination_token=next_token, usage=result.usage)

        return Paginator(fetch_page=fetch_page, initial_token=pagination_token)
