"""The status of a bulk import, and the handle you get when you start one."""

from __future__ import annotations

from msgspec import Struct

from pinecone.models._mixin import StructDictMixin


class ImportValidationResult(StructDictMixin, Struct, kw_only=True, rename="camel"):
    """How many records passed and failed the validation run over an import's data.

    The server validates the data before writing it and reports the tally on
    :attr:`ImportModel.validation_result` once that run has happened.

    Attributes:
        import_successes: Records that passed validation, or ``None`` when the server
            did not report a count.
        import_errors: Records that failed validation, or ``None`` when the server did
            not report a count.

    Examples:
        .. code-block:: python

            operation = idx.bulk_imports.describe(id=import_id)
            if operation.validation_result is not None:
                print(operation.validation_result.import_errors)
    """

    import_successes: int | None = None
    import_errors: int | None = None


class ImportModel(StructDictMixin, Struct, kw_only=True, rename="camel"):
    """The current state of one bulk import, as ``index.bulk_imports.describe`` reports it.

    A bulk import runs server-side after you start it, so this is the model you poll.
    Three fields answer the questions worth asking: ``status`` says whether it is still
    running, ``percent_complete`` says how far along, and ``records_imported`` says how
    much has actually landed. Poll until ``status`` is a terminal value — ``Completed``,
    ``Failed``, or ``Cancelled`` — and read ``error`` when it is ``Failed``.

    Attributes:
        id: Identifier of the import, the value to pass back to ``index.bulk_imports.describe``
            and ``index.bulk_imports.cancel``.
        uri: Where the data is being read from.
        status: ``Pending``, ``InProgress``, ``Failed``, ``Completed`` or ``Cancelled``.
            The first two mean keep polling; the rest are terminal.
        created_at: When the import was created, as a timestamp string.
        finished_at: When the import stopped running, or ``None`` while it is still
            running.
        percent_complete: How far along the import is, or ``None`` before the server has a
            figure. Progress alone is not completion — ``status`` is the authority.
        records_imported: Records written so far, or ``None`` before the server has a
            figure. A ``Failed`` import can leave this above zero, so a failure does not
            imply nothing was written.
        error: Why the import failed, or ``None``. Populated only for ``Failed``.
        validation_result: The :class:`ImportValidationResult` tally of records that
            passed and failed validation, or ``None`` until validation has run.

    Examples:
        .. code-block:: python

            operation = idx.bulk_imports.describe(id=import_id)
            print(operation.status, operation.percent_complete, operation.records_imported)
            if operation.status == "Failed":
                print(operation.error)

    .. seealso::
       `Bulk importing vectors <https://sdk.pinecone.io/python/how-to/vectors/bulk-import.html>`__
       — choosing an error mode and polling to completion.
    """

    id: str
    uri: str
    status: str
    created_at: str
    finished_at: str | None = None
    percent_complete: float | None = None
    records_imported: int | None = None
    error: str | None = None
    validation_result: ImportValidationResult | None = None


class StartImportResponse(StructDictMixin, Struct, kw_only=True):
    """The handle ``index.bulk_imports.start`` returns: an ID, and nothing else yet.

    Starting an import is asynchronous, so this comes back before any data has been read.
    Keep the ``id`` — it is the only way to check on the import afterwards, or to cancel
    it.

    Attributes:
        id: Identifier of the import just created. Pass it to
            ``index.bulk_imports.describe`` to poll :class:`ImportModel`, or to
            ``index.bulk_imports.cancel`` to stop it.

    .. seealso::
       `Bulk importing vectors <https://sdk.pinecone.io/python/how-to/vectors/bulk-import.html>`__
       — the whole start-then-poll flow.
    """

    id: str
