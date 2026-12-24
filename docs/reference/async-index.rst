AsyncIndex
==========

``AsyncIndex`` is the asynchronous twin of :class:`~pinecone.index.Index`: the
same data-plane methods, each an ``async def``. Use it inside an ``async with``
block. Get one by awaiting :meth:`pinecone.AsyncPinecone.index`, which resolves
the host for you:

.. code-block:: python

   from pinecone import AsyncPinecone

   pc = AsyncPinecone(api_key="your-api-key")

   async with await pc.index("my-index") as idx:
       stats = await idx.describe_index_stats()

Or construct one directly with the index host and an API key, no client needed:

.. code-block:: python

   from pinecone import AsyncIndex

   async with AsyncIndex(
       host="my-index-abc123.svc.pinecone.io",
       api_key="your-api-key",
   ) as idx:
       stats = await idx.describe_index_stats()

Leaving the ``async with`` block, or calling
:meth:`~pinecone.async_client.async_index.AsyncIndex.close`, releases the HTTP
connection pool.

**Method groups:**

- **Documents**: :attr:`~pinecone.async_client.async_index.AsyncIndex.documents`, an
  :class:`~pinecone.async_client.documents.AsyncDocuments` namespace for
  schema-based indexes (``upsert``, ``search``, ``fetch``, ``delete``, ``update``,
  ``list``, ``batch_upsert``). See `AsyncDocuments`_ below.
- **Vectors**: :meth:`~pinecone.async_client.async_index.AsyncIndex.upsert`,
  :meth:`~pinecone.async_client.async_index.AsyncIndex.upsert_from_dataframe`,
  :meth:`~pinecone.async_client.async_index.AsyncIndex.upsert_records`,
  :meth:`~pinecone.async_client.async_index.AsyncIndex.query`,
  :meth:`~pinecone.async_client.async_index.AsyncIndex.query_namespaces`,
  :meth:`~pinecone.async_client.async_index.AsyncIndex.fetch`,
  :meth:`~pinecone.async_client.async_index.AsyncIndex.fetch_by_metadata`,
  :meth:`~pinecone.async_client.async_index.AsyncIndex.update`,
  :meth:`~pinecone.async_client.async_index.AsyncIndex.delete`,
  :meth:`~pinecone.async_client.async_index.AsyncIndex.list`,
  :meth:`~pinecone.async_client.async_index.AsyncIndex.list_paginated`
- **Stats**: :meth:`~pinecone.async_client.async_index.AsyncIndex.describe_index_stats`
- **Legacy Records API** (legacy integrated indexes): :meth:`~pinecone.async_client.async_index.AsyncIndex.search`,
  :meth:`~pinecone.async_client.async_index.AsyncIndex.search_records`
- **Namespaces**: :attr:`~pinecone.async_client.async_index.AsyncIndex.namespaces`, a
  :class:`~pinecone.async_client.namespaces.AsyncNamespaces` resource (``create``, ``describe``, ``delete``, ``list``,
  ``list_paginated``). See `AsyncNamespaces`_ below. The flat methods it replaces
  (``create_namespace``, ``describe_namespace``, ``delete_namespace``,
  ``list_namespaces``, ``list_namespaces_paginated``) still work and are deprecated.
- **Namespace aliases**: :attr:`~pinecone.async_client.async_index.AsyncIndex.namespace_aliases`, a
  :class:`~pinecone.async_client.namespace_aliases.AsyncNamespaceAliases` resource (``create``, ``describe``, ``update``,
  ``delete``, ``list``, ``list_paginated``). See `AsyncNamespaceAliases`_ below.
- **Bulk import**: :attr:`~pinecone.async_client.async_index.AsyncIndex.bulk_imports`, a
  :class:`~pinecone.async_client.bulk_imports.AsyncBulkImports` resource (``start``, ``describe``, ``cancel``, ``list``,
  ``list_paginated``). See `AsyncBulkImports`_ below. The flat methods it replaces
  (``start_import``, ``describe_import``, ``cancel_import``, ``list_imports``,
  ``list_imports_paginated``) still work and are deprecated.
- **Lifecycle**: :attr:`~pinecone.async_client.async_index.AsyncIndex.host`,
  :meth:`~pinecone.async_client.async_index.AsyncIndex.close`

.. autoclass:: pinecone.async_client.async_index.AsyncIndex
   :members:
   :undoc-members: False
   :show-inheritance:
   :special-members: __init__, __aenter__, __aexit__
   :member-order: bysource


AsyncDocuments
--------------

.. autoclass:: pinecone.async_client.documents.AsyncDocuments
   :members:
   :undoc-members: False
   :show-inheritance:

AsyncNamespaces
---------------

.. autoclass:: pinecone.async_client.namespaces.AsyncNamespaces
   :members:
   :undoc-members: False
   :show-inheritance:

AsyncNamespaceAliases
---------------------

.. autoclass:: pinecone.async_client.namespace_aliases.AsyncNamespaceAliases
   :members:
   :undoc-members: False
   :show-inheritance:

AsyncBulkImports
----------------

.. autoclass:: pinecone.async_client.bulk_imports.AsyncBulkImports
   :members:
   :undoc-members: False
   :show-inheritance:
