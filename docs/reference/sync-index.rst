Index
=====

``Index`` is the synchronous data-plane client for one index. Get one from
:meth:`pinecone.Pinecone.index`. Which methods apply depends on how the index was
created:

- A schema-based (document) index is read and written through
  :attr:`~pinecone.index.Index.documents`.
- An index created with top-level ``dimension``/``metric`` is read and written through
  the vector methods.
- A legacy integrated index is read and written through the Legacy Records API.

.. code-block:: python

   from pinecone import Pinecone

   pc = Pinecone(api_key="your-api-key")

   # Resolve host automatically by index name
   idx = pc.index("my-index")

   # Or connect directly with a host URL
   idx = pc.index(host="my-index-abc123.svc.pinecone.io")

**Method groups:**

- **Documents**: :attr:`~pinecone.index.Index.documents`, a
  :class:`~pinecone.client.documents.Documents` namespace for schema-based indexes
  (``upsert``, ``search``, ``fetch``, ``delete``, ``update``, ``list``,
  ``batch_upsert``). See `Documents`_ below.
- **Vectors**: :meth:`~pinecone.index.Index.upsert`,
  :meth:`~pinecone.index.Index.upsert_from_dataframe`,
  :meth:`~pinecone.index.Index.upsert_records`,
  :meth:`~pinecone.index.Index.query`,
  :meth:`~pinecone.index.Index.query_namespaces`,
  :meth:`~pinecone.index.Index.fetch`,
  :meth:`~pinecone.index.Index.fetch_by_metadata`,
  :meth:`~pinecone.index.Index.update`,
  :meth:`~pinecone.index.Index.delete`,
  :meth:`~pinecone.index.Index.list`,
  :meth:`~pinecone.index.Index.list_paginated`
- **Stats**: :meth:`~pinecone.index.Index.describe_index_stats`
- **Legacy Records API** (legacy integrated indexes): :meth:`~pinecone.index.Index.search`,
  :meth:`~pinecone.index.Index.search_records`
- **Namespaces**: :attr:`~pinecone.index.Index.namespaces`, a
  :class:`~pinecone.client.namespaces.Namespaces` resource (``create``, ``describe``, ``delete``, ``list``,
  ``list_paginated``). See `Namespaces`_ below. The flat methods it replaces
  (``create_namespace``, ``describe_namespace``, ``delete_namespace``,
  ``list_namespaces``, ``list_namespaces_paginated``) still work and are deprecated.
- **Namespace aliases**: :attr:`~pinecone.index.Index.namespace_aliases`, a
  :class:`~pinecone.client.namespace_aliases.NamespaceAliases` resource (``create``, ``describe``, ``update``,
  ``delete``, ``list``, ``list_paginated``). See `NamespaceAliases`_ below.
- **Bulk import**: :attr:`~pinecone.index.Index.bulk_imports`, a
  :class:`~pinecone.client.bulk_imports.BulkImports` resource (``start``, ``describe``, ``cancel``, ``list``,
  ``list_paginated``). See `BulkImports`_ below. The flat methods it replaces
  (``start_import``, ``describe_import``, ``cancel_import``, ``list_imports``,
  ``list_imports_paginated``) still work and are deprecated.
- **Lifecycle**: :attr:`~pinecone.index.Index.host`,
  :meth:`~pinecone.index.Index.close`

.. autoclass:: pinecone.index.Index
   :members:
   :undoc-members: False
   :show-inheritance:
   :special-members: __init__, __enter__, __exit__
   :member-order: bysource


Documents
---------

.. autoclass:: pinecone.client.documents.Documents
   :members:
   :undoc-members: False
   :show-inheritance:

Namespaces
----------

.. autoclass:: pinecone.client.namespaces.Namespaces
   :members:
   :undoc-members: False
   :show-inheritance:

NamespaceAliases
----------------

.. autoclass:: pinecone.client.namespace_aliases.NamespaceAliases
   :members:
   :undoc-members: False
   :show-inheritance:

BulkImports
-----------

.. autoclass:: pinecone.client.bulk_imports.BulkImports
   :members:
   :undoc-members: False
   :show-inheritance:
