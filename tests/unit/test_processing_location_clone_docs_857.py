"""``FieldEmbedConfig.processing_location`` warns that 10.2.0 clones lose it (#857).

10.2.0's describe drops ``processing_location``, so an index cloned from its
schema gets ``"global"``. 10.2.0 can't be patched, so the docstring is where a
caller learns to upgrade copy tooling. Sync and async share this model.
"""

from __future__ import annotations

import inspect
import re

from pinecone.models.indexes.schema import FieldEmbedConfig


def _processing_location_doc() -> str:
    flat = re.sub(r"\s+", " ", inspect.getdoc(FieldEmbedConfig) or "")
    head = flat.index("processing_location: ")
    return flat[head : flat.index("write_parameters: ", head)]


def test_processing_location_doc_names_10_2_0_and_global() -> None:
    doc = _processing_location_doc()
    assert "10.2.0" in doc
    assert '``"global"``' in doc
    assert "10.3.0" in doc
    assert "describe()" in doc
