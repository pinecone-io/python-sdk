"""Unit tests for IndexesAdapter decode paths (2026-07)."""

from __future__ import annotations

from typing import Any

import pytest

from pinecone._internal.adapters.indexes_adapter import IndexesAdapter
from pinecone.errors.exceptions import ResponseParsingError
from pinecone.models.indexes.deployment import ManagedDeployment
from pinecone.models.indexes.index import IndexModel
from pinecone.models.indexes.read_capacity import (
    ReadCapacityDedicatedResponse,
    ScalingConfigAuto,
)
from pinecone.models.indexes.schema import (
    BooleanField,
    DenseVectorField,
    FloatField,
    IntegerField,
    LegacyMetadataField,
    StringListField,
)
from tests.factories import make_index_response
from tests.unit.json_reference import reference_dumps


def test_describe_decodes_legacy_untyped_field() -> None:
    data = make_index_response()
    data["schema"] = {"fields": {"old_meta": {"filterable": True}}}

    model = IndexesAdapter.to_index_model(reference_dumps(data))

    field = model.schema.fields["old_meta"]
    assert isinstance(field, LegacyMetadataField)
    assert field.filterable is True


def test_describe_decodes_metadata_field_types() -> None:
    data = make_index_response()
    data["schema"] = {
        "fields": {
            "count": {"type": "integer", "filterable": True},
            "year": {"type": "float", "filterable": True},
            "active": {"type": "boolean", "filterable": False},
            "genres": {"type": "string_list", "filterable": True},
            "old": {"filterable": False},
        }
    }

    model = IndexesAdapter.to_index_model(reference_dumps(data))

    assert isinstance(model.schema.fields["count"], IntegerField)
    assert isinstance(model.schema.fields["year"], FloatField)
    assert isinstance(model.schema.fields["active"], BooleanField)
    assert isinstance(model.schema.fields["genres"], StringListField)
    assert isinstance(model.schema.fields["old"], LegacyMetadataField)


def test_describe_reads_unknown_deployment_type_as_none() -> None:
    data = make_index_response(
        deployment={"deployment_type": "quantum", "cloud": {"nested": 1}, "region": "us-east-1"}
    )

    model = IndexesAdapter.to_index_model(reference_dumps(data))

    assert model.deployment is None
    assert model.spec.serverless is None
    assert "deployment=None" in repr(model)


def test_describe_reads_unknown_read_capacity_mode_as_none() -> None:
    data = make_index_response(read_capacity={"mode": "Turbo", "status": {"state": "Ready"}})

    model = IndexesAdapter.to_index_model(reference_dumps(data))

    assert model.name == data["name"]
    assert model.read_capacity is None
    assert isinstance(model.deployment, ManagedDeployment)


def test_list_keeps_an_index_with_an_unknown_read_capacity_mode() -> None:
    unknown = make_index_response(name="turbo-index")
    unknown["read_capacity"] = {"mode": "Turbo", "turbo": {}, "status": {"state": "Ready"}}
    plain = make_index_response(name="plain-index")

    result = IndexesAdapter.to_index_list(reference_dumps({"indexes": [unknown, plain]}))

    assert result.names() == ["turbo-index", "plain-index"]
    assert result[0].read_capacity is None


def _dedicated(dedicated: dict[str, Any]) -> IndexModel:
    data = make_index_response(
        read_capacity={
            "mode": "Dedicated",
            "dedicated": dedicated,
            "status": {"state": "Ready", "current_shards": 2, "current_replicas": 1},
        }
    )
    return IndexesAdapter.to_index_model(reference_dumps(data))


def test_describe_decodes_a_2026_10_manual_dedicated_index() -> None:
    model = _dedicated(
        {"node_type": "b1", "shards": 2, "scaling": "Manual", "manual": {"replicas": 1}}
    )

    rc = model.read_capacity
    assert isinstance(rc, ReadCapacityDedicatedResponse)
    assert rc.dedicated.shards == 2
    assert rc.dedicated.manual is not None
    assert rc.dedicated.manual.replicas == 1
    assert rc.dedicated.manual.shards == 2


def test_describe_decodes_a_2026_10_auto_dedicated_index() -> None:
    model = _dedicated(
        {
            "node_type": "t1",
            "shards": 3,
            "scaling": "Auto",
            "auto": {"min_replicas": 1, "max_replicas": 4},
        }
    )

    rc = model.read_capacity
    assert isinstance(rc, ReadCapacityDedicatedResponse)
    assert rc.dedicated.scaling == "Auto"
    assert rc.dedicated.shards == 3
    assert rc.dedicated.manual is None
    assert rc.dedicated.auto == ScalingConfigAuto(min_replicas=1, max_replicas=4)


def test_describe_passes_an_unknown_scaling_strategy_through() -> None:
    model = _dedicated({"node_type": "b1", "shards": 1, "scaling": "Predictive"})

    rc = model.read_capacity
    assert isinstance(rc, ReadCapacityDedicatedResponse)
    assert rc.dedicated.scaling == "Predictive"


def test_describe_still_decodes_a_2026_07_manual_dedicated_index() -> None:
    model = _dedicated(
        {"node_type": "b1", "scaling": "Manual", "manual": {"replicas": 1, "shards": 2}}
    )

    rc = model.read_capacity
    assert isinstance(rc, ReadCapacityDedicatedResponse)
    assert rc.dedicated.shards == 2
    assert rc.dedicated.manual is not None
    assert rc.dedicated.manual.shards == 2


def test_legacy_spec_view_keeps_manual_shards_for_a_2026_10_index() -> None:
    model = _dedicated(
        {"node_type": "b1", "shards": 2, "scaling": "Manual", "manual": {"replicas": 1}}
    )

    serverless = model.spec.serverless
    assert serverless is not None
    assert serverless.read_capacity is not None
    assert serverless.read_capacity["dedicated"]["manual"] == {"replicas": 1, "shards": 2}


def test_describe_skips_schema_fields_of_unknown_type() -> None:
    data = make_index_response()
    data["schema"] = {
        "fields": {
            "e": {"type": "dense_vector", "dimension": 4, "metric": "cosine"},
            "where": {"type": "geo_point"},
            "multi": {"type": "multivector", "dimension": "wide"},
            "old": {"filterable": True},
        }
    }

    model = IndexesAdapter.to_index_model(reference_dumps(data))

    assert set(model.schema.fields) == {"e", "old"}
    assert isinstance(model.schema.fields["e"], DenseVectorField)


def test_describe_invalid_json_raises_parsing_error() -> None:
    with pytest.raises(ResponseParsingError):
        IndexesAdapter.to_index_model(b"this is not json")


def test_list_mixes_legacy_and_typed_indexes() -> None:
    typed = make_index_response(name="typed-index")
    legacy = make_index_response(name="legacy-index")
    legacy["schema"] = {"fields": {"old": {"filterable": True}}}

    result = IndexesAdapter.to_index_list(reference_dumps({"indexes": [typed, legacy]}))

    assert result.names() == ["typed-index", "legacy-index"]


def test_list_keeps_indexes_with_unknown_variants() -> None:
    good = make_index_response(name="good-index")
    newer = make_index_response(
        name="newer-index", read_capacity={"mode": "Burst", "status": {"state": "Ready"}}
    )
    newer["deployment"] = {"deployment_type": "quantum"}
    newer["schema"]["fields"]["where"] = {"type": "geo_point"}

    result = IndexesAdapter.to_index_list(reference_dumps({"indexes": [good, newer]}))

    assert result.names() == ["good-index", "newer-index"]
    assert result[1].deployment is None
    assert result[1].read_capacity is None


def test_list_skips_only_an_undecodable_index() -> None:
    good = make_index_response(name="good-index")
    bad = make_index_response(name="bad-index")
    bad["status"] = "not-an-object"

    result = IndexesAdapter.to_index_list(reference_dumps({"indexes": [good, bad]}))

    assert result.names() == ["good-index"]
