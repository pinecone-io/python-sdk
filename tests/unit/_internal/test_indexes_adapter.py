"""Unit tests for IndexesAdapter decode paths (2026-07)."""

from __future__ import annotations

from typing import Any

import orjson
import pytest

from pinecone._internal.adapters.indexes_adapter import IndexesAdapter
from pinecone.errors.exceptions import ResponseParsingError
from pinecone.models.indexes.index import IndexModel
from pinecone.models.indexes.read_capacity import (
    ReadCapacityDedicatedResponse,
    ScalingConfigAuto,
)
from pinecone.models.indexes.schema import (
    BooleanField,
    FloatField,
    IntegerField,
    LegacyMetadataField,
    StringListField,
)
from tests.factories import make_index_response


def test_describe_decodes_legacy_untyped_field() -> None:
    data = make_index_response()
    data["schema"] = {"fields": {"old_meta": {"filterable": True}}}

    model = IndexesAdapter.to_index_model(orjson.dumps(data))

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

    model = IndexesAdapter.to_index_model(orjson.dumps(data))

    assert isinstance(model.schema.fields["count"], IntegerField)
    assert isinstance(model.schema.fields["year"], FloatField)
    assert isinstance(model.schema.fields["active"], BooleanField)
    assert isinstance(model.schema.fields["genres"], StringListField)
    assert isinstance(model.schema.fields["old"], LegacyMetadataField)


def test_describe_unknown_deployment_type_error_lists_allowed_values() -> None:
    data = make_index_response(
        deployment={"deployment_type": "quantum", "cloud": "aws", "region": "us-east-1"}
    )

    with pytest.raises(ResponseParsingError) as exc_info:
        IndexesAdapter.to_index_model(orjson.dumps(data))

    message = str(exc_info.value)
    assert "quantum" in message
    assert "deployment_type" in message
    assert "'managed', 'pod', 'byoc'" in message


def test_describe_unknown_read_capacity_mode_reads_as_none() -> None:
    data = make_index_response(read_capacity={"mode": "Turbo", "status": {"state": "Ready"}})

    model = IndexesAdapter.to_index_model(orjson.dumps(data))

    assert model.name == data["name"]
    assert model.read_capacity is None


def test_list_keeps_an_index_with_an_unknown_read_capacity_mode() -> None:
    unknown = make_index_response(name="turbo-index")
    unknown["read_capacity"] = {"mode": "Turbo", "turbo": {}, "status": {"state": "Ready"}}
    plain = make_index_response(name="plain-index")

    result = IndexesAdapter.to_index_list(orjson.dumps({"indexes": [unknown, plain]}))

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
    return IndexesAdapter.to_index_model(orjson.dumps(data))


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


def test_describe_invalid_json_raises_parsing_error() -> None:
    with pytest.raises(ResponseParsingError):
        IndexesAdapter.to_index_model(b"this is not json")


def test_list_mixes_legacy_and_typed_indexes() -> None:
    typed = make_index_response(name="typed-index")
    legacy = make_index_response(name="legacy-index")
    legacy["schema"] = {"fields": {"old": {"filterable": True}}}

    result = IndexesAdapter.to_index_list(orjson.dumps({"indexes": [typed, legacy]}))

    assert result.names() == ["typed-index", "legacy-index"]


def test_list_skips_only_the_malformed_index() -> None:
    good = make_index_response(name="good-index")
    bad = make_index_response(name="bad-index")
    bad["deployment"] = {"deployment_type": "quantum"}

    result = IndexesAdapter.to_index_list(orjson.dumps({"indexes": [good, bad]}))

    assert result.names() == ["good-index"]
