import pytest
import time
from pinecone import QueryResponse, Vector, FilterBuilder
from tests.integration.helpers import embedding_values, poll_until_lsn_reconciled, generate_name
import logging
from pinecone.grpc import GRPCIndex
from concurrent.futures import wait, ALL_COMPLETED


logger = logging.getLogger(__name__)


def find_by_id(matches, id):
    with_id = [match for match in matches if match.id == id]
    return with_id[0] if len(with_id) > 0 else None


def poll_until_query_has_results(
    idx,
    query_params: dict,
    expected_count: int,
    max_wait_time: int = 60,
    metadata_field: str = None,
):
    """Poll until query returns the expected number of results.

    Args:
        idx: The index client
        query_params: Dictionary of query parameters (id, namespace, filter, etc.)
        expected_count: The expected number of results
        max_wait_time: Maximum time to wait in seconds
        metadata_field: Optional metadata field to check for. If None, counts all matches.

    Raises:
        TimeoutError: If the expected count is not reached within max_wait_time seconds
    """
    time_waited = 0
    wait_per_iteration = 2

    while time_waited < max_wait_time:
        query_result = idx.query(**query_params, async_req=True).result()
        # If metadata_field is specified and include_metadata is True, filter by that field
        # Otherwise, just count all matches
        if metadata_field and query_params.get("include_metadata", False):
            matches_with_metadata = [
                match
                for match in query_result.matches
                if match.metadata is not None and match.metadata.get(metadata_field) is not None
            ]
            count = len(matches_with_metadata)
            logger.debug(f"Matches with metadata: {matches_with_metadata}")
        else:
            count = len(query_result.matches)

        if count >= expected_count:
            logger.debug(f"Query returned {count} results (expected {expected_count})")
            return

        logger.debug(
            f"Polling for query results. Current count: {count}, "
            f"expected: {expected_count}, waited: {time_waited}s"
        )

        time.sleep(wait_per_iteration)
        time_waited += wait_per_iteration

    raise TimeoutError(
        f"Timeout waiting for query to return {expected_count} results after {time_waited} seconds"
    )


@pytest.fixture(scope="session")
def query_namespace():
    return generate_name("query_namespace", "test")


def seed(idx, namespace):
    # Upsert without metadata
    logger.info(f"Seeding vectors without metadata into namespace '{namespace}'")
    upsert1 = idx.upsert(
        vectors=[
            ("1", embedding_values(2), {"test_file": "test_query_future.py"}),
            ("2", embedding_values(2), {"test_file": "test_query_future.py"}),
            ("3", embedding_values(2), {"test_file": "test_query_future.py"}),
        ],
        namespace=namespace,
        async_req=True,
    )

    # Upsert with metadata
    logger.info(f"Seeding vectors with metadata into namespace '{namespace}'")
    upsert2 = idx.upsert(
        vectors=[
            Vector(
                id="4",
                values=embedding_values(2),
                metadata={"genre": "action", "runtime": 120, "test_file": "test_query_future.py"},
            ),
            Vector(
                id="5",
                values=embedding_values(2),
                metadata={"genre": "comedy", "runtime": 90, "test_file": "test_query_future.py"},
            ),
            Vector(
                id="6",
                values=embedding_values(2),
                metadata={"genre": "romance", "runtime": 240, "test_file": "test_query_future.py"},
            ),
        ],
        namespace=namespace,
        async_req=True,
    )

    # Upsert with dict
    upsert3 = idx.upsert(
        vectors=[
            {
                "id": "7",
                "values": embedding_values(2),
                "metadata": {"test_file": "test_query_future.py"},
            },
            {
                "id": "8",
                "values": embedding_values(2),
                "metadata": {"test_file": "test_query_future.py"},
            },
            {
                "id": "9",
                "values": embedding_values(2),
                "metadata": {"test_file": "test_query_future.py"},
            },
        ],
        namespace=namespace,
        async_req=True,
    )

    wait([upsert1, upsert2, upsert3], timeout=10, return_when=ALL_COMPLETED)

    upsert_results = [upsert1.result(), upsert2.result(), upsert3.result()]
    for upsert_result in upsert_results:
        poll_until_lsn_reconciled(idx, upsert_result._response_info, namespace=namespace)


@pytest.fixture(scope="class")
def seed_for_query(idx, query_namespace):
    seed(idx, query_namespace)
    seed(idx, "")
    yield


@pytest.mark.usefixtures("seed_for_query")
class TestQueryAsync:
    def setup_method(self):
        self.expected_dimension = 2

    def test_query_by_id(self, idx: GRPCIndex, query_namespace: str):
        target_namespace = query_namespace

        query_future = idx.query(
            id="1",
            namespace=target_namespace,
            filter=FilterBuilder().eq("test_file", "test_query_future.py").build(),
            top_k=10,
            async_req=True,
        )

        done, not_done = wait([query_future], timeout=10, return_when=ALL_COMPLETED)

        assert len(done) == 1
        assert len(not_done) == 0

        query_result = query_future.result()

        assert isinstance(query_result, QueryResponse) == True
        assert query_result.namespace == target_namespace

        assert query_result.usage is not None
        assert query_result.usage["read_units"] is not None
        assert query_result.usage["read_units"] > 0

        # By default, does not include values or metadata
        record_with_metadata = find_by_id(query_result.matches, "4")
        assert record_with_metadata.metadata is None
        assert record_with_metadata.values == []

    @pytest.mark.parametrize("use_nondefault_namespace", [True, False])
    def test_query_by_vector(self, idx, query_namespace, use_nondefault_namespace):
        target_namespace = query_namespace if use_nondefault_namespace else ""

        query_result = idx.query(
            vector=embedding_values(2), namespace=target_namespace, top_k=10, async_req=True
        ).result()
        assert isinstance(query_result, QueryResponse) == True
        assert query_result.namespace == target_namespace

    @pytest.mark.parametrize("use_nondefault_namespace", [True, False])
    def test_query_by_vector_include_values(self, idx, query_namespace, use_nondefault_namespace):
        target_namespace = query_namespace if use_nondefault_namespace else ""

        query_result = idx.query(
            vector=embedding_values(2),
            namespace=target_namespace,
            include_values=True,
            top_k=10,
            async_req=True,
        ).result()
        assert isinstance(query_result, QueryResponse) == True
        assert query_result.namespace == target_namespace
        assert len(query_result.matches) > 0
        assert query_result.matches[0].values is not None
        assert len(query_result.matches[0].values) == self.expected_dimension

    def test_query_by_vector_include_metadata(self, idx, query_namespace):
        target_namespace = query_namespace

        query_result = idx.query(
            vector=embedding_values(2),
            namespace=target_namespace,
            include_metadata=True,
            top_k=10,
            filter=FilterBuilder().eq("test_file", "test_query_future.py").build(),
            async_req=True,
        ).result()
        assert isinstance(query_result, QueryResponse) == True
        assert query_result.namespace == target_namespace

        matches_with_metadata = [
            match
            for match in query_result.matches
            if match.metadata is not None and match.metadata != {}
        ]
        # Check that we have at least the vectors we seeded
        assert len(matches_with_metadata) >= 3
        assert find_by_id(query_result.matches, "4") is not None
        assert find_by_id(query_result.matches, "4").metadata["genre"] == "action"

    def test_query_by_vector_include_values_and_metadata(self, idx, query_namespace):
        target_namespace = query_namespace

        query_result = idx.query(
            vector=embedding_values(2),
            namespace=target_namespace,
            filter=FilterBuilder().eq("test_file", "test_query_future.py").build(),
            include_values=True,
            include_metadata=True,
            top_k=10,
            async_req=True,
        ).result()
        assert isinstance(query_result, QueryResponse) == True
        assert query_result.namespace == target_namespace

        matches_with_metadata = [
            match
            for match in query_result.matches
            if match.metadata is not None and match.metadata != {}
        ]
        # Check that we have at least the vectors we seeded
        assert len(matches_with_metadata) >= 3
        assert find_by_id(query_result.matches, "4") is not None
        assert find_by_id(query_result.matches, "4").metadata["genre"] == "action"
        assert len(query_result.matches[0].values) == self.expected_dimension


class TestQueryEdgeCasesAsync:
    def test_query_in_empty_namespace(self, idx):
        query_result = idx.query(id="1", namespace="empty", top_k=10, async_req=True).result()
        assert isinstance(query_result, QueryResponse) == True
        assert query_result.namespace == "empty"
        assert len(query_result.matches) == 0


@pytest.mark.usefixtures("seed_for_query")
class TestQueryWithFilterAsync:
    def test_query_by_id_with_filter(self, idx, query_namespace):
        target_namespace = query_namespace

        # Poll to ensure vectors are available for querying
        query_params = {
            "id": "1",
            "namespace": target_namespace,
            "filter": {"genre": "action"},
            "top_k": 10,
        }
        poll_until_query_has_results(idx, query_params, expected_count=1)

        query_result = idx.query(**query_params, async_req=True).result()
        assert isinstance(query_result, QueryResponse) == True
        assert query_result.namespace == target_namespace
        # Check that we have at least the vector we seeded
        assert len(query_result.matches) >= 1
        assert find_by_id(query_result.matches, "4") is not None

    def test_query_by_id_with_filter_gt(self, idx, query_namespace):
        target_namespace = query_namespace

        # Vector(id='4', values=embedding_values(2), metadata={'genre': 'action', 'runtime': 120 }),
        # Vector(id='5', values=embedding_values(2), metadata={'genre': 'comedy', 'runtime': 90 }),
        # Vector(id='6', values=embedding_values(2), metadata={'genre': 'romance', 'runtime': 240 })

        # Poll to ensure vectors are available for querying
        query_params = {
            "id": "1",
            "namespace": target_namespace,
            "filter": {"runtime": {"$gt": 100}},
            "top_k": 10,
        }
        poll_until_query_has_results(idx, query_params, expected_count=2)

        query_result = idx.query(**query_params, async_req=True).result()
        assert isinstance(query_result, QueryResponse) == True
        assert query_result.namespace == target_namespace
        assert len(query_result.matches) == 2
        assert find_by_id(query_result.matches, "4") is not None
        assert find_by_id(query_result.matches, "6") is not None

    def test_query_by_id_with_filter_gte(self, idx, query_namespace):
        target_namespace = query_namespace

        # Vector(id='4', values=embedding_values(2), metadata={'genre': 'action', 'runtime': 120 }),
        # Vector(id='5', values=embedding_values(2), metadata={'genre': 'comedy', 'runtime': 90 }),
        # Vector(id='6', values=embedding_values(2), metadata={'genre': 'romance', 'runtime': 240 })

        # Poll to ensure vectors are available for querying
        query_params = {
            "id": "1",
            "namespace": target_namespace,
            "filter": {"runtime": {"$gte": 90}},
            "top_k": 10,
        }
        poll_until_query_has_results(idx, query_params, expected_count=3)

        query_result = idx.query(**query_params, async_req=True).result()
        assert isinstance(query_result, QueryResponse) == True
        assert query_result.namespace == target_namespace
        assert len(query_result.matches) == 3
        assert find_by_id(query_result.matches, "4") is not None
        assert find_by_id(query_result.matches, "5") is not None
        assert find_by_id(query_result.matches, "6") is not None

    def test_query_by_id_with_filter_lt(self, idx, query_namespace):
        target_namespace = query_namespace

        # Vector(id='4', values=embedding_values(2), metadata={'genre': 'action', 'runtime': 120 }),
        # Vector(id='5', values=embedding_values(2), metadata={'genre': 'comedy', 'runtime': 90 }),
        # Vector(id='6', values=embedding_values(2), metadata={'genre': 'romance', 'runtime': 240 })

        # Poll to ensure vectors are available for querying
        query_params = {
            "id": "1",
            "namespace": target_namespace,
            "filter": {"runtime": {"$lt": 100}},
            "top_k": 10,
        }
        poll_until_query_has_results(idx, query_params, expected_count=1)

        query_result = idx.query(**query_params, async_req=True).result()
        assert isinstance(query_result, QueryResponse) == True
        assert query_result.namespace == target_namespace
        assert len(query_result.matches) == 1
        assert find_by_id(query_result.matches, "5") is not None

    def test_query_by_id_with_filter_lte(self, idx, query_namespace):
        target_namespace = query_namespace

        # Vector(id='4', values=embedding_values(2), metadata={'genre': 'action', 'runtime': 120 }),
        # Vector(id='5', values=embedding_values(2), metadata={'genre': 'comedy', 'runtime': 90 }),
        # Vector(id='6', values=embedding_values(2), metadata={'genre': 'romance', 'runtime': 240 })

        # Poll to ensure vectors are available for querying
        query_params = {
            "id": "1",
            "namespace": target_namespace,
            "filter": {"runtime": {"$lte": 120}},
            "top_k": 10,
        }
        poll_until_query_has_results(idx, query_params, expected_count=2)

        query_result = idx.query(**query_params, async_req=True).result()
        assert isinstance(query_result, QueryResponse) == True
        assert query_result.namespace == target_namespace
        assert len(query_result.matches) == 2
        assert find_by_id(query_result.matches, "4") is not None
        assert find_by_id(query_result.matches, "5") is not None

    def test_query_by_id_with_filter_in(self, idx, query_namespace):
        target_namespace = query_namespace

        # Vector(id='4', values=embedding_values(2), metadata={'genre': 'action', 'runtime': 120 }),
        # Vector(id='5', values=embedding_values(2), metadata={'genre': 'comedy', 'runtime': 90 }),
        # Vector(id='6', values=embedding_values(2), metadata={'genre': 'romance', 'runtime': 240 })

        # Poll to ensure vectors are available for querying
        query_params = {
            "id": "1",
            "namespace": target_namespace,
            "filter": {"genre": {"$in": ["romance"]}},
            "top_k": 10,
        }
        poll_until_query_has_results(idx, query_params, expected_count=1)

        query_result = idx.query(**query_params, async_req=True).result()
        assert isinstance(query_result, QueryResponse) == True
        assert query_result.namespace == target_namespace
        assert len(query_result.matches) == 1
        assert find_by_id(query_result.matches, "6") is not None

    @pytest.mark.skip(reason="flake")
    def test_query_by_id_with_filter_nin(self, idx, query_namespace):
        target_namespace = query_namespace

        # Vector(id='4', values=embedding_values(2), metadata={'genre': 'action', 'runtime': 120 }),
        # Vector(id='5', values=embedding_values(2), metadata={'genre': 'comedy', 'runtime': 90 }),
        # Vector(id='6', values=embedding_values(2), metadata={'genre': 'romance', 'runtime': 240 })

        # Poll to ensure vectors are available for querying
        query_params = {
            "id": "1",
            "namespace": target_namespace,
            "filter": FilterBuilder().nin("genre", ["romance"]).build(),
            "include_metadata": True,
            "top_k": 10,
        }
        poll_until_query_has_results(idx, query_params, expected_count=2, metadata_field="genre")

        query_result = idx.query(**query_params, async_req=True).result()

        assert isinstance(query_result, QueryResponse) == True
        assert query_result.namespace == target_namespace

        matches_with_metadata = [
            match
            for match in query_result.matches
            if match.metadata is not None and match.metadata.get("genre") is not None
        ]
        # Check that we have at least the vectors we seeded
        assert len(matches_with_metadata) >= 2
        for match in matches_with_metadata:
            assert match.metadata["genre"] != "romance"

    def test_query_by_id_with_filter_eq(self, idx, query_namespace):
        target_namespace = query_namespace

        # Vector(id='4', values=embedding_values(2), metadata={'genre': 'action', 'runtime': 120 }),
        # Vector(id='5', values=embedding_values(2), metadata={'genre': 'comedy', 'runtime': 90 }),
        # Vector(id='6', values=embedding_values(2), metadata={'genre': 'romance', 'runtime': 240 })

        # Poll to ensure vectors are available for querying
        query_params = {
            "id": "1",
            "namespace": target_namespace,
            "filter": {"genre": {"$eq": "action"}},
            "include_metadata": True,
            "top_k": 10,
        }
        poll_until_query_has_results(idx, query_params, expected_count=1)

        query_result = idx.query(**query_params, async_req=True).result()

        assert isinstance(query_result, QueryResponse) == True
        assert query_result.namespace == target_namespace
        for match in query_result.matches:
            logger.info(f"Match: id: {match.id} metadata: {match.metadata}")

        matches_with_metadata = [
            match
            for match in query_result.matches
            if match.metadata is not None and match.metadata.get("genre") is not None
        ]
        # Check that we have at least the vector we seeded
        assert len(matches_with_metadata) >= 1
        # Verify that vector "4" is in the results
        assert find_by_id(query_result.matches, "4") is not None
        assert find_by_id(query_result.matches, "4").metadata["genre"] == "action"

    @pytest.mark.skip(reason="flake")
    def test_query_by_id_with_filter_ne(self, idx, query_namespace):
        target_namespace = query_namespace

        # Vector(id='4', values=embedding_values(2), metadata={'genre': 'action', 'runtime': 120 }),
        # Vector(id='5', values=embedding_values(2), metadata={'genre': 'comedy', 'runtime': 90 }),
        # Vector(id='6', values=embedding_values(2), metadata={'genre': 'romance', 'runtime': 240 })

        # Poll to ensure vectors are available for querying
        query_params = {
            "id": "1",
            "namespace": target_namespace,
            "filter": {"genre": {"$ne": "action"}},
            "include_metadata": True,
            "top_k": 10,
        }
        poll_until_query_has_results(idx, query_params, expected_count=2, metadata_field="genre")

        query_result = idx.query(**query_params, async_req=True).result()
        for match in query_result.matches:
            logger.info(f"Match: id: {match.id} metadata: {match.metadata}")
        assert isinstance(query_result, QueryResponse) == True
        assert query_result.namespace == target_namespace

        matches_with_metadata = [
            match
            for match in query_result.matches
            if match.metadata is not None and match.metadata.get("genre") is not None
        ]
        # Check that we have at least the vectors we seeded
        assert len(matches_with_metadata) >= 2
        # Verify that vectors "5" and "6" are in the results
        assert find_by_id(query_result.matches, "5") is not None
        assert find_by_id(query_result.matches, "6") is not None
        for match in matches_with_metadata:
            assert match.metadata["genre"] != "action"
            assert match.id != "4"
