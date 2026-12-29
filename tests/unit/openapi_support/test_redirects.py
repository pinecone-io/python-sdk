import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from pinecone.config.openapi_configuration import Configuration
from pinecone.exceptions import PineconeApiException
from pinecone.openapi_support.rest_aiohttp import AiohttpRestClient
from pinecone.openapi_support.rest_urllib3 import Urllib3RestClient

REDIRECT_STATUSES = [301, 302, 303, 307, 308]

REQUESTS = [
    pytest.param("GET", {}, id="GET"),
    pytest.param("POST", {"body": {"a": 1}}, id="POST-json"),
    pytest.param(
        "POST",
        {"body": [{"a": 1}], "headers": {"Content-Type": "application/x-ndjson"}},
        id="POST-ndjson",
    ),
]

URLLIB3_ONLY_REQUESTS = [
    pytest.param(
        "POST",
        {
            "post_params": [("a", "1")],
            "headers": {"Content-Type": "application/x-www-form-urlencoded"},
        },
        id="POST-form",
    ),
    pytest.param(
        "POST",
        {"post_params": [("a", "1")], "headers": {"Content-Type": "multipart/form-data"}},
        id="POST-multipart",
    ),
    pytest.param(
        "POST", {"body": "text", "headers": {"Content-Type": "text/plain"}}, id="POST-text"
    ),
]


class LocalServer:
    """Records each request path; redirects "/start" when given a status and location."""

    def __init__(self):
        self.paths = []
        self.redirect_status = None
        self.location = None
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def handle_request(self):
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                outer.paths.append(self.path)
                redirecting = self.path == "/start" and outer.redirect_status is not None
                self.send_response(outer.redirect_status if redirecting else 200)
                if redirecting:
                    self.send_header("Location", outer.location)
                body = b"" if redirecting else b"{}"
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            do_GET = do_POST = handle_request

            def log_message(self, *args):
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self._server.server_address[1]
        self._thread = threading.Thread(
            target=self._server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
        )
        self._thread.start()

    def close(self):
        self._server.shutdown()
        self._server.server_close()
        self._thread.join()


@pytest.fixture
def first_server():
    server = LocalServer()
    yield server
    server.close()


@pytest.fixture
def second_server():
    server = LocalServer()
    yield server
    server.close()


def request_kwargs(kwargs):
    return {**kwargs, "headers": {"Api-Key": "fake-key", **kwargs.get("headers", {})}}


def send_sync(server, method, kwargs):
    client = Urllib3RestClient(Configuration())
    try:
        return client.request(
            method, f"http://127.0.0.1:{server.port}/start", **request_kwargs(kwargs)
        )
    finally:
        client.pool_manager.clear()


async def send_asyncio(server, method, kwargs):
    client = AiohttpRestClient(Configuration())
    try:
        return await client.request(
            method, f"http://127.0.0.1:{server.port}/start", **request_kwargs(kwargs)
        )
    finally:
        await client.close()


def assert_redirect_error(error, status, location):
    assert type(error) is PineconeApiException
    assert error.status == status
    assert error.headers["Location"] == location
    assert str(status) in str(error)
    assert location in str(error)


@pytest.mark.parametrize("status", REDIRECT_STATUSES)
class TestRedirectToAnotherHost:
    @pytest.fixture(autouse=True)
    def redirect(self, first_server, second_server, status):
        first_server.redirect_status = status
        first_server.location = f"http://localhost:{second_server.port}/end"

    @pytest.mark.parametrize("method, kwargs", REQUESTS + URLLIB3_ONLY_REQUESTS)
    def test_sync_raises_without_following(
        self, first_server, second_server, status, method, kwargs
    ):
        with pytest.raises(PineconeApiException) as exc_info:
            send_sync(first_server, method, kwargs)

        assert_redirect_error(exc_info.value, status, first_server.location)
        assert first_server.paths == ["/start"]
        assert second_server.paths == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize("method, kwargs", REQUESTS)
    async def test_asyncio_raises_without_following(
        self, first_server, second_server, status, method, kwargs
    ):
        with pytest.raises(PineconeApiException) as exc_info:
            await send_asyncio(first_server, method, kwargs)

        assert_redirect_error(exc_info.value, status, first_server.location)
        assert first_server.paths == ["/start"]
        assert second_server.paths == []


class TestRedirectToSameHost:
    @pytest.fixture(autouse=True)
    def redirect(self, first_server):
        first_server.redirect_status = 307
        first_server.location = "/end"

    def test_sync_raises_without_following(self, first_server):
        with pytest.raises(PineconeApiException) as exc_info:
            send_sync(first_server, "GET", {})

        assert_redirect_error(exc_info.value, 307, "/end")
        assert first_server.paths == ["/start"]

    @pytest.mark.asyncio
    async def test_asyncio_raises_without_following(self, first_server):
        with pytest.raises(PineconeApiException) as exc_info:
            await send_asyncio(first_server, "GET", {})

        assert_redirect_error(exc_info.value, 307, "/end")
        assert first_server.paths == ["/start"]
