import io
import socket
from threading import BoundedSemaphore, Event, Timer
from time import monotonic

import pytest

from harness.service_ontology import _public_http as transport


PUBLIC_IP = "93.184.216.34"
URL = "https://statistics.example.org/v1/archive.csv"


def _address(ip):
    return (socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", (ip, 443))


class _FakeSocket:
    def __init__(self, response):
        self.response = response
        self.connected = []
        self.sent = []
        self.timeouts = []

    def connect(self, address):
        self.connected.append(address)

    def settimeout(self, seconds):
        self.timeouts.append(seconds)

    def sendall(self, data):
        self.sent.append(data)

    def makefile(self, _mode, *, buffering):
        assert buffering == 0
        return io.BytesIO(self.response)

    def close(self):
        pass


def _fake_request(monkeypatch, response):
    sockets = []
    names = []
    tls_names = []

    def lookup(name, *_args, **_kwargs):
        names.append(name)
        return [_address(PUBLIC_IP)]

    def new_socket(*_args):
        sock = _FakeSocket(response)
        sockets.append(sock)
        return sock

    class TLS:
        def wrap_socket(self, sock, *, server_hostname):
            tls_names.append(server_hostname)
            return sock

    monkeypatch.setattr(transport.socket, "getaddrinfo", lookup)
    monkeypatch.setattr(transport.socket, "socket", new_socket)
    monkeypatch.setattr(transport.ssl, "create_default_context", TLS)
    return sockets, names, tls_names


def test_one_public_address_is_pinned_for_tcp_and_tls_keeps_original_hostname(monkeypatch):
    response = b"HTTP/1.1 200 OK\r\nContent-Length: 4\r\nConnection: close\r\n\r\ntest"
    sockets, names, tls_names = _fake_request(monkeypatch, response)
    assert transport.fetch_pinned_https(URL) == b"test"
    assert names == ["statistics.example.org."]
    assert tls_names == ["statistics.example.org"]
    assert len(sockets) == 1
    assert sockets[0].connected == [(PUBLIC_IP, 443)]
    assert sockets[0].sent[0].startswith(b"GET /v1/archive.csv HTTP/1.1\r\nHost: statistics.example.org\r\n")


def test_dns_private_result_prevents_all_connections(monkeypatch):
    monkeypatch.setattr(transport.socket, "getaddrinfo",
                        lambda *_args, **_kwargs: [_address(PUBLIC_IP), _address("10.1.1.1")])

    def unexpected(*_args):
        pytest.fail("Refused DNS must not open a socket")

    monkeypatch.setattr(transport.socket, "socket", unexpected)
    with pytest.raises(transport.PublicHTTPError) as failure:
        transport.fetch_pinned_https(URL)
    assert failure.value.data_category == "internal_snapshot"


def test_dns_resolution_has_the_same_deadline_as_the_request(monkeypatch):
    release = Event()

    def lookup(*_args, **_kwargs):
        release.wait(timeout=1)
        return [_address(PUBLIC_IP)]

    monkeypatch.setattr(transport.socket, "getaddrinfo", lookup)
    try:
        with pytest.raises(transport.PublicHTTPError, match="TimeoutError"):
            transport.fetch_pinned_https(URL, timeout=0.03)
    finally:
        release.set()


@pytest.fixture
def saturated_dns_workers(monkeypatch):
    workers = BoundedSemaphore(8)
    for _ in range(8):
        assert workers.acquire(blocking=False)
    monkeypatch.setattr(transport, "_DNS_WORKERS", workers)
    return workers


def test_dns_waits_for_a_temporarily_busy_slot(monkeypatch, saturated_dns_workers):
    response = b"HTTP/1.1 200 OK\r\nContent-Length: 4\r\nConnection: close\r\n\r\ntest"
    _, names, _ = _fake_request(monkeypatch, response)

    release = Timer(0.05, saturated_dns_workers.release)
    release.start()
    try:
        assert transport.fetch_pinned_https(URL) == b"test"
    finally:
        release.join()
    assert names == ["statistics.example.org."]


@pytest.mark.parametrize(("timeout", "wait_limit"), [(5, 2), (0.2, 0.2)])
@pytest.mark.usefixtures("saturated_dns_workers")
def test_dns_busy_wait_is_bounded_by_two_seconds_and_request_deadline(monkeypatch, timeout, wait_limit):
    sockets, names, _ = _fake_request(monkeypatch, b"")

    start = monotonic()
    with pytest.raises(transport.PublicHTTPError) as failure:
        transport.fetch_pinned_https(URL, timeout=timeout)
    elapsed = monotonic() - start

    assert str(failure.value) == "Public DNS is busy. Retry the source later."
    assert wait_limit - 0.02 <= elapsed < wait_limit + 1
    assert names == []
    assert sockets == []


@pytest.mark.parametrize(("url", "category"), [
    ("http://statistics.example.org/v1/archive.csv", "historical_archive"),
    ("https://statistics.example.org:8443/v1/archive.csv", "historical_archive"),
    ("https://10.1.1.1/v1/archive.csv", "internal_snapshot"),
    ("https://[fc00::1]/v1/archive.csv", "internal_snapshot"),
    ("https://reports.internal/current.csv", "internal_snapshot"),
    ("https://statistics.example.org/v1/archive.csv?api_key=placeholder", "external_api_credentials"),
    ("https://statistics.example.org/login", "external_api_credentials"),
    ("https://statistics.example.org/stream", "realtime_stream"),
])
def test_public_url_preflight_requires_public_credential_free_https(url, category):
    with pytest.raises(transport.PublicHTTPError) as failure:
        transport.check_public_url(url)
    assert failure.value.data_category == category


@pytest.mark.parametrize(("response", "category"), [
    (b"HTTP/1.1 302 Found\r\nLocation: https://statistics.example.org/login\r\n\r\n",
     "external_api_credentials"),
    (b"HTTP/1.1 302 Found\r\nLocation: https://statistics.example.org/other.csv\r\n\r\n",
     "historical_archive"),
    (b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n", "realtime_stream"),
    (b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\n", "historical_archive"),
    (b"HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n12345", "historical_archive"),
])
def test_public_transport_never_follows_redirects_or_reads_oversize_body(monkeypatch, response, category):
    sockets, names, _ = _fake_request(monkeypatch, response)
    with pytest.raises(transport.PublicHTTPError) as failure:
        transport.fetch_pinned_https(URL, max_bytes=4)
    assert failure.value.data_category == category
    assert names == ["statistics.example.org."]
    assert len(sockets) == 1
