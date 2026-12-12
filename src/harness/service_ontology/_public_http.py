"""Bounded HTTPS transport for unauthenticated public data."""

import http.client
import io
import ipaddress
import re
import socket
import ssl
import time
from dataclasses import dataclass
from queue import Empty, Queue
from threading import BoundedSemaphore, Thread
from urllib.parse import parse_qsl, unquote, urlsplit


MAX_PUBLIC_BYTES = 4 * 1024 * 1024
_DNS_WORKERS = BoundedSemaphore(8)
_HOST_LABEL = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", re.I)
_INTERNAL_TLDS = {"internal", "intranet", "local", "localdomain", "localhost", "lan", "corp", "home", "onion"}
_AUTH_PATHS = {"login", "signin", "sign-in", "auth", "oauth", "oauth2", "sso", "authenticate"}
_STREAM_PATHS = {"stream", "streams", "websocket", "websockets", "sse", "subscribe"}
_CREDENTIAL_PARAMS = {
    "key", "apikey", "appkey", "subscriptionkey", "accesstoken", "refreshtoken", "idtoken", "token",
    "auth", "authorization", "secret", "clientsecret", "password", "passwd", "username", "session",
    "sessionid", "signature", "sig", "xamzsignature", "xamzcredential", "xamzsecuritytoken", "sas",
}
_STREAM_TYPES = {"text/event-stream", "application/x-ndjson", "application/stream+json", "multipart/x-mixed-replace"}
_IPV6_TRANSITION = tuple(map(ipaddress.ip_network, (
    "64:ff9b::/96", "64:ff9b:1::/48", "2001::/32", "2002::/16", "::ffff:0:0:0/96",
)))


class PublicHTTPError(ValueError):
    def __init__(self, message, *, status_code=None, retry_after=None, data_category=None):
        super().__init__(message)
        self.status_code = status_code
        self.retry_after = retry_after
        self.data_category = data_category or (
            "external_api_credentials" if status_code in (401, 403) else "historical_archive"
        )


@dataclass(frozen=True)
class PublicTarget:
    host: str
    authority: str
    path: str


def _address(value):
    try:
        return ipaddress.ip_address(value)
    except ValueError:
        return None


def _is_public(address):
    if isinstance(address, ipaddress.IPv6Address) and (
        address.scope_id is not None or address.ipv4_mapped is not None or address.is_site_local
        or any(address in network for network in _IPV6_TRANSITION)
    ):
        return False
    return address.is_global and not (
        address.is_multicast or address.is_reserved or address.is_loopback
        or address.is_link_local or address.is_unspecified
    )


def _segments(path):
    return {segment.casefold() for segment in unquote(path).split("/") if segment}


def check_public_url(url):
    """Check the URL without a network call, including on the injected-fetch path."""
    if (not isinstance(url, str) or not 0 < len(url) <= 4096 or not url.isascii()
            or any(not 32 < ord(char) < 127 for char in url) or any(char in url for char in "\\#")):
        raise PublicHTTPError("The public source needs a valid HTTPS URL on port 443.")
    try:
        parsed = urlsplit(url)
        host = parsed.hostname
        port = parsed.port
    except (TypeError, ValueError) as error:
        raise PublicHTTPError("The public source needs a valid HTTPS URL.") from error
    if parsed.username is not None or parsed.password is not None:
        raise PublicHTTPError("The source URL contains credentials. Supply a URL without secrets.",
                              data_category="external_api_credentials")
    if parsed.scheme in {"ws", "wss"} or _segments(parsed.path) & _STREAM_PATHS:
        raise PublicHTTPError("The source requires a live stream connection.", data_category="realtime_stream")
    if _segments(parsed.path) & _AUTH_PATHS:
        raise PublicHTTPError("The source points to a login or authentication endpoint.",
                              data_category="external_api_credentials")
    if (parsed.scheme != "https" or not host or port not in (None, 443)
            or "%" in parsed.netloc or host.endswith(".")):
        raise PublicHTTPError("The public source needs a valid HTTPS URL on port 443.")
    try:
        query = parse_qsl(parsed.query, keep_blank_values=True, max_num_fields=64)
    except ValueError as error:
        raise PublicHTTPError("The public source URL exceeds the query limit.") from error
    if any(re.sub(r"[^a-z0-9]", "", key.casefold()) in _CREDENTIAL_PARAMS for key, _ in query):
        raise PublicHTTPError("The source URL contains a credential parameter. Supply a URL without secrets.",
                              data_category="external_api_credentials")
    if any(key.casefold() in {"stream", "subscribe"} and value.casefold() in {"1", "true", "yes"}
           for key, value in query):
        raise PublicHTTPError("The source requires a live stream connection.", data_category="realtime_stream")
    address = _address(host)
    if address is not None:
        if not _is_public(address):
            raise PublicHTTPError("The source address is outside the public internet.", data_category="internal_snapshot")
        authority = f"[{host}]" if address.version == 6 else host
    else:
        labels = host.split(".")
        if len(labels) < 2 or labels[-1] in _INTERNAL_TLDS:
            raise PublicHTTPError("The source host is outside the public internet.", data_category="internal_snapshot")
        if len(host) > 253 or any(not _HOST_LABEL.fullmatch(label) for label in labels):
            raise PublicHTTPError("The public source hostname is invalid.")
        authority = host
    if parsed.netloc.casefold() not in {authority, f"{authority}:443"}:
        raise PublicHTTPError("The public source authority is invalid.")
    path = parsed.path or "/"
    if path.startswith("//"):
        raise PublicHTTPError("The public source URL requires a single origin path.")
    return PublicTarget(host, authority, path + (f"?{parsed.query}" if parsed.query else ""))


def _remaining(deadline):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("Public HTTPS deadline exceeded")
    return remaining


def _resolve_public(target, deadline):
    workers = _DNS_WORKERS
    if not workers.acquire(timeout=min(2, _remaining(deadline))):
        raise PublicHTTPError("Public DNS is busy. Retry the source later.")
    result = Queue(maxsize=1)

    def lookup():
        try:
            host = target.host if _address(target.host) is not None else f"{target.host}."
            result.put(socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM, proto=socket.IPPROTO_TCP))
        except OSError as error:
            result.put(error)
        finally:
            workers.release()

    worker = Thread(target=lookup, daemon=True)
    try:
        worker.start()
    except RuntimeError:
        workers.release()
        raise
    try:
        addresses = result.get(timeout=_remaining(deadline))
    except Empty as error:
        raise TimeoutError("Public DNS deadline exceeded") from error
    if isinstance(addresses, OSError):
        raise addresses
    if not addresses:
        raise PublicHTTPError("Public DNS returned no source addresses.")
    endpoints = []
    for family, socktype, protocol, _, sockaddr in addresses:
        address = _address(sockaddr[0])
        if (family not in (socket.AF_INET, socket.AF_INET6) or address is None or not _is_public(address)
                or sockaddr[1] != 443 or (family == socket.AF_INET6 and sockaddr[3] != 0)):
            raise PublicHTTPError("Source DNS includes an address outside the public internet.",
                                  data_category="internal_snapshot")
        endpoint = (family, socktype, protocol, sockaddr)
        if endpoint not in endpoints:
            endpoints.append(endpoint)
    return endpoints


class _DeadlineReader(io.RawIOBase):
    def __init__(self, connection, deadline):
        self.connection = connection
        self.deadline = deadline
        self.reader = connection.makefile("rb", buffering=0)

    def readable(self):
        return True

    def readinto(self, data):
        self.connection.settimeout(_remaining(self.deadline))
        return self.reader.readinto(data)

    def close(self):
        self.reader.close()
        super().close()


class _DeadlineSocket:
    def __init__(self, connection, deadline):
        self.connection = connection
        self.deadline = deadline

    def makefile(self, _mode):
        return io.BufferedReader(_DeadlineReader(self.connection, self.deadline))

    def sendall(self, data):
        self.connection.settimeout(_remaining(self.deadline))
        self.connection.sendall(data)

    def close(self):
        self.connection.close()


def _connect_public(target, endpoints, deadline):
    context = ssl.create_default_context()
    last_error = None
    for family, socktype, protocol, sockaddr in endpoints:
        remaining = _remaining(deadline)
        transport = socket.socket(family, socktype, protocol)
        try:
            transport.settimeout(remaining)
            transport.connect(sockaddr)
            transport.settimeout(_remaining(deadline))
            connection = context.wrap_socket(transport, server_hostname=target.host)
            return _DeadlineSocket(connection, deadline)
        except OSError as error:
            last_error = error
            transport.close()
    raise last_error


def _response_body(response, deadline, max_bytes):
    if 300 <= response.status <= 399 and _segments(urlsplit(response.headers.get("Location", "")).path) & _AUTH_PATHS:
        raise PublicHTTPError("The source redirects to a login endpoint.", status_code=response.status,
                              data_category="external_api_credentials")
    if response.status != 200:
        raise PublicHTTPError(f"Public source returned HTTP {response.status}.", status_code=response.status,
                              retry_after=response.headers.get("Retry-After"))
    if response.headers.get_content_type() in _STREAM_TYPES:
        raise PublicHTTPError("The source returned a live response stream.", data_category="realtime_stream")
    if response.headers.get("Content-Encoding", "identity").casefold() != "identity":
        raise PublicHTTPError("The public response uses an unsupported content encoding.")
    length = response.headers.get("Content-Length")
    advertised = None if length is None else int(length)
    if advertised is not None and not 0 <= advertised <= max_bytes:
        raise PublicHTTPError("The public response exceeds its byte limit.")
    body = bytearray()
    while True:
        _remaining(deadline)
        chunk = response.read1(min(65_536, max_bytes + 1 - len(body)))
        if not chunk:
            if advertised is not None and advertised != len(body):
                raise PublicHTTPError("The public response is incomplete.")
            return bytes(body)
        body.extend(chunk)
        if len(body) > max_bytes:
            raise PublicHTTPError("The public response exceeds its byte limit.")


def fetch_pinned_https(url, *, post_data=None, timeout=15, max_bytes=MAX_PUBLIC_BYTES):
    """Resolve once and connect only to checked IPs, retaining the original TLS hostname."""
    target = check_public_url(url)
    deadline = time.monotonic() + timeout
    client = http.client.HTTPConnection(target.host)
    headers = {"Host": target.authority, "User-Agent": "OntologyEnrichment/1.0", "Accept-Encoding": "identity",
               "Connection": "close"}
    if post_data is not None:
        headers["Content-Type"] = "application/json"
    try:
        endpoints = _resolve_public(target, deadline)
        client.sock = _connect_public(target, endpoints, deadline)
        client.request("GET" if post_data is None else "POST", target.path, body=post_data, headers=headers)
        with client.getresponse() as response:
            return _response_body(response, deadline, max_bytes)
    except PublicHTTPError:
        raise
    except (http.client.HTTPException, OSError, ValueError) as error:
        raise PublicHTTPError(f"Public HTTPS fetch failed ({type(error).__name__}).") from error
    finally:
        client.close()
