"""Tiny stdlib HTTP JSON client (no requests dependency) with typed errors."""
from __future__ import annotations

import json
import socket
import urllib.error
import urllib.request

from agsim.control.llm.types import BackendError


def http_json(url: str, payload: dict | None = None, timeout: float = 60.0,
              headers: dict | None = None) -> dict:
    """POST ``payload`` (or GET when None) and decode a JSON reply.

    Raises BackendError(kind=) 'connection' (refused / DNS), 'timeout',
    'api_status' (HTTP >= 400, ``status`` set, body excerpt in message),
    'bad_response' (non-JSON body)."""
    data = None if payload is None else json.dumps(payload).encode()
    h = {"Content-Type": "application/json", "Accept": "application/json"}
    h.update(headers or {})
    req = urllib.request.Request(url, data=data, headers=h, method="GET" if data is None else "POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            body = r.read()
    except urllib.error.HTTPError as e:
        excerpt = e.read()[:300].decode(errors="replace") if hasattr(e, "read") else ""
        raise BackendError(f"HTTP {e.code} from {url}: {excerpt}", "api_status", e.code) from e
    except (socket.timeout, TimeoutError) as e:
        raise BackendError(f"timeout after {timeout}s calling {url}", "timeout") from e
    except urllib.error.URLError as e:
        if isinstance(e.reason, (socket.timeout, TimeoutError)):
            raise BackendError(f"timeout after {timeout}s calling {url}", "timeout") from e
        raise BackendError(f"cannot connect to {url}: {e.reason}", "connection") from e
    except (ConnectionError, OSError) as e:
        raise BackendError(f"cannot connect to {url}: {e}", "connection") from e
    try:
        return json.loads(body.decode() or "{}")
    except ValueError as e:
        raise BackendError(f"non-JSON reply from {url}: {body[:200]!r}", "bad_response") from e
