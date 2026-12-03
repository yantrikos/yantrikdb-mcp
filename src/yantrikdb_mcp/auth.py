"""Bearer token authentication middleware for YantrikDB MCP network transports."""

import hmac
import json


class BearerTokenMiddleware:
    """Pure ASGI middleware for bearer token auth.

    Uses raw ASGI instead of BaseHTTPMiddleware to avoid issues with
    SSE streaming (long-lived connections that BaseHTTPMiddleware can't handle).

    Usage:
        YANTRIKDB_API_KEY=mysecret yantrikdb-mcp --transport sse

    Client connects with:
        Authorization: Bearer mysecret
    """

    def __init__(self, app, api_key: str):
        self.app = app
        self._api_key = api_key

    async def __call__(self, scope, receive, send):
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return

        # Extract bearer token from headers
        headers = dict(scope.get("headers", []))
        auth_header = headers.get(b"authorization", b"").decode()

        token = auth_header[7:] if auth_header.startswith("Bearer ") else ""

        if not hmac.compare_digest(token, self._api_key):
            body = json.dumps({"error": "Invalid or missing bearer token"}).encode()
            await send({
                "type": "http.response.start",
                "status": 401,
                "headers": [
                    [b"content-type", b"application/json"],
                    [b"www-authenticate", b"Bearer"],
                    [b"content-length", str(len(body)).encode()],
                ],
            })
            await send({
                "type": "http.response.body",
                "body": body,
            })
            return

        await self.app(scope, receive, send)


class ApiKeyConfigError(RuntimeError):
    """YANTRIKDB_API_KEY / YANTRIKDB_API_KEY_FILE are unusable together."""


def resolve_api_key(environ=None) -> str | None:
    """The bearer key a network server should require, or None.

    Sources:
      YANTRIKDB_API_KEY       the key itself (original interface)
      YANTRIKDB_API_KEY_FILE  a file holding the key (what `service install`
                              uses, so the key never sits in a unit file,
                              plist or scheduled-task definition)

    When both are set they must agree. Silently preferring one would leave an
    operator who rotated the other believing the old key was revoked.
    """
    import os
    from pathlib import Path

    from .setup_common import KeyFileError, read_key

    environ = os.environ if environ is None else environ
    key = (environ.get("YANTRIKDB_API_KEY") or "").strip() or None
    key_file = (environ.get("YANTRIKDB_API_KEY_FILE") or "").strip() or None
    if not key_file:
        return key
    try:
        file_key = read_key(Path(key_file).expanduser())
    except KeyFileError as exc:
        raise ApiKeyConfigError(f"YANTRIKDB_API_KEY_FILE: {exc}") from None
    if key is not None and not hmac.compare_digest(key, file_key):
        raise ApiKeyConfigError(
            "YANTRIKDB_API_KEY and YANTRIKDB_API_KEY_FILE are both set and differ. "
            "Unset one of them (the service uses YANTRIKDB_API_KEY_FILE)."
        )
    return file_key
