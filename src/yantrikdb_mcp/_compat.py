"""MCP SDK compatibility layer — supports both the 1.x and 2.x SDK lines.

WHY THIS EXISTS
---------------
mcp 2.0.0 removed `mcp.server.fastmcp` (2.1.x ships it again alongside the
canonical `mcp.server.mcpserver`, so its presence is no longer a line
discriminator — the shim imports the canonical 2.x names first). Every symbol this package imports at
module scope moved, so `import yantrikdb_mcp` raised ModuleNotFoundError on
the new SDK — and because the dependency was pinned `>=1.2.0` with no
ceiling, already-published releases silently re-shipped themselves broken the
day 2.0.0 landed (see tests/test_dependency_pins.py).

The migration turned out to be a SYMBOL-LOCATION change, not a semantic one.
Verified empirically against mcp 2.0.0 before this module was written:

  - `MCPServer(name, instructions=..., lifespan=...)` accepts the same
    arguments we pass to `FastMCP`
  - `@server.tool(annotations=ToolAnnotations(...))` keeps the same shape,
    and the annotations survive to the wire in tools/list
  - a `lifespan` async-context-manager yielding a dict is still reachable as
    `ctx.request_context.lifespan_context`
  - `ToolError` still renders as `isError: true` on the result envelope
  - `mcp.types.ToolAnnotations` did not move at all
  - `.run(transport="stdio"|"sse"|"streamable-http")` is unchanged

Because the semantics match, ONE codebase can serve both lines: this module
resolves the symbols and the rest of the package imports them from here.
Nothing else in the package may import from `mcp.server.*` directly — the
dependency-pin suite asserts that, so a future contributor can't reintroduce
a version-specific import path that only fails on the other line.

WHICH LINE AM I ON?
-------------------
`MCP_MAJOR` is 1 or 2, resolved by probing the import, never by parsing a
version string. That is the same discipline the engine contract suites use:
two builds can report the same version and behave differently, so the probe
is the truth and the version is a backstop.
"""
from __future__ import annotations

import os

# ToolAnnotations lives in mcp.types on BOTH lines — no shim needed, but it's
# re-exported here so callers have exactly one import site for MCP symbols.
from mcp.types import ToolAnnotations

try:
    # ── mcp 2.x ──
    from mcp.server import MCPServer as _ServerClass
    from mcp.server.mcpserver import Context
    from mcp.server.mcpserver.exceptions import ToolError

    MCP_MAJOR = 2
except ImportError:  # pragma: no cover - exercised on the 1.x CI leg
    # ── mcp 1.x ──
    # FastMCP is the 1.x name for the same object; alias it so the rest of
    # the package speaks one vocabulary regardless of the installed line.
    from mcp.server.fastmcp import Context, FastMCP as _ServerClass
    from mcp.server.fastmcp.exceptions import ToolError

    MCP_MAJOR = 1

# The canonical name used throughout this package. On 1.x this IS FastMCP;
# on 2.x it IS MCPServer. Callers must not care which.
MCPServer = _ServerClass

__all__ = [
    "MCPServer",
    "Context",
    "ToolError",
    "ToolAnnotations",
    "MCP_MAJOR",
    "build_network_app",
    "is_loopback_host",
    "sdk_line",
    "transport_security_for",
]


def sdk_line() -> str:
    """Human-readable SDK line, for --help / diagnostics."""
    return f"mcp {MCP_MAJOR}.x"


LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "[::1]")


def is_loopback_host(host: str) -> bool:
    """True for 127.0.0.0/8, ::1 and `localhost` (the bind address forms)."""
    import ipaddress

    h = (host or "").strip().lower()
    if h == "localhost":
        return True
    try:
        return ipaddress.ip_address(h.strip("[]")).is_loopback
    except ValueError:
        return False


def transport_security_for(host: str):
    """Host/Origin checks for a server bound to `host`.

    Non-loopback binds stay deliberately permissive, as before: such a server
    is reached over a LAN/tunnel under names we cannot predict and is fronted
    by bearer-token auth (auth.BearerTokenMiddleware), not by allowlists.

    A LOOPBACK bind is the shared local server (`yantrikdb-mcp service
    install`). Only processes on this machine can reach it, but a web page in
    the user's browser can try: via DNS rebinding (attacker hostname resolving
    to 127.0.0.1, so the Host header names the attacker) or a plain
    cross-origin request (Host is 127.0.0.1, Origin is the page). The bearer
    key already blocks both; the allowlist is defence in depth so a leaked or
    absent key is not the only control. Allowed: the loopback names on any
    port, plus anything in YANTRIKDB_ALLOWED_HOSTS (comma-separated
    `host:port` / `host:*` entries; each also admits the matching http(s)
    Origin). Requests without an Origin header (every MCP client that is not
    a browser) are unaffected.
    """
    from mcp.server.transport_security import TransportSecuritySettings

    if not is_loopback_host(host):
        return TransportSecuritySettings(
            enable_dns_rebinding_protection=False,
            allowed_hosts=["*"],
            allowed_origins=["*"],
        )
    extra = [
        h.strip()
        for h in os.environ.get("YANTRIKDB_ALLOWED_HOSTS", "").split(",")
        if h.strip()
    ]
    hosts: list[str] = []
    for name in (*LOOPBACK_HOSTS, *extra):
        has_port = ("]:" in name) if name.startswith("[") else (":" in name)
        for entry in (name, name if has_port else f"{name}:*"):
            if entry not in hosts:
                hosts.append(entry)
    origins = [f"{scheme}://{h}" for h in hosts for scheme in ("http", "https")]
    return TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=hosts,
        allowed_origins=origins,
    )


def build_network_app(server, transport: str, host: str, port: int):
    """Build the ASGI app for `sse` / `streamable-http` on either SDK line.

    THE SECOND REAL DIVERGENCE between the majors, and the one that actually
    bites deployments rather than tests:

      1.x  configuration is MUTABLE STATE on the server —
             server.settings.host = ...
             server.settings.transport_security.allowed_hosts = [...]
           then `server.sse_app()` reads it back.

      2.x  `Settings` has NO host/port/transport_security fields at all;
           assigning one raises `ValueError: "Settings" object has no field
           "host"`. Host and security are ARGUMENTS to the app factory:
             server.sse_app(host=..., transport_security=...)

    So the 1.x code path doesn't merely misconfigure on 2.x — it raises, and
    the server never starts. That is invisible to a stdio test suite, which is
    exactly how it shipped in v0.12.0: every e2e case drives stdio, while the
    deployed SSE servers take this path. Fixed in v0.12.1, with
    `tests/test_network_transport_compat.py` covering both lines.

    TransportSecuritySettings itself is identical on both majors — only the
    place you attach it moved.

    Binding note: uvicorn is what actually binds host:port (see
    `_run_network`). On 1.x the settings assignment additionally feeds the
    SDK's own URL construction, so it is still set there for fidelity.
    """
    security = transport_security_for(host)

    # STATELESS streamable-http: the only configuration that actually SURVIVES
    # a server restart.
    #
    # Both SSE and stateful streamable-http keep a session table in memory. A
    # restart empties it, the client's session id becomes unknown, and every
    # subsequent call fails — SSE with `404 Could not find session`, 2.x
    # streamable-http with `-32600 Session not found`. The server is behaving
    # correctly in both cases; the client simply has no session to resume, and
    # most clients surface that as an opaque error rather than reconnecting.
    #
    # Stateless mode removes the session entirely: every request carries its
    # own context, so there is nothing to go stale. That converts "restart the
    # client after every server upgrade" into a non-event. Opt-in because it
    # costs per-request re-initialisation and rules out server->client
    # streaming features that need a durable session.
    stateless = os.environ.get("YANTRIKDB_STATELESS_HTTP", "").strip().lower() in (
        "1", "true", "yes",
    )
    if stateless and transport != "streamable-http":
        # Honest surface: SSE has no stateless mode, so silently ignoring the
        # flag would leave the operator believing restarts are survivable.
        raise ValueError(
            "YANTRIKDB_STATELESS_HTTP requires --transport streamable-http; "
            "SSE is session-bound by design and cannot run stateless."
        )

    if MCP_MAJOR == 1:
        server.settings.host = host
        server.settings.port = port
        server.settings.transport_security = security
        if transport == "sse":
            return server.sse_app()
        # 1.x reads stateless_http off settings when the app is built.
        server.settings.stateless_http = stateless
        return server.streamable_http_app()

    # 2.x — pass configuration in rather than mutating settings.
    if transport == "sse":
        return server.sse_app(host=host, transport_security=security)
    return server.streamable_http_app(
        host=host, transport_security=security, stateless_http=stateless,
    )
