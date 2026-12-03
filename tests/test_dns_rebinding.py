"""Host/Origin allowlisting for a loopback-bound network server.

The behavioural check (a rebinding Host header gets 421 from a real server)
is in tests/test_shared_server_e2e.py; this pins the configuration.
"""
from __future__ import annotations

import pytest

from yantrikdb_mcp._compat import (
    MCP_MAJOR,
    build_network_app,
    is_loopback_host,
    transport_security_for,
)


@pytest.mark.parametrize("host, loopback", [
    ("127.0.0.1", True), ("127.1.2.3", True), ("::1", True), ("[::1]", True),
    ("localhost", True), ("LOCALHOST", True),
    ("0.0.0.0", False), ("::", False), ("192.168.1.10", False), ("example.com", False),
])
def test_is_loopback_host(host, loopback):
    assert is_loopback_host(host) is loopback


def test_loopback_bind_enables_protection(monkeypatch):
    monkeypatch.delenv("YANTRIKDB_ALLOWED_HOSTS", raising=False)
    s = transport_security_for("127.0.0.1")
    assert s.enable_dns_rebinding_protection is True
    for h in ("127.0.0.1:*", "localhost:*", "[::1]:*"):
        assert h in s.allowed_hosts
    assert "*" not in s.allowed_hosts
    assert "http://127.0.0.1:*" in s.allowed_origins
    assert "http://localhost:*" in s.allowed_origins


def test_extra_allowed_hosts_from_env(monkeypatch):
    monkeypatch.setenv("YANTRIKDB_ALLOWED_HOSTS", " mybox.local , other:9000,[fe80::1]")
    s = transport_security_for("localhost")
    assert {"mybox.local", "mybox.local:*", "other:9000", "[fe80::1]:*"} <= set(s.allowed_hosts)
    assert "other:9000:*" not in s.allowed_hosts
    assert "http://mybox.local:*" in s.allowed_origins


def test_non_loopback_stays_permissive(monkeypatch):
    monkeypatch.setenv("YANTRIKDB_ALLOWED_HOSTS", "x")
    s = transport_security_for("0.0.0.0")
    assert s.enable_dns_rebinding_protection is False
    assert s.allowed_hosts == ["*"] and s.allowed_origins == ["*"]


@pytest.mark.skipif(MCP_MAJOR != 1, reason="1.x attaches security to server.settings")
def test_1x_build_attaches_loopback_security():
    from yantrikdb_mcp.server import mcp

    build_network_app(mcp, "streamable-http", "127.0.0.1", 8420)
    assert mcp.settings.transport_security.enable_dns_rebinding_protection is True
    build_network_app(mcp, "streamable-http", "0.0.0.0", 8420)
    assert mcp.settings.transport_security.enable_dns_rebinding_protection is False


@pytest.mark.parametrize("transport", ["sse", "streamable-http"])
def test_loopback_app_builds(transport):
    from yantrikdb_mcp.server import mcp

    assert callable(build_network_app(mcp, transport, "127.0.0.1", 8420))
