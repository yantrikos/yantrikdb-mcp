"""`yantrikdb-mcp service` with an injected runner and prober in a fake home.

Nothing here registers a real systemd unit, launchd job or scheduled task:
every OS command goes to FakeRunner, and the health probe is a stub. The
real-server checks live in tests/test_shared_server_e2e.py.
"""
from __future__ import annotations

import os
import plistlib
import stat
import sys

import pytest
from conftest import FakeRunner

from yantrikdb_mcp import service, setup_common
from yantrikdb_mcp.service import Probe, parse_initialize_response
from yantrikdb_mcp.setup_common import RunResult

PORT = 18420


def healthy(port, key):
    return Probe(True, 200, "yantrikdb", "9.9.9")


def down(port, key):
    return Probe(False, None, error="not reachable")


def do_install(kind, runner, capsys, **kw):
    kw.setdefault("prober", healthy)
    kw.setdefault("in_use", lambda port: False)
    code = service.install(PORT, runner=runner, kind=kind, health_timeout=0, **kw)
    out = capsys.readouterr()
    return code, out.out + out.err


def all_text(home):
    return "\n".join(
        p.read_text(errors="replace") for p in home.rglob("*")
        if p.is_file() and p.name != "api-key"
    )


# ── key file ───────────────────────────────────────────────────────────


def test_install_creates_key_file_owner_only_and_never_prints_it(fake_home, runner, capsys):
    code, out = do_install("linux", runner, capsys)
    assert code == 0, out
    path = setup_common.key_file_path()
    key = setup_common.read_key(path)
    assert len(key) >= 40
    assert key not in out
    assert key not in all_text(fake_home), "the key must live only in the key file"
    if os.name == "nt":
        user = os.environ.get("USERNAME")
        assert ["icacls", str(path), "/inheritance:r", "/grant:r", f"{user}:F"] in runner.calls
    else:
        assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_existing_key_is_reused(fake_home, key_file, runner, capsys):
    do_install("linux", runner, capsys)
    assert setup_common.read_key(setup_common.key_file_path()) == key_file


def test_empty_key_file_is_an_error_not_a_silent_regen(fake_home, runner):
    path = setup_common.key_file_path()
    path.parent.mkdir(parents=True)
    path.write_text("  \n")
    with pytest.raises(setup_common.KeyFileError):
        service.install(PORT, runner=runner, kind="linux", prober=healthy,
                        in_use=lambda p: False, health_timeout=0)


# ── per-OS rendering and commands ──────────────────────────────────────


def test_linux_unit_and_commands(fake_home, runner, capsys, monkeypatch):
    monkeypatch.setenv("YANTRIKDB_DB_PATH", "/data/my memory.db")
    monkeypatch.setenv("YANTRIKDB_API_KEY", "must-not-leak")
    code, out = do_install("linux", runner, capsys)
    assert code == 0, out
    unit = (fake_home / ".config/systemd/user/yantrikdb-mcp.service").read_text()
    assert f"--transport streamable-http --host 127.0.0.1 --port {PORT}" in unit
    assert "-m yantrikdb_mcp" in unit
    assert "Environment=" + service._systemd_quote(
        f"YANTRIKDB_API_KEY_FILE={setup_common.key_file_path()}") in unit
    assert "YANTRIKDB_STATELESS_HTTP=1" in unit
    assert '"YANTRIKDB_DB_PATH=/data/my memory.db"' in unit
    assert "must-not-leak" not in unit and "YANTRIKDB_API_KEY=" not in unit
    assert runner.calls[-2:] == [
        ["systemctl", "--user", "daemon-reload"],
        ["systemctl", "--user", "enable", "--now", "yantrikdb-mcp"],
    ]
    assert "enable-linger" in out

    runner.calls.clear()
    code, _ = do_install("linux", runner, capsys)
    assert code == 0
    assert runner.calls[-1] == ["systemctl", "--user", "restart", "yantrikdb-mcp"], \
        "re-install must restart to pick up the rewritten unit"


def test_macos_plist_and_commands(fake_home, runner, capsys):
    code, out = do_install("macos", runner, capsys)
    assert code == 0, out
    path = fake_home / "Library/LaunchAgents/com.yantrikdb.mcp.plist"
    plist = plistlib.loads(path.read_bytes())
    assert plist["Label"] == "com.yantrikdb.mcp"
    assert plist["RunAtLoad"] is True and plist["KeepAlive"] is True
    assert plist["ProgramArguments"][1:] == [
        "-m", "yantrikdb_mcp", "--transport", "streamable-http",
        "--host", "127.0.0.1", "--port", str(PORT)]
    assert plist["EnvironmentVariables"]["YANTRIKDB_STATELESS_HTTP"] == "1"
    assert plist["StandardErrorPath"].startswith(str(fake_home / ".yantrikdb"))
    bootstrap = [c for c in runner.calls if c[:2] == ["launchctl", "bootstrap"]]
    assert bootstrap and bootstrap[0][2].startswith("gui/") and bootstrap[0][3] == str(path)


def test_windows_launcher_and_task(fake_home, runner, capsys):
    code, out = do_install("windows", runner, capsys)
    assert code == 0, out
    launcher = fake_home / ".yantrikdb" / "run-mcp-server.cmd"
    raw = launcher.read_bytes()
    assert raw.count(b"\n") == raw.count(b"\r\n"), "cmd files want CRLF"
    text = raw.decode()
    assert f'set "YANTRIKDB_API_KEY_FILE={setup_common.key_file_path()}"' in text
    assert 'set "YANTRIKDB_STATELESS_HTTP=1"' in text
    assert 'start "" /B' in text and "mcp-server.log" in text
    assert f"--port {PORT}" in text
    create = ["schtasks", "/Create", "/SC", "ONLOGON", "/TN", "YantrikDB-MCP",
              "/TR", service._schtasks_tr(launcher), "/F"]
    assert create in runner.calls
    assert ["schtasks", "/Run", "/TN", "YantrikDB-MCP"] in runner.calls
    assert runner.spawned == []


def test_windows_falls_back_to_startup_folder(fake_home, capsys):
    def handler(argv):
        if argv[:2] == ["schtasks", "/Create"]:
            return RunResult(1, "", "ERROR: Access is denied.")
        return RunResult(0, "", "")

    r = FakeRunner(handler=handler)
    code, out = do_install("windows", r, capsys)
    assert code == 0, out
    startup = (fake_home / "AppData/Roaming/Microsoft/Windows/Start Menu/Programs/Startup"
               / "yantrikdb-mcp.cmd")
    assert "run-mcp-server.cmd" in startup.read_text()
    assert r.spawned == [["cmd", "/c", str(fake_home / ".yantrikdb" / "run-mcp-server.cmd")]]
    assert not any(c[:2] == ["schtasks", "/Run"] for c in r.calls)


def test_systemd_quoting():
    unit = service.render_systemd_unit(["/opt/my py/python", "-m", "x"], {"A": "50%"})
    assert 'ExecStart="/opt/my py/python" -m x' in unit
    assert "Environment=A=50%%" in unit


# ── dry run / refusal / failure ────────────────────────────────────────


@pytest.mark.parametrize("kind", ["linux", "macos", "windows"])
def test_dry_run_changes_nothing(fake_home, runner, capsys, kind):
    code, out = do_install(kind, runner, capsys, dry_run=True)
    assert code == 0, out
    assert runner.calls == [] and runner.spawned == []
    assert list(fake_home.rglob("*")) == []
    assert "Dry run" in out and "would be created" in out


def test_dry_run_with_existing_key_redacts(fake_home, key_file, runner, capsys):
    code, out = do_install("linux", runner, capsys, dry_run=True)
    assert code == 0 and key_file not in out
    assert not (fake_home / ".config").exists()


def test_refuses_when_port_is_taken_by_something_else(fake_home, runner, capsys):
    code, out = do_install("linux", runner, capsys, in_use=lambda p: True,
                           prober=lambda p, k: Probe(False, 404, error="HTTP 404"))
    assert code == 1 and "already in use" in out
    assert runner.calls == [] or all(c[0] == "icacls" for c in runner.calls)
    assert not (fake_home / ".config").exists()


def test_updates_in_place_when_our_server_holds_the_port(fake_home, runner, capsys):
    code, out = do_install("linux", runner, capsys, in_use=lambda p: True)
    assert code == 0, out
    assert "updating in place" in out


def test_unhealthy_after_start_is_an_error(fake_home, runner, capsys):
    code, out = do_install("linux", runner, capsys, prober=down)
    assert code == 1 and "journalctl" in out


def test_failed_systemctl_is_reported(fake_home, capsys):
    r = FakeRunner(handler=lambda argv: RunResult(
        1 if "enable" in argv else 0, "", "Failed to connect to bus"))
    code, out = do_install("linux", r, capsys)
    assert code == 1 and "Failed to connect to bus" in out


# ── uninstall / status ─────────────────────────────────────────────────


@pytest.mark.parametrize("kind", ["linux", "macos"])
def test_uninstall_keeps_key_and_database(fake_home, runner, capsys, kind):
    do_install(kind, runner, capsys)
    db = fake_home / ".yantrikdb" / "memory.db"
    db.write_bytes(b"db")
    runner.calls.clear()
    code = service.uninstall(port=PORT, runner=runner, kind=kind)
    out = capsys.readouterr().out
    assert code == 0
    assert db.exists() and setup_common.key_file_path().exists()
    assert not (fake_home / ".config/systemd/user/yantrikdb-mcp.service").exists()
    assert not (fake_home / "Library/LaunchAgents/com.yantrikdb.mcp.plist").exists()
    assert "--purge-key" in out
    if kind == "linux":
        assert ["systemctl", "--user", "disable", "--now", "yantrikdb-mcp"] in runner.calls
    else:
        assert any(c[:2] == ["launchctl", "bootout"] for c in runner.calls)

    service.uninstall(port=PORT, runner=runner, kind=kind, purge_key=True)
    assert not setup_common.key_file_path().exists() and db.exists()


def test_uninstall_windows_removes_task_and_launcher(fake_home, runner, capsys, monkeypatch):
    monkeypatch.setattr(service, "port_in_use", lambda port: False)
    do_install("windows", runner, capsys)
    runner.calls.clear()
    service.uninstall(port=PORT, runner=runner, kind="windows")
    assert ["schtasks", "/Delete", "/TN", "YantrikDB-MCP", "/F"] in runner.calls
    assert not (fake_home / ".yantrikdb" / "run-mcp-server.cmd").exists()


def test_status_reports_registration_and_health(fake_home, key_file, capsys):
    r = FakeRunner(handler=lambda argv: RunResult(0, "", ""))
    code = service.status(PORT, runner=r, kind="linux", prober=healthy)
    out = capsys.readouterr().out
    assert code == 0
    assert "enabled, active" in out and "yantrikdb 9.9.9" in out
    assert key_file not in out

    r = FakeRunner(handler=lambda argv: RunResult(1, "", ""))
    code = service.status(PORT, runner=r, kind="windows", prober=down)
    out = capsys.readouterr().out
    assert code == 1 and "not registered" in out and "not reachable" in out


# ── initialize response parsing ────────────────────────────────────────

INIT = '{"jsonrpc":"2.0","id":1,"result":{"serverInfo":{"name":"yantrikdb","version":"1.2"}}}'


def test_parse_json_response():
    msg = parse_initialize_response(INIT, "application/json")
    assert msg["result"]["serverInfo"]["name"] == "yantrikdb"


@pytest.mark.parametrize("body", [
    f"event: message\ndata: {INIT}\n\n",
    f"event: message\r\ndata: {INIT}\r\n\r\n",
    f": ping\n\nevent: message\nid: 7\ndata: {INIT}\n\n",
])
def test_parse_sse_framed_response(body):
    msg = parse_initialize_response(body, "text/event-stream")
    assert msg["result"]["serverInfo"]["version"] == "1.2"


def test_parse_sse_without_response_raises():
    with pytest.raises(ValueError):
        parse_initialize_response(": ping\n\n", "text/event-stream")


def test_service_uses_this_interpreter():
    assert service.server_argv(1)[0] == sys.executable
