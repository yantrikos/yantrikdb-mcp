"""`yantrikdb-mcp service install|uninstall|status` — one shared local server.

WHY
---
In stdio mode every client session spawns its own server process on the same
database. Each process loads its in-memory indexes when it opens the store and
never sees writes another process makes afterwards, so per-workspace memories
silently diverge (and every process loads its own embedder). One long-running
server per user, reached by every client over HTTP, removes the problem.

WHAT INSTALL DOES
-----------------
Runs `<this python> -m yantrikdb_mcp --transport streamable-http --host
127.0.0.1 --port P` under the OS's per-user service manager with

  YANTRIKDB_API_KEY_FILE=~/.yantrikdb/api-key   (generated if missing, 0600)
  YANTRIKDB_STATELESS_HTTP=1                     (clients survive restarts)

  Linux    ~/.config/systemd/user/yantrikdb-mcp.service  (systemctl --user)
  macOS    ~/Library/LaunchAgents/com.yantrikdb.mcp.plist (launchctl bootstrap)
  Windows  ~/.yantrikdb/run-mcp-server.cmd + a logon scheduled task
           (falls back to the per-user Startup folder if schtasks refuses)

The key lives only in the key file: unit files, plists and task definitions
name the file, never the key.

All commands go through an injectable `Runner`; `--dry-run` prints the files
and commands (key redacted) and executes nothing.
"""
from __future__ import annotations

import json
import os
import plistlib
import socket
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from . import setup_common as sc

UNIT_NAME = "yantrikdb-mcp"
LAUNCHD_LABEL = "com.yantrikdb.mcp"
TASK_NAME = "YantrikDB-MCP"

# Settings the service inherits from the installing shell, so a user who runs
# on a custom database path or embedder gets the same store from the service.
# An ALLOWLIST: never copy env by prefix — YANTRIKDB_API_KEY / _TOKEN must not
# be written into a unit file.
PASSTHROUGH_ENV = (
    "YANTRIKDB_DB_PATH",
    "YANTRIKDB_EMBEDDER",
    "YANTRIKDB_EMBEDDING_MODEL",
    "YANTRIKDB_EMBEDDING_DIM",
    "YANTRIKDB_TOOL_PROFILE",
    "YANTRIKDB_MCP_UPDATES",
    "YANTRIKDB_STATE_LANE",
)

HEALTH_TIMEOUT_S = 120.0  # first start may download the default embedder


def platform_kind() -> str:
    if sys.platform == "win32":
        return "windows"
    if sys.platform == "darwin":
        return "macos"
    return "linux"


# ── Health probe (MCP initialize) ──────────────────────────────────────


@dataclass
class Probe:
    ok: bool
    status: int | None = None
    server_name: str | None = None
    server_version: str | None = None
    error: str | None = None

    @property
    def label(self) -> str:
        """`name version`, or just the name: serverInfo.version can be empty."""
        return " ".join(x for x in (self.server_name, self.server_version) if x)


def initialize_request() -> bytes:
    from . import __version__

    return json.dumps({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-03-26",
            "capabilities": {},
            "clientInfo": {"name": "yantrikdb-mcp-status", "version": __version__},
        },
    }).encode()


def parse_initialize_response(body: str, content_type: str = "") -> dict:
    """The JSON-RPC message from a JSON or SSE-framed initialize response."""
    body = body.strip()
    if "text/event-stream" in content_type or body.startswith(("event:", "data:", "id:", ":")):
        messages = []
        for event in body.replace("\r\n", "\n").split("\n\n"):
            data = "\n".join(
                ln[5:].lstrip(" ") for ln in event.split("\n") if ln.startswith("data:")
            )
            if data:
                messages.append(json.loads(data))
        for msg in messages:
            if isinstance(msg, dict) and ("result" in msg or "error" in msg):
                return msg
        raise ValueError("no JSON-RPC response in the event stream")
    return json.loads(body)


def probe(port: int, key: str | None, timeout: float = 5.0) -> Probe:
    """Authenticated MCP `initialize` against the local server.

    There is no unauthenticated health route (the bearer middleware guards
    every path), so a real handshake is the health check. It also proves the
    key works, which is what clients need.
    """
    url = sc.server_url(port)
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
    }
    if key:
        headers["Authorization"] = f"Bearer {key}"
    # Loopback only: never route the key through an HTTP(S)_PROXY.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(url, data=initialize_request(), headers=headers, method="POST")
    try:
        with opener.open(req, timeout=timeout) as resp:
            ctype = resp.headers.get("Content-Type", "")
            session = resp.headers.get("mcp-session-id")
            raw = resp.read().decode("utf-8", "replace")
            status = resp.status
    except urllib.error.HTTPError as exc:
        hint = " (API key rejected)" if exc.code == 401 else ""
        return Probe(False, exc.code, error=f"HTTP {exc.code}{hint}")
    except (urllib.error.URLError, OSError) as exc:
        reason = getattr(exc, "reason", exc)
        return Probe(False, None, error=f"not reachable ({reason})")
    if session:  # stateful server: don't leave a session behind
        try:
            end = urllib.request.Request(
                url, headers={**headers, "mcp-session-id": session}, method="DELETE")
            opener.open(end, timeout=timeout).close()
        except (urllib.error.URLError, OSError):
            pass
    try:
        msg = parse_initialize_response(raw, ctype)
    except ValueError as exc:
        return Probe(False, status, error=f"unexpected response: {exc}")
    if "error" in msg:
        return Probe(False, status, error=f"initialize failed: {msg['error']}")
    info = (msg.get("result") or {}).get("serverInfo") or {}
    return Probe(True, status, info.get("name"), info.get("version"))


def port_in_use(port: int, host: str = "127.0.0.1") -> bool:
    try:
        with socket.create_connection((host, port), timeout=0.5):
            return True
    except OSError:
        return False


# ── Rendering ──────────────────────────────────────────────────────────


def server_argv(port: int, python: str | None = None) -> list[str]:
    return [
        python or sys.executable, "-m", "yantrikdb_mcp",
        "--transport", "streamable-http", "--host", "127.0.0.1", "--port", str(port),
    ]


def service_env(key_file: Path) -> dict[str, str]:
    env = {"YANTRIKDB_API_KEY_FILE": str(key_file), "YANTRIKDB_STATELESS_HTTP": "1"}
    for name in PASSTHROUGH_ENV:
        value = sc.env(name)
        if value:
            env[name] = value
    return env


def _systemd_quote(arg: str) -> str:
    arg = arg.replace("%", "%%")
    if any(c in arg for c in " \t\"'\\;$"):
        return '"' + arg.replace("\\", "\\\\").replace('"', '\\"') + '"'
    return arg


def render_systemd_unit(argv: list[str], env: dict[str, str]) -> str:
    lines = [
        "# Managed by `yantrikdb-mcp service install`; re-running it overwrites this file.",
        "[Unit]",
        "Description=YantrikDB MCP shared local memory server",
        "After=network.target",
        "",
        "[Service]",
        "Type=simple",
        "ExecStart=" + " ".join(_systemd_quote(a) for a in argv),
    ]
    lines += [f"Environment={_systemd_quote(f'{k}={v}')}" for k, v in env.items()]
    lines += ["Restart=on-failure", "RestartSec=3", "", "[Install]", "WantedBy=default.target", ""]
    return "\n".join(lines)


def render_launchd_plist(argv: list[str], env: dict[str, str], log_dir: Path) -> str:
    plist = {
        "Label": LAUNCHD_LABEL,
        "ProgramArguments": argv,
        "EnvironmentVariables": env,
        "RunAtLoad": True,
        "KeepAlive": True,
        "StandardOutPath": str(log_dir / "mcp-server.log"),
        "StandardErrorPath": str(log_dir / "mcp-server.err.log"),
    }
    return plistlib.dumps(plist).decode("utf-8")


def _cmd_quote(arg: str) -> str:
    arg = arg.replace("%", "%%")
    return f'"{arg}"' if any(c in arg for c in ' &()^|<>,;=') or not arg else arg


def render_windows_launcher(argv: list[str], env: dict[str, str], log_path: Path) -> str:
    lines = [
        "@echo off",
        "rem Managed by `yantrikdb-mcp service install`; re-running it overwrites this file.",
    ]
    lines += [f'set "{k}={v.replace("%", "%%")}"' for k, v in env.items()]
    cmd = " ".join(_cmd_quote(a) for a in argv)
    lines.append(f'start "" /B {cmd} >> {_cmd_quote(str(log_path))} 2>&1')
    return "\r\n".join(lines) + "\r\n"


def windowless_python() -> str:
    exe = Path(sys.executable)
    pythonw = exe.with_name("pythonw.exe")
    return str(pythonw) if pythonw.exists() else str(exe)


# ── Plans ──────────────────────────────────────────────────────────────


@dataclass
class Layout:
    kind: str
    port: int
    unit: Path | None = None
    plist: Path | None = None
    launcher: Path | None = None
    startup: Path | None = None
    files: dict[Path, str] = field(default_factory=dict)


def _startup_dir() -> Path:
    appdata = sc.env("APPDATA")
    base = Path(appdata) if appdata else sc.user_home() / "AppData" / "Roaming"
    return base / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "Startup"


def layout(kind: str, port: int) -> Layout:
    home = sc.user_home()
    key_file = sc.key_file_path()
    env = service_env(key_file)
    lay = Layout(kind, port)
    if kind == "linux":
        lay.unit = home / ".config" / "systemd" / "user" / f"{UNIT_NAME}.service"
        lay.files[lay.unit] = render_systemd_unit(server_argv(port), env)
    elif kind == "macos":
        lay.plist = home / "Library" / "LaunchAgents" / f"{LAUNCHD_LABEL}.plist"
        lay.files[lay.plist] = render_launchd_plist(server_argv(port), env, sc.state_dir())
    else:
        lay.launcher = sc.state_dir() / "run-mcp-server.cmd"
        lay.startup = _startup_dir() / "yantrikdb-mcp.cmd"
        lay.files[lay.launcher] = render_windows_launcher(
            server_argv(port, windowless_python()), env, sc.state_dir() / "mcp-server.log")
    return lay


def _uid() -> int:
    return os.getuid() if hasattr(os, "getuid") else 0


def _schtasks_tr(launcher: Path) -> str:
    s = str(launcher)
    return f'"{s}"' if " " in s else s


def start_commands(lay: Layout, *, existed: bool) -> list[list[str]]:
    if lay.kind == "linux":
        cmds = [
            ["systemctl", "--user", "daemon-reload"],
            ["systemctl", "--user", "enable", "--now", UNIT_NAME],
        ]
        if existed:  # pick up the rewritten unit
            cmds.append(["systemctl", "--user", "restart", UNIT_NAME])
        return cmds
    if lay.kind == "macos":
        domain = f"gui/{_uid()}"
        return [
            ["launchctl", "bootout", f"{domain}/{LAUNCHD_LABEL}"],  # ignore failure
            ["launchctl", "bootstrap", domain, str(lay.plist)],
        ]
    return [
        ["schtasks", "/Create", "/SC", "ONLOGON", "/TN", TASK_NAME,
         "/TR", _schtasks_tr(lay.launcher), "/F"],
        ["schtasks", "/Run", "/TN", TASK_NAME],
    ]


def stop_commands(lay: Layout) -> list[list[str]]:
    if lay.kind == "linux":
        return [
            ["systemctl", "--user", "disable", "--now", UNIT_NAME],
            ["systemctl", "--user", "daemon-reload"],
        ]
    if lay.kind == "macos":
        return [["launchctl", "bootout", f"gui/{_uid()}/{LAUNCHD_LABEL}"]]
    return [
        ["schtasks", "/End", "/TN", TASK_NAME],
        ["schtasks", "/Delete", "/TN", TASK_NAME, "/F"],
    ]


# ── Windows process control ────────────────────────────────────────────
# The launcher's `start /B` detaches pythonw, so the scheduled task ends as
# soon as it has started the server and `schtasks /End` cannot stop it. The
# server is found by the port it listens on, and only killed after it has
# answered our key as `yantrikdb` (so we never kill someone else's process).


def _windows_listener_pid(runner: sc.Runner, port: int) -> int | None:
    res = runner.run([
        "powershell", "-NoProfile", "-NonInteractive", "-Command",
        (f"(Get-NetTCPConnection -LocalPort {port} -State Listen "
         "-ErrorAction SilentlyContinue | Select-Object -First 1).OwningProcess"),
    ])
    text = res.stdout.strip()
    return int(text) if res.returncode == 0 and text.isdigit() else None


def _stop_windows_server(runner: sc.Runner, port: int, key: str | None,
                         out: Callable[[str], None]) -> None:
    if not port_in_use(port):
        return
    p = probe(port, key)
    if not (p.ok and p.server_name == sc.SERVER_NAME):
        out(f"  port {port} is held by something that is not our server; leaving it alone")
        return
    pid = _windows_listener_pid(runner, port)
    if pid is None:
        out(f"  could not find the process listening on {port}; stop it by hand")
        return
    runner.run(["taskkill", "/PID", str(pid), "/F"])
    for _ in range(50):
        if not port_in_use(port):
            break
        time.sleep(0.1)


# ── install / uninstall / status ───────────────────────────────────────


def _print_files(lay: Layout, out: Callable[[str], None]) -> None:
    for path, text in lay.files.items():
        out(f"--- {path}")
        for ln in text.splitlines():
            out("    " + ln)


def _read_key_or_none() -> str | None:
    try:
        return sc.read_key(sc.key_file_path())
    except sc.KeyFileError:
        return None


def install(port: int = sc.DEFAULT_PORT, *, dry_run: bool = False,
            runner: sc.Runner | None = None, kind: str | None = None,
            out: Callable[[str], None] = print,
            prober: Callable[[int, str | None], Probe] = probe,
            in_use: Callable[[int], bool] = port_in_use,
            health_timeout: float = HEALTH_TIMEOUT_S) -> int:
    runner = runner or sc.Runner()
    kind = kind or platform_kind()
    lay = layout(kind, port)

    key_path, created = sc.ensure_key_file(runner, dry_run=dry_run)
    out(f"API key file: {key_path} ({'would be created' if dry_run and created else 'created' if created else 'exists'}; never printed)")
    key = None if (dry_run and created) else sc.read_key(key_path)

    ours_running = False
    if in_use(port):
        p = prober(port, key)
        if p.ok and p.server_name == sc.SERVER_NAME:
            ours_running = True
            out(f"Port {port}: our server is already running ({p.label}); updating in place.")
        else:
            out(f"error: port {port} is already in use by something else ({p.error or p.server_name}). "
                "Choose another port with --port, or stop that process.")
            return 1

    existed = any(path.exists() for path in lay.files)
    cmds = start_commands(lay, existed=existed)
    if dry_run:
        out("Dry run: would write")
        _print_files(lay, out)
        out("and run:")
        for argv in cmds:
            out("    " + sc.redact(" ".join(argv), key))
        out("Nothing was written or run.")
        return 0

    for path, text in lay.files.items():
        sc.atomic_write_text(path, text, mode=0o644 if kind != "windows" else None)
        out(f"Wrote {path}")

    if kind == "windows" and ours_running:
        _stop_windows_server(runner, port, key, out)

    ok = True
    if kind == "windows":
        create, run_task = cmds
        res = runner.run(create)
        if res.returncode == 0:
            if lay.startup and lay.startup.exists():
                lay.startup.unlink()
            runner.run(run_task)
            out(f"Registered scheduled task {TASK_NAME} (runs at logon) and started it.")
        else:
            # Some machines only let administrators create logon tasks. The
            # per-user Startup folder needs no privileges.
            sc.atomic_write_text(lay.startup, f'@call "{lay.launcher}"\r\n')
            runner.spawn(["cmd", "/c", str(lay.launcher)])
            out(f"schtasks refused ({(res.stderr or res.stdout).strip()}); "
                f"installed {lay.startup} instead (runs at logon) and started the server.")
    else:
        for argv in cmds:
            res = runner.run(argv)
            if res.returncode != 0 and argv[:2] != ["launchctl", "bootout"]:
                out(f"error: `{' '.join(argv)}` failed: {(res.stderr or res.stdout).strip()}")
                ok = False
                break
    if not ok:
        return 1
    if kind == "linux":
        out("Note: a systemd user service stops when you log out. To keep it running "
            f"without a login session: loginctl enable-linger {os.environ.get('USER', '$USER')}")

    deadline = time.monotonic() + health_timeout
    p = prober(port, key)
    while not p.ok and time.monotonic() < deadline:
        time.sleep(1.0)
        p = prober(port, key)
    if not p.ok:
        where = {
            "linux": f"journalctl --user -u {UNIT_NAME}",
            "macos": str(sc.state_dir() / "mcp-server.err.log"),
        }.get(kind, str(sc.state_dir() / "mcp-server.log"))
        out(f"error: the server did not answer on {sc.server_url(port)} ({p.error}). See {where}.")
        return 1
    out(f"Healthy: {p.label} at {sc.server_url(port)}")
    out("Next: yantrikdb-mcp connect <claude|codex|code-puppy|cursor> --dry-run")
    return 0


def uninstall(*, port: int = sc.DEFAULT_PORT, purge_key: bool = False,
              runner: sc.Runner | None = None, kind: str | None = None,
              out: Callable[[str], None] = print) -> int:
    runner = runner or sc.Runner()
    kind = kind or platform_kind()
    lay = layout(kind, port)
    for argv in stop_commands(lay):
        runner.run(argv)  # absent units/tasks are fine
    if kind == "windows":
        _stop_windows_server(runner, port, _read_key_or_none(), out)
    for path in (lay.unit, lay.plist, lay.launcher, lay.startup):
        if path is not None and path.exists():
            path.unlink()
            out(f"Removed {path}")
    if kind == "linux":
        runner.run(["systemctl", "--user", "daemon-reload"])
    key_path = sc.key_file_path()
    if purge_key and key_path.exists():
        key_path.unlink()
        out(f"Removed {key_path}. Clients still configured with it will fail to connect.")
    out("Service removed. The database "
        + ("" if purge_key else f"and the API key file ({key_path}) ")
        + "were kept"
        + ("" if purge_key else "; pass --purge-key to delete the key")
        + ". Remove client entries with `yantrikdb-mcp connect <client> --remove`.")
    return 0


def registration(lay: Layout, runner: sc.Runner) -> tuple[bool, str]:
    if lay.kind == "linux":
        enabled = runner.run(["systemctl", "--user", "is-enabled", UNIT_NAME]).returncode == 0
        active = runner.run(["systemctl", "--user", "is-active", UNIT_NAME]).returncode == 0
        return enabled, f"systemd user unit {UNIT_NAME}: {'enabled' if enabled else 'not enabled'}, {'active' if active else 'inactive'}"
    if lay.kind == "macos":
        res = runner.run(["launchctl", "print", f"gui/{_uid()}/{LAUNCHD_LABEL}"])
        loaded = res.returncode == 0
        running = "state = running" in res.stdout
        return loaded, f"launchd agent {LAUNCHD_LABEL}: {'loaded' if loaded else 'not loaded'}{', running' if running else ''}"
    task = runner.run(["schtasks", "/Query", "/TN", TASK_NAME]).returncode == 0
    if task:
        return True, f"scheduled task {TASK_NAME}: registered"
    if lay.startup and lay.startup.exists():
        return True, f"Startup-folder launcher {lay.startup}: present"
    return False, "not registered (no scheduled task or Startup-folder launcher)"


def status(port: int = sc.DEFAULT_PORT, *, runner: sc.Runner | None = None,
           kind: str | None = None, out: Callable[[str], None] = print,
           prober: Callable[[int, str | None], Probe] = probe) -> int:
    runner = runner or sc.Runner()
    kind = kind or platform_kind()
    lay = layout(kind, port)
    key = _read_key_or_none()
    out(f"Key file: {sc.key_file_path()} ({'present' if key else 'missing'})")
    _registered, detail = registration(lay, runner)
    out(f"OS service: {detail}")
    p = prober(port, key)
    if p.ok:
        out(f"Server: {p.label} answering at {sc.server_url(port)}")
    else:
        out(f"Server: not healthy at {sc.server_url(port)}: {p.error}")
    return 0 if p.ok else 1
