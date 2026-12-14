"""`yantrikdb-mcp capsule`: print the working set, for a session-start hook.

Two ways to read it:

* **Server** (``--url`` or ``--port``): calls ``session(action="capsule")``
  on a running yantrikdb-mcp over streamable HTTP, with the key from
  ``--key-file`` (default ``~/.yantrikdb/api-key``) or $YANTRIKDB_API_KEY.
  Use this when a shared server owns the store (``service install``): the
  hook then never opens the database itself.
* **Embedded** (default): opens $YANTRIKDB_DB_PATH (or ``--db``) with the
  same engine loader the server uses, renders, closes. A missing database
  prints nothing; it is never created.

With ``--hook`` the command reads Claude Code's hook input (JSON on stdin)
for the working directory, maps it to a line of work through the map file,
prints the capsule as plain text (Claude Code adds a SessionStart hook's
stdout to the context), and always exits 0: a failure prints a one-line
note on stderr and nothing on stdout, so a broken memory never blocks a
session.

The map file (``--map``, $YANTRIKDB_WORK_MAP, or ``~/.yantrikdb/work-map.json``
when it exists) is operator config: ``{"<directory>": "<line id>"}``. The
longest directory that contains the working directory wins; that line is
shown first.
"""

from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

MAP_ENV = "YANTRIKDB_WORK_MAP"


def _norm_dir(p: str) -> str:
    return os.path.normcase(os.path.abspath(os.path.expanduser(p))).rstrip("\\/")


def map_line(cwd: str | None, map_path: str | None) -> str | None:
    """The line of work the map file assigns to `cwd`, or None."""
    if not cwd:
        return None
    if map_path is None:
        map_path = os.environ.get(MAP_ENV, "").strip() or None
    if map_path is None:
        from .setup_common import state_dir

        default = state_dir() / "work-map.json"
        map_path = str(default) if default.exists() else None
    if map_path is None:
        return None
    try:
        mapping = json.loads(Path(map_path).expanduser().read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        raise ValueError(f"work map {map_path}: {e}") from e
    if not isinstance(mapping, dict):
        raise ValueError(f"work map {map_path}: expected {{\"<directory>\": \"<line>\"}}")
    here = _norm_dir(cwd)
    best, best_len = None, -1
    for directory, line in mapping.items():
        if not isinstance(directory, str) or not isinstance(line, str):
            continue
        d = _norm_dir(directory)
        if (here == d or here.startswith(d + os.sep)) and len(d) > best_len:
            best, best_len = line.strip().lower(), len(d)
    return best


def render_embedded(db_path: str, namespace: str, focus: str | None) -> dict:
    """Open the store, render the capsule, close. {} when there is no store."""
    if not Path(db_path).exists():
        return {}
    from . import working_set as ws
    from .embedder import load_engine

    db = load_engine(db_path, model_name=os.environ.get("YANTRIKDB_EMBEDDING_MODEL",
                                                        "all-MiniLM-L6-v2"))
    try:
        profile = ws.load_profile()
        heads, read = ws.read_work_heads(db, namespace)
        text, info = ws.render(heads, profile, focus=focus)
        return {"capsule": text, "namespace": namespace, **info, **read}
    finally:
        try:
            db.close()
        except AttributeError:
            pass


def _post(url: str, payload: dict, key: str | None, session: str | None, timeout: float):
    headers = {"Content-Type": "application/json",
               "Accept": "application/json, text/event-stream"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    if session:
        headers["mcp-session-id"] = session
    # Never route the key through an HTTP(S)_PROXY.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers=headers,
                                 method="POST")
    with opener.open(req, timeout=timeout) as resp:
        return (resp.headers.get("mcp-session-id"), resp.headers.get("Content-Type", ""),
                resp.read().decode("utf-8", "replace"))


def render_remote(url: str, key: str | None, namespace: str, focus: str | None,
                  timeout: float = 10.0) -> dict:
    """session(action="capsule") on a running server over streamable HTTP."""
    from . import __version__
    from .service import parse_initialize_response

    session, ctype, body = _post(url, {
        "jsonrpc": "2.0", "id": 1, "method": "initialize",
        "params": {"protocolVersion": "2025-03-26", "capabilities": {},
                   "clientInfo": {"name": "yantrikdb-mcp-capsule", "version": __version__}},
    }, key, None, timeout)
    init = parse_initialize_response(body, ctype)
    if "error" in init:
        raise RuntimeError(f"initialize failed: {init['error']}")
    try:
        _post(url, {"jsonrpc": "2.0", "method": "notifications/initialized"},
              key, session, timeout)
        args = {"action": "capsule", "namespace": namespace}
        if focus:
            args["line"] = focus
        _, ctype, body = _post(url, {
            "jsonrpc": "2.0", "id": 2, "method": "tools/call",
            "params": {"name": "session", "arguments": args},
        }, key, session, timeout)
    finally:
        if session:  # a stateful server: don't leave the session behind
            try:
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                hdrs = {"mcp-session-id": session}
                if key:
                    hdrs["Authorization"] = f"Bearer {key}"
                opener.open(urllib.request.Request(url, headers=hdrs, method="DELETE"),
                            timeout=timeout).close()
            except (urllib.error.URLError, OSError):
                pass
    msg = parse_initialize_response(body, ctype)
    if "error" in msg:
        raise RuntimeError(f"tools/call failed: {msg['error']}")
    result = msg.get("result") or {}
    text = "".join(c.get("text", "") for c in result.get("content", []))
    if result.get("isError"):
        raise RuntimeError(text or "session(action='capsule') failed")
    out = json.loads(text)
    if "error" in out:
        raise RuntimeError(out["error"])
    return out


def _resolve_key(key_file: str | None) -> str | None:
    from .setup_common import key_file_path, read_key

    if key_file:
        return read_key(Path(key_file).expanduser())
    env = os.environ.get("YANTRIKDB_API_KEY", "").strip()
    if env:
        return env
    default = key_file_path()
    return read_key(default) if default.exists() else None


def run(args) -> int:
    """Entry point for the subcommand (args from the argparse namespace)."""
    try:  # values may hold any script; a cp1252 console must not crash the hook
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
    cwd = None
    if args.hook:
        try:
            raw = sys.stdin.read()
            data = json.loads(raw) if raw.strip() else {}
            cwd = data.get("cwd") if isinstance(data, dict) else None
        except (OSError, ValueError):
            cwd = None
    cwd = cwd or os.getcwd()
    try:
        focus = args.line or map_line(cwd, args.map)
        if args.url or args.port:
            from .setup_common import server_url

            url = args.url or server_url(args.port)
            out = render_remote(url, _resolve_key(args.key_file), args.namespace, focus)
        else:
            db_path = args.db or os.environ.get(
                "YANTRIKDB_DB_PATH", str(Path.home() / ".yantrikdb" / "memory.db"))
            out = render_embedded(db_path, args.namespace, focus)
    except Exception as e:  # noqa: BLE001 - a hook must never fail the session
        print(f"yantrikdb-mcp capsule: {type(e).__name__}: {e}", file=sys.stderr)
        return 0 if args.hook else 1
    if args.json:
        print(json.dumps(out))
    elif out.get("capsule"):
        print(out["capsule"])
    return 0
