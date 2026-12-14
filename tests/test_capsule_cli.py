"""`yantrikdb-mcp capsule`: the session-start hook's printer.

Embedded mode against a temp store, hook mode (stdin JSON, directory map,
never failing), and server mode against the real shared-server process.
"""
from __future__ import annotations

import io
import json
import os

import pytest
from test_shared_server_e2e import _call_tool, shared_server  # noqa: F401 - fixture

from yantrikdb_mcp import build_parser, capsule_cli

NS = "default"


class _Ctx:
    def __init__(self, db):
        self.request_context = type(
            "R", (), {"lifespan_context": {"lazy": type("L", (), {"db": db})()}})()


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("YANTRIKDB_EMBEDDER", "bundled")
    from yantrikdb_mcp.embedder import load_engine
    from yantrikdb_mcp.tools import session

    path = tmp_path / "memory.db"
    db = load_engine(str(path), model_name="bundled")
    if not hasattr(db, "fact_key_heads"):
        pytest.skip("engine predates named facts")
    out = json.loads(session(action="checkin", namespace=NS, ctx=_Ctx(db), fields={
        "engine/status": "0.30 in review", "engine/next": "tag after the gate",
        "plugin/status": "key pass-through drafted"}))
    assert out["committed"] == 3
    db.close()
    return path


def _run(argv, stdin=None, monkeypatch=None):
    args = build_parser().parse_args(["capsule", *argv])
    if stdin is not None:
        monkeypatch.setattr("sys.stdin", io.StringIO(stdin))
    return capsule_cli.run(args)


def test_prints_the_capsule_from_the_local_store(store, capsys):
    assert _run(["--db", str(store)]) == 0
    out = capsys.readouterr().out
    assert out.startswith("[working set from memory")
    assert "engine | status 0.30 in review | next tag after the gate" in out
    assert len(out.rstrip("\n")) <= 1200


def test_line_first_and_json(store, capsys):
    assert _run(["--db", str(store), "--line", "plugin", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["shown_lines"] == ["plugin", "engine"]
    assert out["approx_tokens"] <= 300


def test_hook_maps_the_working_directory_to_a_line(store, tmp_path, capsys, monkeypatch):
    repo = tmp_path / "repos" / "plugin"
    (repo / "src").mkdir(parents=True)
    work_map = tmp_path / "work-map.json"
    work_map.write_text(json.dumps({str(tmp_path / "repos"): "engine", str(repo): "plugin"}),
                        encoding="utf-8")
    hook_input = json.dumps({"session_id": "s", "hook_event_name": "SessionStart",
                             "source": "startup", "cwd": str(repo / "src")})
    assert _run(["--hook", "--db", str(store), "--map", str(work_map)],
                stdin=hook_input, monkeypatch=monkeypatch) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[1].startswith("plugin | "), "the longest mapped directory wins"


def test_a_missing_store_prints_nothing_and_is_not_created(tmp_path, capsys, monkeypatch):
    path = tmp_path / "absent.db"
    assert _run(["--hook", "--db", str(path)], stdin="", monkeypatch=monkeypatch) == 0
    assert capsys.readouterr().out == ""
    assert not path.exists()


def test_hook_mode_never_fails(tmp_path, capsys, monkeypatch):
    bad_map = tmp_path / "map.json"
    bad_map.write_text("{not json", encoding="utf-8")
    assert _run(["--hook", "--map", str(bad_map), "--db", str(tmp_path / "x.db")],
                stdin=json.dumps({"cwd": str(tmp_path)}), monkeypatch=monkeypatch) == 0
    captured = capsys.readouterr()
    assert captured.out == "" and "work map" in captured.err
    # Outside hook mode the same failure is an error exit.
    assert _run(["--map", str(bad_map), "--db", str(tmp_path / "x.db")]) == 1


def test_server_mode_reads_the_shared_server(shared_server, capsys):  # noqa: F811
    port, key, _ = shared_server
    seeded = json.loads(_call_tool(port, key, "session", {
        "action": "checkin", "fields": {"engine/status": "served over http"}}, 7))
    if "error" in seeded:
        pytest.skip(f"server engine cannot check in: {seeded['error']}")
    from yantrikdb_mcp import setup_common

    key_file = setup_common.key_file_path()
    assert _run(["--port", str(port), "--key-file", str(key_file)]) == 0
    out = capsys.readouterr().out
    assert "engine | status served over http" in out
    assert os.environ.get("YANTRIKDB_API_KEY") is None
