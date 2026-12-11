"""`yantrikdb-mcp connect` against fixture config files in a fake home.

Every test runs under `fake_home` (tests/conftest.py): the real ~/.claude.json,
~/.codex/config.toml and ~/.code_puppy/ are never read or written, and the
real `claude` CLI is never run (FakeRunner).
"""
from __future__ import annotations

import inspect
import json
import re
import sys

import pytest
from conftest import FakeRunner

from yantrikdb_mcp import connect, tools
from yantrikdb_mcp.connect import Options, replace_toml_table
from yantrikdb_mcp.instructions import BLOCK, BlockError, apply_block

URL = "http://127.0.0.1:8420/mcp"


def run(clients, capsys, runner=None, **kw):
    opts = Options(**kw)
    code = connect.run(clients if isinstance(clients, list) else [clients], opts,
                       runner=runner or FakeRunner())
    out = capsys.readouterr()
    return code, out.out, out.err


def backups(path):
    return sorted(path.parent.glob(path.name + ".bak-yantrikdb-*"))


# ── claude (file path: no CLI on PATH) ─────────────────────────────────


def test_claude_fresh_file(fake_home, key_file, capsys):
    code, out, err = run("claude", capsys)
    assert code == 0, err
    data = json.loads((fake_home / ".claude.json").read_text())
    assert data == {"mcpServers": {"yantrikdb": {
        "type": "http", "url": URL, "headers": {"Authorization": f"Bearer {key_file}"}}}}
    assert key_file not in out + err


def test_claude_preserves_other_keys_backs_up_and_is_idempotent(fake_home, key_file, capsys):
    path = fake_home / ".claude.json"
    original = {"numStartups": 7, "mcpServers": {"other": {"command": "x"}},
                "projects": {"/p": {"allowedTools": []}}}
    path.write_text(json.dumps(original, indent=2))
    code, out, err = run("claude", capsys)
    assert code == 0, err
    data = json.loads(path.read_text())
    assert data["numStartups"] == 7 and data["projects"] == original["projects"]
    assert data["mcpServers"]["other"] == {"command": "x"}
    assert data["mcpServers"]["yantrikdb"]["url"] == URL
    assert list(data) == ["numStartups", "mcpServers", "projects"]  # order kept
    assert len(backups(path)) == 1
    assert json.loads(backups(path)[0].read_text()) == original

    before = path.read_bytes()
    code, out, _ = run("claude", capsys)
    assert code == 0 and "unchanged" in out
    assert path.read_bytes() == before
    assert len(backups(path)) == 1, "a no-op run must not create another backup"


def test_claude_warns_on_stdio_and_local_scope_entries(fake_home, key_file, capsys):
    (fake_home / ".claude.json").write_text(json.dumps({
        "mcpServers": {"yantrikdb": {"command": "uvx", "args": ["yantrikdb-mcp"]}},
        "projects": {"/repo": {"mcpServers": {"yantrikdb": {"command": "yantrikdb-mcp"}}}},
    }))
    (fake_home.parent / "work" / ".mcp.json").write_text(
        json.dumps({"mcpServers": {"yantrikdb": {"command": "yantrikdb-mcp"}}}))
    code, _, err = run("claude", capsys)
    assert code == 0
    assert "stdio" in err
    assert "local-scope" in err and "/repo" in err
    assert "project scope" in err
    entry = json.loads((fake_home / ".claude.json").read_text())["mcpServers"]["yantrikdb"]
    assert entry["type"] == "http", "the user-scope stdio entry is replaced"


def test_claude_remove(fake_home, key_file, capsys):
    run("claude", capsys)
    path = fake_home / ".claude.json"
    data = json.loads(path.read_text())
    data["mcpServers"]["keep"] = {"command": "k"}
    path.write_text(json.dumps(data))
    code, _, err = run("claude", capsys, remove=True)
    assert code == 0, err
    assert json.loads(path.read_text())["mcpServers"] == {"keep": {"command": "k"}}


def test_dry_run_writes_nothing_and_redacts(fake_home, key_file, capsys):
    path = fake_home / ".claude.json"
    path.write_text('{"a": 1}\n')
    code, out, err = run(["claude", "codex", "code-puppy", "cursor"], capsys,
                         dry_run=True, instructions=True)
    assert code == 0, err
    assert path.read_text() == '{"a": 1}\n'
    assert not backups(path)
    for rel in (".codex", ".code_puppy", ".cursor", ".claude"):
        assert not (fake_home / rel).exists(), rel
    assert key_file not in out + err
    assert "<redacted>" in out
    assert "+  \"yantrikdb\"" in out or '"yantrikdb"' in out
    assert "yantrikdb:begin v1" in out  # instruction diff shown


def test_show_key_prints_key_in_dry_run(fake_home, key_file, capsys):
    _, out, _ = run("cursor", capsys, dry_run=True, show_key=True)
    assert key_file in out


def test_missing_key_file_is_a_clear_error(fake_home, capsys):
    code, _, err = run("claude", capsys)
    assert code == 1
    assert "service install" in err
    assert not (fake_home / ".claude.json").exists()


# ── claude (CLI on PATH) ───────────────────────────────────────────────


def test_claude_cli_add_replaces_existing_entry(fake_home, key_file, capsys):
    (fake_home / ".claude.json").write_text(json.dumps(
        {"mcpServers": {"yantrikdb": {"command": "uvx"}}}))
    r = FakeRunner(which={"claude": "/bin/claude"})
    code, out, err = run("claude", capsys, runner=r)
    assert code == 0, err
    assert r.calls == [
        ["/bin/claude", "mcp", "remove", "yantrikdb", "-s", "user"],
        ["/bin/claude", "mcp", "add", "--transport", "http", "--scope", "user",
         "yantrikdb", URL, "--header", f"Authorization: Bearer {key_file}"],
    ]
    assert key_file not in out + err
    assert len(backups(fake_home / ".claude.json")) == 1


def test_claude_cli_noop_when_already_registered(fake_home, key_file, capsys):
    (fake_home / ".claude.json").write_text(json.dumps({"mcpServers": {"yantrikdb": {
        "type": "http", "url": URL, "headers": {"Authorization": f"Bearer {key_file}"}}}}))
    r = FakeRunner(which={"claude": "/bin/claude"})
    code, out, _ = run("claude", capsys, runner=r)
    assert code == 0 and r.calls == [] and "unchanged" in out


def test_claude_cli_dry_run_runs_nothing(fake_home, key_file, capsys):
    r = FakeRunner(which={"claude": "/bin/claude"})
    code, out, _ = run("claude", capsys, runner=r, dry_run=True)
    assert code == 0 and r.calls == []
    assert "would run" in out and key_file not in out and "<redacted>" in out


def test_claude_cli_failure_is_reported_redacted(fake_home, key_file, capsys):
    from yantrikdb_mcp.setup_common import RunResult

    r = FakeRunner(which={"claude": "/bin/claude"},
                   handler=lambda argv: RunResult(1, "", f"boom {argv[-1]}"))
    code, _, err = run("claude", capsys, runner=r)
    assert code == 1
    assert "boom" in err and key_file not in err


# ── codex ──────────────────────────────────────────────────────────────

CODEX_EXISTING = """\
# my codex config
model = "gpt-5"

[mcp_servers.other]
command = "other-server"   # keep this comment

[mcp_servers.yantrikdb]
command = "uvx"
args = ["yantrikdb-mcp"]

[mcp_servers.yantrikdb.env]
YANTRIKDB_DB_PATH = "/x/memory.db"

# comment that belongs to the next table
[profiles.fast]
model = "gpt-5-mini"
"""


def test_codex_fresh(fake_home, key_file, capsys):
    code, _, err = run("codex", capsys)
    assert code == 0, err
    text = (fake_home / ".codex" / "config.toml").read_text()
    assert text == (
        "[mcp_servers.yantrikdb]\n"
        f'url = "{URL}"\n'
        f'http_headers = {{ "Authorization" = "Bearer {key_file}" }}\n'
    )


def test_codex_replaces_table_and_subtables_preserving_the_rest(fake_home, key_file, capsys):
    path = fake_home / ".codex" / "config.toml"
    path.parent.mkdir()
    path.write_text(CODEX_EXISTING)
    code, _, err = run("codex", capsys)
    assert code == 0, err
    text = path.read_text()
    head, _ = CODEX_EXISTING.split("[mcp_servers.yantrikdb]\n")
    assert text.startswith(head), "everything before our table is byte-identical"
    assert text.endswith("\n# comment that belongs to the next table\n[profiles.fast]\nmodel = \"gpt-5-mini\"\n")
    assert "uvx" not in text and "YANTRIKDB_DB_PATH" not in text
    assert "stdio" in err
    if sys.version_info >= (3, 11):
        import tomllib

        doc = tomllib.loads(text)
        assert doc["mcp_servers"]["yantrikdb"] == {
            "url": URL, "http_headers": {"Authorization": f"Bearer {key_file}"}}
        assert doc["mcp_servers"]["other"] == {"command": "other-server"}
        assert doc["profiles"] == {"fast": {"model": "gpt-5-mini"}}
    assert len(backups(path)) == 1

    before = path.read_bytes()
    code, out, _ = run("codex", capsys)
    assert code == 0 and "unchanged" in out and path.read_bytes() == before
    assert len(backups(path)) == 1


def test_codex_append_then_remove_round_trips_byte_for_byte(fake_home, key_file, capsys):
    path = fake_home / ".codex" / "config.toml"
    path.parent.mkdir()
    original = 'model = "gpt-5"\n\n[mcp_servers.other]\nurl = "http://x"\n'
    path.write_bytes(original.encode())
    run("codex", capsys)
    assert path.read_text().startswith(original)
    code, _, err = run("codex", capsys, remove=True)
    assert code == 0, err
    assert path.read_bytes() == original.encode()


def test_codex_crlf_file_keeps_crlf(fake_home, key_file, capsys):
    path = fake_home / ".codex" / "config.toml"
    path.parent.mkdir()
    path.write_bytes(b'model = "gpt-5"\r\n')
    run("codex", capsys)
    raw = path.read_bytes()
    assert b"\r\n[mcp_servers.yantrikdb]\r\n" in raw
    assert raw.count(b"\n") == raw.count(b"\r\n")


def test_codex_home_env_is_honoured(fake_home, key_file, capsys, monkeypatch, tmp_path):
    custom = tmp_path / "codexhome"
    monkeypatch.setenv("CODEX_HOME", str(custom))
    run("codex", capsys)
    assert (custom / "config.toml").exists()
    assert not (fake_home / ".codex").exists()


@pytest.mark.skipif(sys.version_info < (3, 11), reason="validation needs tomllib")
def test_codex_refuses_inline_definition(fake_home, key_file, capsys):
    path = fake_home / ".codex" / "config.toml"
    path.parent.mkdir()
    original = '[mcp_servers]\nyantrikdb = { command = "uvx" }\n'
    path.write_text(original)
    code, _, err = run("codex", capsys)
    assert code == 1 and "by hand" in err
    assert path.read_text() == original


def test_codex_refuses_invalid_toml(fake_home, key_file, capsys):
    path = fake_home / ".codex" / "config.toml"
    path.parent.mkdir()
    path.write_text("this is = = not toml\n")
    code, _, err = run("codex", capsys)
    assert code == 1 and "not valid TOML" in err
    assert path.read_text() == "this is = = not toml\n"


def test_replace_toml_table_unit():
    text = "a = 1\n[mcp_servers.yantrikdb]\nurl = 'old'\n[b]\nc = 2\n"
    assert replace_toml_table(text, "[mcp_servers.yantrikdb]\nurl = 'new'\n") == \
        "a = 1\n[mcp_servers.yantrikdb]\nurl = 'new'\n[b]\nc = 2\n"
    quoted = 'x = 1\n[mcp_servers."yantrikdb"]\nurl = "o"\n'
    assert "url = \"o\"" not in replace_toml_table(quoted, "[mcp_servers.yantrikdb]\nurl = 'n'\n")
    other = "[mcp_servers.yantrikdb-old]\nurl = 'keep'\n"
    assert replace_toml_table(other, None) == other


# ── code-puppy ─────────────────────────────────────────────────────────


def test_code_puppy_fresh_writes_server_and_binding(fake_home, key_file, capsys):
    code, out, err = run("code-puppy", capsys)
    assert code == 0, err
    cfg = fake_home / ".code_puppy"
    servers = json.loads((cfg / "mcp_servers.json").read_text())
    assert servers == {"mcp_servers": {"yantrikdb": {
        "type": "http", "url": URL, "headers": {"Authorization": f"Bearer {key_file}"},
        "timeout": 30}}}
    bindings = json.loads((cfg / "mcp_agent_bindings.json").read_text())
    assert bindings == {"bindings": {"code-puppy": {"yantrikdb": {"auto_start": True}}}}
    assert key_file not in out + err


def test_code_puppy_merges_and_is_idempotent(fake_home, key_file, capsys):
    cfg = fake_home / ".code_puppy"
    cfg.mkdir()
    (cfg / "mcp_servers.json").write_text(json.dumps(
        {"mcp_servers": {"serena": {"type": "stdio", "command": "serena"},
                         "yantrikdb": {"type": "stdio", "command": "yantrikdb-mcp"}}}))
    (cfg / "mcp_agent_bindings.json").write_text(json.dumps(
        {"bindings": {"code-puppy": {"serena": {"auto_start": False}},
                      "planner": {"yantrikdb": {"auto_start": True}}}}))
    code, _, err = run("code-puppy", capsys, agent="code-puppy")
    assert code == 0, err
    assert "stdio" in err
    servers = json.loads((cfg / "mcp_servers.json").read_text())["mcp_servers"]
    assert servers["serena"] == {"type": "stdio", "command": "serena"}
    assert servers["yantrikdb"]["type"] == "http"
    b = json.loads((cfg / "mcp_agent_bindings.json").read_text())["bindings"]
    assert b["code-puppy"] == {"serena": {"auto_start": False}, "yantrikdb": {"auto_start": True}}
    assert b["planner"] == {"yantrikdb": {"auto_start": True}}
    snap = {p.name: p.read_bytes() for p in cfg.iterdir()}
    run("code-puppy", capsys)
    assert {p.name: p.read_bytes() for p in cfg.iterdir()} == snap

    code, _, err = run("code-puppy", capsys, remove=True)
    assert code == 0, err
    assert "yantrikdb" not in json.loads((cfg / "mcp_servers.json").read_text())["mcp_servers"]
    b = json.loads((cfg / "mcp_agent_bindings.json").read_text())["bindings"]
    assert b == {"code-puppy": {"serena": {"auto_start": False}}, "planner": {}}


def test_code_puppy_custom_agent_and_xdg(fake_home, key_file, capsys, monkeypatch, tmp_path):
    xdg = tmp_path / "xdg"
    monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg))
    run("code-puppy", capsys, agent="planner", instructions=True)
    b = json.loads((xdg / "code_puppy" / "mcp_agent_bindings.json").read_text())
    assert b == {"bindings": {"planner": {"yantrikdb": {"auto_start": True}}}}
    assert BLOCK in (xdg / "code_puppy" / "AGENTS.md").read_text()
    assert not (fake_home / ".code_puppy").exists()


# ── cursor / print ─────────────────────────────────────────────────────


def test_cursor_writes_entry_and_prints_rules_block(fake_home, key_file, capsys):
    path = fake_home / ".cursor" / "mcp.json"
    path.parent.mkdir()
    path.write_text(json.dumps({"mcpServers": {"gh": {"url": "https://gh"}}}))
    code, out, err = run("cursor", capsys, instructions=True)
    assert code == 0, err
    data = json.loads(path.read_text())
    assert data["mcpServers"]["gh"] == {"url": "https://gh"}
    assert data["mcpServers"]["yantrikdb"] == {
        "url": URL, "headers": {"Authorization": f"Bearer {key_file}"}}
    assert "User Rules" in out and "yantrikdb:begin v1" in out


def test_print_redacts_by_default(fake_home, key_file, capsys):
    code, out, _ = run("print", capsys, instructions=True)
    assert code == 0
    assert key_file not in out and "Bearer <redacted>" in out
    for marker in ("claude mcp add", "[mcp_servers.yantrikdb]", "auto_start", "mcpServers"):
        assert marker in out
    _, out, _ = run("print", capsys, show_key=True)
    assert f"Bearer {key_file}" in out


def test_print_works_without_a_key_file(fake_home, capsys):
    code, out, _ = run("print", capsys)
    assert code == 0 and "<redacted>" in out


# ── instruction block ──────────────────────────────────────────────────


def test_block_insert_replace_remove():
    original = "# My rules\n\nBe terse.\n"
    once = apply_block(original)
    assert once == original + "\n" + BLOCK
    assert apply_block(once) == once
    stale = once.replace("## Memory: YantrikDB is the default", "## old heading")
    assert apply_block(stale) == once, "an edited/older block is replaced in place"
    assert apply_block(once, remove=True) == original
    assert apply_block(original, remove=True) == original
    assert apply_block("") == BLOCK and apply_block(BLOCK, remove=True) == ""


def test_block_in_the_middle_and_crlf():
    text = "top\r\n" + BLOCK.replace("\n", "\r\n") + "bottom\r\n"
    updated = apply_block(text)
    assert updated == text
    assert apply_block(text, remove=True) == "top\r\nbottom\r\n"
    assert "\n" not in apply_block("a\r\n").replace("\r\n", "")


def test_block_rejects_broken_markers():
    with pytest.raises(BlockError):
        apply_block("<!-- yantrikdb:begin v1 -->\nno end\n")
    with pytest.raises(BlockError):
        apply_block("text\n<!-- yantrikdb:end -->\n")


def test_claude_instructions_file(fake_home, key_file, capsys):
    md = fake_home / ".claude" / "CLAUDE.md"
    md.parent.mkdir()
    md.write_text("# Global\n")
    run("claude", capsys, instructions=True)
    assert md.read_text() == "# Global\n\n" + BLOCK
    run("claude", capsys, instructions=True)
    assert md.read_text() == "# Global\n\n" + BLOCK
    run("claude", capsys, instructions=True, remove=True)
    assert md.read_text() == "# Global\n"


@pytest.mark.parametrize("override, expected", [
    (None, "AGENTS.md"), ("", "AGENTS.md"), ("   \n", "AGENTS.md"),
    ("# team override\n", "AGENTS.override.md"),
])
def test_codex_instructions_target(fake_home, key_file, capsys, override, expected):
    home = fake_home / ".codex"
    home.mkdir()
    if override is not None:
        (home / "AGENTS.override.md").write_text(override)
    run("codex", capsys, instructions=True)
    assert BLOCK in (home / expected).read_text()
    other = "AGENTS.override.md" if expected == "AGENTS.md" else "AGENTS.md"
    assert BLOCK not in ((home / other).read_text() if (home / other).exists() else "")


def test_block_names_real_tools_and_actions():
    """The shipped block must name tools/actions this server actually has."""
    for tool in ("session", "memory", "remember", "recall", "correct"):
        assert f"`{tool}" in BLOCK
        assert callable(getattr(tools, tool)), tool
    assert '"digest"' in inspect.getsource(tools.session)
    assert '"chain_head"' in inspect.getsource(tools.memory)
    assert "reason" in inspect.signature(tools.correct).parameters
    assert re.search(r'session\(action="digest"\)', BLOCK)
    assert re.search(r'memory\(action="chain_head"\)', BLOCK)


# ── --url / --key-file: a server elsewhere ────────────────────────────

RURL = "https://memory.example.com/mcp"
RKEY = "remote-key-" + "y" * 30


@pytest.fixture
def remote_key(tmp_path):
    """A key file outside ~/.yantrikdb, as for a server on another machine."""
    path = tmp_path / "secrets" / "remote-api-key"
    path.parent.mkdir()
    path.write_text(RKEY + "\n", encoding="utf-8")
    return path


def _remote(**kw):
    return {"url": RURL, **kw}


def test_url_and_key_file_used_by_every_file_writer(fake_home, remote_key, capsys):
    code, out, err = run(["claude", "codex", "code-puppy", "cursor"], capsys,
                         **_remote(key_file=remote_key))
    assert code == 0, err
    auth = f"Bearer {RKEY}"
    claude = json.loads((fake_home / ".claude.json").read_text())["mcpServers"]["yantrikdb"]
    assert claude == {"type": "http", "url": RURL, "headers": {"Authorization": auth}}
    codex = (fake_home / ".codex" / "config.toml").read_text()
    assert f'url = "{RURL}"' in codex and f'"Authorization" = "{auth}"' in codex
    puppy = json.loads((fake_home / ".code_puppy" / "mcp_servers.json").read_text())
    assert puppy["mcp_servers"]["yantrikdb"]["url"] == RURL
    assert puppy["mcp_servers"]["yantrikdb"]["headers"] == {"Authorization": auth}
    cursor = json.loads((fake_home / ".cursor" / "mcp.json").read_text())
    assert cursor["mcpServers"]["yantrikdb"] == {"url": RURL, "headers": {"Authorization": auth}}
    assert RKEY not in out + err
    assert "127.0.0.1" not in out + err
    assert not (fake_home / ".yantrikdb").exists(), "the local key file is not consulted"


def test_url_with_claude_cli(fake_home, remote_key, capsys):
    r = FakeRunner(which={"claude": "/bin/claude"})
    code, out, err = run("claude", capsys, runner=r, **_remote(key_file=remote_key))
    assert code == 0, err
    assert r.calls == [["/bin/claude", "mcp", "add", "--transport", "http", "--scope", "user",
                        "yantrikdb", RURL, "--header", f"Authorization: Bearer {RKEY}"]]
    assert RKEY not in out + err and RURL in out


def test_url_print(fake_home, remote_key, capsys):
    code, out, err = run("print", capsys, url="http://192.168.4.79:8420/mcp", key_file=remote_key)
    assert code == 0, err
    assert "# Shared YantrikDB server: http://192.168.4.79:8420/mcp" in out
    assert str(remote_key) in out
    assert out.count("http://192.168.4.79:8420/mcp") >= 5  # header + every client section
    assert "127.0.0.1" not in out and RKEY not in out and "Bearer <redacted>" in out
    _, out, _ = run("print", capsys, url=RURL, key_file=remote_key, show_key=True)
    assert f"Bearer {RKEY}" in out


def test_key_file_alone_keeps_the_local_url(fake_home, remote_key, capsys):
    code, _, err = run("cursor", capsys, key_file=remote_key)
    assert code == 0, err
    entry = json.loads((fake_home / ".cursor" / "mcp.json").read_text())["mcpServers"]["yantrikdb"]
    assert entry == {"url": URL, "headers": {"Authorization": f"Bearer {RKEY}"}}


@pytest.mark.parametrize("content", [None, "", "  \n"])
def test_bad_key_file_is_a_clear_error(fake_home, tmp_path, capsys, content):
    path = tmp_path / "k"
    if content is not None:
        path.write_text(content)
    code, _, err = run(["claude", "cursor"], capsys, **_remote(key_file=path))
    assert code == 1
    assert str(path) in err and "service install" not in err
    assert not (fake_home / ".claude.json").exists()
    assert not (fake_home / ".cursor").exists()


def test_url_without_key_file_or_local_key_points_at_key_file(fake_home, capsys):
    code, _, err = run("cursor", capsys, **_remote())
    assert code == 1 and "--key-file" in err


@pytest.mark.parametrize("bad, says", [
    ("ftp://memory.example.com/mcp", "http:// or https://"),
    ("memory.example.com/mcp", "http:// or https://"),
    ("memory.example.com:8420/mcp", "http:// or https://"),
    ("https:///mcp", "no host"),
    ("https://memory.example.com", "/mcp"),
    ("https://memory.example.com/", "try --url https://memory.example.com/mcp"),
    ("https://user:pw@memory.example.com/mcp", "credentials"),
    ("https://memory.example.com/mcp?token=x", "query"),
    ("https://memory.example.com/mcp#x", "fragment"),
    ("https://memory.example.com:99999/mcp", "99999"),
    ("https://memory.example.com:abc/mcp", "--url"),
    ("https://memory.example.com/m cp", "spaces"),
    (" https://memory.example.com/mcp", "spaces"),
    ("", "spaces"),
])
def test_invalid_url_is_refused_and_writes_nothing(fake_home, remote_key, capsys, bad, says):
    r = FakeRunner(which={"claude": "/bin/claude"})
    before = sorted(p.relative_to(fake_home) for p in fake_home.rglob("*"))
    code, out, err = run(["claude", "codex", "code-puppy", "cursor", "print"], capsys,
                         runner=r, url=bad, key_file=remote_key, instructions=True)
    assert code != 0
    assert says in err, err
    assert r.calls == []
    assert sorted(p.relative_to(fake_home) for p in fake_home.rglob("*")) == before
    assert out == ""
    assert RKEY not in err


def test_url_and_port_are_mutually_exclusive(fake_home, remote_key, capsys):
    code, out, err = run(["cursor", "print"], capsys, url=RURL, port=8420, key_file=remote_key)
    assert code != 0 and "mutually exclusive" in err and out == ""
    assert not (fake_home / ".cursor").exists()


@pytest.mark.parametrize("url, warns", [
    ("http://192.168.4.79:8420/mcp", True),
    ("http://memory.example.com/mcp", True),
    ("HTTP://memory.example.com/mcp", True),
    ("https://memory.example.com/mcp", False),
    ("https://192.168.4.79/mcp", False),
    ("http://localhost:8420/mcp", False),
    ("http://127.0.0.1:9000/mcp", False),
    ("http://[::1]:8420/mcp", False),
])
def test_plain_http_to_a_remote_host_warns(fake_home, remote_key, capsys, url, warns):
    code, _, err = run("cursor", capsys, url=url, key_file=remote_key)
    assert code == 0, err
    assert ("unencrypted" in err and "https://" in err) == warns, err
    entry = json.loads((fake_home / ".cursor" / "mcp.json").read_text())["mcpServers"]["yantrikdb"]
    assert entry["url"] == url


def test_url_dry_run_redacts_and_writes_nothing(fake_home, remote_key, capsys):
    r = FakeRunner(which={"claude": "/bin/claude"})
    code, out, err = run(["claude", "codex", "code-puppy", "cursor"], capsys, runner=r,
                         dry_run=True, instructions=True, **_remote(key_file=remote_key))
    assert code == 0, err
    assert r.calls == []
    assert RKEY not in out + err and "<redacted>" in out and RURL in out
    assert sorted(p.name for p in fake_home.iterdir()) == []
    _, out, _ = run("cursor", capsys, dry_run=True, show_key=True, **_remote(key_file=remote_key))
    assert RKEY in out


def test_url_rerun_is_a_noop_and_remove_finds_url_entries(fake_home, remote_key, capsys):
    clients = ["claude", "codex", "code-puppy", "cursor"]
    code, _, err = run(clients, capsys, instructions=True, **_remote(key_file=remote_key))
    assert code == 0, err

    def snapshot():
        return {p: p.read_bytes() for p in sorted(fake_home.rglob("*")) if p.is_file()}

    snap = snapshot()
    code, out, err = run(clients, capsys, instructions=True, **_remote(key_file=remote_key))
    assert code == 0, err
    assert snapshot() == snap, "a repeated --url run must change nothing (and back up nothing)"
    assert "updated" not in out and "created" not in out

    # --remove needs neither the URL nor a key: our entries are found by name.
    code, _, err = run(clients, capsys, remove=True, instructions=True)
    assert code == 0, err
    assert "yantrikdb" not in json.loads((fake_home / ".claude.json").read_text())["mcpServers"]
    assert "yantrikdb" not in (fake_home / ".codex" / "config.toml").read_text()
    assert "yantrikdb" not in json.loads(
        (fake_home / ".code_puppy" / "mcp_servers.json").read_text())["mcp_servers"]
    assert json.loads((fake_home / ".code_puppy" / "mcp_agent_bindings.json").read_text()) == {
        "bindings": {"code-puppy": {}}}
    assert "yantrikdb" not in json.loads((fake_home / ".cursor" / "mcp.json").read_text())["mcpServers"]
    assert "yantrikdb:begin" not in (fake_home / ".claude" / "CLAUDE.md").read_text()


def test_switching_local_to_url_replaces_the_entry(fake_home, key_file, remote_key, capsys):
    run("claude", capsys)
    code, _, err = run("claude", capsys, **_remote(key_file=remote_key))
    assert code == 0, err
    entry = json.loads((fake_home / ".claude.json").read_text())["mcpServers"]["yantrikdb"]
    assert entry["url"] == RURL and entry["headers"]["Authorization"] == f"Bearer {RKEY}"


# ── best-effort warning reads never block connect ─────────────────────


def test_unreadable_project_configs_do_not_stop_connect(fake_home, key_file, capsys, monkeypatch, tmp_path):
    """Found on a real Linux box: `connect` run from a directory whose
    .mcp.json the user cannot read (e.g. /root) crashed with PermissionError
    inside the warning-only project-scope check."""
    proj = tmp_path / "someone-elses-dir"
    for rel in (".mcp.json", ".codex/config.toml", ".code_puppy/mcp_servers.json", ".cursor/mcp.json"):
        (proj / rel).parent.mkdir(parents=True, exist_ok=True)
        (proj / rel).write_text("{}")
    real = connect.sc.read_text

    def guarded(path):
        if str(path).startswith(str(proj)):
            raise PermissionError(13, "Permission denied", str(path))
        return real(path)

    monkeypatch.setattr(connect.sc, "read_text", guarded)
    (fake_home / ".codex").mkdir(exist_ok=True)
    code, out, err = run(["claude", "codex", "code-puppy", "cursor"], capsys, cwd=proj)
    assert code == 0, err
    assert json.loads((fake_home / ".claude.json").read_text())["mcpServers"]["yantrikdb"]["url"] == URL
    assert "Traceback" not in out + err
