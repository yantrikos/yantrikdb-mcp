"""Smoke tests for the console entrypoint (subprocess — real install layout)."""

import subprocess
import sys

import pytest

import yantrikdb_mcp
from yantrikdb_mcp import build_parser, main, network_warnings


def test_version_exits_zero():
    proc = subprocess.run(
        [sys.executable, "-m", "yantrikdb_mcp", "--version"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "yantrikdb-mcp" in proc.stdout


def test_help_exits_zero():
    proc = subprocess.run(
        [sys.executable, "-m", "yantrikdb_mcp", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    out = proc.stdout + proc.stderr
    assert "--transport" in out
    assert "YANTRIKDB_DB_PATH" in out


# ── argparse back-compat (0.28) ───────────────────────────────────────
# The pre-0.28 hand-rolled parser only understood `--name value`, so
# `--host=127.0.0.1` was silently ignored and the server bound 0.0.0.0.


@pytest.mark.parametrize("argv", [
    ["--transport", "streamable-http", "--host", "127.0.0.1", "--port", "9001"],
    ["--transport=streamable-http", "--host=127.0.0.1", "--port=9001"],
])
def test_both_option_spellings_parse(argv):
    args = build_parser().parse_args(argv)
    assert (args.transport, args.host, args.port) == ("streamable-http", "127.0.0.1", 9001)
    assert args.command is None


def test_defaults_are_unchanged():
    args = build_parser().parse_args([])
    assert (args.transport, args.host, args.port) == ("stdio", None, 8420)


def test_main_dispatches_network_with_equals_host(monkeypatch):
    seen = []
    monkeypatch.setattr(yantrikdb_mcp, "_run_network", lambda *a: seen.append(a))
    main(["--transport=sse", "--host=127.0.0.1", "--port=9002"])
    assert seen == [("sse", "127.0.0.1", 9002)]


def test_main_stdio_tolerates_unknown_args(monkeypatch, capsys):
    ran = []
    monkeypatch.setattr(yantrikdb_mcp.mcp, "run", lambda transport: ran.append(transport))
    main(["--some-old-flag", "x"])
    assert ran == ["stdio"]
    assert "ignoring unrecognized arguments" in capsys.readouterr().err


def test_subcommand_rejects_unknown_args():
    with pytest.raises(SystemExit) as exc:
        main(["service", "status", "--bogus"])
    assert exc.value.code == 2


def test_connect_parses_multiple_clients():
    args = build_parser().parse_args(
        ["connect", "claude", "codex", "--instructions", "--dry-run", "--port=9003",
         "--agent", "planner"])
    assert args.clients == ["claude", "codex"]
    assert args.instructions and args.dry_run and args.port == 9003 and args.agent == "planner"
    with pytest.raises(SystemExit):
        build_parser().parse_args(["connect", "vim"])


def test_connect_parses_url_and_key_file():
    args = build_parser().parse_args(
        ["connect", "claude", "--url", "https://h.example/mcp", "--key-file", "/k"])
    assert args.url == "https://h.example/mcp" and args.key_file == "/k"
    assert args.port is None, "an unset --port must stay None so --url can exclude it"


def test_connect_url_with_port_exits_nonzero(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["connect", "print", "--url", "https://h.example/mcp", "--port", "9000"])
    assert exc.value.code != 0
    assert "mutually exclusive" in capsys.readouterr().err


def test_subcommand_help_exits_zero():
    for sub in (["service", "--help"], ["connect", "--help"], ["service", "install", "--help"]):
        proc = subprocess.run([sys.executable, "-m", "yantrikdb_mcp", *sub],
                              capture_output=True, text=True, check=False)
        assert proc.returncode == 0, proc.stderr


def test_network_warnings():
    both = network_warnings(None, "0.0.0.0", has_key=False)
    assert len(both) == 2
    assert "127.0.0.1 in 0.29" in both[0]
    assert "YANTRIKDB_ALLOW_UNAUTHENTICATED=1" in both[1]
    assert network_warnings("0.0.0.0", "0.0.0.0", has_key=True) == []
    assert network_warnings("127.0.0.1", "127.0.0.1", has_key=False) == []
    assert len(network_warnings("192.168.1.5", "192.168.1.5", has_key=False)) == 1


def _stub_uvicorn(monkeypatch):
    import uvicorn

    served = []

    async def serve(self):
        served.append((self.config.host, self.config.port))

    monkeypatch.setattr(uvicorn.Server, "serve", serve)
    return served


def test_run_network_logs_the_warnings(monkeypatch, caplog):
    """The use, not just the helper: _run_network must emit them."""
    monkeypatch.delenv("YANTRIKDB_API_KEY", raising=False)
    monkeypatch.delenv("YANTRIKDB_API_KEY_FILE", raising=False)
    served = _stub_uvicorn(monkeypatch)
    with caplog.at_level("WARNING", logger="yantrikdb.mcp"):
        yantrikdb_mcp._run_network("streamable-http", None, 18999)
    assert served == [("0.0.0.0", 18999)]
    text = caplog.text
    assert "becomes 127.0.0.1 in 0.29" in text
    assert "UNAUTHENTICATED server on a non-loopback address" in text


def test_run_network_refuses_mismatched_keys(monkeypatch, tmp_path):
    key_file = tmp_path / "k"
    key_file.write_text("from-file\n")
    monkeypatch.setenv("YANTRIKDB_API_KEY", "from-env")
    monkeypatch.setenv("YANTRIKDB_API_KEY_FILE", str(key_file))
    served = _stub_uvicorn(monkeypatch)
    with pytest.raises(SystemExit) as exc:
        yantrikdb_mcp._run_network("streamable-http", "127.0.0.1", 18998)
    assert exc.value.code == 2 and served == []


def test_episode_preload_precedes_stdio_and_is_optional(monkeypatch):
    snowball = pytest.importorskip("nltk.stem.snowball")
    events = []
    monkeypatch.setattr(snowball, "EnglishStemmer", lambda: events.append("stemmer"))
    monkeypatch.setattr(yantrikdb_mcp.mcp, "run", lambda transport: events.append(transport))
    main([])
    assert events == ["stdio"]
    main(["--preload-episodes"])
    assert events == ["stdio", "stemmer", "stdio"]
