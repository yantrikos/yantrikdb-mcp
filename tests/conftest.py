"""Shared fixtures for the `service` / `connect` tests.

`fake_home` is the safety net for every test that could write a client
config, a key file or a service definition: the home directory, every env var
those code paths consult, and `setup_common.user_home()` (the single function
all paths derive from) are pointed at a temp dir, and the test fails loudly if
the redirect did not take.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from yantrikdb_mcp import setup_common
from yantrikdb_mcp.setup_common import Runner, RunResult

_REAL_HOME = Path(os.path.expanduser("~")).resolve()

_CLEARED_ENV = (
    "XDG_CONFIG_HOME", "CODEX_HOME", "CLAUDE_CONFIG_DIR",
    "YANTRIKDB_API_KEY", "YANTRIKDB_API_KEY_FILE", "YANTRIKDB_DB_PATH",
    "YANTRIKDB_EMBEDDER", "YANTRIKDB_EMBEDDING_MODEL", "YANTRIKDB_EMBEDDING_DIM",
    "YANTRIKDB_TOOL_PROFILE", "YANTRIKDB_ALLOWED_HOSTS",
)


@pytest.fixture
def fake_home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("APPDATA", str(home / "AppData" / "Roaming"))
    for var in _CLEARED_ENV:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(setup_common, "user_home", lambda: home)
    monkeypatch.chdir(work)
    assert setup_common.user_home().resolve() != _REAL_HOME
    assert not str(setup_common.key_file_path().resolve()).startswith(str(_REAL_HOME / ".yantrikdb"))
    return home


class FakeRunner(Runner):
    """Records commands instead of running them. Never executes anything."""

    def __init__(self, which: dict | None = None, handler=None):
        self.calls: list[list[str]] = []
        self.spawned: list[list[str]] = []
        self._which = which or {}
        self._handler = handler or (lambda argv: RunResult(0, "", ""))

    def which(self, name):
        return self._which.get(name)

    def run(self, argv, *, timeout=120):
        self.calls.append(list(argv))
        return self._handler(list(argv))

    def spawn(self, argv):
        self.spawned.append(list(argv))


@pytest.fixture
def runner():
    return FakeRunner()


@pytest.fixture
def key_file(fake_home):
    """A key file as `service install` would leave it."""
    path = setup_common.key_file_path()
    path.parent.mkdir(parents=True)
    key = "test-key-" + "x" * 30
    path.write_text(key + "\n", encoding="utf-8")
    return key
