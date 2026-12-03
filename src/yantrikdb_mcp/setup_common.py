"""Shared plumbing for `yantrikdb-mcp service` and `yantrikdb-mcp connect`.

Everything that touches the user's machine goes through this module:

- ``user_home()`` is the ONE place the home directory is resolved. Every path
  `service` and `connect` read or write is derived from it (or from an
  explicit client env var such as CODEX_HOME), so tests replace this single
  function and can never touch the real home.
- ``Runner`` is the ONE place OS commands are executed. Tests inject a fake
  that records the argv instead of running `claude`, `schtasks`, `systemctl`…
- File writes are backup-then-atomic-replace, and never happen in dry-run.
- The API key is read from / generated into a key file and is never printed;
  ``redact`` scrubs it from anything that is.
"""
from __future__ import annotations

import os
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import NamedTuple

DEFAULT_PORT = 8420
SERVER_NAME = "yantrikdb"
REDACTED = "<redacted>"


# ── Paths ──────────────────────────────────────────────────────────────


def user_home() -> Path:
    """The user's home directory. Tests monkeypatch this function."""
    return Path.home()


def env(name: str) -> str | None:
    """A non-empty environment variable, or None."""
    value = os.environ.get(name, "").strip()
    return value or None


def state_dir() -> Path:
    """`~/.yantrikdb` — database, key file, logs and the Windows launcher."""
    return user_home() / ".yantrikdb"


def key_file_path() -> Path:
    return state_dir() / "api-key"


def server_url(port: int) -> str:
    return f"http://127.0.0.1:{port}/mcp"


# ── Command runner ─────────────────────────────────────────────────────


class RunResult(NamedTuple):
    returncode: int
    stdout: str
    stderr: str


class Runner:
    """Executes OS commands. Replaced by a recording fake in tests.

    Callers pass argv that may contain the API key (the `claude mcp add
    --header` call does). Nothing here logs argv; callers print commands only
    through ``redact``.
    """

    def which(self, name: str) -> str | None:
        return shutil.which(name)

    def run(self, argv: list[str], *, timeout: float = 120) -> RunResult:
        try:
            proc = subprocess.run(
                argv, capture_output=True, text=True, timeout=timeout, check=False,
            )
        except FileNotFoundError as exc:
            return RunResult(127, "", str(exc))
        except subprocess.TimeoutExpired:
            return RunResult(124, "", f"timed out after {timeout:.0f}s")
        return RunResult(proc.returncode, proc.stdout or "", proc.stderr or "")

    def spawn(self, argv: list[str]) -> None:
        """Start a detached background process and do not wait for it."""
        kwargs: dict = {
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.DEVNULL,
            "close_fds": True,
        }
        if sys.platform == "win32":
            kwargs["creationflags"] = (
                subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
                | subprocess.CREATE_NO_WINDOW
            )
        else:
            kwargs["start_new_session"] = True
        subprocess.Popen(argv, **kwargs)


# ── Output helpers ─────────────────────────────────────────────────────


def redact(text: str, key: str | None) -> str:
    if key:
        text = text.replace(key, REDACTED)
    return text


def warn(message: str) -> None:
    print(f"warning: {message}", file=sys.stderr)


# ── File writes ────────────────────────────────────────────────────────


def read_text(path: Path) -> str | None:
    """File content with line endings untouched, or None if absent."""
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return None
    return data.decode("utf-8-sig")  # tolerate a BOM some editors add


def backup(path: Path) -> Path | None:
    """Copy `path` to `<path>.bak-yantrikdb-<timestamp>` before modifying it."""
    if not path.exists():
        return None
    stamp = time.strftime("%Y%m%d-%H%M%S")
    dst = path.with_name(f"{path.name}.bak-yantrikdb-{stamp}")
    n = 1
    while dst.exists():
        n += 1
        dst = path.with_name(f"{path.name}.bak-yantrikdb-{stamp}-{n}")
    shutil.copy2(path, dst)
    return dst


def atomic_write_text(path: Path, text: str, *, mode: int | None = None) -> None:
    """Write via a temp file in the same directory and os.replace it in.

    An existing file's permission bits are carried over (~/.claude.json may
    be 0600); `mode` applies only to files that did not exist.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    old_mode = None
    if path.exists():
        old_mode = path.stat().st_mode & 0o7777
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(text.encode("utf-8"))
        if os.name != "nt":
            if old_mode is not None:
                os.chmod(tmp, old_mode)
            elif mode is not None:
                os.chmod(tmp, mode)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


# ── API key file ───────────────────────────────────────────────────────


class KeyFileError(RuntimeError):
    pass


def read_key(path: Path) -> str:
    """The key stored in `path` (surrounding whitespace stripped)."""
    try:
        key = path.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        raise KeyFileError(f"API key file {path} does not exist") from None
    except OSError as exc:
        raise KeyFileError(f"cannot read API key file {path}: {exc}") from None
    if not key:
        raise KeyFileError(f"API key file {path} is empty")
    return key


def restrict_to_user(path: Path, runner: Runner) -> bool:
    """Owner-only access: 0600 on POSIX, an owner-only ACL on Windows.

    Windows is best-effort: icacls can be missing or refuse (e.g. on a
    network home), in which case the caller warns and carries on.
    """
    if os.name != "nt":
        os.chmod(path, 0o600)
        return True
    user = os.environ.get("USERNAME")
    if not user:
        return False
    result = runner.run(["icacls", str(path), "/inheritance:r", "/grant:r", f"{user}:F"])
    return result.returncode == 0


def ensure_key_file(runner: Runner, *, dry_run: bool = False) -> tuple[Path, bool]:
    """Return (key file path, created). Generates the key when missing.

    The key itself is never returned to a caller that prints: read it with
    ``read_key`` where it is needed.
    """
    path = key_file_path()
    if path.exists():
        read_key(path)  # validate: empty/unreadable is an error, not a regen
        if os.name != "nt" and path.stat().st_mode & 0o077:
            warn(f"{path} is readable by other users; run: chmod 600 {path}")
        return path, False
    if dry_run:
        return path, True
    path.parent.mkdir(parents=True, exist_ok=True)
    key = secrets.token_urlsafe(32)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
    fd = os.open(str(path), flags, 0o600)
    with os.fdopen(fd, "wb") as fh:
        fh.write((key + "\n").encode("ascii"))
    if not restrict_to_user(path, runner):
        warn(
            f"could not restrict {path} to the current user; "
            "check its permissions by hand (it holds the server's API key)"
        )
    return path, True
