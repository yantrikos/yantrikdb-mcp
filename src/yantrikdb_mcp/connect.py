"""`yantrikdb-mcp connect <client>` — point MCP clients at one shared server.

Every client is registered at USER scope with the streamable-http URL of the
server `yantrikdb-mcp service install` runs (http://127.0.0.1:<port>/mcp),
authenticating with the key from ~/.yantrikdb/api-key. `--url` and
`--key-file` point the same entries at a server elsewhere instead. Either way
every workspace and every agent talks to ONE server process, so a memory
written in one session is visible to the next call in any other. (Two stdio
processes on one database do not have that property: each loads its indexes
at open and never sees the other's later writes.)

Safety contract, for every file touched:
  - unchanged content is never rewritten (a second run is a no-op);
  - an existing file is copied to `<file>.bak-yantrikdb-<timestamp>` first;
  - writes are atomic (temp file + os.replace);
  - `--dry-run` writes nothing and prints a diff;
  - the key is written into the client's own user config (where the client
    needs it) but is never printed unless `--show-key` is given.
"""
from __future__ import annotations

import copy
import difflib
import json
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

from . import setup_common as sc
from ._compat import is_loopback_host
from .instructions import BLOCK, BlockError, apply_block

CLIENTS = ("claude", "codex", "code-puppy", "cursor", "print")
DEFAULT_PUPPY_AGENT = "code-puppy"

try:  # Python 3.11+
    import tomllib as _toml
except ModuleNotFoundError:  # pragma: no cover - 3.10 without tomli
    try:
        import tomli as _toml  # type: ignore[no-redef]
    except ModuleNotFoundError:
        _toml = None


class ConnectError(RuntimeError):
    pass


@dataclass
class Options:
    port: int | None = None  # None: sc.DEFAULT_PORT (and leaves --url free)
    url: str | None = None  # a full MCP endpoint elsewhere; excludes `port`
    key_file: Path | None = None  # None: ~/.yantrikdb/api-key
    instructions: bool = False
    dry_run: bool = False
    remove: bool = False
    show_key: bool = False
    agent: str = DEFAULT_PUPPY_AGENT
    cwd: Path = field(default_factory=Path.cwd)


class Session:
    """One `connect` invocation: options, runner, output, and the key."""

    def __init__(self, opts: Options, runner: sc.Runner | None = None,
                 out: Callable[[str], None] = print):
        self.opts = opts
        self.runner = runner or sc.Runner()
        self.out = out
        self._key: str | None = None
        self.changed: list[Path] = []

    # ── key ──
    @property
    def key_path(self) -> Path:
        return Path(self.opts.key_file) if self.opts.key_file else sc.key_file_path()

    def key(self) -> str:
        if self._key is None:
            try:
                self._key = sc.read_key(self.key_path)
            except sc.KeyFileError as exc:
                if self.opts.key_file:
                    hint = "Put the server's API key in that file (one line)."
                elif self.opts.url:
                    hint = ("Pass --key-file with a file holding the API key of the server at "
                            f"{self.opts.url}.")
                else:
                    hint = ("Run `yantrikdb-mcp service install` first; it creates the key "
                            "and starts the shared server.")
                raise ConnectError(f"{exc}. {hint}") from None
        return self._key

    def show(self, text: str) -> str:
        """Text safe to print: the key redacted unless --show-key."""
        if self.opts.show_key or self._key is None:
            return text
        return sc.redact(text, self._key)

    @property
    def url(self) -> str:
        if self.opts.url:
            return self.opts.url
        return sc.server_url(self.opts.port if self.opts.port is not None else sc.DEFAULT_PORT)

    def auth_header(self) -> str:
        return f"Bearer {self.key()}"

    # ── file edits ──
    def write(self, path: Path, new: str, *, secret: bool = True) -> bool:
        """Apply a whole-file edit under the safety contract. True if changed."""
        old = sc.read_text(path)
        if old == new:
            self.out(f"  unchanged  {path}")
            return False
        if self.opts.dry_run:
            self.out(f"  would {'update' if old is not None else 'create'}  {path}")
            diff = difflib.unified_diff(
                (old or "").splitlines(keepends=True), new.splitlines(keepends=True),
                fromfile=f"{path} (current)", tofile=f"{path} (after connect)",
            )
            for line in diff:
                self.out(self.show(line.rstrip("\r\n")))
            return True
        bak = sc.backup(path)
        sc.atomic_write_text(path, new, mode=0o600 if secret else None)
        self.changed.append(path)
        self.out(f"  {'updated' if old is not None else 'created'}  {path}"
                 + (f"  (backup: {bak.name})" if bak else ""))
        return True

    def instructions_file(self, path: Path) -> None:
        if not self.opts.instructions:
            return
        old = sc.read_text(path)
        if self.opts.remove and old is None:
            self.out(f"  unchanged  {path}")
            return
        try:
            new = apply_block(old, remove=self.opts.remove)
        except BlockError as exc:
            raise ConnectError(f"{path}: {exc}; fix the markers by hand") from None
        self.write(path, new, secret=False)


# ── JSON helpers ───────────────────────────────────────────────────────


def _load_json(path: Path) -> dict | None:
    text = sc.read_text(path)
    if text is None or not text.strip():
        return None
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ConnectError(f"{path} is not valid JSON ({exc}); not touching it") from None
    if not isinstance(data, dict):
        raise ConnectError(f"{path} does not hold a JSON object; not touching it")
    return data


def _json_edit(s: Session, path: Path, mutate: Callable[[dict], None]) -> bool:
    """Load, mutate, and write back only if the data actually changed.

    json.loads keeps key order, so untouched keys stay where they were.
    """
    data = _load_json(path)
    work = copy.deepcopy(data) if data is not None else {}
    mutate(work)
    if work == (data if data is not None else {}):
        s.out(f"  unchanged  {path}")
        return False
    return s.write(path, json.dumps(work, indent=2, ensure_ascii=False) + "\n")


def _is_stdio(entry) -> bool:
    return isinstance(entry, dict) and ("command" in entry or entry.get("type") == "stdio")


def _warn_divergent(where: str, entry) -> None:
    if _is_stdio(entry):
        sc.warn(
            f"{where} has a stdio (command-based) `yantrikdb` entry. A stdio server is a "
            "separate process on the same database and will not see the shared server's "
            "new memories (nor it, yours) until restarted."
        )


# ── claude ─────────────────────────────────────────────────────────────
# User scope lives in ~/.claude.json under the top-level "mcpServers" key;
# local scope under "projects.<path>.mcpServers"; project scope in the
# repository's .mcp.json. Precedence is local > project > user, so a local or
# project `yantrikdb` entry SHADOWS the shared server in that directory.
# CLI form (docs.claude.com/en/docs/claude-code/mcp and `claude mcp add --help`):
#   claude mcp add --transport http --scope user <name> <url> --header "K: V"
# CLAUDE_CONFIG_DIR, when set, relocates both .claude.json and CLAUDE.md.


def _claude_dir() -> Path:
    custom = sc.env("CLAUDE_CONFIG_DIR")
    return Path(custom) if custom else sc.user_home() / ".claude"


def _claude_json() -> Path:
    custom = sc.env("CLAUDE_CONFIG_DIR")
    return Path(custom) / ".claude.json" if custom else sc.user_home() / ".claude.json"


def claude_entry(url: str, auth: str) -> dict:
    return {"type": "http", "url": url, "headers": {"Authorization": auth}}


def _claude_warnings(s: Session, data: dict | None) -> None:
    data = data or {}
    _warn_divergent("~/.claude.json (user scope)", (data.get("mcpServers") or {}).get(sc.SERVER_NAME))
    for proj, cfg in (data.get("projects") or {}).items():
        entry = ((cfg or {}).get("mcpServers") or {}).get(sc.SERVER_NAME)
        if entry is not None:
            sc.warn(
                f"Claude Code has a local-scope `yantrikdb` entry for {proj}; it overrides the "
                "shared server there. Remove it from that directory with: "
                "claude mcp remove yantrikdb -s local"
            )
    proj_file = s.opts.cwd / ".mcp.json"
    proj = _load_json_quiet(proj_file)
    if proj and sc.SERVER_NAME in (proj.get("mcpServers") or {}):
        sc.warn(
            f"{proj_file} (project scope) defines `yantrikdb`; in this project it overrides "
            "the shared server. Remove that entry if you want the shared server here."
        )
    settings = _load_json_quiet(_claude_dir() / "settings.json") or {}
    for plugin, enabled in (settings.get("enabledPlugins") or {}).items():
        if enabled and str(plugin).split("@")[0] == sc.SERVER_NAME:
            sc.warn(
                f"the Claude Code plugin {plugin} is enabled; it starts its own stdio server. "
                f"Disable it (/plugin disable {plugin}) to use only the shared server."
            )


def _load_json_quiet(path: Path) -> dict | None:
    """Best-effort read for warnings only: an unreadable or malformed file
    (another user's directory, a permission error, bad encoding) must never
    stop `connect`; it just means there is nothing to warn about."""
    try:
        return _load_json(path)
    except (ConnectError, OSError, UnicodeDecodeError):
        return None


def connect_claude(s: Session) -> None:
    path = _claude_json()
    data = _load_json(path)
    current = ((data or {}).get("mcpServers") or {}).get(sc.SERVER_NAME)
    cli = s.runner.which("claude")
    s.out(f"claude ({'via the claude CLI' if cli else 'editing ' + str(path)}):")
    _claude_warnings(s, data)

    if s.opts.remove:
        if current is None:
            s.out("  no user-scope yantrikdb entry")
        elif cli:
            _claude_cli(s, path, [[cli, "mcp", "remove", sc.SERVER_NAME, "-s", "user"]])
        else:
            _json_edit(s, path, lambda d: (d.get("mcpServers") or {}).pop(sc.SERVER_NAME, None))
    else:
        want = claude_entry(s.url, s.auth_header())
        if current == want:
            s.out(f"  unchanged  {path}")
        elif cli:
            cmds = []
            if current is not None:
                cmds.append([cli, "mcp", "remove", sc.SERVER_NAME, "-s", "user"])
            cmds.append([cli, "mcp", "add", "--transport", "http", "--scope", "user",
                         sc.SERVER_NAME, s.url, "--header", f"Authorization: {s.auth_header()}"])
            _claude_cli(s, path, cmds)
        else:
            _json_edit(s, path, lambda d: d.setdefault("mcpServers", {}).__setitem__(sc.SERVER_NAME, want))
    s.instructions_file(_claude_dir() / "CLAUDE.md")


def _claude_cli(s: Session, path: Path, cmds: list[list[str]]) -> None:
    if s.opts.dry_run:
        for argv in cmds:
            s.out("  would run: " + s.show(" ".join(_quote(a) for a in argv)))
        return
    bak = sc.backup(path)
    if bak:
        s.out(f"  backup: {bak}")
    for argv in cmds:
        res = s.runner.run(argv)
        is_remove = argv[1:3] == ["mcp", "remove"]
        if res.returncode != 0 and not (is_remove and not s.opts.remove):
            raise ConnectError(
                "`" + s.show(" ".join(_quote(a) for a in argv[:4])) + " …` failed: "
                + s.show((res.stderr or res.stdout).strip())
            )
    s.changed.append(path)
    s.out(f"  {'removed' if s.opts.remove else 'registered'} user-scope yantrikdb ({s.url})")


def _quote(arg: str) -> str:
    return f'"{arg}"' if (" " in arg or not arg) else arg


# ── codex ──────────────────────────────────────────────────────────────
# ~/.codex/config.toml (or $CODEX_HOME/config.toml). A streamable-HTTP server
# is a table with `url` and an optional `http_headers` map
# (developers.openai.com/codex/mcp, "Streamable HTTP" config keys).
# No TOML writer dependency: our table (and any of its sub-tables) is
# replaced textually, everything else stays byte-identical, and the result is
# parsed with tomllib before it replaces the file.


def _codex_home() -> Path:
    custom = sc.env("CODEX_HOME")
    return Path(custom) if custom else sc.user_home() / ".codex"


def _toml_str(value: str) -> str:
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


def codex_table(url: str, auth: str, nl: str = "\n") -> str:
    return nl.join([
        f"[mcp_servers.{sc.SERVER_NAME}]",
        f"url = {_toml_str(url)}",
        f'http_headers = {{ "Authorization" = {_toml_str(auth)} }}',
    ]) + nl


_ANY_HEADER = re.compile(r"^[ \t]*\[")
_OUR_HEADER = re.compile(
    r"""^[ \t]*\[[ \t]*mcp_servers[ \t]*\.[ \t]*(?:yantrikdb|"yantrikdb"|'yantrikdb')"""
    r"""[ \t]*(?:\.[^\]\r\n]*)?\][ \t]*(?:\#.*)?$"""
)


def replace_toml_table(text: str, table: str | None) -> str:
    """Replace `[mcp_servers.yantrikdb]` and its sub-tables with `table`
    (or delete them when `table` is None). Text outside them is untouched."""
    lines = text.splitlines(keepends=True)
    headers = [i for i, ln in enumerate(lines) if _ANY_HEADER.match(ln)]
    spans: list[tuple[int, int]] = []
    for n, i in enumerate(headers):
        if not _OUR_HEADER.match(lines[i].rstrip("\r\n")):
            continue
        end = headers[n + 1] if n + 1 < len(headers) else len(lines)
        # Trailing blank/comment lines belong to whatever follows.
        while end > i + 1 and (not lines[end - 1].strip() or lines[end - 1].lstrip().startswith("#")):
            end -= 1
        if table is None:  # removing: take the blank lines after the body too
            while end < len(lines) and not lines[end].strip():
                end += 1
            if end == len(lines) and i > 0 and not lines[i - 1].strip():
                i -= 1  # last table: drop the separator insert added before it
        spans.append((i, end))
    if not spans:
        if table is None:
            return text
        nl = "\r\n" if "\r\n" in text else "\n"
        if not text.strip():
            return table
        if not text.endswith(("\n", "\r\n")):
            text += nl
        return text + nl + table
    out: list[str] = []
    pos = 0
    for k, (start, end) in enumerate(spans):
        out.extend(lines[pos:start])
        if k == 0 and table is not None:
            out.append(table)
        pos = end
    out.extend(lines[pos:])
    return "".join(out)


def _strip_ours(doc: dict) -> dict:
    doc = json.loads(json.dumps(doc, default=str))
    servers = doc.get("mcp_servers")
    if isinstance(servers, dict):
        servers.pop(sc.SERVER_NAME, None)
        if not servers:
            doc.pop("mcp_servers")
    return doc


def _validate_toml(path: Path, old: str, new: str, want: dict | None) -> None:
    """The edit must parse, set exactly our entry, and change nothing else."""
    if _toml is None:  # pragma: no cover - 3.10 without tomli
        return
    try:
        after = _toml.loads(new)
    except Exception as exc:  # noqa: BLE001 - any parse failure aborts
        raise ConnectError(
            f"editing {path} would produce invalid TOML ({exc}); not touching it. "
            "Add the [mcp_servers.yantrikdb] table by hand (see `yantrikdb-mcp connect print`)."
        ) from None
    before = _toml.loads(old) if old.strip() else {}
    got = (after.get("mcp_servers") or {}).get(sc.SERVER_NAME)
    if got != want or _strip_ours(after) != _strip_ours(before):
        raise ConnectError(
            f"{path} defines yantrikdb in a form this tool cannot edit safely (inline or "
            "dotted keys); not touching it. Edit it by hand (see `yantrikdb-mcp connect print`)."
        )


def connect_codex(s: Session) -> None:
    home = _codex_home()
    path = home / "config.toml"
    s.out(f"codex (editing {path}):")
    old = sc.read_text(path) or ""
    if old.strip() and _toml is not None:
        try:
            doc = _toml.loads(old)
        except Exception as exc:  # noqa: BLE001
            raise ConnectError(f"{path} is not valid TOML ({exc}); not touching it") from None
        _warn_divergent(str(path), (doc.get("mcp_servers") or {}).get(sc.SERVER_NAME))
    proj = s.opts.cwd / ".codex" / "config.toml"
    if _proj_has_codex(proj):
        sc.warn(f"{proj} (project config) defines yantrikdb; it overrides the shared server in this project.")

    if s.opts.remove:
        new, want = replace_toml_table(old, None), None
    else:
        nl = "\r\n" if "\r\n" in old else "\n"
        auth = s.auth_header()
        new = replace_toml_table(old, codex_table(s.url, auth, nl))
        want = {"url": s.url, "http_headers": {"Authorization": auth}}
    if new != old:
        _validate_toml(path, old, new, want)
        s.write(path, new)
    else:
        s.out(f"  unchanged  {path}")

    override = home / "AGENTS.override.md"
    override_text = sc.read_text(override)
    target = override if override_text and override_text.strip() else home / "AGENTS.md"
    s.instructions_file(target)


def _proj_has_codex(path: Path) -> bool:
    try:
        text = sc.read_text(path)
    except (OSError, UnicodeDecodeError):
        return False  # best-effort warning check; never block `connect`
    if not text:
        return False
    return any(_OUR_HEADER.match(ln) for ln in text.splitlines())


# ── code-puppy ─────────────────────────────────────────────────────────
# Config dir: $XDG_CONFIG_HOME/code_puppy when XDG_CONFIG_HOME is set, else
# ~/.code_puppy (code_puppy/config.py `_get_xdg_dir`). Servers live in
# mcp_servers.json under "mcp_servers"; an http server is
# {"type": "http", "url", "headers"} (code_puppy/mcp_/managed_server.py).
# Servers are STRICTLY OPT-IN per agent: an agent only gets servers bound in
# mcp_agent_bindings.json as bindings.<agent>.<server>.auto_start
# (code_puppy/mcp_/agent_bindings.py). Without the binding the server is
# registered but never started, so the binding is not optional.


def _puppy_dir() -> Path:
    xdg = sc.env("XDG_CONFIG_HOME")
    return Path(xdg) / "code_puppy" if xdg else sc.user_home() / ".code_puppy"


def puppy_entry(url: str, auth: str) -> dict:
    return {"type": "http", "url": url, "headers": {"Authorization": auth}, "timeout": 30}


def connect_code_puppy(s: Session) -> None:
    cfg = _puppy_dir()
    servers_path = cfg / "mcp_servers.json"
    bindings_path = cfg / "mcp_agent_bindings.json"
    s.out(f"code-puppy (editing {servers_path} and {bindings_path.name}, agent {s.opts.agent!r}):")
    data = _load_json(servers_path) or {}
    current = (data.get("mcp_servers") or data.get("mcpServers") or {}).get(sc.SERVER_NAME)
    _warn_divergent(str(servers_path), current)
    proj = _load_json_quiet(s.opts.cwd / ".code_puppy" / "mcp_servers.json") or {}
    if sc.SERVER_NAME in (proj.get("mcp_servers") or proj.get("mcpServers") or {}):
        sc.warn(f"{s.opts.cwd / '.code_puppy' / 'mcp_servers.json'} (project config) defines "
                "yantrikdb; when trusted it overrides the shared server in this project.")

    if s.opts.remove:
        def drop_server(d: dict) -> None:
            for k in ("mcp_servers", "mcpServers"):
                if isinstance(d.get(k), dict):
                    d[k].pop(sc.SERVER_NAME, None)

        def drop_bindings(d: dict) -> None:
            for agent_map in (d.get("bindings") or {}).values():
                if isinstance(agent_map, dict):
                    agent_map.pop(sc.SERVER_NAME, None)

        _json_edit(s, servers_path, drop_server)
        _json_edit(s, bindings_path, drop_bindings)
    else:
        want = puppy_entry(s.url, s.auth_header())

        def set_server(d: dict) -> None:
            # Keep the wrapper key the file already uses (both are accepted).
            key = "mcpServers" if "mcpServers" in d and "mcp_servers" not in d else "mcp_servers"
            d.setdefault(key, {})[sc.SERVER_NAME] = want

        def set_binding(d: dict) -> None:
            agent_map = d.setdefault("bindings", {}).setdefault(s.opts.agent, {})
            opts = dict(agent_map.get(sc.SERVER_NAME) or {})
            opts["auto_start"] = True
            agent_map[sc.SERVER_NAME] = opts

        _json_edit(s, servers_path, set_server)
        _json_edit(s, bindings_path, set_binding)
    s.instructions_file(cfg / "AGENTS.md")


# ── cursor ─────────────────────────────────────────────────────────────
# Global servers: ~/.cursor/mcp.json, "mcpServers": {name: {"url", "headers"}}
# (docs.cursor.com/context/model-context-protocol). Cursor's global rules are
# app settings, not a file, so the instruction block is printed for pasting.


def cursor_entry(url: str, auth: str) -> dict:
    return {"url": url, "headers": {"Authorization": auth}}


def connect_cursor(s: Session) -> None:
    path = sc.user_home() / ".cursor" / "mcp.json"
    s.out(f"cursor (editing {path}):")
    data = _load_json(path) or {}
    _warn_divergent(str(path), (data.get("mcpServers") or {}).get(sc.SERVER_NAME))
    proj = _load_json_quiet(s.opts.cwd / ".cursor" / "mcp.json") or {}
    if sc.SERVER_NAME in (proj.get("mcpServers") or {}):
        sc.warn(f"{s.opts.cwd / '.cursor' / 'mcp.json'} (project config) defines yantrikdb; "
                "it overrides the shared server in this project.")
    if s.opts.remove:
        _json_edit(s, path, lambda d: (d.get("mcpServers") or {}).pop(sc.SERVER_NAME, None))
    else:
        want = cursor_entry(s.url, s.auth_header())
        _json_edit(s, path, lambda d: d.setdefault("mcpServers", {}).__setitem__(sc.SERVER_NAME, want))
    if s.opts.instructions:
        if s.opts.remove:
            s.out("  Cursor rules are app settings: delete the YantrikDB block from "
                  "Settings -> Rules -> User Rules by hand.")
        else:
            s.out("  Cursor keeps global rules in app settings. Paste this block into "
                  "Settings -> Rules -> User Rules:")
            s.out(BLOCK.rstrip("\n"))


# ── print ──────────────────────────────────────────────────────────────


def connect_print(s: Session) -> None:
    if s.opts.show_key:
        auth = s.auth_header()
    else:
        auth = f"Bearer {sc.REDACTED}"
    url = s.url
    s.out("# Shared YantrikDB server: " + url)
    s.out(f"# Key file: {s.key_path}"
          + ("" if s.opts.show_key else "  (key shown as <redacted>; --show-key prints it)"))
    s.out("\n## Claude Code (user scope)")
    s.out(f'claude mcp add --transport http --scope user yantrikdb {url} --header "Authorization: {auth}"')
    s.out(json.dumps({"mcpServers": {sc.SERVER_NAME: claude_entry(url, auth)}}, indent=2))
    s.out("\n## Codex (~/.codex/config.toml)")
    s.out(codex_table(url, auth).rstrip("\n"))
    s.out("\n## code-puppy (~/.code_puppy/mcp_servers.json + mcp_agent_bindings.json)")
    s.out(json.dumps({"mcp_servers": {sc.SERVER_NAME: puppy_entry(url, auth)}}, indent=2))
    s.out(json.dumps({"bindings": {s.opts.agent: {sc.SERVER_NAME: {"auto_start": True}}}}, indent=2))
    s.out("\n## Cursor (~/.cursor/mcp.json)")
    s.out(json.dumps({"mcpServers": {sc.SERVER_NAME: cursor_entry(url, auth)}}, indent=2))
    if s.opts.instructions:
        s.out("\n## Instruction block for a global instructions file")
        s.out(BLOCK.rstrip("\n"))


HANDLERS: dict[str, Callable[[Session], None]] = {
    "claude": connect_claude,
    "codex": connect_codex,
    "code-puppy": connect_code_puppy,
    "cursor": connect_cursor,
    "print": connect_print,
}


def validate_url(url: str) -> list[str]:
    """Check a `--url` value. Returns warnings; raises ConnectError if unusable.

    The URL is written verbatim into every client's config, so it is refused
    rather than repaired: no scheme other than http/https, no missing host,
    no bare `/` path (the MCP endpoint is a path such as /mcp), and nothing a
    client config should not carry (credentials, query, fragment, spaces).
    """
    if not url or url != url.strip() or any(c.isspace() or ord(c) < 32 for c in url):
        raise ConnectError(f"--url {url!r}: must be a URL without spaces or control characters")
    try:
        parts = urlsplit(url)
        parts.port  # noqa: B018 - raises ValueError on a non-numeric or out-of-range port
    except ValueError as exc:
        raise ConnectError(f"--url {url}: {exc}") from None
    if parts.scheme.lower() not in ("http", "https"):
        raise ConnectError(f"--url {url}: the scheme must be http:// or https://")
    host = parts.hostname or ""
    if not host:
        raise ConnectError(f"--url {url}: no host name")
    if parts.username is not None or parts.password is not None:
        raise ConnectError(f"--url {url}: credentials do not belong in the URL; "
                           "the key is read from --key-file")
    if parts.query or parts.fragment or url.endswith(("?", "#")):
        raise ConnectError(f"--url {url}: the MCP endpoint takes no query or fragment")
    if parts.path in ("", "/"):
        base = f"{parts.scheme}://{parts.netloc}"
        raise ConnectError(
            f"--url {url}: no endpoint path. The server serves MCP at a path, normally "
            f"/mcp: try --url {base}/mcp"
        )
    warnings = []
    if parts.scheme.lower() == "http" and not is_loopback_host(host):
        warnings.append(
            f"{url} is plain http to a non-loopback host: the bearer token travels "
            "unencrypted to anyone on the network path. Prefer https:// (a TLS reverse "
            "proxy in front of the server)."
        )
    return warnings


def run(clients: list[str], opts: Options, runner: sc.Runner | None = None,
        out: Callable[[str], None] = print) -> int:
    if opts.url is not None:
        if opts.port is not None:
            print("error: --url and --port are mutually exclusive: the port goes in the URL",
                  file=sys.stderr)
            return 2
        try:
            for message in validate_url(opts.url):
                sc.warn(message)
        except ConnectError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
    s = Session(opts, runner, out)
    failed = False
    for client in dict.fromkeys(clients):
        try:
            HANDLERS[client](s)
        except (ConnectError, sc.KeyFileError) as exc:
            print(f"error: {client}: {s.show(str(exc))}", file=sys.stderr)
            failed = True
    if s.changed and not opts.dry_run:
        out("Restart the connected client(s) to pick up the change.")
    if opts.dry_run:
        out("Dry run: nothing was written.")
    return 1 if failed else 0
