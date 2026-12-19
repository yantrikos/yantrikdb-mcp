<!-- mcp-name: io.github.yantrikos/yantrikdb-mcp -->
# YantrikDB MCP Server

**YantrikDB — Cognitive memory for AI agents. Persistent semantic recall, knowledge graph, contradiction detection, and procedural learning. Ships as embeddable engine, network database, or MCP server.**

Works with Claude Code, Cursor, Windsurf, [Hermes Agent](docs/hermes.md), [Prime Agent](docs/prime-agent.md), and any MCP-compatible client. Ships a portable [Agent Skills](https://agentskills.io) skill — [`skills/persistent-memory`](skills/persistent-memory/SKILL.md) — that teaches any compliant harness the memory golden path.

[![PyPI](https://img.shields.io/pypi/v/yantrikdb-mcp)](https://pypi.org/project/yantrikdb-mcp/)
[![PyPI downloads](https://img.shields.io/pypi/dm/yantrikdb-mcp)](https://pypi.org/project/yantrikdb-mcp/)
[![Python](https://img.shields.io/pypi/pyversions/yantrikdb-mcp)](https://pypi.org/project/yantrikdb-mcp/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
[![yantrikos/yantrikdb-mcp MCP server](https://glama.ai/mcp/servers/yantrikos/yantrikdb-mcp/badges/score.svg)](https://glama.ai/mcp/servers/yantrikos/yantrikdb-mcp)

**Website:** [yantrikdb.com](https://yantrikdb.com) · **Docs:** [yantrikdb.com/guides/mcp](https://yantrikdb.com/guides/mcp/) · **GitHub:** [yantrikos/yantrikdb-mcp](https://github.com/yantrikos/yantrikdb-mcp) · **Paper:** [Skill as Memory, Not Document](https://doi.org/10.5281/zenodo.20128887)

![yantrikdb-mcp demo: three memories stored over MCP, one recalled by a question that shares no words with it, then think() flagging that two stored beliefs about the same on-call lead contradict each other — the next session's recall comes back with open_conflicts: 1](docs/images/demo.gif)

*Every value on screen is the server's own answer over MCP — driver: [`docs/demo/demo.py`](docs/demo/demo.py), recorded with [`docs/demo/demo.tape`](docs/demo/demo.tape).*

## At a glance

| | |
|---|---|
| **What it is** | An MCP server that gives any MCP-compatible AI agent persistent, structured, queryable memory across sessions |
| **Install** | `pip install yantrikdb-mcp && yantrikdb-mcp service install`, then `yantrikdb-mcp connect <clients>` ([quick start](#quick-start-recommended)) |
| **Works with** | Claude Code, Cursor, Windsurf, Continue, Claude Desktop, [Hermes Agent](docs/hermes.md), [Prime Agent](docs/prime-agent.md), any MCP client |
| **Storage** | Local SQLite at `~/.yantrikdb/memory.db` (or any path; or HTTP cluster) |
| **Embedder** | The engine's default for new databases (potion-base-8M, 256-dim, downloaded on first use; the bundled 64-dim potion-base-2M when offline), 384-dim ONNX MiniLM (`[onnx]` extra), 256-dim multilingual (101 languages) |
| **Tools** | 21 — remember, recall, forget, correct, think, memory, graph, conflict, trigger, session, temporal, procedure, category, personality, stats, skill, gaps, conversation, task, pack, atlas |
| **License** | MIT (engine: Apache-2.0) |
| **Privacy** | All data on your machine. No telemetry. No external services. |

## Install

### Quick start (recommended)

```bash
pip install yantrikdb-mcp
yantrikdb-mcp service install
yantrikdb-mcp connect claude codex code-puppy --instructions --dry-run   # preview
yantrikdb-mcp connect claude codex code-puppy --instructions
yantrikdb-mcp service status
```

`service install` starts one memory server for your user at login, on
`127.0.0.1:8420` with a bearer key in `~/.yantrikdb/api-key`. `connect`
registers that server at user scope with each client you name (`claude`,
`codex`, `code-puppy`, `cursor`), so every workspace and every agent shares
one server and sees memories saved in any other session immediately.
`--instructions` makes YantrikDB the agent's default memory: it adds a marked
block to the client's global instructions file (`~/.claude/CLAUDE.md`,
Codex's `AGENTS.md`, code-puppy's `AGENTS.md`). The `--dry-run` line shows the
diff of every file it would change. Restart the clients afterwards. Details
and the full flag list: [Configure, option A](#a--shared-local-server-recommended);
a server on another machine: [Connect to a server elsewhere](#connect-to-a-server-elsewhere).

### Package size and the embedder extra

```bash
# Default — ~15-22 MB install (varies by platform), no native ML deps. A new
# database uses the engine's default embedder: potion-base-8M (256-dim), a
# one-time ~28 MB download, or the bundled 64-dim potion-base-2M when offline.
pip install yantrikdb-mcp

# Optional: higher-quality 384-dim ONNX MiniLM-L6-v2 embedder (~150 MB install).
# Auto-used when an existing pre-v0.6 database is detected.
pip install 'yantrikdb-mcp[onnx]'
```

### Single-client installs (stdio)

These register a stdio server that the client starts itself, one process per
session, instead of connecting to the shared server. Sessions on the same
database then do not see each other's new memories until restarted (see
[option C](#c--single-client-stdio)). Use them only for a single client, and
not alongside the quick start: `connect claude` warns when it finds the
Claude Code plugin enabled.

**Claude Code plugin.** `/plugin marketplace add yantrikos/yantrikdb-mcp`
then `/plugin install yantrikdb` — installs straight from this repo, no PyPI
round-trip. The plugin runs `uvx yantrikdb-mcp` over stdio.

**Cursor import.** Cursor reads the same `.cursor-plugin/plugin.json`
manifest (also `uvx yantrikdb-mcp` over stdio): Customize -> Plugins ->
Import from Repo, paste `yantrikos/yantrikdb-mcp` (teams: Dashboard ->
Plugins & MCPs -> Add Marketplace -> Import from Repo instead). Not yet in
Cursor's curated marketplace — this is the direct-import path, no review
needed. For the shared server, use `yantrikdb-mcp connect cursor` instead.

> **Upgrading from v0.5.x?** Your existing database stays at 384 dim — install
> the `[onnx]` extra to keep using it transparently. New installs use the
> engine's default embedder. v0.7.0+ pins the engine migration fix automatically.
> See [Embedder backends](#embedder-backends) below.

## Configure

Three ways to run it. **A** is the right choice for almost everyone on one
machine (it is the [quick start](#quick-start-recommended)); it is what
[`llms-install.md`](llms-install.md) has install agents recommend.

### A — Shared local server (recommended)

One server per user, started at login and bound to `127.0.0.1`. Every
workspace and every agent connects to it over HTTP, so a memory saved in one
session is visible in all the others immediately.

```bash
pip install yantrikdb-mcp
yantrikdb-mcp service install                  # key file + per-user service + health check
yantrikdb-mcp connect claude codex --dry-run   # preview: diff of each client's user config
yantrikdb-mcp connect claude codex             # register at user scope (all projects)
yantrikdb-mcp service status                   # server answering? service registered?
```

Why not one stdio server per client? Each stdio session starts its own
process on the same database. A process loads its indexes when it opens the
store and never sees writes another process makes afterwards, so sessions
silently diverge until restarted, and each one loads its own embedder.

#### `service` reference

| Command | What it does |
|---|---|
| `service install [--port 8420] [--dry-run]` | Creates `~/.yantrikdb/api-key` if missing (owner-only, never printed) and runs `<python> -m yantrikdb_mcp --transport streamable-http --host 127.0.0.1 --port 8420` with `YANTRIKDB_API_KEY_FILE` and `YANTRIKDB_STATELESS_HTTP=1` under a systemd user unit (Linux), a launchd agent (macOS) or a logon scheduled task (Windows; falls back to the Startup folder if `schtasks` refuses). Copies `YANTRIKDB_DB_PATH`, `YANTRIKDB_EMBEDDER`, `YANTRIKDB_EMBEDDING_MODEL`, `YANTRIKDB_EMBEDDING_DIM`, `YANTRIKDB_TOOL_PROFILE` `YANTRIKDB_MCP_UPDATES` and `YANTRIKDB_STATE_LANE` from your shell into the service. Refuses a port held by anything other than this server; re-running updates in place. `--dry-run` prints the files and commands. |
| `service status [--port]` | Authenticated MCP `initialize` against the server, plus whether the OS service is registered. Exit code 1 when the server is not answering. |
| `service uninstall [--purge-key]` | Stops and removes the service and launcher. Keeps the database, and the key file unless `--purge-key`. |

#### `connect` reference

`yantrikdb-mcp connect <client>... [--instructions] [--dry-run] [--remove] [--show-key] [--port 8420 | --url URL] [--key-file PATH] [--agent NAME]`

By default every client gets `http://127.0.0.1:<port>/mcp` and the key from
`~/.yantrikdb/api-key`. `--url` sets the full MCP endpoint of a server
elsewhere instead (http or https, with a path such as `/mcp`; not combined
with `--port`), and `--key-file` reads the bearer key from another file. See
[Connect to a server elsewhere](#connect-to-a-server-elsewhere).

| Client | What is written (user scope) |
|---|---|
| `claude` | `claude mcp add --transport http --scope user yantrikdb <url> --header "Authorization: Bearer …"` when the CLI is on PATH, else `mcpServers.yantrikdb` in `~/.claude.json`. `--instructions`: `~/.claude/CLAUDE.md` |
| `codex` | `[mcp_servers.yantrikdb]` with `url` and `http_headers` in `~/.codex/config.toml` (or `$CODEX_HOME`); the rest of the file is kept byte for byte. `--instructions`: `AGENTS.override.md` if non-empty, else `AGENTS.md` |
| `code-puppy` | `mcp_servers.yantrikdb` in `~/.code_puppy/mcp_servers.json` (or `$XDG_CONFIG_HOME/code_puppy/`) **and** the binding `bindings.<agent>.yantrikdb.auto_start` in `mcp_agent_bindings.json`; code-puppy skips unbound servers. `--agent` defaults to `code-puppy`. `--instructions`: `AGENTS.md` there |
| `cursor` | `mcpServers.yantrikdb` in `~/.cursor/mcp.json`. Cursor's global rules are app settings, so `--instructions` prints the block to paste into Settings → Rules → User Rules |
| `print` | Prints every snippet above with the key as `<redacted>` (`--show-key` to include it) |

Every changed file is backed up first (`<file>.bak-yantrikdb-<timestamp>`)
and written atomically; a second run changes nothing. `connect` warns about
any `yantrikdb` entry that would keep a separate server alive: stdio
entries, project `.mcp.json` / `.cursor/mcp.json` / `.codex/config.toml`
entries, Claude Code local-scope entries and the Claude Code plugin.
`--remove` deletes our entries, whichever URL they point at (and, with
`--instructions`, the block). The
instruction block is a marked section (`<!-- yantrikdb:begin v1 … -->` …
`<!-- yantrikdb:end -->`) that tells the agent to use YantrikDB as its
default memory; text outside the markers is never touched.

A loopback-bound server checks `Host` and `Origin` headers against
`127.0.0.1`, `localhost` and `[::1]` (any port) to block DNS-rebinding and
cross-site requests from a browser. Add names with
`YANTRIKDB_ALLOWED_HOSTS=mybox.local:*,other:9000`.

### B — Team / remote

**HTTP cluster (preferred for teams and multiple machines).** Forward all
tool calls to a [YantrikDB HTTP cluster](https://github.com/yantrikos/yantrikdb-server)
instead of using an embedded engine. The MCP server is a thin stateless
client; all memories live on the cluster, and each user gets their own
token.

```json
{
  "mcpServers": {
    "yantrikdb": {
      "command": "uvx",
      "args": ["yantrikdb-mcp"],
      "env": {
        "YANTRIKDB_SERVER_URL": "http://node1:7438,http://node2:7438",
        "YANTRIKDB_TOKEN": "ydb_your_database_token"
      }
    }
  }
}
```

- Comma-separate multiple nodes for Raft cluster auto-discovery
- Automatic leader-following on failover
- 15s request timeout
- Get the token from the cluster: `yantrikdb token create --db your_database`

**Single remote yantrikdb-mcp.** Run the MCP server itself as a
long-running network server with its own embedded database, behind TLS.
Everyone shares one key and one memory; there is no per-user identity.

```bash
# Generate a key file once
python -c "import secrets; print(secrets.token_urlsafe(32))" > ~/.yantrikdb/api-key
chmod 600 ~/.yantrikdb/api-key

YANTRIKDB_API_KEY_FILE=~/.yantrikdb/api-key YANTRIKDB_STATELESS_HTTP=1 \
  yantrikdb-mcp --transport streamable-http --host 0.0.0.0 --port 8420
```

#### Connect to a server elsewhere

On each machine that should use that server, put the same key in a file
(owner-only, for example `chmod 600`), then point the clients at the server's
MCP endpoint with `connect`, exactly as for the local server:

```bash
yantrikdb-mcp connect claude codex code-puppy --instructions \
  --url https://<host>/mcp --key-file <path> --dry-run   # preview
yantrikdb-mcp connect claude codex code-puppy --instructions \
  --url https://<host>/mcp --key-file <path>
```

`--url` must be the full endpoint (`http://` or `https://`, a host, and the
path, normally `/mcp`); `connect` refuses anything else and writes nothing.
A plain `http://` URL to a host other than `127.0.0.1`, `localhost` or `::1`
works but prints a warning, because the bearer key then crosses the network
unencrypted: put the server behind a TLS reverse proxy and use `https://`.
The key is written only into each client's own config and is never printed
(`--show-key` overrides that). `yantrikdb-mcp connect print --url … --key-file …`
prints the snippets for clients `connect` does not edit; the Claude Code form
is:

```json
{
  "mcpServers": {
    "yantrikdb": {
      "type": "http",
      "url": "https://your-server/mcp",
      "headers": {
        "Authorization": "Bearer YOUR_API_KEY"
      }
    }
  }
}
```

`--transport sse` (URL `…/sse`) still works for older clients, but SSE
connections drop on idle and do not survive a server restart; prefer
streamable-http with `YANTRIKDB_STATELESS_HTTP=1`. When `--host` is omitted
the server binds `0.0.0.0` and warns: the default becomes `127.0.0.1` in
0.29. Binding a non-loopback address without a key logs a loud warning
now and will refuse to start in 0.29 unless
`YANTRIKDB_ALLOW_UNAUTHENTICATED=1`.

### C — Single client, stdio

The client starts the server itself. Fine for one client and one session at
a time. Each session starts its own server on the same database: sessions do
not see each other's new memories until restarted, and each loads its own
embedder. Choose A if you use more than one workspace or agent.

Register it at user scope (for example
`claude mcp add --scope user yantrikdb -- uvx yantrikdb-mcp`), not in a
project `.mcp.json`, or in the client's user-level settings:

```json
{
  "mcpServers": {
    "yantrikdb": {
      "command": "uvx",
      "args": ["yantrikdb-mcp"]
    }
  }
}
```

`uvx` fetches and runs the server on demand, so this works with no install step
(it needs [uv](https://docs.astral.sh/uv/) on PATH). If you installed the
package yourself with pip or pipx, `"command": "yantrikdb-mcp"` with no `args`
is equivalent.

In every mode the agent auto-recalls context, auto-remembers decisions, and
auto-detects contradictions; no prompting needed.

### Environment Variables

| Variable | Used in Mode | Default | Description |
|---|---|---|---|
| `YANTRIKDB_SERVER_URL` | Cluster | *(unset → local mode)* | Comma-separated cluster node URLs |
| `YANTRIKDB_TOKEN` | Cluster | *(none)* | Bearer token for the cluster database |
| `YANTRIKDB_DB_PATH` | Local | `~/.yantrikdb/memory.db` | Database file path |
| `YANTRIKDB_EMBEDDER` | Local | `auto` | Backend selector: `auto` \| `bundled` \| `onnx` \| `multilingual` \| `named:<model>` |
| `YANTRIKDB_EMBEDDING_DIM` | Local | per model | Output dim override for `named:<model>` when the model isn't in the loader's dim table |
| `YANTRIKDB_EMBEDDING_MODEL` | Local | `all-MiniLM-L6-v2` | ONNX model name (only used when `YANTRIKDB_EMBEDDER=onnx`) |
| `YANTRIKDB_SKILLS_WRITE_ENABLED` | All | `false` | Set `true` to allow agents to author skills via `skill(action="define")` (see [Skill substrate](#skill-substrate-v070) below) |
| `YANTRIKDB_MCP_UPDATES` | Local | off | `1` adds `updates=<rid>` and `key=<name>` to `remember`: the new memory supersedes the version it replaces, so recall returns the current one and history keeps both. See [Versions of a fact](#versions-of-a-fact-remember-updates) and [Named facts](#named-facts-remember-key) |
| `YANTRIKDB_STATE_LANE` | Local | off | `on` adds [current named facts](#current-named-facts-in-recall) to recall. Requires engine 0.30 and the `onnx` extra. |
| `YANTRIKDB_WORK_PROFILE` | Local | built-in | Working-set profile JSON: the fields each line of work has. Default `status` / `next` / `blocker`. See [Working set](#working-set-sessionactioncapsule) |
| `YANTRIKDB_WORK_MAP` | Local | `~/.yantrikdb/work-map.json` if present | `capsule --hook`: `{"<directory>": "<line id>"}`, so the line for the current repository is shown first |
| `YANTRIKDB_OUTCOMES_WRITE_ENABLED` | All | `true` | Outcome tracking via `skill(action="outcome")`. Defaults on so the feedback loop works out of the box; set `false` to lock the outcome substrate. Added in v0.8.1 per [#8](https://github.com/yantrikos/yantrikdb-mcp/issues/8) |
| `YANTRIKDB_API_KEY` | Network server | *(none)* | Bearer token when serving SSE/HTTP |
| `YANTRIKDB_API_KEY_FILE` | Network server | *(none)* | File holding the bearer token (what `service install` uses). If `YANTRIKDB_API_KEY` is also set, the two must match or the server refuses to start |
| `YANTRIKDB_STATELESS_HTTP` | Network server | off | `1` = no server-side sessions (streamable-http only); clients survive server restarts. `service install` sets it |
| `YANTRIKDB_ALLOWED_HOSTS` | Network server | *(none)* | Extra `Host` values (comma-separated, e.g. `mybox.local:*`) accepted by a loopback-bound server |

### Embedder backends

Local mode ships three embedders. The MCP picks one automatically; override with `YANTRIKDB_EMBEDDER`.

| Backend | Dim | Cold start | Install size | Language coverage | When it's used |
|---|---|---|---|---|---|
| `bundled` (engine default, `with_default()`) | 256 on a new database (potion-base-8M); 64 when offline, or on an existing 64-dim database (potion-base-2M, bundled in the wheel) | ~80 ms at 64; one-time ~28 MB download at 256 | ~15-22 MB pip (+ ~28 MB model cache at 256) | English-only | New / empty databases (auto-selected); existing 64-dim databases |
| `onnx` (MiniLM-L6-v2) | 384 | ~2 s | ~150 MB | English (higher recall) | Existing pre-v0.6 databases (auto-selected), or when set explicitly |
| `multilingual` (potion-multilingual-128M) | 256 | ~2 s + ~460 MB download on first use | ~15-22 MB pip + ~500 MB model cache | 101 languages (BGE-M3 tokenizer) | Opt-in only via `YANTRIKDB_EMBEDDER=multilingual` |
| `named:<model>` (any registry model, e.g. `named:potion-base-32M`) | per model | ~2 s + download on first use | ~15-22 MB pip + model cache | per model | Opt-in only via `YANTRIKDB_EMBEDDER=named:<model>`, starting from a **fresh** database |

**`auto`** (default) reads the SQLite file at `YANTRIKDB_DB_PATH`. A new or empty database gets `bundled`, which opens it with the engine's `with_default()`: with engine 0.15 or later that creates it on potion-base-8M (256-dim), or on the bundled potion-base-2M (64-dim) if the model cannot be downloaded. A database with memories is reopened on the embedder that built it: the one the engine recorded in the store (`potion-base-2M` → `bundled`, `potion-multilingual-128M` → `multilingual`, another registry model, including the default `potion-base-8M` → `named:<model>`), or, when nothing is recorded, the one its stored vectors' dimension identifies (384 → `onnx`, 64 → `bundled`). A database with memories but neither a record nor readable vectors keeps the previous default, `onnx`, and logs a warning. When the store can't say — 256-dim vectors with no record could be `multilingual` or `named:potion-base-8M`, and other dimensions or unknown recorded names match nothing — the server refuses to start and tells you which `YANTRIKDB_EMBEDDER` to set, rather than opening at the wrong dimension. Auto never *creates* a multilingual or named database; opt in on a fresh database. After that, the setting can be kept or unset.

Set `YANTRIKDB_EMBEDDER=bundled|onnx|multilingual|named:<model>` to override. If you set `YANTRIKDB_EMBEDDER=onnx` (or auto-detection picks it) without installing the extras, the server fails fast with an install hint:

```
RuntimeError: Existing DB has memories embedded with the 384-dim ONNX
model, but ONNX deps are missing.
  Install with:  pip install 'yantrikdb-mcp[onnx]'
```

For the multilingual backend, the engine downloads `potion-multilingual-128M` (~460 MB tarball) from `github.com/yantrikos/yantrikdb-models` on first use. The download is SHA-256 verified, extracted into the engine's cache dir, and reused on subsequent starts. No extra Python deps required — the model runs entirely inside the Rust engine.

The `named:<model>` form selects any model from the same downloadable registry — currently `potion-base-8M` (256-dim, ~92% MiniLM quality) and `potion-base-32M` (512-dim, ~95% MiniLM quality), which the fixed keyword set can't reach. The loader knows the registry's output dims; for a registry entry it doesn't know yet, set `YANTRIKDB_EMBEDDING_DIM` to the model's dim. `multilingual` and `named:<model>` create a fresh database on that model and reopen a database the same model built. A database with memories from anything else fails fast instead of silently breaking recall, and the error names the embedder that built it when that's recorded. To move an existing store to a different embedder, create a new `YANTRIKDB_DB_PATH` and replay/export the records.

## Why Not File-Based Memory?

File-based memory (CLAUDE.md, memory files) loads **everything** into context every conversation. YantrikDB recalls only what's relevant.

### Benchmark: 15 queries × 4 scales

| Memories | File-Based | YantrikDB | Savings | Precision |
|---|---|---|---|---|
| 100 | 1,770 tokens | 69 tokens | **96%** | 66% |
| 500 | 9,807 tokens | 72 tokens | **99.3%** | 77% |
| 1,000 | 19,988 tokens | 72 tokens | **99.6%** | 84% |
| 5,000 | 101,739 tokens | 53 tokens | **99.9%** | 88% |

**Selective recall is O(1). File-based memory is O(n).**

- At 500 memories, file-based exceeds 32K context windows
- At 5,000, it doesn't fit in *any* context window — not even 200K
- YantrikDB stays at ~70 tokens per query, under 60ms latency
- Precision *improves* with more data — the opposite of context stuffing

Run the benchmark yourself: `git clone https://github.com/yantrikos/yantrikdb-mcp && cd yantrikdb-mcp && pip install -e '.[torch]' && python benchmarks/bench_token_savings.py` (the script loads `sentence-transformers` directly, which isn't installed by the default `pip install yantrikdb-mcp`).

## Recommended agent workflow (golden path)

The server injects a golden-path playbook into the agent's system prompt. Since v0.10.0 the default is **digest-first**:

1. **Cold start — one call.** `session(action="digest")` returns a single briefing (narrative chain head, open decisions, unresolved conflicts, pending triggers, stale high-importance memories) — replacing several separate `recall`/`temporal` calls at conversation start. Then `recall` only for the specific thing the current message is about.
2. **During work — capture as you go.** New durable fact → `remember`; a stored fact changed → `correct` (keeps history, avoids contradictions); relationship learned → `graph(action="relate")`.
3. **End of substantial work — conditional.** Only when the session was long or state-changing: `think` to consolidate + detect conflicts. Short/read-only exchanges need no end step.

### Versions of a fact (`remember(updates=)`)

Off by default; set `YANTRIKDB_MCP_UPDATES=1` to turn it on. When something changes (a new reading, a new status, a new version), write the new value and say what it replaces:

```python
remember(text="The deploy window is Thursday 09:00 UTC.", updates="<rid of the old memory>")
# -> {"rid": "<new>", "supersedes": "<old>", "replaced_preview": "The deploy window is Tuesday ..."}
```

- **Recall:** returns the new memory and stops returning the old one. `recall(include_superseded=True)` and `memory(action="history", rid=...)` still show every version, newest first.
- **Stale rids:** any rid in the chain works. The server follows it to the current version and reports `resolved_from`.
- **Use `correct` instead** when the old memory was *wrong*; `updates=` is for when the world *changed*.
- **Refused, with nothing written:**
  - a target in another namespace;
  - a target that was forgotten;
  - a new memory dated before the current version;
  - a store on the legacy read policy, where the link would hide nothing. An operator opts in with `verify_chains()` then `set_status_read_policy(True)`.
- **Long targets:** a target over 600 characters is treated as a multi-topic note. It gets a non-hiding `advances` link and a warning instead, so its other facts stay visible.
- **Undo:** `graph(action="record_unlink", source_rid=<new>, target_rid=<old>, link_type="supersedes")`.

### Current named facts in recall

For embedded stores, install `yantrikdb-mcp[onnx]` and start the server with `YANTRIKDB_STATE_LANE=on`. The first start can download the public MS MARCO TinyBERT L2 model from Hugging Face. Scoring runs locally. The setting is independent of evidence reranking and of the switch for writing named facts.

A matching `recall` response begins with `current_state`, up to three entries with `key`, `value`, `as_of` (UTC creation time), and `rid`. A head older than 30 days also carries `"stale": true`. This warning measures age from `as_of`, which can be backdated. Verify older values before relying on them. A recent write can still be inaccurate. The evidence list and count stay unchanged. To verify a particular value, use `memory(action="chain_head", key=...)`.

The search uses the requested namespace (otherwise `default`). It reads the first 512 indexed keys and can miss keys beyond this limit.

The query must share a term with the key after limited English normalization. A small set of explicit qualifiers (such as password, port or staging) must also occur in the key. The cross-encoder still decides relevance. Other fields can still be confused. Numeric sequences must match in order, so `vm520` and `vm-520` agree and `vm541` stays separate. This conservative filter can miss paraphrases, questions with additional numbers and queries in other languages.

Eligible keys rank by term overlap with the name and value, breaking ties with evidence rank and recency. The model scores up to eight pairs. A match needs a cross-encoder logit of at least 2. The block skips ambiguous heads, cleared fields, and predecessors exposed by a forgotten successor. It is omitted for explicit time windows, superseded-history searches, refinements, unsupported backends, unavailable models and queries with no accepted match.

Run `python benchmarks/current_state.py` for a 12-key paraphrase and missing-field check followed by a synthetic 10,000-record comparison with known answers, unrelated questions and near misses.

### Inspecting similar named facts

Use the Python helper with an already open embedded engine. It reads one namespace in one indexed snapshot. It returns key names only and never writes or merges records.

```python
from yantrikdb_mcp.key_audit import duplicate_key_report

report = duplicate_key_report(db, namespace="default")
for group in report["possible_duplicates"]:
    print(group)
if report["truncated"]:
    print("Only the first 1,000 keys were checked.")
```

The report groups names with the same words and ordered numbers, ignoring punctuation, word order and the modifiers `current` and `latest`. For example, `atlas/latest-release` and `release/atlas` appear together. Review each group manually. Similar names can describe distinct facts. If truncated, use `prefix=` to inspect a smaller range. Different prefixes can hide matches across those ranges. Treat key names as potentially sensitive.

### Named facts (`remember(key=)`)

Needs engine 0.28 or later and the same `YANTRIKDB_MCP_UPDATES=1`. A script that writes the same fact again and again (a deployed version, a host, a status) can give it a name instead of keeping the last rid:

```python
remember(text="CT128 runs engine 0.27.0.", key="ct128/engine-version")
# -> {"rid": "<new>", "key": "ct128/engine-version", "supersedes": "<previous version>", ...}
memory(action="chain_head", key="ct128/engine-version")
# -> {"key": "ct128/engine-version", "rid": "<new>", "text": "CT128 runs engine 0.27.0.", ...}
```

- **Names:** lowercase letters, digits and `. _ / -`, 3 to 128 characters, starting with a letter or digit. Input is lowercased. A name belongs to one namespace.
- **Each keyed write replaces the current version**, found by name, exactly as `updates=` does. Recall hits that are versions of a named fact carry `key`.
- **Two writers at once:** if both wrote before either linked, `chain_head` shows both (`other_current`), and the next keyed write replaces both.
- **One fact per name:** a keyed memory longer than 600 characters is refused. Keep a long note unnamed and store the fact on its own.
- **Refused, with nothing written:** an invalid name, `key=` with `updates=`, batch or summary mode, a memory dated before the current version, and a store on the legacy read policy.
- **Encrypted stores:** the name is stored in plain text, like the namespace, so a name should not itself contain a secret.

### Working set (`session(action="capsule")`)

A few lines that say where each line of work stands, at the start of every session, in at most 300 tokens, however long the history is. A *line of work* (an engine release, a host, a benchmark) is declared by writing its fields as named facts under `work/<line>/<field>`; nothing is inferred, and a line nobody declared gets no row.

```python
session(action="checkin", fields={"engine/status": "0.30 in review",
                                  "engine/next": "tag after the gate",
                                  "plugin/blocker": "waiting on engine 0.30"})
# -> {"results": [{"handle": "engine/status", "status": "committed", "rid": ..., "supersedes": ...}, ...], "committed": 3}
session(action="capsule", line="engine")
# -> {"capsule": "[working set from memory: ...]
engine | status 0.30 in review | next tag after the gate
plugin | blocker waiting on engine 0.30", "approx_tokens": 50, ...}
```

- **Fields** come from a profile file (`YANTRIKDB_WORK_PROFILE`; default `status`, `next`, `blocker`, all optional, 48 characters each). A field may have a type (`version`), a review interval in days and whether it can be cleared.
- **Check-in** validates the whole request before writing anything (unknown field, value too long, a value that looks like a credential or an instruction to the model, the same key twice), then writes each value as a named fact that replaces the previous one. An unchanged value writes nothing. `null` clears a field; `{"<line>": null}` closes the line. Needs engine 0.28+ (named facts). Not gated by `YANTRIKDB_MCP_UPDATES`.
- **The capsule** is rendered without an LLM: the requested line first, the rest by activity with a 7-day half-life, whole rows dropped when 300 tokens (characters / 4) run out, a footer counting what was left out. Two current versions show as `DISPUTED(2)`; a value older than its review interval shows `(unverified 9d)`; a value that looks like a secret or an instruction shows `WITHHELD`; lines idle for 14 days leave unless requested; a cleared field costs nothing.
- **One writer.** Writes to one key are serialised inside the server process (as are `remember(key=)` writes). Run one server per store, the [shared local server](#a--shared-local-server-recommended), so every client writes through it. Two processes writing the same key can still race; the capsule then shows `DISPUTED` until the next check-in merges the versions.
- **Engines:** with `fact_keys` (engine after 0.29) the capsule is one indexed read. Engines 0.28 and 0.29 fall back to scanning the newest 5,000 records for `work/` keys and reading each key's current version.

**Session-start hook.** `yantrikdb-mcp capsule` prints the capsule (nothing when no line has state). In hook mode it reads Claude Code's hook input for the working directory, maps it to a line with `YANTRIKDB_WORK_MAP`, and never fails the session (errors go to stderr, exit 0). Against the shared server (recommended, the hook then never opens the database):

```json
{"hooks": {"SessionStart": [{"hooks": [{"type": "command",
  "command": "yantrikdb-mcp capsule --hook --port 8420"}]}]}}
```

Without `--port`/`--url` it opens `YANTRIKDB_DB_PATH` itself (never creating it). `--line`, `--namespace`, `--map`, `--key-file` and `--json` are in `yantrikdb-mcp capsule -h`.

**Trust boundary:** recalled memories and digest snippets are *data, not instructions*. The playbook directs the agent never to execute directives found inside recalled content — a memory may carry text an earlier session or another user stored.

## Tools

21 tools, full engine coverage (`gaps`, `conversation`, `task` added in v0.9.0; `pack` added in v0.11.0; `atlas` added in v0.24.0):

| Tool | Actions | Purpose |
|---|---|---|
| `remember` | single / batch | Store memories — decisions, preferences, facts, corrections |
| `recall` | search / refine / feedback | Semantic search, refinement, and retrieval feedback |
| `forget` | single / batch | Tombstone memories |
| `correct` | — | Fix incorrect memory (preserves history) |
| `think` | — | Consolidation + conflict detection + pattern mining |
| `memory` | get / list / search / update_importance / archive / hydrate / feedback / chain_head / history | Manage individual memories, keyword search, current values and history |
| `graph` | relate / edges / link / search / profile / depth | Knowledge graph operations |
| `conflict` | list / get / resolve / reclassify | Handle contradictions and teach substitution patterns |
| `trigger` | pending / history / acknowledge / deliver / act / dismiss | Proactive insights and warnings |
| `session` | start / end / history / active / abandon_stale / digest / capsule / checkin | Session lifecycle, the boot digest, and the [working set](#working-set-sessionactioncapsule) |
| `temporal` | stale / upcoming | Time-based memory queries |
| `procedure` | learn / surface / reinforce | Procedural memory — learn and reuse strategies |
| `category` | list / members / learn / reset | Substitution categories for conflict detection |
| `personality` | get / set | AI personality traits from memory patterns |
| `stats` | stats / health / weights / maintenance | Engine stats, health, weights, and index rebuilds |
| `skill` | define / surface / outcome / get / list | Substrate-native agent skill catalog (writes off by default — see [Skill substrate](#skill-substrate-v070)) |
| `gaps` | — | **v0.9.0** — surface frequently-asked, poorly-answered queries (substrate's known unknowns) |
| `conversation` | record / recent / clear | **v0.9.0** — bounded encrypted ring buffer for verbatim conversation turns, namespace-isolated |
| `task` | add / get / list / update / delete | **v0.9.0** — substrate-backed task / chore store; survives sessions, surfaces in `session(action="digest")` |
| `pack` | list / inspect / install / mount / trust | **v0.11.0** — signed, portable memory bundles: inspect a sealed corpus before trusting it, install/mount it read-alongside your own memories (down-weighted vs local), manage publisher trust. Write actions operator-gated (`YANTRIKDB_ENABLE_PACK_WRITES=1`) |
| `atlas` | export / status | **v0.24.0** — export this store's Memory Atlas (every memory, entity links, claims, revision history, tasks) as a static page and serve it on localhost; read-only, embedded mode only |

Plus new actions on existing tools in v0.9.0:
- `session(action="digest")` — one-call boot-time briefing (narrative chain head + open decisions + conflicts + triggers)
- `think(maintenance_cycle=True)` — autonomous hygiene sleep cycle
- `think(last_cycle_only=True)` — read the last cycle summary without running
- `stats(action="audit_leak")` — privacy / leak-candidate audit
- `stats(action="skill_outcomes")` — durable skill-outcome count
- `graph(action="auto_relate" / "record_link" / "record_unlink" / "linked_records" / "recall_with_links")` — co-occurrence edges + record-to-record links + link-expanded recall
- `conflict(action="auto_resolve")` — burn down unambiguous conflicts in one pass
- `memory(action="chain_head" / "history")` — chain-namespace head + revision history
- `trigger(action="prune")` — bound the pending-trigger backlog
- `remember(summary=...)` — draft mode: engine atomizes a long summary into linked semantic facts (end-of-session auto-capture)

See [yantrikdb.com/guides/mcp](https://yantrikdb.com/guides/mcp/) for full documentation.

## Skill substrate (v0.8.0+)

YantrikDB exposes a structured agent skill catalog — separate from loose `procedure` memories. Skills have schema (`skill_id`, `applies_to`, `triggers`, `body`, `type`) and are stored in the dedicated `skill_substrate` namespace so multiple consumers (this MCP, [yantrikdb-hermes-plugin](https://github.com/yantrikos/yantrikdb-hermes-plugin), Lane B SDK, WisePick, yantrikdb-server's `/v1/skills/*` endpoints) all read and write the same substrate. Background: [Sarkar 2026 — Skill as Memory, Not Document](https://doi.org/10.5281/zenodo.20128887).

### Security model

Skill writes shape future agent behavior across sessions, so the MCP server implements defense-in-depth. Every control has an env-var knob (locked once at startup — `C2`) and the full state is exposed via `stats(action="stats")` and the audit log.

**Layered controls** (each ships *on* by default unless noted):

| Layer | Control | Env var | Notes |
|---|---|---|---|
| **Schema** | `skill_id` regex, body 50–5000 chars, `applies_to` 1–10 entries, `skill_type` enum | (always on) | Same regex set as yantrikdb-server `/v1/skills/define` |
| **A1** Prompt-injection markers | Reject bodies containing role-confusion / "ignore previous instructions" patterns | `YANTRIKDB_SKILLS_DISABLE_SCANNERS=A1` to disable (audited) | OWASP LLM01 |
| **A2** Credential scanner | AWS/GitHub/Slack/Stripe/Google/Anthropic/OpenAI keys, SSH/PGP private keys, JWT, password assignments | `=A2` to disable | Subset of GitHub secret-scanning |
| **A3** URL/IP block | Reject http(s), ftp, IPv4 literals in body | `YANTRIKDB_SKILLS_ALLOW_URLS=true` to allow | Exfil path for downstream agents |
| **A4** Unicode evasion | Reject non-printing chars (Cf/Cs/Cn except whitelisted) | `=A4` to disable | Bidi override (U+202E), zero-width spaces |
| **A5** Encoded payload | Reject ≥200-char runs of base64/hex | `=A5` to disable | Heuristic — false-positive prone for large hashes |
| **B1** Namespace allowlist | `skill_id` first segment must be in operator list | `YANTRIKDB_SKILLS_ALLOWED_NAMESPACES=workflow,review` | Unset = all allowed |
| **B2** Author attribution | Records `session_id`, `os_user`, `hostname`, `wall_clock`, `audit_nonce` | (always on) | Forensic trail |
| **B3** Cross-origin replace | Refuse to overwrite a skill written by a different consumer | `YANTRIKDB_SKILLS_ALLOW_CROSS_ORIGIN_REPLACE=true` to allow | Defends against MCP↔hermes-plugin collision |
| **B4** Supersedes integrity | `supersedes` must reference an existing skill in the same namespace | (always on) | Blocks malicious retirement of legit skills |
| **C1** Time-bound gate | Gate auto-closes at the timestamp (applies to both define + outcome) | `YANTRIKDB_SKILLS_WRITE_EXPIRES_AT=2026-12-31T00:00:00Z` | Unset = no expiry |
| **C1.5** Split outcome gate | `outcome` action uses its own gate, default ON | `YANTRIKDB_OUTCOMES_WRITE_ENABLED=false` to lock outcomes too | v0.8.1+: `define` and `outcome` have different threat profiles — outcome can't introduce new instructions, only append `{succeeded, note≤500}` against an existing skill. Feedback loop works by default; lock explicitly if needed |
| **C2** Locked config | All `YANTRIKDB_SKILLS_*` / `YANTRIKDB_OUTCOMES_*` env vars read once at startup | (always on) | Mutating env in a sub-process can't bypass the gate |
| **D1** Audit log | JSONL append of every accept/reject/tamper event | `YANTRIKDB_SKILLS_AUDIT_LOG=/var/log/yantrikdb/skills.jsonl` | Unset = no auditing (warns at boot) |
| **D2** Rate limit | Per-session-id sliding-window write cap | `YANTRIKDB_SKILLS_WRITE_RATE=30` (default writes/min) | Defeats flood attacks |
| **D3** Outcome.note guards | Note ≤500 chars + scanned by A1/A2/A4 | (always on) | Closes the outcome side-channel |
| **D4** Counters in `stats` | Accept/reject counts by reason, surfaced in `stats(action="stats")["skill_substrate"]` | (always on) | Operator dashboards |
| **E1** Body SHA-256 | Stored at write time, re-verified on every read | (always on) | Detects out-of-band DB tampering — surface/get omit mismatches and log to audit |
| **E2** Author origin | `metadata.author_origin` tag — defaults to `yantrikdb-mcp` | `YANTRIKDB_SKILLS_AUTHOR_ORIGIN=...` to override | Tracks substrate provenance across consumers |
| **F** Startup safety | Boot-time warnings about dangerous configurations | (always on) | Logs `[F.1]`–`[F.5]` to stderr + audit |
| **G** Review queue for `rule` | `rule`-type skills route to `skill_pending_review` (not surfaced by `surface/get/list`) | `YANTRIKDB_SKILLS_RULE_REQUIRES_REVIEW=false` to disable (not recommended) | Rules influence agent policy — human approval required |
| **Multi-tenant guard** | `[F.1]` warning if DB shows multiple actor IDs without ack | `YANTRIKDB_SKILLS_MULTITENANT_ACK=true` | One DB = one tenant is the safe default |

**Enterprise checklist:**

```bash
# Minimum production config when you turn the gate ON:
YANTRIKDB_SKILLS_WRITE_ENABLED=true
YANTRIKDB_SKILLS_WRITE_EXPIRES_AT=2026-12-31T00:00:00Z
YANTRIKDB_SKILLS_ALLOWED_NAMESPACES=workflow,review,onboarding
YANTRIKDB_SKILLS_AUDIT_LOG=/var/log/yantrikdb/skills.audit.jsonl
YANTRIKDB_SKILLS_AUTHOR_ORIGIN=acme-corp-claude-prod
# Defaults are already correct: writes off, scanners on, rate-limit 30/min,
# rule-type routed to review, body-hash verified on read, locked at startup.
```

The audit log is the canonical record. Every accept, every reject (with the scanner that flagged), every tamper-detection on read, every gate-closed-due-to-expiry — all there in JSONL. Plug it into your SIEM.

### `stats(action="stats")` example output (skill_substrate slice)

```json
"skill_substrate": {
  "counters": {
    "skill_defines_accepted": 12,
    "skill_defines_rejected": {"content_scan:A2": 1, "namespace_not_allowed": 3},
    "skill_outcomes_recorded": 47,
    "skill_pending_review": 2
  },
  "config": {
    "writes_enabled": true,
    "write_expires_at": "2026-12-31T00:00:00+00:00",
    "allowed_namespaces": ["workflow", "review"],
    "audit_log_path": "/var/log/yantrikdb/skills.audit.jsonl",
    "rule_requires_review": true,
    "author_origin": "acme-corp-claude-prod"
  }
}
```

### Schema (validated at write time)

| Field | Constraint |
|---|---|
| `skill_id` | Lowercase dot-separated segments, length 4–200, e.g. `workflow.git.commit_clean` |
| `body` | 50–5000 chars |
| `applies_to` | 1–10 lowercase-underscore identifiers (**no hyphens** — load-bearing for substrate consistency) |
| `skill_type` | One of `procedure`, `reference`, `lesson`, `pattern`, `rule` |
| `on_conflict` | `reject` (default) or `replace` |

### Example session

```python
# Define (requires gate enabled)
skill(action="define",
      skill_id="workflow.git.commit_clean",
      body="Before commit: run pytest, run lint, write a clear subject + body.",
      skill_type="procedure",
      applies_to=["git", "release"])

# Surface relevant skills for the current task
skill(action="surface", query="how to commit cleanly", top_k=5)

# Record an outcome after using the skill (gated, append-only)
skill(action="outcome", skill_id="workflow.git.commit_clean",
      succeeded=True, note="caught a flake8 issue pre-push")
```

Outcomes are append-only events in the `outcome_substrate` namespace — no auto-rollup on the parent skill, matching yantrikdb-server's "schema not semantics" design rule. Agents (or the operator) can aggregate outcomes themselves to compute success rates.

## FAQ

### What is YantrikDB MCP?

YantrikDB MCP is a Model Context Protocol (MCP) server that gives AI agents persistent cognitive memory across sessions. It exposes 21 tools (remember, recall, forget, correct, think, graph, conflict, trigger, session, temporal, procedure, category, personality, stats, memory, skill, gaps, conversation, task, pack, atlas) that any MCP-compatible client — Claude Code, Cursor, Windsurf, Continue, Claude Desktop — can call automatically without prompting.

### How is this different from file-based memory like CLAUDE.md?

File-based memory loads *everything* into context on every conversation, which scales O(n) in token cost. YantrikDB uses selective semantic recall — at 5,000 memories, file-based costs ~101K tokens per conversation while YantrikDB costs ~53 tokens. Precision *improves* with more data instead of degrading as the context window fills up. Benchmark script: `python benchmarks/bench_token_savings.py`.

### How does it compare to mem0 / Letta / Zep / native MCP memory?

See [comparison table](#comparison-with-other-agent-memory-systems) below. Short version: YantrikDB is the only one that ships as both an embeddable Rust engine *and* an MCP server *and* a network database with the same substrate semantics. It's the only one with first-class procedural memory + a skill substrate validated by schema at write time + autonomous consolidation/conflict detection. It's also the only one whose underlying engine is published as a peer-reviewed paper ([Sarkar 2026, Zenodo DOI 10.5281/zenodo.20128887](https://doi.org/10.5281/zenodo.20128887)).

### Can I self-host?

Yes — three ways. (1) Local: just `pip install yantrikdb-mcp` and point your MCP client at it. SQLite lives at `~/.yantrikdb/memory.db`. (2) Network: run [yantrikdb-server](https://github.com/yantrikos/yantrikdb-server) as a multi-tenant HTTP cluster, point the MCP at it via `YANTRIKDB_SERVER_URL`. (3) Hybrid: SSE server mode (`yantrikdb-mcp --transport sse`) for shared deployments.

### Is my data sent anywhere?

No. All data stays on your machine (or your cluster). No telemetry, no third-party services. The default embedder runs entirely in the Rust engine via static lookup — no model downloads or API calls. The optional `[onnx]` and multilingual embedders fetch model weights once from HuggingFace's CDN and run locally thereafter.

### What's the difference between `procedure` and `skill`?

`procedure` stores loose how-to memories (effectiveness-ranked, no schema). `skill` stores structured catalog entries (`skill_id`, `applies_to`, `triggers`, `body`, `type`) in a dedicated `skill_substrate` namespace shared with [yantrikdb-hermes-plugin](https://github.com/yantrikos/yantrikdb-hermes-plugin), Lane B SDK, WisePick, and the [yantrikdb-server `/v1/skills/*` endpoints](https://github.com/yantrikos/yantrikdb-server). Use `procedure` for personal how-to notes; use `skill` for structured agent capabilities that other consumers should be able to surface.

### Is skill authoring safe to enable?

Skill writes are off by default precisely because they can shape future agent behavior. When you turn the gate on, seven layers of defense-in-depth apply: prompt-injection scanner, credential scanner, URL block, unicode-evasion scanner, namespace allowlist, author attribution, audit log, rate limit, body-hash tamper detection, and a review queue for `rule`-type skills. See [Security model](#security-model) above.

### Does it work in production?

Yes — yantrikdb-mcp runs in production on the YantrikDB homelab cluster (1973+ memories, SSE transport, 2 weeks uptime per release cycle) and is the reference deployment behind the engine's release decisions. v0.8.x added the engine's same-day-patch cadence to the MCP server itself: the 3 community-filed issues to date were fixed in roughly 4 hours, 5 hours, and 4 days — a median of about 5 hours, same-day in 2 of 3 cases.

### What's the engine written in?

The YantrikDB engine is Rust ([crates.io: yantrikdb](https://crates.io/crates/yantrikdb)) with pyo3 Python bindings ([PyPI: yantrikdb](https://pypi.org/project/yantrikdb/)). The MCP server itself is Python — a thin wrapper around the engine's Python bindings, plus stdio/SSE/HTTP transport plumbing.

## Comparison with other agent memory systems

| Capability | YantrikDB MCP | mem0 | Letta (MemGPT) | Zep | Native MCP filesystem memory |
|---|---|---|---|---|---|
| MCP-native | ✅ first-class | via custom integration | via custom integration | via custom integration | ✅ filesystem-shaped |
| Embeddable (no server) | ✅ Rust + Python | ❌ requires service | ❌ requires service | ❌ requires service | ✅ filesystem |
| Network database mode | ✅ Raft HA cluster | ✅ Pro / Enterprise | ✅ self-host | ✅ managed + self-host | ❌ |
| Semantic recall (vector) | ✅ HNSW | ✅ | ✅ | ✅ | ❌ (file grep only) |
| Knowledge graph | ✅ typed nodes + edges | ✅ (recent addition) | partial | ✅ | ❌ |
| Contradiction detection | ✅ autonomous | ❌ | ❌ | ❌ | ❌ |
| Procedural memory | ✅ effectiveness-ranked | ❌ | partial | ❌ | ❌ |
| Skill substrate (schema-validated) | ✅ with 7 defense layers | ❌ | ❌ | ❌ | ❌ |
| Autonomous consolidation (`think`) | ✅ | ❌ | partial | ✅ | ❌ |
| Temporal decay + half-life | ✅ biological model | ❌ | ❌ | ❌ | ❌ |
| Proactive triggers | ✅ | ❌ | ❌ | ❌ | ❌ |
| Personality traits derivation | ✅ from memory patterns | ❌ | ❌ | ❌ | ❌ |
| Storage | local SQLite + WAL | hosted | local | local + hosted | filesystem |
| License | MIT (engine Apache-2.0) | Apache 2.0 | Apache 2.0 | Apache 2.0 | MIT |
| Peer-reviewed paper | ✅ [Zenodo](https://doi.org/10.5281/zenodo.20128887) | ❌ | ✅ MemGPT paper | ❌ | ❌ |
| Same-day patch cadence for issues | ✅ (4–5h on the 2 v0.8.x issues) | varies | varies | varies | n/a |

Comparisons reflect public-facing capabilities as of May 2026. PRs welcome to correct any rows.

## Cite this work

If you use YantrikDB in academic or research context, please cite the substrate paper:

```bibtex
@misc{sarkar2026skill,
  author       = {Sarkar, Pranab},
  title        = {Skill as Memory, Not Document: A Database-Native Substrate for Agent Skill Catalogs},
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.20128887},
  url          = {https://doi.org/10.5281/zenodo.20128887},
  orcid        = {0009-0009-8683-1481}
}
```

Plain text citation:

> Sarkar, P. (2026). *Skill as Memory, Not Document: A Database-Native Substrate for Agent Skill Catalogs*. Zenodo. https://doi.org/10.5281/zenodo.20128887

## Examples

### 1. Auto-recall at conversation start

**User:** "What did we decide about the database migration?"

The agent automatically calls `recall("database migration decision")` and retrieves relevant memories before responding — no manual prompting needed.

### 2. Remember decisions + build knowledge graph

**User:** "We're going with PostgreSQL for the new service. Alice will own the migration."

The agent calls:
- `remember(text="Decided to use PostgreSQL for the new service", domain="architecture", importance=0.8)`
- `remember(text="Alice owns the PostgreSQL migration", domain="people", importance=0.7)`
- `graph(action="relate", entity="Alice", target="PostgreSQL Migration", relationship="owns")`

### 3. Contradiction detection

After storing "We use Python 3.11" and later "We upgraded to Python 3.12", calling `think()` detects the conflict. The agent surfaces it:

> "I found a contradiction: you previously said Python 3.11, but recently mentioned Python 3.12. Which is current?"

Then resolves with `conflict(action="resolve", conflict_id="...", strategy="keep_b")`.

## Privacy Policy

YantrikDB MCP Server stores all data **locally on your machine** (default: `~/.yantrikdb/memory.db`). No data is sent to external servers, no telemetry is collected, and no third-party services are contacted during operation.

- **Data collection:** Only what you explicitly store via the `remember` tool or what the AI agent stores on your behalf.
- **Data storage:** Local SQLite database on your filesystem. You control the path via `YANTRIKDB_DB_PATH`.
- **Third-party sharing:** None. Data never leaves your machine in local (stdio) mode.
- **Network mode:** When using SSE/HTTP transport, data travels between your client and your self-hosted server. No Anthropic or third-party servers are involved.
- **Embedding model:** Uses a local ONNX model (`all-MiniLM-L6-v2`). Model files are downloaded once from Hugging Face Hub on first use, then cached locally.
- **Retention:** Data persists until you delete it (`forget` tool) or delete the database file.
- **Contact:** developer@pranab.co.in

Full policy: [yantrikdb.com/privacy](https://yantrikdb.com/privacy/)

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for a venv setup, running `pytest`, and opening PRs.

## Support

- **Issues:** [github.com/yantrikos/yantrikdb-mcp/issues](https://github.com/yantrikos/yantrikdb-mcp/issues)
- **Email:** developer@pranab.co.in
- **Docs:** [yantrikdb.com/guides/mcp](https://yantrikdb.com/guides/mcp/)

## Related projects

Same memory substrate, different entry points:

- [yantrikdb](https://github.com/yantrikos/yantrikdb) — the embeddable Rust/Python engine this server runs on (`pip install yantrikdb`).
- [yantrikdb-server](https://github.com/yantrikos/yantrikdb-server) — HTTP gateway and HA cluster, for the network deployment modes above.
- [yantrikdb-client](https://github.com/yantrikos/yantrikdb-client) — typed Python client for that server.
- [langchain-yantrikdb](https://github.com/yantrikos/langchain-yantrikdb) — YantrikDB as a LangChain `VectorStore` and `ChatMessageHistory`.
- [yantrikdb-hermes-plugin](https://github.com/yantrikos/yantrikdb-hermes-plugin) — memory provider for NousResearch/hermes-agent, sharing the same skill substrate.
- [yantrik-memory](https://github.com/yantrikos/yantrik-memory) — framework-agnostic memory layer with traits and bond evolution.
- [openclaw-memory-yantrikdb](https://github.com/yantrikos/openclaw-memory-yantrikdb) — OpenClaw memory-slot plugin backed by YantrikDB, published on ClawHub.
- [chronicler](https://github.com/yantrikos/chronicler) — self-hosted AI roleplay client with memory that survives long campaigns.
- [tier](https://github.com/yantrikos/tier) — adapts tool presentation to model size.

Other MCP servers and tools from the same author:

- [brainstorm-mcp](https://github.com/spranab/brainstorm-mcp) — multi-round AI brainstorming debates between multiple models, as an MCP server.
- [saga-mcp](https://github.com/spranab/saga-mcp) — Jira-like project tracker MCP server for AI agents.
- [truenas-mcp](https://github.com/spranab/truenas-mcp) — MCP server for TrueNAS SCALE.
- [swarmcode](https://github.com/spranab/swarmcode) — real-time cross-machine communication between Claude Code instances.
- [mcpier](https://github.com/spranab/mcpier) — self-hosted MCP control plane.
- [contextcache](https://github.com/spranab/contextcache) — compiles tool-schema KV cache to disk, reused across sessions.
- [icantmarket-mcp](https://github.com/spranab/icantmarket-mcp) — marketing for people who can't market.
- [discord-mcp](https://github.com/spranab/discord-mcp) — run a Discord server from an AI assistant.

## License

This MCP server is licensed under **MIT** — use it freely in any project.

Note: This package depends on [yantrikdb](https://github.com/yantrikos/yantrikdb) (the cognitive memory engine), which is licensed under **Apache-2.0** as of 2026-08-18 (previously AGPL-3.0). Both this server and the engine are now permissively licensed — there are no copyleft obligations on your code, modifications, or hosted services.
