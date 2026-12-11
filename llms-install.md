# Installing yantrikdb-mcp (for install agents)

This file is for an agent (Cline, Claude Code, Cursor, Codex, …) setting this
server up on a user's machine. Follow it top to bottom; do not improvise.

## What the user gets

A local memory store their agents can write to and read back in later
sessions: `remember` / `recall`, contradiction detection, a knowledge graph,
and consolidation. Everything is stored in one SQLite file on the user's
machine. No account, no external service, no telemetry.

## Requirements

- Python 3.10 or newer (`python --version`)
- `pip`
- Nothing else. No compiler, no model download step, no Docker.

## Step 0: ask the user which setup they want

Show the user these three options and **ask which one they want** before
changing anything. Recommend A.

**A. Shared local server (recommended).** One background server per user,
started at login on `127.0.0.1`. Every workspace and every agent (Claude
Code, Codex, code-puppy, Cursor, …) connects to it over HTTP, so a memory
saved in one session is visible in every other one immediately.

**B. Team / remote.** Memory lives on a server other machines reach:
a yantrikdb-server cluster (preferred: per-user tokens), or a single
yantrikdb-mcp behind TLS (one shared key, no per-user identity).

**C. Single client, stdio.** The client starts its own server process. Only
suitable when the user runs one client and one session at a time. Warn
them: *Each session starts its own server on the same database. Sessions do
not see each other's new memories until restarted, and each loads its own
embedder. Choose A if you use more than one workspace or agent.*

## Option A: shared local server

1. Install the package:

   ```bash
   pip install yantrikdb-mcp
   ```

   If `yantrikdb-mcp` is not on PATH afterwards, use `python -m yantrikdb_mcp`
   in place of `yantrikdb-mcp` below. (`pipx install yantrikdb-mcp` also
   works.) The service runs with the same Python interpreter that runs
   `service install`, so install it into an environment that will stay put
   (not a throwaway venv).

2. Install and start the service:

   ```bash
   yantrikdb-mcp service install
   ```

   This creates `~/.yantrikdb/api-key` (owner-only; it is never printed),
   registers a per-user service (systemd user unit on Linux, launchd agent
   on macOS, logon task on Windows) and checks that the server answers on
   `http://127.0.0.1:8420/mcp`. Use `--port N` if 8420 is taken, and pass
   the same `--port` to every command below. On Linux, tell the user that
   `loginctl enable-linger $USER` keeps it running without a login session.

3. Ask the user which clients they use, then preview the change for each:

   ```bash
   yantrikdb-mcp connect claude codex --instructions --dry-run
   ```

   Clients: `claude`, `codex`, `code-puppy`, `cursor`. `--instructions`
   adds a short marked block to that client's global instructions file
   telling it to use YantrikDB as its memory; drop it if the user does not
   want that. **Show the user the diff and the warnings and ask for
   confirmation.** Then run the same command without `--dry-run`.

   `connect` registers the server at user scope (all projects), backs up
   every file before changing it, and is safe to re-run. The key is written
   into the client's own user config; it is shown as `<redacted>` in all
   output.

4. If `connect` warned about an older `yantrikdb` entry (a stdio/`command`
   entry, a project `.mcp.json`, a Claude Code local-scope entry, or the
   Claude Code plugin), remove it, with the user's OK: those start separate
   server processes that do not share new memories.

5. Verify:

   ```bash
   yantrikdb-mcp service status
   ```

   It must report the server answering. Then restart the client(s), call
   `remember` once with a short fact, and `recall` with a short query about
   it; the fact must come back. If you can, run the `recall` from a second
   client or session too.

Undo: `yantrikdb-mcp connect <client> --remove [--instructions]` and
`yantrikdb-mcp service uninstall` (keeps the database and key file).

## Option B: team / remote

**yantrikdb-server cluster (preferred).** Each user gets their own token.
Register at user scope in each client:

```json
{
  "mcpServers": {
    "yantrikdb": {
      "command": "yantrikdb-mcp",
      "env": {
        "YANTRIKDB_SERVER_URL": "https://node1:7438,https://node2:7438",
        "YANTRIKDB_TOKEN": "<the user's token>"
      }
    }
  }
}
```

Only set `YANTRIKDB_SERVER_URL` / `YANTRIKDB_TOKEN` when the user has given
you a reachable cluster and a token; without one the server fails.

**Single remote yantrikdb-mcp.** Everyone shares one key and one memory;
there is no per-user identity. On the server host:
`YANTRIKDB_API_KEY_FILE=/path/to/key YANTRIKDB_STATELESS_HTTP=1 yantrikdb-mcp --transport streamable-http --host 0.0.0.0 --port 8420`,
behind a TLS reverse proxy.

On each client machine, the user needs the server's MCP endpoint (for
example `https://<host>/mcp`) and a file holding the same key. Ask for both;
do not ask the user to paste the key into the chat, and never print it.
Then preview the change for the clients the user uses:

```bash
yantrikdb-mcp connect claude codex --instructions --url https://<host>/mcp --key-file <path> --dry-run
```

Clients and `--instructions` are as in Option A step 3. **Show the user the
diff and the warnings and ask for confirmation.** Then run the same command
without `--dry-run`. `connect` refuses a URL without `http://`/`https://`, a
host and a path (normally `/mcp`), and writes nothing in that case. If it
warns that the URL is plain `http://` to a non-loopback host, tell the user
the key would cross the network unencrypted and recommend `https://` (a TLS
reverse proxy); continue only if they accept that. Handle other warnings as
in Option A step 4, and verify as in A step 5 (skip `service status`, which
checks the local service only).

## Option C: single client, stdio

Repeat the warning from Step 0 to the user first. Register at **user**
scope, never in a project `.mcp.json` (that pins it to one workspace):

```bash
claude mcp add --scope user yantrikdb -- yantrikdb-mcp
```

or, for clients configured by JSON, in the user-level MCP settings file:

```json
{
  "mcpServers": {
    "yantrikdb": {
      "command": "yantrikdb-mcp"
    }
  }
}
```

With [uv](https://docs.astral.sh/uv/) you can skip the pip step and use
`"command": "uvx", "args": ["yantrikdb-mcp"]`.

Verify as in A step 5 (restart the client, `remember`, then `recall`). If
tools do not appear, check the client's MCP log for the launch command; the
usual cause is `yantrikdb-mcp` not being on the PATH the client uses. Fix it
by pointing `command` at the absolute path of the installed script.

## Optional settings (only if the user asks)

Set these in the environment of the server process (for A: in the shell
that runs `service install`, which copies them into the service; for C: the
`env` block).

| Variable | Default | What it changes |
|---|---|---|
| `YANTRIKDB_DB_PATH` | `~/.yantrikdb/memory.db` | Where the SQLite database lives |
| `YANTRIKDB_EMBEDDER` | `auto` | `auto` reopens an existing database on the embedder that built it, and opens a new one on the engine's default (potion-base-8M, 256-dim, ~28 MB one-time download; the bundled 64-dim potion-base-2M when offline). Overrides: `bundled` (the engine default, as above), `onnx` (384-dim, needs `pip install 'yantrikdb-mcp[onnx]'`), `multilingual` (256-dim) |

The `[onnx]` extra adds roughly 150 MB of install. Do not install it by
default; the engine's own embedders need no native ML dependencies.

## Uninstall

```bash
yantrikdb-mcp connect claude codex code-puppy cursor --remove --instructions
yantrikdb-mcp service uninstall --purge-key
pip uninstall yantrikdb-mcp
```

The database file is left in place. Delete `~/.yantrikdb/memory.db` (or the
path set in `YANTRIKDB_DB_PATH`) to remove the stored memories as well.

## Full documentation

<https://github.com/yantrikos/yantrikdb-mcp#readme> ·
<https://yantrikdb.com/guides/mcp/>
