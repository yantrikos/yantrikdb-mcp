"""YantrikDB MCP Server — expose the cognitive memory engine as MCP tools."""

import argparse
import importlib.metadata
import sys

from .server import mcp

__version__ = importlib.metadata.version("yantrikdb-mcp")

DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 8420

_ENV_HELP = """\
Environment variables:
  YANTRIKDB_DB_PATH          Database file path (default: ~/.yantrikdb/memory.db)
  YANTRIKDB_TOOL_PROFILE     Advertised tool set: full (all 21) | core (10 golden-path, ~36% smaller schema)
  YANTRIKDB_MCP_UPDATES      1 = remember(updates=<rid> / key=<name>): a new version supersedes the old one (default: off)
  YANTRIKDB_EMBEDDER         Embedder backend: auto|bundled|onnx|multilingual (default: auto)
  YANTRIKDB_EMBEDDING_MODEL  Sentence transformer model (default: all-MiniLM-L6-v2)
  YANTRIKDB_EMBEDDING_DIM    Embedding dimension (default: 384)
  YANTRIKDB_API_KEY          Bearer token for SSE/HTTP auth (required for network transports)
  YANTRIKDB_API_KEY_FILE     File holding that token (what `service install` uses).
                             If both are set they must match.
  YANTRIKDB_STATELESS_HTTP   1 = no server-side sessions (streamable-http only).
                             Survives server restarts: clients need no reconnect.
  YANTRIKDB_ALLOWED_HOSTS    Extra Host values (comma-separated) a loopback-bound
                             server accepts, e.g. "mybox.local:*"
  YANTRIKDB_ENABLE_PACK_WRITES  Allow pack install/mount/trust writes (default: off; reads always on)

Remote cluster mode (set YANTRIKDB_SERVER_URL to use HTTP backend instead of embedded engine):
  YANTRIKDB_SERVER_URL       Comma-separated cluster node URLs (e.g. http://node1:7438,http://node2:7438)
  YANTRIKDB_TOKEN            Bearer token for the cluster database

  YANTRIKDB_WORK_PROFILE     Working-set profile JSON (default: status / next / blocker)
  YANTRIKDB_WORK_MAP         `capsule --hook`: {"<directory>": "<line id>"} (default:
                             ~/.yantrikdb/work-map.json when it exists)

Working set (session(action="capsule") / "checkin"):
  yantrikdb-mcp capsule                 print it from the local store
  yantrikdb-mcp capsule --hook --port 8420   SessionStart hook against the shared server

Shared local server (one server per user, every client over HTTP):
  yantrikdb-mcp service install         start it at login on 127.0.0.1:8420
  yantrikdb-mcp connect claude --dry-run   register it with a client (see `connect -h`)
  yantrikdb-mcp connect claude --url https://host/mcp --key-file PATH   a server elsewhere
"""


SUBCOMMANDS = ("service", "connect", "capsule")
_VALUE_OPTIONS = ("--transport", "--host", "--port")


def _subcommand_of(argv) -> str | None:
    """The subcommand named in argv, skipping top-level options and values."""
    skip = False
    for tok in argv:
        if skip:
            skip = False
            continue
        if tok in _VALUE_OPTIONS:
            skip = True
            continue
        if tok.startswith("-"):
            continue
        return tok if tok in SUBCOMMANDS else None
    return None


def build_parser(subcommands: bool = True) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="yantrikdb-mcp",
        description=f"yantrikdb-mcp {__version__}: YantrikDB memory as an MCP server. "
                    "With no subcommand, runs the server (stdio by default).",
        epilog=_ENV_HELP,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--transport", choices=["stdio", "sse", "streamable-http"],
                        default="stdio", help="Transport protocol (default: stdio)")
    parser.add_argument("--host", default=None,
                        help=f"Bind address for SSE/HTTP (default: {DEFAULT_HOST}; "
                             "becomes 127.0.0.1 in 0.29)")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT,
                        help=f"Port for SSE/HTTP (default: {DEFAULT_PORT})")
    parser.add_argument("--preload-episodes", action="store_true",
                        help="Load the optional episode stemmer before starting the stdio reader")
    parser.add_argument("--version", "-V", action="store_true",
                        help="Show version and exit")

    if not subcommands:
        parser.set_defaults(command=None)
        return parser
    sub = parser.add_subparsers(dest="command", metavar="{service,connect,capsule}")

    svc = sub.add_parser(
        "service", help="Install/remove/check the shared local server for this user",
        description="Run ONE yantrikdb-mcp per user (127.0.0.1, streamable-http, bearer key "
                    "in ~/.yantrikdb/api-key) under the OS service manager, so every client "
                    "shares one live view of the database.")
    svc_sub = svc.add_subparsers(dest="service_command", metavar="{install,uninstall,status}")
    svc_sub.required = True
    p_install = svc_sub.add_parser("install", help="Install (or update) and start the service")
    p_install.add_argument("--port", type=int, default=DEFAULT_PORT)
    p_install.add_argument("--dry-run", action="store_true",
                           help="Print the files and commands; change nothing")
    p_uninstall = svc_sub.add_parser("uninstall", help="Stop and remove the service")
    p_uninstall.add_argument("--port", type=int, default=DEFAULT_PORT)
    p_uninstall.add_argument("--purge-key", action="store_true",
                             help="Also delete ~/.yantrikdb/api-key")
    p_status = svc_sub.add_parser("status", help="Health-check the server and the OS service")
    p_status.add_argument("--port", type=int, default=DEFAULT_PORT)

    from .connect import CLIENTS, DEFAULT_PUPPY_AGENT

    con = sub.add_parser(
        "connect", help="Register the shared server with MCP clients (user scope)",
        description="Register the shared server with each client at user scope: by default "
                    "http://127.0.0.1:<port>/mcp with the key in ~/.yantrikdb/api-key (what "
                    "`service install` runs), or a server elsewhere with --url and "
                    "--key-file. Files are backed up before the first change and written "
                    "atomically; a repeated run is a no-op. The key is never printed unless "
                    "--show-key.")
    con.add_argument("clients", nargs="+", choices=CLIENTS, metavar="CLIENT",
                     help="One or more of: " + ", ".join(CLIENTS))
    con.add_argument("--instructions", action="store_true",
                     help="Also add/update the managed YantrikDB block in the client's "
                          "global instructions file")
    con.add_argument("--dry-run", action="store_true", help="Show a diff; change nothing")
    con.add_argument("--remove", action="store_true",
                     help="Remove our entries (and, with --instructions, the block)")
    con.add_argument("--show-key", action="store_true",
                     help="Print the API key instead of <redacted>")
    con.add_argument("--port", type=int, default=None,
                     help=f"Port of the local shared server (default: {DEFAULT_PORT})")
    con.add_argument("--url", default=None,
                     help="Full MCP endpoint of a server elsewhere, e.g. "
                          "https://memory.example.com/mcp (not with --port)")
    con.add_argument("--key-file", default=None, metavar="PATH",
                     help="File holding the server's API key (default: ~/.yantrikdb/api-key)")
    con.add_argument("--agent", default=DEFAULT_PUPPY_AGENT,
                     help=f"code-puppy agent to bind the server to (default: {DEFAULT_PUPPY_AGENT})")

    cap = sub.add_parser(
        "capsule", help="Print the working set (for a session-start hook)",
        description="Print the working set: the current status/next/blocker of each line of "
                    "work (named facts work/<line>/<field>), at most 300 tokens, rendered "
                    "without an LLM. Reads the local store (YANTRIKDB_DB_PATH, never created) "
                    "or, with --url/--port, a running server. Prints nothing when no line "
                    "has state.")
    cap.add_argument("--namespace", default="default", help="Namespace (default: default)")
    cap.add_argument("--line", default=None, help="Line of work to show first")
    cap.add_argument("--map", default=None, metavar="PATH",
                     help="Directory-to-line map JSON (default: $YANTRIKDB_WORK_MAP, else "
                          "~/.yantrikdb/work-map.json if present)")
    cap.add_argument("--hook", action="store_true",
                     help="Claude Code hook mode: read the hook JSON on stdin for cwd; "
                          "never fail (errors go to stderr, exit 0)")
    cap.add_argument("--db", default=None, metavar="PATH",
                     help="Database file (default: $YANTRIKDB_DB_PATH or ~/.yantrikdb/memory.db)")
    cap.add_argument("--url", default=None,
                     help="MCP endpoint of a running server, e.g. http://127.0.0.1:8420/mcp")
    cap.add_argument("--port", type=int, default=None,
                     help="Port of the local shared server (http://127.0.0.1:<port>/mcp)")
    cap.add_argument("--key-file", default=None, metavar="PATH",
                     help="API key file for --url/--port (default: $YANTRIKDB_API_KEY, else "
                          "~/.yantrikdb/api-key if present)")
    cap.add_argument("--json", action="store_true", help="Print the full JSON result")
    return parser


def main(argv=None):
    """Entry point for the yantrikdb-mcp console script."""
    argv = sys.argv[1:] if argv is None else list(argv)
    # Subcommands parse strictly. Plain server invocations keep the pre-0.28
    # tolerance for stray arguments (that parser ignored anything it did not
    # know), so they use a parser without subcommands: otherwise a stray
    # positional would be read as an invalid subcommand and abort startup.
    wants_help = any(t in ("-h", "--help") for t in argv)
    parser = build_parser(subcommands=_subcommand_of(argv) is not None or wants_help)
    args, unknown = parser.parse_known_args(argv)

    if args.version:
        # Report the SDK line too: this package supports both mcp 1.x and
        # 2.x, and "which line am I actually on" is the first question in
        # any import-error bug report.
        from ._compat import sdk_line

        print(f"yantrikdb-mcp {__version__} ({sdk_line()})")
        sys.exit(0)

    if args.command is not None:
        if unknown:
            parser.error("unrecognized arguments: " + " ".join(unknown))
        sys.exit(_run_subcommand(args))

    if unknown:
        # The pre-0.28 parser ignored anything it did not know; keep starting
        # so an existing client config with a stray argument still works.
        print("warning: ignoring unrecognized arguments: " + " ".join(unknown), file=sys.stderr)

    # Network transports: configure host/port and optional auth
    if args.transport in ("sse", "streamable-http"):
        _run_network(args.transport, args.host, args.port)
    else:
        if args.preload_episodes:
            # Some Windows SciPy builds stall while loading BLAS via NLTK
            # after the stdio reader starts. Keep normal startup lazy.
            try:
                from nltk.stem.snowball import EnglishStemmer

                EnglishStemmer()
            except ImportError:
                parser.error("--preload-episodes requires the episode extra with nltk")
        mcp.run(transport="stdio")


def _run_subcommand(args) -> int:
    if args.command == "capsule":
        from . import capsule_cli

        return capsule_cli.run(args)

    if args.command == "service":
        from . import service

        if args.service_command == "install":
            return service.install(args.port, dry_run=args.dry_run)
        if args.service_command == "uninstall":
            return service.uninstall(port=args.port, purge_key=args.purge_key)
        return service.status(args.port)

    from pathlib import Path

    from . import connect

    opts = connect.Options(
        port=args.port, url=args.url,
        key_file=Path(args.key_file).expanduser() if args.key_file else None,
        instructions=args.instructions, dry_run=args.dry_run,
        remove=args.remove, show_key=args.show_key, agent=args.agent,
    )
    return connect.run(args.clients, opts)


def network_warnings(host_arg, host: str, has_key: bool) -> list:
    """Startup warnings for a network transport (0.28: warn; 0.29: enforce)."""
    from ._compat import is_loopback_host

    out = []
    if host_arg is None:
        out.append(
            f"--host not given: binding {host}. The default becomes 127.0.0.1 in 0.29; "
            "pass --host explicitly to keep listening on other interfaces."
        )
    if not has_key and not is_loopback_host(host):
        out.append(
            f"!!! UNAUTHENTICATED server on a non-loopback address ({host}): anyone who can "
            "reach this port can read and write your memories. Set YANTRIKDB_API_KEY or "
            "YANTRIKDB_API_KEY_FILE. Starting in 0.29 this will refuse to start unless "
            "YANTRIKDB_ALLOW_UNAUTHENTICATED=1. !!!"
        )
    return out


def _run_network(transport: str, host_arg=None, port: int = DEFAULT_PORT):
    """Run with SSE or streamable-http transport, with optional bearer token auth."""
    import logging

    import anyio
    import uvicorn

    from .auth import ApiKeyConfigError, resolve_api_key

    log = logging.getLogger("yantrikdb.mcp")

    host = host_arg or DEFAULT_HOST

    try:
        api_key = resolve_api_key()
    except ApiKeyConfigError as exc:
        log.error("%s", exc)
        sys.exit(2)

    for message in network_warnings(host_arg, host, bool(api_key)):
        log.warning("%s", message)

    # Host/transport-security configuration moved between SDK majors: 1.x
    # mutates server.settings, while 2.x has no such fields and takes them as
    # arguments to the app factory. `_compat.build_network_app` owns that
    # divergence — see its docstring.
    from ._compat import build_network_app

    app = build_network_app(mcp, transport, host, port)

    # Wrap with bearer token auth if configured
    if api_key:
        from .auth import BearerTokenMiddleware
        app = BearerTokenMiddleware(app, api_key=api_key)
        log.info("Bearer token auth enabled")
    else:
        log.warning(
            "No YANTRIKDB_API_KEY set — server is UNAUTHENTICATED. "
            "Set YANTRIKDB_API_KEY env var to require bearer token auth."
        )

    log.info("Starting %s transport on %s:%d", transport, host, port)

    config = uvicorn.Config(app, host=host, port=port, log_level="info")
    server = uvicorn.Server(config)
    anyio.run(server.serve)
