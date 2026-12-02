"""Embedder + engine loader for YantrikDB MCP server.

v0.7.0+ supports three backends:

1. **Bundled** (default for new installs) — the engine's `with_default()`.
   An existing store keeps its dimension. A new store gets the engine
   default, potion-base-8M (256 dim, ~28 MB one-time download) on engine
   >=0.15, or the potion-base-2M Rust embedder bundled in the wheel (64 dim,
   ~80 ms cold start) when offline. No extra Python deps.

2. **ONNX MiniLM-L6-v2** (legacy / opt-in) — 384-dim, higher English
   recall quality. Requires `pip install yantrikdb-mcp[onnx]`.

3. **Multilingual** (opt-in, v0.7.0+) — `potion-multilingual-128M` from
   the engine's downloadable registry. 256-dim, 101 languages. Engine
   downloads the model on first use; no extra Python deps. Requires
   yantrikdb engine v0.7.9+.

Selection is automatic ("auto" — the default). Auto reads the store rather
than guessing (see `probe_store` / `resolve_auto_backend`):
  - New / empty DB → "bundled", i.e. the engine's `with_default()` (engine
    >=0.15 creates new files on potion-base-8M, 256 dim, falling back to the
    bundled potion-base-2M, 64 dim, when offline).
  - Existing DB whose `meta.embedder_name` records the model that built it →
    that model's backend: potion-base-2M → bundled, potion-multilingual-128M
    → multilingual, another registry model → `named:<model>`. An unknown
    recorded name is refused. A recorded name whose dim disagrees with the
    stored vectors is ignored (the engine's own rule: vectors outrank the
    record), and the vector dim decides instead.
  - Otherwise the stored hot-row vector dim decides: 384 → ONNX (back-compat
    with pre-v0.6 installs; the ONNX path never records an identity),
    64 → bundled. 256 is ambiguous (potion-base-8M and
    potion-multilingual-128M) and any other dim is unknown; both are refused
    with a message saying which YANTRIKDB_EMBEDDER to set. A store with
    memories but no recorded embedder and no readable vectors keeps the
    previous default (ONNX) with a warning, so it still opens as before.
  - Auto never *creates* a multilingual or named store; those are opt-in.

Override with `YANTRIKDB_EMBEDDER=auto|bundled|onnx|multilingual`.

4. **Named registry embedder** (opt-in) — `YANTRIKDB_EMBEDDER=named:<model>`
   selects any model from the engine's downloadable registry
   (`potion-base-8M` 256-dim, `potion-base-32M` 512-dim,
   `potion-multilingual-128M` 256-dim). The dimension is taken from the
   built-in registry table; set `YANTRIKDB_EMBEDDING_DIM` to override for
   registry entries this table doesn't know yet.

`multilingual` and `named:<model>` create a fresh database on that model and
reopen a database the same model built. A database with memories from anything
else is refused: see `_open_registry_store`.
"""

import json
import logging
import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path

log = logging.getLogger("yantrikdb.mcp")


# ─────────────────────────────────────────────────────────────────────
# ONNX MiniLM-L6-v2 embedder (384-dim, legacy/opt-in)
# ─────────────────────────────────────────────────────────────────────


class OnnxEmbedder:
    """Minimal ONNX embedder that implements the YantrikDB Embedder interface."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        import numpy as np
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        self._np = np
        t0 = time.time()
        # Try local cache first (no network), fall back to download
        try:
            model_path = hf_hub_download(model_name, "onnx/model.onnx", local_files_only=True)
            tokenizer_path = hf_hub_download(model_name, "tokenizer.json", local_files_only=True)
        except Exception:
            model_path = hf_hub_download(model_name, "onnx/model.onnx")
            tokenizer_path = hf_hub_download(model_name, "tokenizer.json")

        from .onnx_runtime import session_options

        self._session = ort.InferenceSession(model_path, sess_options=session_options(ort))
        self._tokenizer = Tokenizer.from_file(tokenizer_path)
        self._tokenizer.enable_padding()
        self._tokenizer.enable_truncation(max_length=256)
        self._dim = 384
        log.info("ONNX MiniLM-L6-v2 embedder loaded in %.1fs (dim=384)", time.time() - t0)

    def encode(self, text: str) -> list[float]:
        """Alias for compatibility with sentence-transformers API."""
        return self.embed(text)

    def embed(self, text: str) -> list[float]:
        np = self._np
        enc = self._tokenizer.encode(text)
        input_ids = np.array([enc.ids], dtype=np.int64)
        attention_mask = np.array([enc.attention_mask], dtype=np.int64)
        token_type_ids = np.array([enc.type_ids], dtype=np.int64)

        outputs = self._session.run(None, {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "token_type_ids": token_type_ids,
        })

        token_embeddings = outputs[0]
        mask_expanded = attention_mask[:, :, np.newaxis].astype(np.float32)
        pooled = (token_embeddings * mask_expanded).sum(axis=1) / mask_expanded.sum(axis=1)
        norm = np.linalg.norm(pooled, axis=1, keepdims=True)
        pooled = pooled / norm

        return pooled[0].tolist()

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        np = self._np
        encodings = self._tokenizer.encode_batch(texts)
        max_len = max(len(e.ids) for e in encodings)

        input_ids = np.zeros((len(texts), max_len), dtype=np.int64)
        attention_mask = np.zeros((len(texts), max_len), dtype=np.int64)
        token_type_ids = np.zeros((len(texts), max_len), dtype=np.int64)

        for i, enc in enumerate(encodings):
            length = len(enc.ids)
            input_ids[i, :length] = enc.ids
            attention_mask[i, :length] = enc.attention_mask
            token_type_ids[i, :length] = enc.type_ids

        outputs = self._session.run(None, {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "token_type_ids": token_type_ids,
        })

        token_embeddings = outputs[0]
        mask_expanded = attention_mask[:, :, np.newaxis].astype(np.float32)
        pooled = (token_embeddings * mask_expanded).sum(axis=1) / mask_expanded.sum(axis=1)
        norms = np.linalg.norm(pooled, axis=1, keepdims=True)
        pooled = pooled / norms

        return pooled.tolist()

    def dim(self) -> int:
        return self._dim


# ─────────────────────────────────────────────────────────────────────
# Auto-detect helpers
# ─────────────────────────────────────────────────────────────────────


_PROBE_CODE = textwrap.dedent(
    """
    import json, sqlite3, sys
    p = sys.argv[1]
    out = {"has_memories": False, "embedder_name": None,
           "embedder_dim": None, "vector_bytes": None}
    try:
        c = sqlite3.connect(f"file:{p}?mode=ro", uri=True, timeout=2.0)
    except Exception:
        print(json.dumps(out))
        raise SystemExit(0)
    try:
        for q in (
            "SELECT 1 FROM memories WHERE tombstoned = 0 LIMIT 1",
            "SELECT 1 FROM memories LIMIT 1",
        ):
            try:
                if c.execute(q).fetchone():
                    out["has_memories"] = True
                    break
            except sqlite3.Error:
                continue
        try:
            meta = dict(c.execute(
                "SELECT key, value FROM meta "
                "WHERE key IN ('embedder_name', 'embedder_dim')"
            ).fetchall())
            out["embedder_name"] = meta.get("embedder_name") or None
            out["embedder_dim"] = meta.get("embedder_dim") or None
        except sqlite3.Error:
            pass
        # Hot rows hold raw little-endian f32 vectors; cold rows are
        # zstd-compressed (storage_tier = 'cold'), so they are filtered out.
        # Stores predating the tier column fall back to every row. The most
        # common length wins, which tolerates a few odd rows.
        for where in ("AND storage_tier = 'hot'", ""):
            try:
                row = c.execute(
                    "SELECT length(embedding) AS n FROM memories "
                    "WHERE embedding IS NOT NULL AND length(embedding) > 0 "
                    "AND length(embedding) % 4 = 0 " + where + " "
                    "GROUP BY n ORDER BY COUNT(*) DESC, n LIMIT 1"
                ).fetchone()
                out["vector_bytes"] = row[0] if row else None
                break
            except sqlite3.Error:
                continue
    finally:
        c.close()
    print(json.dumps(out))
    """
)


def probe_store(db_path: str | os.PathLike) -> dict:
    """Read what an existing YantrikDB SQLite file says about itself.

    Returns ``{"has_memories", "embedder_name", "embedder_dim", "vector_dim"}``.
    ``embedder_name`` / ``embedder_dim`` come from the engine's ``meta`` table
    (absent on older stores and on stores whose vectors came from a
    Python-side embedder such as ONNX). ``vector_dim`` is the most common
    length / 4 among hot rows whose length is a multiple of 4 (cold rows are
    zstd-compressed and skipped). It is a measurement, not a record: it
    cross-checks the recorded identity and decides only when that is absent
    or contradicted.

    Missing/empty/locked/unreadable files, and any probe failure, report
    "no memories, nothing known", so the caller defaults to the lean path.

    The probe runs in a CHILD process on purpose (yantrikdb issue #225,
    CONCURRENCY.md Rule 9): the engine bundles its own SQLite, and the
    stdlib ``sqlite3`` module is a second one. Two SQLite libraries on one
    store in one process corrupt it silently — POSIX locks are per
    process, so the stdlib connection's unlock releases the engine's. A
    child process is serialised by the kernel, so this stays safe even if
    a caller probes while the engine is open, and this process never
    loads the stdlib SQLite at all. The child opens the file read-only.
    """
    result = {"has_memories": False, "embedder_name": None, "embedder_dim": None, "vector_dim": None}
    p = Path(db_path)
    if not p.exists() or p.stat().st_size == 0:
        return result
    try:
        out = subprocess.run(
            [sys.executable, "-I", "-c", _PROBE_CODE, str(p)],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        raw = json.loads(out.stdout.strip() or "{}")
    except Exception as e:
        log.debug("probe_store failed for %s: %s", p, e)
        return result
    if not isinstance(raw, dict):
        return result
    result["has_memories"] = raw.get("has_memories") is True
    name = raw.get("embedder_name")
    result["embedder_name"] = name if isinstance(name, str) and name.strip() else None
    try:
        result["embedder_dim"] = int(raw.get("embedder_dim")) or None
    except (TypeError, ValueError):
        result["embedder_dim"] = None
    nbytes = raw.get("vector_bytes")
    if isinstance(nbytes, int) and nbytes > 0 and nbytes % 4 == 0:
        result["vector_dim"] = nbytes // 4
    return result


def db_has_memories(db_path: str | os.PathLike) -> bool:
    """Probe a YantrikDB SQLite file for existing active memories.

    Returns False for missing/empty/locked files — anything that fails
    is treated as "no prior data", so we default to the lean path. Runs in
    a child process; see `probe_store` for why.
    """
    return probe_store(db_path)["has_memories"]


def _onnx_deps_available() -> bool:
    try:
        import huggingface_hub  # noqa: F401
        import numpy  # noqa: F401
        import onnxruntime  # noqa: F401
        import tokenizers  # noqa: F401
        return True
    except ImportError:
        return False


# ─────────────────────────────────────────────────────────────────────
# Engine loader (the v0.5.0 entry point)
# ─────────────────────────────────────────────────────────────────────


# Engine registry name for the multilingual backend (engine v0.7.9+).
# Held as a constant so tests can monkeypatch the dim/name without touching
# load_engine internals.
MULTILINGUAL_MODEL = "potion-multilingual-128M"
MULTILINGUAL_DIM = 256

# Output dims for the engine's downloadable embedder registry. The engine
# itself knows these too, but the store's embedding_dim must be passed at
# YantrikDB() construction — before the named embedder is attached — so the
# loader needs the dim locally. YANTRIKDB_EMBEDDING_DIM overrides for
# registry entries added after this table was written.
NAMED_EMBEDDER_DIMS = {
    "potion-base-8M": 256,
    "potion-base-32M": 512,
    "potion-multilingual-128M": 256,
}


# Engine name of the bundled embedder (engine `BUNDLED_EMBEDDER_NAME`).
BUNDLED_MODEL = "potion-base-2M"
BUNDLED_DIM = 64
ONNX_DIM = 384


def resolve_auto_backend(probe: dict) -> tuple[str, str]:
    """Pick the backend auto mode uses for a probed store.

    Returns ``(choice, reason)`` where choice is ``bundled``, ``onnx``,
    ``multilingual`` or ``named:<model>``. Raises RuntimeError when the store
    does not say clearly enough which embedder built it — guessing wrong
    opens it at the wrong dimension, and every later write fails.
    """
    if not probe.get("has_memories"):
        return "bundled", "New/empty DB → engine default embedder (with_default)"

    name = probe.get("embedder_name")
    vector_dim = probe.get("vector_dim")
    if name:
        if name == BUNDLED_MODEL:
            choice, dim = "bundled", BUNDLED_DIM
        elif name == MULTILINGUAL_MODEL:
            choice, dim = "multilingual", MULTILINGUAL_DIM
        elif name in NAMED_EMBEDDER_DIMS:
            choice, dim = f"named:{name}", NAMED_EMBEDDER_DIMS[name]
        else:
            raise RuntimeError(
                f"The existing database records embedder {name!r}, which this server "
                "does not know how to load. Set YANTRIKDB_EMBEDDER to the backend that "
                f"built it (e.g. YANTRIKDB_EMBEDDER=named:{name} with "
                "YANTRIKDB_EMBEDDING_DIM=<dim>), or point YANTRIKDB_DB_PATH at a new file."
            )
        if not vector_dim or vector_dim == dim:
            return choice, f"Existing DB records embedder {name} → {choice}"
        # The engine's own rule (detect_existing_dim): a stored vector outranks
        # the recorded identity, which only says what was attached when the
        # first vector was produced. A production store recorded potion-base-2M
        # over 384-dim MiniLM vectors. So the record is not trusted here.
        log.warning(
            "Existing DB records embedder %s (%d dim) but its stored vectors are "
            "%d-dim; ignoring the recorded identity and deciding by vector dim",
            name, dim, vector_dim,
        )
        dim, source = vector_dim, f"records {name} but stored vector"
    else:
        # Same precedence as the engine: measured vectors before recorded dim.
        dim = vector_dim or probe.get("embedder_dim")
        source = "has no recorded embedder; " + ("stored vector" if vector_dim else "recorded")

    if dim == ONNX_DIM:
        return "onnx", f"Existing DB {source} dim 384 → ONNX MiniLM (384 dim) for back-compat"
    if dim == BUNDLED_DIM:
        return "bundled", f"Existing DB {source} dim 64 → engine bundled embedder"
    if dim == 256:
        raise RuntimeError(
            "The existing database has 256-dim vectors and no usable recorded embedder. Two "
            "embedders produce 256-dim vectors: potion-multilingual-128M and "
            "potion-base-8M, so auto mode cannot tell which built it. Set "
            "YANTRIKDB_EMBEDDER=multilingual (potion-multilingual-128M) or "
            "YANTRIKDB_EMBEDDER=named:potion-base-8M to match the store."
        )
    if dim:
        raise RuntimeError(
            f"The existing database has {dim}-dim vectors and no usable recorded embedder, "
            "which matches no backend auto mode can pick (bundled 64, onnx 384). "
            "Set YANTRIKDB_EMBEDDER to the backend that built it (e.g. "
            "named:<model>, with YANTRIKDB_EMBEDDING_DIM if needed)."
        )
    # Nothing to measure and nothing recorded (e.g. a replication follower whose
    # rows arrived without vectors). Refusing here would stop a store that opened
    # before this change, so keep the previous default and say so loudly.
    log.warning(
        "Existing DB has memories but no recorded embedder and no readable vectors; "
        "falling back to ONNX MiniLM (384 dim) as before. If this store was built "
        "with another embedder, set YANTRIKDB_EMBEDDER=bundled|multilingual|named:<model>."
    )
    return "onnx", "Existing DB has no recorded embedder and no readable vectors → ONNX MiniLM (384 dim), the previous default"


def _open_registry_store(YantrikDB, db_path, model: str, dim: int, has_data: bool, selector: str):
    """Open or create a store on a downloadable registry embedder.

    A store with memories opens only if its recorded embedder is this model.
    The engine refuses a different model or dimension by itself, but a store with
    no recorded identity at the same dimension (vectors supplied by the caller, or
    written before identities existed) would attach silently and be stamped with
    an identity its vectors never had, so that case has to be caught here.
    `embedder_identity` is probed because the supported engine range predates it;
    without it nothing can be verified, so the store is refused.
    """
    # Construct at the target dim, then attach: `with_default()` picks its own dim
    # and the engine rejects `set_embedder_named` for a mismatched one. A refused
    # open leaves the store intact.
    db = YantrikDB(db_path=str(db_path), embedding_dim=dim)
    if has_data:
        identity = db.embedder_identity() if hasattr(db, "embedder_identity") else None
        recorded = (identity or {}).get("name")
        if recorded != model:
            db.close()
            if recorded:
                remedy = (
                    f"Set YANTRIKDB_EMBEDDER=named:{recorded} to keep using it, "
                    "or point YANTRIKDB_DB_PATH at a new file."
                )
            else:
                remedy = (
                    "It has no recorded embedder, so it cannot be verified. Either point "
                    "YANTRIKDB_DB_PATH at a new file, or unset YANTRIKDB_EMBEDDER to use "
                    "the back-compat backend for this DB."
                )
            raise RuntimeError(
                f"YANTRIKDB_EMBEDDER={selector} requested but the existing database at "
                f"{db_path} contains memories from a different embedder "
                f"({recorded or 'unknown'}), so {model} ({dim} dim) cannot read them. {remedy}"
            )
    db.set_embedder_named(model)
    return db


def load_engine(db_path: str | os.PathLike, model_name: str = "all-MiniLM-L6-v2"):
    """Open a YantrikDB engine with the right embedder for this install.

    Resolves backend in this order:

    1. `YANTRIKDB_EMBEDDER` env var: "auto" (default), "bundled", "onnx",
       "multilingual", or "named:<model>".
    2. In auto mode: `resolve_auto_backend` reads the store — new/empty DB →
       the engine's `with_default()`; otherwise the recorded embedder, else
       the stored vector dim, else a refusal (or, with neither a record nor
       readable vectors, the previous ONNX default). See the module docstring.

    Returns the ready-to-use `YantrikDB` instance.
    """
    from yantrikdb import YantrikDB

    raw = os.environ.get("YANTRIKDB_EMBEDDER", "auto").strip()
    choice = raw.lower()

    probe = probe_store(db_path)
    has_data = probe["has_memories"]

    if not choice.startswith("named:") and choice not in (
        "auto", "bundled", "onnx", "multilingual"
    ):
        log.warning("Unknown YANTRIKDB_EMBEDDER=%r, treating as 'auto'", choice)
        choice = "auto"

    # Resolve auto → bundled / onnx / multilingual / named:<model>
    if choice == "auto":
        choice, reason = resolve_auto_backend(probe)
        raw = choice
        log.info(reason)

    # Named registry embedder: "named:<model>" (e.g. potion-base-32M).
    # Model names are case-sensitive (potion-base-32M), so extract from the
    # raw value, not the lowercased `choice`.
    if choice.startswith("named:"):
        model = raw[len("named:") :].strip()
        # Canonicalise case against the dim table (e.g. potion-base-8m →
        # potion-base-8M) so set_embedder_named gets the registry's spelling.
        canonical = next(
            (k for k in NAMED_EMBEDDER_DIMS if k.lower() == model.lower()), model
        )
        model = canonical
        if not model:
            raise RuntimeError(
                "YANTRIKDB_EMBEDDER=named:<model> requires a model name; "
                f"known: {', '.join(sorted(NAMED_EMBEDDER_DIMS))}"
            )
        dim = int(os.environ.get("YANTRIKDB_EMBEDDING_DIM", 0)) or NAMED_EMBEDDER_DIMS.get(model)
        if not dim:
            raise RuntimeError(
                f"Unknown output dim for embedder {model!r}; set "
                f"YANTRIKDB_EMBEDDING_DIM to the model's vector dimension. "
                f"Models with a built-in dim: {', '.join(sorted(NAMED_EMBEDDER_DIMS))}"
            )
        if not hasattr(YantrikDB, "with_default") or not hasattr(YantrikDB, "set_embedder_named"):
            raise RuntimeError(
                f"Named embedder {model!r} requires yantrikdb engine >=0.7.9 "
                "(with set_embedder_named + with_default). "
                "Run: pip install --upgrade 'yantrikdb-mcp[onnx]' to refresh "
                "the engine, or unset YANTRIKDB_EMBEDDER to fall back to auto."
            )
        t0 = time.time()
        db = _open_registry_store(YantrikDB, db_path, model, dim, has_data, f"named:{model}")
        log.info(
            "YantrikDB opened with named embedder (%s, %d dim) in %.2fs",
            model, dim, time.time() - t0,
        )
        return db

    # Bundled: engine handles everything
    if choice == "bundled":
        if not hasattr(YantrikDB, "with_default"):
            # Engine too old — fall through to ONNX (if available) or fail loudly.
            log.warning(
                "yantrikdb engine too old for bundled embedder (need >=0.7.8). "
                "Falling back to ONNX."
            )
            choice = "onnx"
        else:
            t0 = time.time()
            db = YantrikDB.with_default(str(db_path))
            # with_default() keeps an existing store's dimension; a new store
            # gets the engine default (potion-base-8M, 256 dim), or the bundled
            # potion-base-2M (64 dim) when the download fails. The binding has
            # no dimension getter, so name the constructor, not a model.
            log.info("YantrikDB opened via the engine's with_default() in %.2fs", time.time() - t0)
            return db

    # Multilingual: engine downloads the model on first use, no Python deps.
    if choice == "multilingual":
        if not hasattr(YantrikDB, "with_default") or not hasattr(YantrikDB, "set_embedder_named"):
            raise RuntimeError(
                "Multilingual embedder requires yantrikdb engine >=0.7.9 "
                "(with set_embedder_named + with_default). "
                "Run: pip install --upgrade 'yantrikdb-mcp[onnx]' to refresh "
                "the engine, or unset YANTRIKDB_EMBEDDER to fall back to auto."
            )
        t0 = time.time()
        db = _open_registry_store(
            YantrikDB, db_path, MULTILINGUAL_MODEL, MULTILINGUAL_DIM, has_data, "multilingual"
        )
        log.info(
            "YantrikDB opened with multilingual embedder (%s, %d dim) in %.2fs",
            MULTILINGUAL_MODEL, MULTILINGUAL_DIM, time.time() - t0,
        )
        return db

    # ONNX path
    if choice == "onnx":
        if not _onnx_deps_available():
            msg = (
                "ONNX embedder requested but optional deps not installed.\n"
                "  Install with:  pip install 'yantrikdb-mcp[onnx]'\n"
                "  Or set YANTRIKDB_EMBEDDER=bundled to use the engine's "
                "default embedder (note: existing 384-dim DBs will "
                "not recall properly with the bundled embedder)."
            )
            if has_data:
                raise RuntimeError(
                    "Existing DB has memories embedded with the 384-dim ONNX "
                    "model, but ONNX deps are missing.\n\n" + msg
                )
            raise RuntimeError(msg)

        hf_name = model_name if "/" in model_name else f"sentence-transformers/{model_name}"
        embedder = OnnxEmbedder(hf_name)
        embedding_dim = embedder.dim()
        t0 = time.time()
        db = YantrikDB(db_path=str(db_path), embedding_dim=embedding_dim, embedder=embedder)
        log.info(
            "YantrikDB opened with ONNX embedder (dim=%d) in %.2fs",
            embedding_dim, time.time() - t0,
        )
        return db

    raise RuntimeError(f"Unreachable: choice={choice!r}")


# ─────────────────────────────────────────────────────────────────────
# Backwards compatibility — keep load_embedder for external imports
# ─────────────────────────────────────────────────────────────────────


def load_embedder(model_name: str = "all-MiniLM-L6-v2"):
    """Deprecated since v0.5.0 — prefer `load_engine()`.

    Still works: returns an `OnnxEmbedder` (or raises if ONNX deps missing).
    """
    if not _onnx_deps_available():
        raise RuntimeError(
            "load_embedder() requires ONNX deps. "
            "Install with: pip install 'yantrikdb-mcp[onnx]'"
        )
    hf_name = model_name if "/" in model_name else f"sentence-transformers/{model_name}"
    return OnnxEmbedder(hf_name)
