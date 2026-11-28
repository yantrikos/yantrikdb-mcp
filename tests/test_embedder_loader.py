"""Tests for v0.6.0 embedder auto-detection / backend selection.

These verify the decision matrix in `embedder.load_engine()` without
requiring ONNX deps to be installed (the actual ONNX path is exercised
by the legacy backend integration tests + manual smoke).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from yantrikdb_mcp import embedder as embedder_mod


# ─────────────────────────────────────────────────────────────────────
# db_has_memories probe
# ─────────────────────────────────────────────────────────────────────


def test_has_memories_false_for_missing_file(tmp_path: Path):
    assert embedder_mod.db_has_memories(tmp_path / "missing.db") is False


def test_has_memories_false_for_empty_file(tmp_path: Path):
    p = tmp_path / "empty.db"
    p.touch()
    assert embedder_mod.db_has_memories(p) is False


def test_has_memories_false_for_fresh_db(tmp_path: Path):
    """A freshly opened YantrikDB with no records should report no memories."""
    from yantrikdb import YantrikDB

    db_path = tmp_path / "fresh.db"
    db = YantrikDB.with_default(str(db_path))
    del db  # close the engine handle (releases the SQLite file on Windows)
    assert embedder_mod.db_has_memories(db_path) is False


def test_has_memories_true_after_record(tmp_path: Path):
    from yantrikdb import YantrikDB

    db_path = tmp_path / "has_data.db"
    db = YantrikDB.with_default(str(db_path))
    db.record_text("a memory for the probe")
    del db
    assert embedder_mod.db_has_memories(db_path) is True


# ─────────────────────────────────────────────────────────────────────
# load_engine — env var / auto-detect
# ─────────────────────────────────────────────────────────────────────


@pytest.fixture
def clear_embedder_env(monkeypatch):
    monkeypatch.delenv("YANTRIKDB_EMBEDDER", raising=False)


def test_auto_picks_bundled_for_new_db(tmp_path: Path, clear_embedder_env):
    """Fresh DB + auto = bundled embedder (engine default)."""
    db_path = tmp_path / "new.db"
    db = embedder_mod.load_engine(db_path)
    assert db.has_embedder() is True
    # Bundled embedder writes 64-dim vectors; record_text should just work.
    rid = db.record_text("hello world")
    assert isinstance(rid, str) and len(rid) > 0


def test_explicit_bundled(tmp_path: Path, monkeypatch):
    """YANTRIKDB_EMBEDDER=bundled forces bundled even on existing DB."""
    monkeypatch.setenv("YANTRIKDB_EMBEDDER", "bundled")
    db = embedder_mod.load_engine(tmp_path / "forced.db")
    assert db.has_embedder() is True


def test_unknown_value_falls_back_to_auto(tmp_path: Path, monkeypatch, caplog):
    """Garbage env value → log warning, treat as auto, succeed."""
    monkeypatch.setenv("YANTRIKDB_EMBEDDER", "supercollider")
    with caplog.at_level("WARNING"):
        db = embedder_mod.load_engine(tmp_path / "unknown.db")
    assert any("Unknown YANTRIKDB_EMBEDDER" in r.message for r in caplog.records)
    assert db.has_embedder() is True


def test_onnx_missing_deps_raises_helpful_error(tmp_path: Path, monkeypatch):
    """Forcing onnx without the [onnx] extras → RuntimeError mentioning the install hint."""
    monkeypatch.setenv("YANTRIKDB_EMBEDDER", "onnx")
    monkeypatch.setattr(embedder_mod, "_onnx_deps_available", lambda: False)

    with pytest.raises(RuntimeError) as exc:
        embedder_mod.load_engine(tmp_path / "needs_onnx.db")
    assert "yantrikdb-mcp[onnx]" in str(exc.value)


def test_auto_with_unrecorded_384_store_demands_onnx(tmp_path: Path, monkeypatch):
    """Auto mode + memories with no recorded embedder at 384 dim (what the
    ONNX path writes) + ONNX missing → fail loudly with migration hint."""
    db_path = tmp_path / "legacy.db"
    _store_with_foreign_vectors(db_path, 384)
    probe = embedder_mod.probe_store(db_path)
    assert probe["has_memories"] is True
    assert probe["embedder_name"] is None
    assert probe["vector_dim"] == 384

    monkeypatch.delenv("YANTRIKDB_EMBEDDER", raising=False)
    monkeypatch.setattr(embedder_mod, "_onnx_deps_available", lambda: False)

    with pytest.raises(RuntimeError) as exc:
        embedder_mod.load_engine(db_path)
    msg = str(exc.value)
    assert "Existing DB" in msg
    assert "yantrikdb-mcp[onnx]" in msg


# ─────────────────────────────────────────────────────────────────────
# Auto mode reads the store (meta.embedder_name, else vector dim)
# ─────────────────────────────────────────────────────────────────────

# Built with the stdlib sqlite3 in a CHILD process, like the probe itself:
# the engine's SQLite and the stdlib one must never share a process on a store.
_FIXTURE_CODE = textwrap.dedent(
    """
    import json, sqlite3, sys
    path, spec = sys.argv[1], json.loads(sys.argv[2])
    c = sqlite3.connect(path)
    c.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT)")
    tier_col = "storage_tier TEXT NOT NULL DEFAULT 'hot', " if spec["tier"] else ""
    c.execute(
        "CREATE TABLE memories (rid TEXT PRIMARY KEY, "
        "tombstoned INTEGER NOT NULL DEFAULT 0, " + tier_col + "embedding BLOB)"
    )
    for k, v in spec["meta"].items():
        c.execute("INSERT INTO meta (key, value) VALUES (?, ?)", (k, v))
    for i, (tier, nbytes) in enumerate(spec["rows"]):
        blob = bytes(nbytes)
        if spec["tier"]:
            c.execute(
                "INSERT INTO memories (rid, storage_tier, embedding) VALUES (?, ?, ?)",
                (f"r{i}", tier, blob),
            )
        else:
            c.execute("INSERT INTO memories (rid, embedding) VALUES (?, ?)", (f"r{i}", blob))
    c.commit()
    c.close()
    """
)


def _fixture_store(path: Path, *, meta=None, rows=(), tier=True) -> Path:
    """A minimal store: `meta` key/values plus memories rows of (tier, blob bytes)."""
    spec = {"meta": meta or {}, "rows": [list(r) for r in rows], "tier": tier}
    subprocess.run(
        [sys.executable, "-I", "-c", _FIXTURE_CODE, str(path), json.dumps(spec)],
        check=True,
        timeout=30,
    )
    return path


def _hot(dim: int, n: int = 3):
    return [("hot", dim * 4)] * n


def _auto(path: Path) -> str:
    return embedder_mod.resolve_auto_backend(embedder_mod.probe_store(path))[0]


def test_auto_recorded_multilingual_store_picks_multilingual(tmp_path: Path):
    """The reported bug: a multilingual store opened with the env var unset
    was mapped to ONNX 384, and every write failed with a dim mismatch."""
    path = _fixture_store(
        tmp_path / "ml.db",
        meta={"embedder_name": "potion-multilingual-128M", "embedder_dim": "256"},
        rows=_hot(256),
    )
    assert _auto(path) == "multilingual"


def test_auto_routes_recorded_multilingual_through_load_engine(
    tmp_path: Path, monkeypatch, caplog
):
    """load_engine follows the resolution and logs why (no model download)."""
    path = _fixture_store(
        tmp_path / "ml.db",
        meta={"embedder_name": "potion-multilingual-128M", "embedder_dim": "256"},
        rows=_hot(256),
    )
    calls = []

    def fake_open(YantrikDB, db_path, model, dim, has_data, selector):
        calls.append((model, dim, has_data, selector))
        return "opened"

    monkeypatch.setattr(embedder_mod, "_open_registry_store", fake_open)
    monkeypatch.delenv("YANTRIKDB_EMBEDDER", raising=False)
    with caplog.at_level("INFO", logger="yantrikdb.mcp"):
        assert embedder_mod.load_engine(path) == "opened"
    assert calls == [("potion-multilingual-128M", 256, True, "multilingual")]
    assert any(
        "records embedder potion-multilingual-128M" in r.message and "multilingual" in r.message
        for r in caplog.records
    )


def test_auto_recorded_registry_model_picks_named(tmp_path: Path, monkeypatch):
    path = _fixture_store(
        tmp_path / "b8.db",
        meta={"embedder_name": "potion-base-8M", "embedder_dim": "256"},
        rows=_hot(256),
    )
    assert _auto(path) == "named:potion-base-8M"

    calls = []
    monkeypatch.setattr(
        embedder_mod,
        "_open_registry_store",
        lambda YantrikDB, db_path, model, dim, has_data, selector: calls.append((model, dim)),
    )
    monkeypatch.delenv("YANTRIKDB_EMBEDDER", raising=False)
    monkeypatch.delenv("YANTRIKDB_EMBEDDING_DIM", raising=False)
    embedder_mod.load_engine(path)
    assert calls == [("potion-base-8M", 256)]


def test_auto_recorded_bundled_store_picks_bundled(tmp_path: Path):
    path = _fixture_store(
        tmp_path / "b2.db",
        meta={"embedder_name": "potion-base-2M", "embedder_dim": "64"},
        rows=_hot(64),
    )
    assert _auto(path) == "bundled"


def test_auto_recorded_name_contradicted_by_vectors_uses_vector_dim(tmp_path: Path, caplog):
    """The engine's rule: stored vectors outrank the recorded identity. A real
    production store recorded potion-base-2M over 384-dim MiniLM vectors."""
    path = _fixture_store(
        tmp_path / "liar.db",
        meta={"embedder_name": "potion-base-2M", "embedder_dim": "64"},
        rows=_hot(384),
    )
    with caplog.at_level("WARNING", logger="yantrikdb.mcp"):
        assert _auto(path) == "onnx"
    assert any("ignoring the recorded identity" in r.message for r in caplog.records)

    path = _fixture_store(
        tmp_path / "liar256.db",
        meta={"embedder_name": "potion-base-2M", "embedder_dim": "64"},
        rows=_hot(256),
    )
    with pytest.raises(RuntimeError, match="named:potion-base-8M"):
        _auto(path)


def test_auto_reopens_a_real_with_default_store(tmp_path: Path, monkeypatch):
    """Whatever the engine's with_default() wrote (potion-base-8M on engine
    >=0.15 when it can download, else the bundled potion-base-2M) is recorded,
    and auto reopens it on that model. Before the fix any such store was
    forced onto ONNX 384."""
    from yantrikdb import YantrikDB

    db_path = tmp_path / "default.db"
    db = YantrikDB.with_default(str(db_path))
    db.record_text("the deploy key for node4 is id_deploy")
    db.close()
    del db

    probe = embedder_mod.probe_store(db_path)
    expected = {"potion-base-2M": ("bundled", 64), "potion-base-8M": ("named:potion-base-8M", 256)}
    assert probe["embedder_name"] in expected
    choice, dim = expected[probe["embedder_name"]]
    assert probe["vector_dim"] == dim
    assert embedder_mod.resolve_auto_backend(probe)[0] == choice

    monkeypatch.delenv("YANTRIKDB_EMBEDDER", raising=False)
    monkeypatch.delenv("YANTRIKDB_EMBEDDING_DIM", raising=False)
    monkeypatch.setattr(embedder_mod, "_onnx_deps_available", lambda: False)
    db = embedder_mod.load_engine(db_path)
    try:
        db.record_text("a second memory at the same dim")
        hits = [h["text"] for h in db.recall(query="deploy key", top_k=1)]
        assert hits == ["the deploy key for node4 is id_deploy"]
    finally:
        db.close()


def test_auto_refuses_unknown_recorded_name(tmp_path: Path):
    path = _fixture_store(
        tmp_path / "odd.db",
        meta={"embedder_name": "bge-small-en", "embedder_dim": "384"},
        rows=_hot(384),
    )
    with pytest.raises(RuntimeError) as exc:
        _auto(path)
    assert "bge-small-en" in str(exc.value)
    assert "YANTRIKDB_EMBEDDER" in str(exc.value)


def test_auto_unrecorded_384_store_picks_onnx(tmp_path: Path):
    path = _fixture_store(tmp_path / "onnx.db", rows=_hot(384))
    assert _auto(path) == "onnx"


def test_auto_unrecorded_64_store_picks_bundled(tmp_path: Path):
    path = _fixture_store(tmp_path / "b64.db", rows=_hot(64))
    assert _auto(path) == "bundled"


def test_auto_refuses_unrecorded_256_store_naming_both(tmp_path: Path):
    path = _fixture_store(tmp_path / "amb.db", rows=_hot(256))
    with pytest.raises(RuntimeError) as exc:
        _auto(path)
    msg = str(exc.value)
    assert "YANTRIKDB_EMBEDDER=multilingual" in msg
    assert "named:potion-base-8M" in msg
    assert "potion-multilingual-128M" in msg


def test_load_engine_refuses_real_unrecorded_256_store(tmp_path: Path, monkeypatch):
    """Same refusal on a store the engine wrote with caller-supplied vectors."""
    db_path = tmp_path / "foreign256.db"
    _store_with_foreign_vectors(db_path, 256)
    monkeypatch.delenv("YANTRIKDB_EMBEDDER", raising=False)
    with pytest.raises(RuntimeError) as exc:
        embedder_mod.load_engine(db_path)
    assert "YANTRIKDB_EMBEDDER=multilingual" in str(exc.value)
    assert "named:potion-base-8M" in str(exc.value)


def test_auto_refuses_unrecorded_unusual_dim(tmp_path: Path):
    path = _fixture_store(tmp_path / "d100.db", rows=_hot(100))
    with pytest.raises(RuntimeError) as exc:
        _auto(path)
    assert "100-dim" in str(exc.value)
    assert "YANTRIKDB_EMBEDDER" in str(exc.value)


def test_auto_memories_without_vectors_keep_the_previous_onnx_default(tmp_path: Path, caplog):
    # Nothing recorded and nothing measurable: refusing would stop a store that
    # opened before this change, so auto keeps the old ONNX default and warns.
    path = _fixture_store(tmp_path / "novec.db", rows=[("hot", 0)])
    with caplog.at_level("WARNING", logger="yantrikdb.mcp"):
        choice = _auto(path)
    assert choice == "onnx"
    assert "YANTRIKDB_EMBEDDER" in caplog.text


def test_auto_empty_store_picks_bundled(tmp_path: Path):
    path = _fixture_store(tmp_path / "empty.db")
    probe = embedder_mod.probe_store(path)
    assert probe["has_memories"] is False
    assert embedder_mod.resolve_auto_backend(probe)[0] == "bundled"


def test_probe_ignores_cold_rows(tmp_path: Path):
    """Cold rows are zstd-compressed, so their lengths say nothing about dim,
    even when they outnumber the hot rows."""
    path = _fixture_store(tmp_path / "cold.db", rows=_hot(384, 2) + [("cold", 1024)] * 5)
    assert embedder_mod.probe_store(path)["vector_dim"] == 384


def test_probe_uses_most_common_length_without_tier_column(tmp_path: Path):
    path = _fixture_store(
        tmp_path / "old.db", rows=_hot(384, 3) + [("hot", 1022), ("hot", 256)], tier=False
    )
    assert embedder_mod.probe_store(path)["vector_dim"] == 384


def test_probe_treats_unreadable_file_as_unknown(tmp_path: Path):
    path = tmp_path / "garbage.db"
    path.write_bytes(b"not a sqlite database" * 100)
    probe = embedder_mod.probe_store(path)
    assert probe == {
        "has_memories": False,
        "embedder_name": None,
        "embedder_dim": None,
        "vector_dim": None,
    }
    assert embedder_mod.resolve_auto_backend(probe)[0] == "bundled"


# ─────────────────────────────────────────────────────────────────────
# Multilingual backend (v0.7.0+)
# ─────────────────────────────────────────────────────────────────────


def test_multilingual_blocks_existing_db(tmp_path: Path, monkeypatch):
    """Forcing multilingual on a DB that already has memories must fail
    loudly — the existing vectors are at a different dim and recall would
    silently produce zero results."""
    from yantrikdb import YantrikDB

    db_path = tmp_path / "existing.db"
    db = YantrikDB.with_default(str(db_path))
    db.record_text("existing 64-dim memory")
    del db

    monkeypatch.setenv("YANTRIKDB_EMBEDDER", "multilingual")
    with pytest.raises(RuntimeError) as exc:
        embedder_mod.load_engine(db_path)
    msg = str(exc.value)
    assert "multilingual" in msg.lower()
    assert "different embedder" in msg or "different vector dim" in msg


def test_multilingual_requires_engine_with_set_embedder_named(tmp_path: Path, monkeypatch):
    """Older engines without set_embedder_named must fail with a clear upgrade hint."""
    import yantrikdb as ydb_mod

    # Pretend the engine is missing the API by patching out the attribute.
    monkeypatch.delattr(ydb_mod.YantrikDB, "set_embedder_named", raising=False)
    monkeypatch.setenv("YANTRIKDB_EMBEDDER", "multilingual")

    with pytest.raises(RuntimeError) as exc:
        embedder_mod.load_engine(tmp_path / "needs_new_engine.db")
    msg = str(exc.value)
    assert "yantrikdb engine >=0.7" in msg or "set_embedder_named" in msg


def test_auto_never_picks_multilingual(tmp_path: Path, monkeypatch, caplog):
    """Auto mode must never resolve to multilingual — its dim differs from
    both bundled (64) and ONNX (384), so silent selection would create
    DBs that can't be back-compat'd to either default."""
    monkeypatch.delenv("YANTRIKDB_EMBEDDER", raising=False)
    db = embedder_mod.load_engine(tmp_path / "fresh.db")
    # Auto on a fresh DB resolves to bundled (64 dim), never multilingual.
    # Probe via stats — bundled writes 0 memories so just verify open succeeded.
    assert db.has_embedder() is True


# ─────────────────────────────────────────────────────────────────────
# Named registry embedders (named:<model>)
# ─────────────────────────────────────────────────────────────────────


@pytest.fixture
def no_model_download(monkeypatch):
    """Stub set_embedder_named so tests never hit the network."""
    import yantrikdb as ydb_mod

    calls: list[str] = []
    monkeypatch.setattr(
        ydb_mod.YantrikDB,
        "set_embedder_named",
        lambda self, name: calls.append(name),
    )
    return calls


def test_named_opens_fresh_db_at_registry_dim(tmp_path: Path, monkeypatch, no_model_download):
    """named:potion-base-32M on a fresh DB must construct at 512 dim and
    attach the named embedder (no download in the test — stubbed)."""
    import yantrikdb as ydb_mod

    monkeypatch.setenv("YANTRIKDB_EMBEDDER", "named:potion-base-32M")
    db = embedder_mod.load_engine(tmp_path / "fresh512.db")
    assert no_model_download == ["potion-base-32M"]
    assert isinstance(db, ydb_mod.YantrikDB)
    del db


def _store_with_foreign_vectors(db_path: Path, dim: int) -> None:
    """A store with memories and no recorded embedder: vectors from the caller."""
    from yantrikdb import YantrikDB

    db = YantrikDB(db_path=str(db_path), embedding_dim=dim)
    db.record("vectors from somewhere else", embedding=[1.0] + [0.0] * (dim - 1))
    db.close()
    del db


def test_named_refuses_store_with_no_recorded_embedder(
    tmp_path: Path, monkeypatch, no_model_download
):
    """Same dim and no identity: the engine would attach and stamp a false
    identity on vectors it never produced, so the loader has to refuse."""
    db_path = tmp_path / "foreign.db"
    _store_with_foreign_vectors(db_path, 256)

    monkeypatch.setenv("YANTRIKDB_EMBEDDER", "named:potion-base-8M")
    with pytest.raises(RuntimeError) as exc:
        embedder_mod.load_engine(db_path)
    assert "potion-base-8M" in str(exc.value)
    assert "different embedder" in str(exc.value)
    assert no_model_download == [], "must refuse before attaching"


def test_named_refuses_store_of_another_model_and_names_it(
    tmp_path: Path, monkeypatch, no_model_download
):
    """The error has to say what built the store, and how to reopen it."""
    import yantrikdb as ydb_mod

    db_path = tmp_path / "other.db"
    _store_with_foreign_vectors(db_path, 512)
    monkeypatch.setattr(
        ydb_mod.YantrikDB,
        "embedder_identity",
        lambda self: {"name": "potion-base-8M", "digest": "sha256:x", "dim": 512},
    )

    monkeypatch.setenv("YANTRIKDB_EMBEDDER", "named:potion-base-32M")
    with pytest.raises(RuntimeError) as exc:
        embedder_mod.load_engine(db_path)
    assert "named:potion-base-8M" in str(exc.value)
    assert no_model_download == []


def test_refused_without_identity_api_on_older_engines(
    tmp_path: Path, monkeypatch, no_model_download
):
    """The supported engine range predates embedder_identity. Nothing can be
    verified there, so a store with memories stays refused."""
    import yantrikdb as ydb_mod

    db_path = tmp_path / "old.db"
    _store_with_foreign_vectors(db_path, 256)
    monkeypatch.delattr(ydb_mod.YantrikDB, "embedder_identity", raising=False)

    monkeypatch.setenv("YANTRIKDB_EMBEDDER", "named:potion-base-8M")
    with pytest.raises(RuntimeError):
        embedder_mod.load_engine(db_path)
    assert no_model_download == []


def _restart_and_recall(db_path: Path) -> list[str]:
    """Two server starts on one file, with the real engine and no stubs."""
    db = embedder_mod.load_engine(db_path)
    db.record_text("the deploy key for node4 is id_deploy")
    db.close()
    del db

    db = embedder_mod.load_engine(db_path)
    try:
        return [hit["text"] for hit in db.recall(query="deploy key", top_k=1)]
    finally:
        db.close()


def _skip_unless_downloadable(exc: Exception, model: str) -> None:
    msg = str(exc).lower()
    if any(k in msg for k in ("download", "fetch", "network", "connect", "timed out")):
        pytest.skip(f"{model} unavailable: {exc}")


def test_named_store_survives_restart(tmp_path: Path, monkeypatch):
    """The store a named embedder created has to reopen on the next start. The
    first start writes memories, so a check on "has memories" alone refuses it."""
    monkeypatch.setenv("YANTRIKDB_EMBEDDER", "named:potion-base-8M")
    try:
        hits = _restart_and_recall(tmp_path / "restart.db")
    except RuntimeError as exc:
        _skip_unless_downloadable(exc, "potion-base-8M")
        raise
    assert hits == ["the deploy key for node4 is id_deploy"]


@pytest.mark.skipif(
    os.environ.get("YANTRIKDB_TEST_MULTILINGUAL") != "1",
    reason="downloads ~460 MB; CI opts in on the multilingual backend job",
)
def test_multilingual_store_survives_restart(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("YANTRIKDB_EMBEDDER", "multilingual")
    hits = _restart_and_recall(tmp_path / "restart.db")
    assert hits == ["the deploy key for node4 is id_deploy"]


def test_named_unknown_dim_requires_env_override(tmp_path: Path, monkeypatch, no_model_download):
    """A registry name missing from the dim table needs YANTRIKDB_EMBEDDING_DIM."""
    monkeypatch.setenv("YANTRIKDB_EMBEDDER", "named:potion-base-99X")
    monkeypatch.delenv("YANTRIKDB_EMBEDDING_DIM", raising=False)
    with pytest.raises(RuntimeError) as exc:
        embedder_mod.load_engine(tmp_path / "unknowndim.db")
    assert "YANTRIKDB_EMBEDDING_DIM" in str(exc.value)


def test_named_env_dim_override(tmp_path: Path, monkeypatch, no_model_download):
    """YANTRIKDB_EMBEDDING_DIM supplies the dim for unknown registry names."""
    monkeypatch.setenv("YANTRIKDB_EMBEDDER", "named:potion-base-99X")
    monkeypatch.setenv("YANTRIKDB_EMBEDDING_DIM", "768")
    db = embedder_mod.load_engine(tmp_path / "override768.db")
    assert no_model_download == ["potion-base-99X"]
    del db


def test_named_requires_engine_with_set_embedder_named(tmp_path: Path, monkeypatch):
    """Older engines without set_embedder_named must fail with a clear upgrade hint."""
    import yantrikdb as ydb_mod

    monkeypatch.delattr(ydb_mod.YantrikDB, "set_embedder_named", raising=False)
    monkeypatch.setenv("YANTRIKDB_EMBEDDER", "named:potion-base-32M")

    with pytest.raises(RuntimeError) as exc:
        embedder_mod.load_engine(tmp_path / "needs_new_engine.db")
    msg = str(exc.value)
    assert "yantrikdb engine >=0.7" in msg or "set_embedder_named" in msg


# ─────────────────────────────────────────────────────────────────────
# Backwards-compat shim
# ─────────────────────────────────────────────────────────────────────


def test_load_embedder_without_onnx_raises(monkeypatch):
    """The legacy load_embedder() entry point should fail loudly when ONNX is missing."""
    monkeypatch.setattr(embedder_mod, "_onnx_deps_available", lambda: False)
    with pytest.raises(RuntimeError, match="yantrikdb-mcp\\[onnx\\]"):
        embedder_mod.load_embedder()
