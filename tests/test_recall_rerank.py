"""Opt-in cross-encoder rerank in the recall tool.

The engine does the reranking (`set_reranker` + `rerank=True`); this layer
attaches a reranker when YANTRIKDB_RERANK asks for one, passes `rerank=True`
when one is attached, and projects `rerank_score` plus a `rerank` block.
A fake reranker stands in for the ONNX model here.
"""
from __future__ import annotations

import json
import os
import tempfile
from importlib import metadata

import numpy as np
import pytest
from packaging.version import Version

from yantrikdb_mcp import reranker as rr
from yantrikdb_mcp.tools import recall


class _Ctx:
    def __init__(self, db):
        self.request_context = type(
            "R", (), {"lifespan_context": {"lazy": type("L", (), {"db": db})()}}
        )()


class Fake:
    name = "fake"

    def __init__(self):
        self.calls = 0

    def score(self, query, docs):
        self.calls += 1
        return [9.0 if "TARGET" in d else -float(i) for i, d in enumerate(docs)]


TEXTS = ("Deploy port is 8425", "Deploy timeout is 3 seconds",
         "TARGET deploy leader election window", "Coffee machine is broken",
         "Cat photos live in Dropbox")


@pytest.fixture()
def db():
    os.environ.setdefault("YANTRIKDB_EMBEDDER", "bundled")
    from yantrikdb_mcp.embedder import load_engine

    d = load_engine(os.path.join(tempfile.mkdtemp(), "rr.db"), model_name="bundled")
    if not hasattr(d, "set_reranker"):
        d.close()
        # Skipping is only honest on an engine that predates the stage. On
        # 0.26+ (or when CI asks for it) a missing capability is a failure,
        # so a green run can never mean "every rerank test skipped".
        engine = Version(metadata.version("yantrikdb"))
        if engine >= Version("0.26.0") or os.environ.get("YANTRIKDB_REQUIRE_RERANK"):
            pytest.fail(f"yantrikdb {engine} has no set_reranker")
        pytest.skip(f"yantrikdb {engine} predates set_reranker")
    for t in TEXTS:
        d.record(t, namespace="r")
    yield d
    d.close()


def test_plain_recall_without_a_reranker(db):
    out = json.loads(recall(query="deploy configuration", namespace="r", top_k=3, ctx=_Ctx(db)))
    assert "rerank" not in out
    assert all("rerank_score" not in r for r in out["results"])


def test_attached_reranker_orders_and_reports(db):
    fake = Fake()
    db.set_reranker(fake)
    out = json.loads(recall(query="deploy configuration", namespace="r", top_k=3, ctx=_Ctx(db)))
    assert out["results"][0]["text"].startswith("TARGET")
    assert out["results"][0]["rerank_score"] == 9.0
    assert out["rerank"]["model"] == "fake"
    assert out["rerank"]["applied"] is True
    assert "fallback" not in out["rerank"]


def test_row_path_is_reranked_too(db):
    db.set_reranker(Fake())
    out = json.loads(recall(query="deploy configuration", namespace="r", top_k=3,
                            order="recency", ctx=_Ctx(db)))
    assert any(r["text"].startswith("TARGET") for r in out["results"])
    assert all("rerank_score" in r for r in out["results"])
    assert out["rerank"] == {"applied": True, "model": "fake"}


def test_min_score_ratio_turns_rerank_off_for_the_call(db):
    fake = Fake()
    db.set_reranker(fake)
    calls = fake.calls
    out = json.loads(recall(query="deploy configuration", namespace="r", top_k=3,
                            min_score_ratio=0.5, ctx=_Ctx(db)))
    assert out["rerank"] == {"applied": False, "skipped": "min_score_ratio"}
    assert fake.calls == calls


def test_a_failing_reranker_is_reported_not_fatal(db):
    class Breaks:
        name = "breaks"
        armed = False

        def score(self, query, docs):
            if self.armed:
                raise RuntimeError("model went away")
            return [0.0] * len(docs)

    b = Breaks()
    db.set_reranker(b)
    b.armed = True
    out = json.loads(recall(query="deploy configuration", namespace="r", top_k=3, ctx=_Ctx(db)))
    assert out["count"] == 3
    assert out["rerank"]["applied"] is False
    assert "model went away" in out["rerank"]["fallback"]


def test_attach_is_off_unless_asked(monkeypatch, db):
    monkeypatch.delenv("YANTRIKDB_RERANK", raising=False)
    assert rr.attach_reranker(db) is None
    assert not rr.reranker_attached(db)


def test_attach_never_fails_start(monkeypatch, db):
    monkeypatch.setenv("YANTRIKDB_RERANK", "on")
    # An engine without the capability (older yantrikdb, HTTP backend).
    assert rr.attach_reranker(object()) is None
    assert not rr.reranker_attached(object())

    # A model that cannot be loaded.
    def boom(repo):
        raise OSError("no network")

    monkeypatch.setattr(rr, "OnnxCrossEncoder", boom)
    assert rr.attach_reranker(db) is None
    assert not rr.reranker_attached(db)


def test_attach_uses_the_configured_model(monkeypatch, db):
    monkeypatch.setenv("YANTRIKDB_RERANK", "1")
    monkeypatch.setenv("YANTRIKDB_RERANK_MODEL", "someone/some-reranker")
    seen = {}

    class Stub(Fake):
        def __init__(self, repo):
            super().__init__()
            seen["repo"] = repo

    monkeypatch.setattr(rr, "OnnxCrossEncoder", Stub)
    assert rr.attach_reranker(db) == "fake"
    assert seen["repo"] == "someone/some-reranker"
    assert rr.reranker_attached(db)


def test_row_path_reports_a_fallback(db):
    class Breaks:
        name = "breaks"
        armed = False

        def score(self, query, docs):
            if self.armed:
                raise RuntimeError("model went away")
            return [0.0] * len(docs)

    b = Breaks()
    db.set_reranker(b)
    b.armed = True
    out = json.loads(recall(query="deploy configuration", namespace="r", top_k=3,
                            include_superseded=True, ctx=_Ctx(db)))
    assert out["rerank"]["applied"] is False
    assert "model went away" in out["rerank"]["fallback"]


# ── the ONNX cross-encoder, with a stub tokenizer and session ──


class _Enc:
    def __init__(self, ids):
        self.ids = ids
        self.attention_mask = [1] * len(ids)
        self.type_ids = [0] * len(ids)


class _Tok:
    """Encodes (query, doc) as [len(query), len(doc)] and records the pairs."""

    def __init__(self):
        self.pairs = []

    def encode_batch(self, pairs):
        self.pairs.extend(pairs)
        return [_Enc([len(q), len(d)]) for q, d in pairs]


class _Input:
    def __init__(self, name):
        self.name = name


class _Session:
    """Logit = the doc length the tokenizer stub encoded, so each score
    names the doc it belongs to."""

    def __init__(self, outputs=1):
        self.outputs = outputs
        self.feeds = []

    def get_inputs(self):
        return [_Input("input_ids"), _Input("attention_mask"), _Input("token_type_ids")]

    def run(self, _names, feed):
        self.feeds.append(feed)
        doc_len = feed["input_ids"][:, 1].astype(np.float32)
        if self.outputs == 1:
            return [doc_len.reshape(-1, 1)]
        return [np.stack([np.zeros_like(doc_len), doc_len], axis=1)]


def _stub_encoder(outputs=1, batch_size=2):
    enc = rr.OnnxCrossEncoder.__new__(rr.OnnxCrossEncoder)
    enc._np = np
    enc.name = "stub"
    tok, sess = _Tok(), _Session(outputs)
    enc._bind(tok, sess, batch_size)
    return enc, tok, sess


def test_scores_come_back_in_input_order():
    enc, tok, sess = _stub_encoder()
    docs = ["ccc", "a", "bbbbb", "dd", "eeee"]  # unsorted lengths, odd batch
    scores = enc.score("why", docs)
    assert scores == [float(len(d)) for d in docs]
    assert all(q == "why" for q, _ in tok.pairs), "pairs are (query, doc)"
    assert sorted(d for _, d in tok.pairs) == sorted(docs)
    assert len(sess.feeds) == 3
    assert all("token_type_ids" in f for f in sess.feeds)


def test_two_class_models_score_by_log_odds():
    enc, _, _ = _stub_encoder(outputs=2)
    assert enc.score("q", ["xy", "x"]) == [2.0, 1.0]
    with pytest.raises(ValueError):
        rr.relevance_from_logits(np.zeros((2, 3)))


def test_long_queries_are_clipped_before_tokenizing():
    enc, tok, _ = _stub_encoder()
    enc.score("q" * 5000, ["doc"])
    assert len(tok.pairs[0][0]) == 1000


def test_models_load_from_the_cache_before_the_network(monkeypatch):
    calls = []

    def fake_download(repo, filename, local_files_only=False):
        calls.append(local_files_only)
        if local_files_only:
            raise OSError("not cached")
        return "/tmp/" + filename

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    assert rr._fetch("org/model", "tokenizer.json") == "/tmp/tokenizer.json"
    assert calls == [True, False]


def test_onnx_threads_follow_this_process_on_linux_and_the_default_elsewhere():
    """On Linux the count is explicit (container pinning fails otherwise);
    where the process owns the machine, ONNX Runtime's physical-core default
    stays (an explicit logical count oversubscribes SMT hosts)."""
    ort = pytest.importorskip("onnxruntime")
    opts = rr.session_options(ort)
    assert opts.inter_op_num_threads == 1
    if hasattr(os, "sched_getaffinity"):
        allowed = os.sched_getaffinity(0)
        assert 1 <= opts.intra_op_num_threads <= len(allowed)
        assert opts.intra_op_num_threads == rr.intra_op_threads()
    else:
        assert rr.intra_op_threads() is None
        assert opts.intra_op_num_threads == ort.SessionOptions().intra_op_num_threads


def _topology(tmp_path, siblings):
    for cpu, group in siblings.items():
        d = tmp_path / f"cpu{cpu}" / "topology"
        d.mkdir(parents=True)
        (d / "core_cpus_list").write_text(group + "\n")
    return str(tmp_path)


def test_physical_cores_counts_smt_siblings_once(tmp_path):
    # 2 cores x 2 threads: cpu0/cpu2 share a core, cpu1/cpu3 share one.
    sys_cpu = _topology(tmp_path, {0: "0,2", 1: "1,3", 2: "0,2", 3: "1,3"})
    assert rr.physical_cores([0, 1, 2, 3], sys_cpu) == 2
    assert rr.physical_cores([0, 2], sys_cpu) == 1


def test_physical_cores_in_a_container_share(tmp_path):
    # CT128's shape: allowed CPUs 1 and 2 of a 16-thread host, on two cores.
    sys_cpu = _topology(tmp_path, {1: "1,9", 2: "2,10", 9: "1,9", 10: "2,10"})
    assert rr.physical_cores([1, 2], sys_cpu) == 2


def test_physical_cores_without_topology_falls_back_to_logical(tmp_path):
    assert rr.physical_cores([0, 1, 2], str(tmp_path)) == 3
    sys_cpu = _topology(tmp_path, {0: "0,1"})
    assert rr.physical_cores([0, 1], sys_cpu) == 2  # cpu1 unreadable -> logical
