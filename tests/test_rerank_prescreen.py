"""The rerank prescreen (`reranker.CascadeReranker`): a small cross-encoder
reads every candidate, the full one reads only the prescreen's `keep` best.

Pinned here: which candidates the full model reads, where the others land
(below every fully scored one, in the prescreen's order), that the engine's
rerank stage ranks by those scores end to end, and that every way the
prescreen can be missing or failing falls back to the full model reading the
whole pool (the ranking before the prescreen existed).
"""
from __future__ import annotations

import logging
import os
import tempfile

import pytest

from yantrikdb_mcp import reranker as rr


class Model:
    """Scores a doc by the number at its end; records what it was asked."""

    def __init__(self, name, sign=1.0, fail=False):
        self.name, self.sign, self.fail, self.calls = name, sign, fail, []

    def score(self, query, docs):
        self.calls.append(list(docs))
        if self.fail:
            raise RuntimeError("prescreen went away")
        return [self.sign * float(d.split()[-1]) if d.split()[-1].isdigit() else 0.0 for d in docs]


def _engine_order(scores):
    return sorted(range(len(scores)), key=lambda i: -scores[i])


def test_split_keeps_the_prescreens_best_and_orders_the_rest_by_it():
    top, rest = rr.cascade_split([0.1, 0.9, 0.5, 0.8, 0.2, 0.7], 3)
    assert (top, rest) == ([1, 3, 5], [2, 4, 0])
    assert rr.cascade_split([1.0, 1.0, 1.0, 1.0], 2) == ([0, 1], [2, 3])  # ties: engine order
    assert rr.cascade_split([0.2, 0.9], 8) == ([1, 0], [])


def test_full_model_reads_only_the_kept_and_the_rest_rank_below():
    docs = [f"doc {v}" for v in (3, 50, 7, 40, 1, 60, 2, 30)]
    pre, final = Model("pre"), Model("final", sign=-1.0)
    c = rr.CascadeReranker(pre, final, keep=3)
    scores = c.score("q", docs)
    assert pre.calls == [docs]
    assert sorted(final.calls[0]) == ["doc 40", "doc 50", "doc 60"]
    order = [docs[i] for i in _engine_order(scores)]
    assert order == ["doc 40", "doc 50", "doc 60", "doc 30", "doc 7", "doc 3", "doc 2", "doc 1"]
    assert c.name == "final+pre>3"


def test_few_candidates_skip_the_prescreen():
    pre, final = Model("pre"), Model("final")
    assert rr.CascadeReranker(pre, final, keep=8).score("q", ["a 1", "b 2"]) == [1.0, 2.0]
    assert pre.calls == []


def test_a_failing_prescreen_falls_back_to_the_full_model(caplog):
    docs = [f"d {i}" for i in range(12)]
    final = Model("final")
    c = rr.CascadeReranker(Model("pre", fail=True), final, keep=3)
    with caplog.at_level(logging.WARNING):
        assert c.score("q", docs) == [float(i) for i in range(12)]
        c.score("q", docs)
    assert final.calls == [docs, docs]
    assert sum("prescreen failed" in r.getMessage() for r in caplog.records) == 1


class _Stub:
    def __init__(self, repo, onnx_file=None, max_length=256, window_head=None):
        if repo in _Stub.fail:
            raise OSError("offline")
        _Stub.built.append((repo, onnx_file, max_length, window_head))
        self.name = repo.split("/")[-1]

    def score(self, query, docs):
        return [0.0] * len(docs)


@pytest.fixture
def stub(monkeypatch):
    _Stub.fail, _Stub.built = set(), []
    monkeypatch.setattr(rr, "OnnxCrossEncoder", _Stub)
    monkeypatch.setenv("YANTRIKDB_RERANK", "on")
    for k in ("YANTRIKDB_RERANK_KEEP", "YANTRIKDB_RERANK_PRESCREEN_MODEL", "YANTRIKDB_RERANK_MODEL",
              "YANTRIKDB_RERANK_ONNX", "YANTRIKDB_RERANK_MAX_TOKENS", "YANTRIKDB_RERANK_WINDOW"):
        monkeypatch.delenv(k, raising=False)
    return _Stub


class _DB:
    def __init__(self):
        self.reranker = None

    def set_reranker(self, r):
        self.reranker = r


def test_default_attach_is_the_cascade(stub):
    db = _DB()
    assert rr.attach_reranker(db) == "ms-marco-MiniLM-L6-v2+ms-marco-TinyBERT-L2-v2>8"
    assert isinstance(db.reranker, rr.CascadeReranker) and db.reranker.keep == rr.DEFAULT_KEEP == 8
    # both read 128 tokens, long records windowed; prescreen: TinyBERT-L2, full precision
    assert stub.built == [(rr.DEFAULT_MODEL, None, 128, rr.WINDOW_HEAD),
                          (rr.PRESCREEN_MODEL, rr.PRESCREEN_ONNX, rr.PRESCREEN_TOKENS, rr.WINDOW_HEAD)]


def test_keep_zero_is_the_full_model_alone(stub, monkeypatch):
    monkeypatch.setenv("YANTRIKDB_RERANK_KEEP", "0")
    db = _DB()
    assert rr.attach_reranker(db) == "ms-marco-MiniLM-L6-v2"
    assert all(b[0] != rr.PRESCREEN_MODEL for b in stub.built)


def test_keep_and_prescreen_model_are_configurable(stub, monkeypatch):
    monkeypatch.setenv("YANTRIKDB_RERANK_KEEP", "12")
    monkeypatch.setenv("YANTRIKDB_RERANK_PRESCREEN_MODEL", "someone/tiny")
    db = _DB()
    assert rr.attach_reranker(db) == "ms-marco-MiniLM-L6-v2+tiny>12"


@pytest.mark.parametrize("bad", ["-1", "1000", "lots"])
def test_a_bad_keep_uses_the_default(stub, monkeypatch, bad):
    monkeypatch.setenv("YANTRIKDB_RERANK_KEEP", bad)
    db = _DB()
    rr.attach_reranker(db)
    assert db.reranker.keep == rr.DEFAULT_KEEP


def test_missing_prescreen_falls_back_to_the_full_model(stub, caplog):
    stub.fail.add(rr.PRESCREEN_MODEL)
    db = _DB()
    with caplog.at_level(logging.WARNING):
        assert rr.attach_reranker(db) == "ms-marco-MiniLM-L6-v2"
    assert not isinstance(db.reranker, rr.CascadeReranker)
    assert any("prescreen" in r.getMessage() for r in caplog.records)


def test_engine_ranks_by_the_cascade_scores():
    """End to end through the engine's rerank stage: the full model's order
    for the kept, then the rest; the engine accepts the placeholder scores."""
    os.environ.setdefault("YANTRIKDB_EMBEDDER", "bundled")
    from yantrikdb_mcp.embedder import load_engine

    db = load_engine(os.path.join(tempfile.mkdtemp(), "pre.db"), model_name="bundled")
    if not hasattr(db, "set_reranker"):
        db.close()
        pytest.skip("engine has no rerank stage")
    try:
        for v in range(10):
            db.record(f"deploy note number {v}", namespace="p")
        final = Model("final", sign=-1.0)  # prefers small numbers
        db.set_reranker(rr.CascadeReranker(Model("pre"), final, keep=3))
        res = db.recall_with_response(query="deploy note", top_k=10, namespace="p",
                                      skip_reinforce=True, rerank=True)
        texts = [r["text"] for r in res["results"]]
        assert (res.get("rerank") or {}).get("fallback") is None
        assert texts[:3] == ["deploy note number 7", "deploy note number 8", "deploy note number 9"]
        assert texts[3:6] == ["deploy note number 6", "deploy note number 5", "deploy note number 4"]
    finally:
        db.close()


# -- Query-aware windows for long records ---------------------------------------

def _is_term(t):
    return t >= 100  # ids below 100 play stopwords / punctuation


def test_a_record_that_fits_is_kept_whole():
    assert rr.choose_windows([500], [[1, 2, 3]], room=5, head=2, is_term=_is_term) == [[1, 2, 3]]


def test_the_window_brings_in_the_answer_past_the_head():
    doc = [1] * 40 + [500] + [2] * 40          # the query term sits at position 40
    (cut,) = rr.choose_windows([500], [doc], room=16, head=4, is_term=_is_term)
    assert len(cut) == 16
    assert cut[:4] == doc[:4], "the head is kept"
    assert 500 in cut, "the matching part is kept"
    assert 500 not in doc[:16], "plain head truncation would have lost it"


def test_no_query_term_past_the_head_is_plain_head_truncation():
    doc = [500] + [1] * 60
    assert rr.choose_windows([500], [doc], room=16, head=4, is_term=_is_term) == [doc[:16]]
    # a query with no content term at all
    doc2 = [1] * 30 + [500] + [1] * 30
    assert rr.choose_windows([3, 4], [doc2], room=16, head=4, is_term=_is_term) == [doc2[:16]]


def test_ties_go_to_the_earliest_window():
    doc = [1] * 20 + [500] + [1] * 20 + [500] + [1] * 20
    (cut,) = rr.choose_windows([500], [doc], room=12, head=2, is_term=_is_term, stride=1)
    # Both matches score the same; the earliest window holding one (start 11
    # covers positions 11..20) wins over the later one at position 41.
    assert cut == doc[:2] + doc[11:21]


def test_a_rare_term_outweighs_a_common_one():
    common, rare = 600, 700
    others = [[common, 1, 1] for _ in range(9)]     # the common term is in every record
    doc = [1] * 30 + [common] + [1] * 30 + [rare] + [1] * 30
    cut = rr.choose_windows([common, rare], others + [doc], room=10, head=2, is_term=_is_term)[-1]
    assert rare in cut and common not in cut
