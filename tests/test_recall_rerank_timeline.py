"""The engine's timeline rule, as the recall tool reports it.

A reranked query that asks for the current state ("now", "latest", ...)
gets its head newest first in the engine; the tool's `rerank` block then
carries `timeline: {trigger, window, moved}`. The block builder is tested
on recorded shapes (both the report path and the row-stamp path), and end
to end when the installed engine has the rule.
"""
from __future__ import annotations

import json
import os
import tempfile
import time

import pytest

from yantrikdb_mcp.tools import _rerank_block, recall

# The engine's stamp, verbatim (yantrikdb engine/rerank.rs, apply_timeline).
STAMP = ('timeline: the query asks for the current state ("now"), so the top 5 are '
         "newest first (reranked position 3)")


def test_the_report_path_carries_the_timeline():
    report = {"model": "fake", "applied": True, "pool": 50, "ms": 12.34,
              "fallback": None, "hits": [],
              "timeline": {"trigger": "now", "window": 5, "moved": 2}}
    block = _rerank_block({"rerank": report}, True, True)
    assert block["timeline"] == {"trigger": "now", "window": 5, "moved": 2}


def test_the_report_path_omits_a_rule_that_did_not_fire():
    for timeline in (None, {}):
        report = {"model": "fake", "applied": True, "pool": 50, "ms": 1.0,
                  "fallback": None, "hits": [], "timeline": timeline}
        assert "timeline" not in _rerank_block({"rerank": report}, True, True)
    # An engine from before the rule has no key at all.
    report = {"model": "fake", "applied": True, "pool": 50, "ms": 1.0, "hits": []}
    assert "timeline" not in _rerank_block({"rerank": report}, True, True)


def test_the_row_path_reads_the_stamps():
    rows = [
        {"why_retrieved": ["reranked by fake (engine rank 3, rerank score 1.000)", STAMP]},
        {"why_retrieved": ["reranked by fake (engine rank 1, rerank score 2.000)", STAMP]},
        {"why_retrieved": ["reranked by fake (engine rank 2, rerank score 0.500)"]},
    ]
    block = _rerank_block({"results": rows}, True, True)
    assert block == {"applied": True, "model": "fake",
                     "timeline": {"trigger": "now", "window": 5, "moved": 2}}
    # No stamp, no timeline.
    block = _rerank_block({"results": rows[2:]}, True, True)
    assert "timeline" not in block


@pytest.fixture()
def dated_db():
    os.environ.setdefault("YANTRIKDB_EMBEDDER", "bundled")
    from yantrikdb_mcp.embedder import load_engine

    d = load_engine(os.path.join(tempfile.mkdtemp(), "tl.db"), model_name="bundled")
    if not hasattr(d, "set_reranker"):
        d.close()
        pytest.skip("this yantrikdb predates set_reranker")
    now = time.time()
    for i, t in enumerate(TEXTS):
        d.record(t, namespace="t", created_at=now - (len(TEXTS) - i) * 10 * 86_400.0)
    yield d
    d.close()


TEXTS = ("the deploy model is alpha", "the deploy model is beta",
         "the deploy model is gamma", "the deploy model is delta")


class ByListOrder:
    """Prefers the oldest record, so the head is oldest first."""

    name = "by-list-order"

    def score(self, query, docs):
        return [10.0 - TEXTS.index(d) if d in TEXTS else -10.0 for d in docs]


def test_a_now_query_reports_the_timeline_end_to_end(dated_db):
    dated_db.set_reranker(ByListOrder())
    probe = dated_db.recall_with_response(query="x", namespace="t", top_k=1,
                                          rerank=True, skip_reinforce=True)
    if "timeline" not in probe["rerank"]:
        pytest.skip("this yantrikdb predates the timeline rule")
    out = json.loads(recall(query="which deploy model do we use now", namespace="t",
                            top_k=4, ctx=_Ctx(dated_db)))
    assert [r["text"] for r in out["results"]] == list(reversed(TEXTS))
    assert out["rerank"]["timeline"] == {"trigger": "now", "window": 4, "moved": 4}
    # Without a trigger word the block has no timeline.
    out = json.loads(recall(query="which deploy model do we use", namespace="t",
                            top_k=4, ctx=_Ctx(dated_db)))
    assert "timeline" not in out["rerank"]


class _Ctx:
    def __init__(self, db):
        self.request_context = type(
            "R", (), {"lifespan_context": {"lazy": type("L", (), {"db": db})()}}
        )()
