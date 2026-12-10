"""recall(skip_reinforce=True): read without counting the hits as accessed.

Recall bumps every hit's access_count and last_access, and ranking reads
both. An automated reader (a prompt hook that recalls on every turn, an
audit, an evaluation) would otherwise make whatever it returns rank higher
next time, so its own reads would feed back into what it reads.
"""
from __future__ import annotations

import json
import os
import tempfile

import pytest

from yantrikdb_mcp._compat import ToolError
from yantrikdb_mcp.tools import recall

NS = "sr"


class _Ctx:
    def __init__(self, db):
        self.request_context = type(
            "R", (), {"lifespan_context": {"lazy": type("L", (), {"db": db})()}}
        )()


@pytest.fixture
def db():
    os.environ.setdefault("YANTRIKDB_EMBEDDER", "bundled")
    from yantrikdb_mcp.embedder import load_engine

    d = load_engine(os.path.join(tempfile.mkdtemp(), "sr.db"), model_name="bundled")
    yield d
    try:
        d.close()
    except AttributeError:
        pass


def _seed(db):
    return [db.record(t, namespace=NS) for t in (
        "The deploy window is Tuesday 14:00 UTC.",
        "Deploys need a second reviewer.",
        "The office plants are watered on Mondays.",
    )]


def _counts(db, rids):
    return {r: (db.get(r)["access_count"], db.get(r)["last_access"]) for r in rids}


def _rids(out):
    return [h["rid"] for h in json.loads(out)["results"]]


def test_default_recall_counts_hits_as_accessed(db):
    rids = _seed(db)
    before = _counts(db, rids)
    hits = _rids(recall(query="when is the deploy window", namespace=NS, ctx=_Ctx(db)))
    after = _counts(db, rids)
    assert hits and any(after[r][0] > before[r][0] for r in hits), "baseline: recall should reinforce"


@pytest.mark.parametrize("extra", [
    {},                               # recall_with_response path
    {"include_superseded": True},     # row-level path
    {"order": "recency"},             # row-level path via order
])
def test_skip_reinforce_leaves_access_counts_alone(db, extra):
    rids = _seed(db)
    before = _counts(db, rids)
    out = recall(query="when is the deploy window", namespace=NS, skip_reinforce=True,
                 ctx=_Ctx(db), **extra)
    assert _rids(out), out
    assert _counts(db, rids) == before


def test_skip_reinforce_returns_the_same_hits(db):
    _seed(db)
    quiet = _rids(recall(query="deploy rules", namespace=NS, skip_reinforce=True, ctx=_Ctx(db)))
    normal = _rids(recall(query="deploy rules", namespace=NS, ctx=_Ctx(db)))
    assert quiet == normal


def test_skip_reinforce_with_refine_is_refused(db):
    _seed(db)
    with pytest.raises(ToolError, match="refine"):
        recall(query="deploy", refine_from="deploy window", namespace=NS,
               skip_reinforce=True, ctx=_Ctx(db))


def test_a_backend_that_cannot_skip_is_refused_not_ignored(db):
    rids = _seed(db)

    class NoSkip:
        """A backend whose recall has no skip_reinforce, like the HTTP one."""

        def __init__(self, inner):
            self._inner = inner

        def recall_with_response(self, *, query, top_k=10, memory_type=None,
                                 include_consolidated=False, expand_entities=True,
                                 namespace=None, domain=None, source=None, time_window=None):
            return self._inner.recall_with_response(query=query, top_k=top_k, namespace=namespace)

        def recall(self, *, query, top_k=10, **kw):
            return self._inner.recall(query=query, top_k=top_k)

        def __getattr__(self, name):
            return getattr(self._inner, name)

    before = _counts(db, rids)
    out = json.loads(recall(query="deploy window", namespace=NS, skip_reinforce=True,
                            ctx=_Ctx(NoSkip(db))))
    assert "skip_reinforce needs the embedded engine" in out["error"]
    assert _counts(db, rids) == before


def test_the_http_backend_is_refused():
    from yantrikdb_mcp.http_backend import HttpBackend

    hb = object.__new__(HttpBackend)   # no network: the guard reads signatures only
    out = json.loads(recall(query="anything", skip_reinforce=True, ctx=_Ctx(hb)))
    assert "skip_reinforce needs the embedded engine" in out["error"]
