"""remember(key=...): named facts (engine 0.28, schema v56), behind
YANTRIKDB_MCP_UPDATES=1.

A key is a stable name for a fact that changes ("ct128/engine-version").
Each keyed write replaces the fact's current version, found by name, so a
script that knows the name never needs the old rid. These tests run the
real engine: what they check is what recall and chain_head return
afterwards, and that every refusal writes nothing.
"""
from __future__ import annotations

import json
import os
import tempfile

import pytest

from yantrikdb_mcp._compat import ToolError
from yantrikdb_mcp.tools import _apply_keyed, _plan_keyed, _remember_impl, memory, recall

NS = "keyed"

class _Ctx:
    def __init__(self, db):
        self.request_context = type(
            "R", (), {"lifespan_context": {"lazy": type("L", (), {"db": db})()}}
        )()


@pytest.fixture
def ctx():
    os.environ.setdefault("YANTRIKDB_EMBEDDER", "bundled")
    from yantrikdb_mcp.embedder import load_engine

    db = load_engine(os.path.join(tempfile.mkdtemp(), "key.db"), model_name="bundled")
    if not hasattr(db, "fact_key_heads"):
        pytest.skip("engine predates named facts (fact_key_heads)")
    yield _Ctx(db)
    try:
        db.close()
    except AttributeError:
        pass


def _db(ctx):
    return ctx.request_context.lifespan_context["lazy"].db


def _remember(ctx, text, **kw):
    kw.setdefault("namespace", NS)
    return json.loads(_remember_impl(text=text, ctx=ctx, **kw))


def _count(ctx, namespace=NS):
    return _db(ctx).list_memories(limit=1000, namespace=namespace)["total"]


def _recall_rids(ctx, query):
    res = _db(ctx).recall(query, top_k=10, namespace=NS, skip_reinforce=True)
    items = res if isinstance(res, list) else res.get("results", [])
    return [r["rid"] for r in items]


def _head(ctx, key, namespace=NS):
    return json.loads(memory(action="chain_head", key=key, namespace=namespace, ctx=ctx))


def _refused(ctx, out, before):
    assert "error" in out, out
    assert "Nothing was recorded" in out["error"], out
    assert _count(ctx) == before, "a refused key= call wrote a record"


# ── the mechanism ────────────────────────────────────────────────────


def test_the_first_keyed_write_starts_the_fact(ctx):
    out = _remember(ctx, "CT128 runs engine 0.26.0.", key="CT128/Engine-Version")
    assert out["status"] == "recorded" and out["key"] == "ct128/engine-version"
    assert "supersedes" not in out
    head = _head(ctx, "ct128/engine-version")
    assert head["rid"] == out["rid"] and head["text"] == "CT128 runs engine 0.26.0."
    stored = _db(ctx).get(out["rid"])
    assert stored["metadata"]["fact_key"] == "ct128/engine-version"


def test_a_second_keyed_write_replaces_the_first_without_its_rid(ctx):
    a = _remember(ctx, "CT128 runs engine 0.26.0.", key="ct128/engine-version")["rid"]
    out = _remember(ctx, "CT128 runs engine 0.27.0.", key="ct128/engine-version")
    b = out["rid"]
    assert out["supersedes"] == a
    assert out["replaced_preview"].startswith("CT128 runs engine 0.26.0")
    assert _db(ctx).get(b)["metadata"]["supersedes"] == a
    assert _head(ctx, "ct128/engine-version")["rid"] == b
    rids = _recall_rids(ctx, "which engine version does CT128 run")
    assert b in rids and a not in rids, rids


def test_a_third_write_extends_the_chain_and_history_shows_it(ctx):
    rids = [_remember(ctx, f"Build number is {n}.", key="ci/build")["rid"] for n in (1, 2, 3)]
    assert _head(ctx, "ci/build")["rid"] == rids[2]
    hist = json.loads(memory(action="history", rid=rids[0], ctx=ctx))
    assert [v["rid"] for v in hist["chain"]] == list(reversed(rids))


def test_keys_are_scoped_by_namespace(ctx):
    a = _remember(ctx, "Owner is Alice.", key="team/owner")["rid"]
    b = _remember(ctx, "Owner is Bob.", key="team/owner", namespace="other")["rid"]
    assert _head(ctx, "team/owner")["rid"] == a
    assert _head(ctx, "team/owner", namespace="other")["rid"] == b
    assert "supersedes" not in _db(ctx).get(b)["metadata"]


def test_a_keyed_write_merges_heads_left_by_a_race(ctx):
    db = _db(ctx)
    v1 = _remember(ctx, "Status is red.", key="svc/status")["rid"]
    # Two writers both read v1 as the head; the second one's link loses.
    w1 = db.record("Status is amber.", namespace=NS, metadata={"fact_key": "svc/status"})
    w2 = db.record("Status is green.", namespace=NS, metadata={"fact_key": "svc/status"})
    db.link(w1, v1, "supersedes")
    assert set(db.fact_key_heads("svc/status", NS)) == {w1, w2}
    head = _head(ctx, "svc/status")
    assert head["rid"] == w2 and head["other_current"] == [w1] and "raced" in head["note"]

    out = _remember(ctx, "Status is blue.", key="svc/status")
    assert out["supersedes"] == w2 and out["also_supersedes"] == [w1]
    assert db.fact_key_heads("svc/status", NS) == [out["rid"]]


def test_losing_a_race_after_the_plan_links_to_the_winner(ctx):
    db = _db(ctx)
    a = _remember(ctx, "Region is us-east.", key="deploy/region")["rid"]
    plan = _plan_keyed(db, "deploy/region", NS, None, {}, text="Region is eu-west.")
    assert plan["heads"] == [a]
    rival = _remember(ctx, "Region is ap-south.", key="deploy/region")["rid"]
    mine = db.record("Region is eu-west.", namespace=NS, metadata={"fact_key": "deploy/region"})
    out = _apply_keyed(db, mine, plan)
    assert out["supersedes"] == rival and "link_error" not in out, out
    assert db.fact_key_heads("deploy/region", NS) == [mine]


def test_recall_hits_carry_their_key(ctx):
    _remember(ctx, "The VPN gateway address is 10.0.0.1.", key="net/vpn-gateway")
    out = json.loads(recall(query="what is the VPN gateway address", namespace=NS,
                            top_k=3, skip_reinforce=True, ctx=ctx))
    keyed = [r for r in out["results"] if r.get("key")]
    assert keyed and keyed[0]["key"] == "net/vpn-gateway", out["results"]


def test_an_idempotent_keyed_retry_does_not_double_write(ctx):
    a = _remember(ctx, "Build: 41", key="ci/build-n")["rid"]
    first = _remember(ctx, "Build: 42", key="ci/build-n", idempotency_key="build-42")
    if "error" in first:
        pytest.skip(f"keyed writes unavailable on this embedder: {first['error'][:80]}")
    assert first["supersedes"] == a
    before = _count(ctx)
    again = _remember(ctx, "Build: 42", key="ci/build-n", idempotency_key="build-42")
    assert again["rid"] == first["rid"] and again["status"] == "already_recorded"
    assert _count(ctx) == before
    assert _head(ctx, "ci/build-n")["rid"] == first["rid"]


def test_a_failed_link_is_reported_not_raised(ctx):
    class FailingLink:
        def __init__(self, db):
            self._db = db

        def link(self, *a, **k):
            raise RuntimeError("disk full")

        def __getattr__(self, name):
            return getattr(self._db, name)

    db = _db(ctx)
    a = _remember(ctx, "Fact v1", key="flaky/fact")["rid"]
    out = json.loads(_remember_impl(text="Fact v2", namespace=NS, key="flaky/fact",
                                    ctx=_Ctx(FailingLink(db))))
    assert out["status"] == "recorded" and out["rid"]
    assert "disk full" in out["link_error"]
    assert out["rid"] in out["hint"] and a in out["hint"]


# ── refusals: each one writes nothing ────────────────────────────────


@pytest.mark.parametrize("bad", ["x", "has space", "-lead", "a!b"])
def test_an_invalid_key_is_refused(ctx, bad):
    before = _count(ctx)
    with pytest.raises(ToolError, match="Nothing was recorded"):
        _remember_impl(text="Some fact.", namespace=NS, key=bad, ctx=ctx)
    assert _count(ctx) == before


def test_a_long_note_cannot_be_a_named_fact(ctx):
    before = _count(ctx)
    out = _remember(ctx, "x" * 601, key="long/note")
    _refused(ctx, out, before)
    assert "601 characters" in out["error"]
    assert _remember(ctx, "y" * 600, key="long/note")["status"] == "recorded"


def test_key_and_updates_together_are_refused(ctx):
    a = _remember(ctx, "Some fact.")["rid"]
    before = _count(ctx)
    with pytest.raises(ToolError, match="not both"):
        _remember_impl(text="New.", namespace=NS, key="some/fact", updates=a, ctx=ctx)
    assert _count(ctx) == before


@pytest.mark.parametrize("kw", [{"memories": [{"text": "a"}]}, {"summary": "a long summary"}])
def test_key_is_single_memory_only(ctx, kw):
    before = _count(ctx)
    with pytest.raises(ToolError, match="single memory"):
        _remember_impl(key="some/fact", namespace=NS, ctx=ctx, **kw)
    assert _count(ctx) == before


@pytest.mark.parametrize("field", ["key", "updates"])
def test_a_batch_item_cannot_carry_key_or_updates(ctx, field):
    # Batch items used to drop these silently: the write was reported as
    # recorded, the fact was not named, and the old version stayed live.
    old = _remember(ctx, "Some fact, first version.")["rid"]
    value = "some/fact" if field == "key" else old
    before = _count(ctx)
    items = [{"text": "A plain fact."}, {"text": "Some fact, second version.", field: value}]
    with pytest.raises(ToolError, match=rf"memories\[1\]\.{field} is not supported in a batch"):
        _remember_impl(memories=items, namespace=NS, ctx=ctx)
    assert _count(ctx) == before, "the valid first item was written before the refusal"
    assert "error" in _head(ctx, "some/fact")


def test_a_batch_without_key_or_updates_still_records(ctx):
    before = _count(ctx)
    out = json.loads(_remember_impl(
        memories=[{"text": "First plain fact."}, {"text": "Second plain fact.", "key": None}],
        namespace=NS, ctx=ctx))
    assert out["count"] == 2, out
    assert _count(ctx) == before + 2


def test_a_disagreeing_metadata_key_is_refused(ctx):
    before = _count(ctx)
    with pytest.raises(ToolError, match="disagree"):
        _remember_impl(text="Fact.", namespace=NS, key="a/b",
                       metadata={"fact_key": "c/d"}, ctx=ctx)
    assert _count(ctx) == before


def test_an_older_created_at_is_refused(ctx):
    _remember(ctx, "Price is 10.", key="item/price")
    before = _count(ctx)
    out = _remember(ctx, "Price is 9.", key="item/price", created_at="2020-01-01")
    _refused(ctx, out, before)
    assert "earlier than the current version" in out["error"]


def test_an_older_event_time_is_refused(ctx):
    _remember(ctx, "Price is 10.", key="item/cost", event_time="2026-06-01")
    before = _count(ctx)
    out = _remember(ctx, "Price is 9.", key="item/cost", event_time="2026-01-01")
    _refused(ctx, out, before)
    assert "event_time" in out["error"]


def test_the_legacy_read_policy_is_refused(ctx):
    _db(ctx).set_status_read_policy(False)
    before = _count(ctx)
    out = _remember(ctx, "Some fact.", key="some/fact")
    _refused(ctx, out, before)
    assert "legacy read policy" in out["error"]


def test_an_engine_without_named_facts_is_refused(ctx):
    class OldEngine:
        def __init__(self, db):
            self._db = db

        def __getattr__(self, name):
            if name == "fact_key_heads":
                raise AttributeError(name)
            return getattr(self._db, name)

    before = _count(ctx)
    out = json.loads(_remember_impl(text="Fact.", namespace=NS, key="a/b",
                                    ctx=_Ctx(OldEngine(_db(ctx)))))
    _refused(ctx, out, before)
    assert out["required_engine"] == "0.28.0"
    head = json.loads(memory(action="chain_head", key="a/b", namespace=NS,
                             ctx=_Ctx(OldEngine(_db(ctx)))))
    assert head["required_engine"] == "0.28.0"


# ── chain_head by key ────────────────────────────────────────────────


def test_chain_head_for_an_unknown_key_says_so(ctx):
    out = _head(ctx, "never/written")
    assert "no current memory is named" in out["error"]


def test_chain_head_for_an_invalid_key_raises(ctx):
    with pytest.raises(ToolError):
        memory(action="chain_head", key="x", ctx=ctx)


def test_chain_head_by_key_defaults_to_the_default_namespace(ctx):
    rid = _remember(ctx, "Default-namespace fact.", key="dflt/fact", namespace="default")["rid"]
    out = json.loads(memory(action="chain_head", key="dflt/fact", ctx=ctx))
    assert out["rid"] == rid and out["namespace"] == "default"


def test_chain_head_without_key_or_namespace_still_raises(ctx):
    with pytest.raises(ToolError, match="namespace"):
        memory(action="chain_head", ctx=ctx)
