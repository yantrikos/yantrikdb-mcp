"""remember(updates=<rid>): "the world changed" as a new record plus a
`supersedes` link (behind YANTRIKDB_MCP_UPDATES=1).

The store this exists for held 9,545 records and 0 supersedes links, so every
version of every fact stayed live and recall returned stale readings. These
tests run the real engine: what they check is what recall does afterwards,
and that every refusal writes nothing.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time

import pytest

from yantrikdb_mcp._compat import ToolError
from yantrikdb_mcp import tools
from yantrikdb_mcp.tools import _apply_succession, _plan_succession, _remember_impl, graph, memory

NS = "upd"


class _Ctx:
    def __init__(self, db):
        self.request_context = type(
            "R", (), {"lifespan_context": {"lazy": type("L", (), {"db": db})()}}
        )()


@pytest.fixture
def ctx():
    os.environ.setdefault("YANTRIKDB_EMBEDDER", "bundled")
    from yantrikdb_mcp.embedder import load_engine

    db = load_engine(os.path.join(tempfile.mkdtemp(), "upd.db"), model_name="bundled")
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
    # list_memories returns {"memories": [...], "total": n, ...}; counting the
    # dict itself would be a constant and make every "wrote nothing" check pass.
    return _db(ctx).list_memories(limit=1000, namespace=namespace)["total"]


def _recall_rids(ctx, query, **kw):
    res = _db(ctx).recall(query, top_k=10, namespace=NS, skip_reinforce=True, **kw)
    items = res if isinstance(res, list) else res.get("results", [])
    return [r["rid"] for r in items]


def _refused(ctx, out, before):
    assert "error" in out, out
    assert "Nothing was recorded" in out["error"], out
    assert _count(ctx) == before, "a refused updates= call wrote a record"


# ── the mechanism ────────────────────────────────────────────────────


def test_the_new_version_hides_the_old_one_from_recall(ctx):
    a = _remember(ctx, "The deploy window is Tuesday 14:00 UTC.")["rid"]
    out = _remember(ctx, "The deploy window is Thursday 09:00 UTC.", updates=a)
    b = out["rid"]
    assert out["supersedes"] == a
    assert out["replaced_preview"].startswith("The deploy window is Tuesday")
    rids = _recall_rids(ctx, "when is the deploy window")
    assert b in rids and a not in rids, rids
    # History keeps the old version.
    assert a in _recall_rids(ctx, "when is the deploy window", include_superseded=True)


def test_a_stale_rid_resolves_to_the_current_version(ctx):
    a = _remember(ctx, "Reddit read path: blocked.")["rid"]
    b = _remember(ctx, "Reddit read path: open.", updates=a)["rid"]
    out = _remember(ctx, "Reddit read path: blocked again.", updates=a)
    assert out["supersedes"] == b
    assert out["resolved_from"] == a
    rids = _recall_rids(ctx, "reddit read path")
    assert out["rid"] in rids and a not in rids and b not in rids, rids


def test_the_resolved_head_is_stamped_in_metadata(ctx):
    a = _remember(ctx, "Engine on CT128: 0.26.0.")["rid"]
    b = _remember(ctx, "Engine on CT128: 0.27.0.", updates=a)["rid"]
    assert _db(ctx).get(b)["metadata"].get("supersedes") == a


def test_a_long_multi_topic_target_is_advanced_not_hidden(ctx):
    note = "Session notes. " + ("The deploy window is Tuesday; the release is Friday. " * 14)
    assert len(note) > tools._FACT_MAX_CHARS
    a = _remember(ctx, note)["rid"]
    out = _remember(ctx, "The deploy window is Thursday.", updates=a)
    assert out.get("advances") == a and "supersedes" not in out
    assert "stays visible" in out["warning"]
    assert a in _recall_rids(ctx, "deploy window release")


def test_a_long_record_already_in_a_chain_is_superseded(ctx):
    # Length marks a multi-topic note only for a record nobody has versioned:
    # a long record that is itself a version of a fact is that fact.
    long_version = "Runbook for deploys, current version. " + ("step; " * 120)
    assert len(long_version) > tools._FACT_MAX_CHARS
    a = _remember(ctx, "Runbook for deploys, first version.")["rid"]
    b = _remember(ctx, long_version, updates=a)["rid"]
    out = _remember(ctx, "Runbook for deploys, third version.", updates=b)
    assert out.get("supersedes") == b and "advances" not in out
    assert b not in _recall_rids(ctx, "runbook for deploys")


def test_a_short_target_at_the_threshold_is_superseded(ctx):
    a = _remember(ctx, "x" * tools._FACT_MAX_CHARS)["rid"]
    out = _remember(ctx, "y", updates=a)
    assert out.get("supersedes") == a


def test_undo_restores_the_old_version(ctx):
    a = _remember(ctx, "The on-call is Alice.")["rid"]
    b = _remember(ctx, "The on-call is Bob.", updates=a)["rid"]
    assert a not in _recall_rids(ctx, "who is on call")
    graph(action="record_unlink", source_rid=b, target_rid=a, link_type="supersedes", ctx=ctx)
    assert a in _recall_rids(ctx, "who is on call")


def test_history_returns_the_version_chain_newest_first(ctx):
    a = _remember(ctx, "Plan: v1")["rid"]
    b = _remember(ctx, "Plan: v2", updates=a)["rid"]
    c = _remember(ctx, "Plan: v3", updates=b)["rid"]
    for rid in (a, b, c):
        chain = json.loads(memory(action="history", rid=rid, ctx=ctx))["chain"]
        assert [v["rid"] for v in chain] == [c, b, a]
        assert [v["current"] for v in chain] == [True, False, False]
        assert chain[0]["first_line"] == "Plan: v3"


def test_history_of_a_record_in_no_chain_has_no_chain(ctx):
    a = _remember(ctx, "A standalone fact.")["rid"]
    assert "chain" not in json.loads(memory(action="history", rid=a, ctx=ctx))


# ── refusals write nothing ───────────────────────────────────────────


def test_unknown_target_is_refused(ctx):
    before = _count(ctx)
    _refused(ctx, _remember(ctx, "new", updates="01a00000-0000-7000-8000-000000000000"), before)


def test_a_target_in_another_namespace_is_refused(ctx):
    a = _remember(ctx, "Fact in another namespace.", namespace="other")["rid"]
    before = _count(ctx)
    out = _remember(ctx, "Its new version.", updates=a)
    _refused(ctx, out, before)
    assert "'other'" in out["error"]


def test_an_older_created_at_is_refused(ctx):
    a = _remember(ctx, "Count: 5")["rid"]
    before = _count(ctx)
    _refused(ctx, _remember(ctx, "Count: 4", updates=a, created_at="30d"), before)


def test_a_newer_created_at_is_accepted(ctx):
    a = _remember(ctx, "Count: 5", created_at="30d")["rid"]
    out = _remember(ctx, "Count: 6", updates=a, created_at="1d")
    assert out.get("supersedes") == a


def test_an_older_event_time_is_refused(ctx):
    now = time.time()
    a = _remember(ctx, "Price: 10", event_time=str(now))["rid"]
    before = _count(ctx)
    _refused(ctx, _remember(ctx, "Price: 9", updates=a, event_time=str(now - 86400)), before)


def test_a_forgotten_target_is_refused(ctx):
    a = _remember(ctx, "Temporary fact.")["rid"]
    _db(ctx).forget(a)
    before = _count(ctx)
    out = _remember(ctx, "Its new version.", updates=a)
    _refused(ctx, out, before)
    assert "tombstoned" in out["error"]


def test_the_legacy_read_policy_is_refused(ctx):
    a = _remember(ctx, "Some fact.")["rid"]
    _db(ctx).set_status_read_policy(False)
    before = _count(ctx)
    out = _remember(ctx, "Its new version.", updates=a)
    _refused(ctx, out, before)
    assert "legacy read policy" in out["error"]


def test_a_backend_without_links_is_refused(ctx):
    class NoLinks:
        def __init__(self, db):
            self._db = db

        def __getattr__(self, name):
            if name == "linked_records":
                raise AttributeError(name)
            return getattr(self._db, name)

    db = _db(ctx)
    a = _remember(ctx, "Some fact.")["rid"]
    before = _count(ctx)
    out = json.loads(_remember_impl(text="new", namespace=NS, updates=a, ctx=_Ctx(NoLinks(db))))
    _refused(ctx, out, before)
    assert "linked_records" in out["error"]


@pytest.mark.parametrize("kw", [{"memories": [{"text": "a"}]}, {"summary": "a long summary"}])
def test_updates_is_single_memory_only(ctx, kw):
    a = _remember(ctx, "Some fact.")["rid"]
    before = _count(ctx)
    with pytest.raises(ToolError, match="single memory"):
        _remember_impl(updates=a, namespace=NS, ctx=ctx, **kw)
    assert _count(ctx) == before


def test_a_forked_chain_is_refused(ctx):
    db = _db(ctx)
    a = _remember(ctx, "Status: red")["rid"]
    b = _remember(ctx, "Status: amber")["rid"]
    c = _remember(ctx, "Status: green")["rid"]
    db.link(b, a, "supersedes")
    try:
        db.link(c, a, "supersedes")
    except Exception:
        pytest.skip("the engine's gate prevents a fork, so there is nothing to refuse")
    before = _count(ctx)
    _refused(ctx, _remember(ctx, "Status: blue", updates=a), before)


# ── after the write ──────────────────────────────────────────────────


def test_losing_a_race_follows_the_chain_once_more(ctx):
    db = _db(ctx)
    a = _remember(ctx, "Owner: Alice")["rid"]
    plan = _plan_succession(db, a, NS, None, {})
    assert plan["head"] == a
    # Another writer replaces a between our plan and our link.
    rival = _remember(ctx, "Owner: Bob", updates=a)["rid"]
    mine = db.record("Owner: Carol", namespace=NS)
    out = _apply_succession(db, mine, plan)
    assert out["supersedes"] == rival and out["resolved_from_race"] == a
    rids = _recall_rids(ctx, "who is the owner")
    assert mine in rids and a not in rids and rival not in rids, rids


def test_a_failed_link_is_reported_with_the_new_rid_not_raised(ctx):
    class FailingLink:
        def __init__(self, db):
            self._db = db

        def link(self, *a, **k):
            raise RuntimeError("disk full")

        def __getattr__(self, name):
            return getattr(self._db, name)

    db = _db(ctx)
    a = _remember(ctx, "Fact v1")["rid"]
    out = json.loads(_remember_impl(text="Fact v2", namespace=NS, updates=a,
                                    ctx=_Ctx(FailingLink(db))))
    assert out["status"] == "recorded" and out["rid"]
    assert "disk full" in out["link_error"]
    assert out["rid"] in out["hint"] and a in out["hint"]


def test_an_idempotent_retry_does_not_double_write_or_fail(ctx):
    a = _remember(ctx, "Build: 41")["rid"]
    first = _remember(ctx, "Build: 42", updates=a, idempotency_key="build-42")
    if "error" in first:
        pytest.skip(f"keyed writes unavailable on this embedder: {first['error'][:80]}")
    before = _count(ctx)
    again = _remember(ctx, "Build: 42", updates=a, idempotency_key="build-42")
    assert again["rid"] == first["rid"]
    assert again["status"] == "already_recorded" and again["supersedes"] == a
    assert _count(ctx) == before


# ── the flag ─────────────────────────────────────────────────────────


def _initialize_and_list(tmp_path, flag: bool):
    env = {**os.environ, "YANTRIKDB_DB_PATH": str(tmp_path / "flag.db"),
           "YANTRIKDB_EMBEDDER": "bundled", "PYTHONIOENCODING": "utf-8"}
    env.pop("YANTRIKDB_TOOL_PROFILE", None)
    env.pop("YANTRIKDB_MCP_UPDATES", None)
    if flag:
        env["YANTRIKDB_MCP_UPDATES"] = "1"
    p = subprocess.Popen([sys.executable, "-m", "yantrikdb_mcp"], stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)

    def rpc(method, params, mid):
        p.stdin.write((json.dumps({"jsonrpc": "2.0", "id": mid, "method": method,
                                   "params": params}) + "\n").encode())
        p.stdin.flush()
        while True:
            line = p.stdout.readline()
            if not line:
                raise RuntimeError(p.stderr.read().decode("utf-8", "replace"))
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            if msg.get("id") == mid:
                return msg

    try:
        init = rpc("initialize", {"protocolVersion": "2024-11-05", "capabilities": {},
                                  "clientInfo": {"name": "t", "version": "0"}}, 1)
        p.stdin.write(b'{"jsonrpc":"2.0","method":"notifications/initialized"}\n')
        p.stdin.flush()
        tools_list = rpc("tools/list", {}, 2)["result"]["tools"]
        return init["result"].get("instructions", ""), tools_list
    finally:
        p.stdin.close()
        try:
            p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            p.kill()


def _remember_props(tools_list):
    (rem,) = [t for t in tools_list if t["name"] == "remember"]
    return rem["inputSchema"]["properties"], rem.get("description", "")


def test_flag_off_leaves_the_schema_and_instructions_as_they_were(tmp_path):
    instructions, tools_list = _initialize_and_list(tmp_path, flag=False)
    props, desc = _remember_props(tools_list)
    assert "updates" not in props and "updates:" not in desc
    # "\n        key:" — the Args entry, not idempotency_key's line.
    assert "key" not in props and "\n        key:" not in desc
    assert "A previously-stored fact changed" in instructions
    assert "updates=" not in instructions


def test_flag_on_adds_updates_and_says_when_to_use_it(tmp_path):
    instructions, tools_list = _initialize_and_list(tmp_path, flag=True)
    props, desc = _remember_props(tools_list)
    assert "updates" in props and "updates:" in desc
    assert "key" in props and "\n        key:" in desc
    assert 'key="ct128/engine-version"' in instructions
    assert "The world CHANGED" in instructions and "updates=" in instructions
    assert "WRONG" in instructions and "A previously-stored fact changed" not in instructions
