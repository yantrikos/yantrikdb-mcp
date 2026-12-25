"""Engine 0.31: forgetting erases, and merging happens only on request.

The same server must stay correct on older engines, where the maintenance
cycle's think() always merges and forget() has no `erase` switch.
"""
from __future__ import annotations

import inspect
import json

import pytest

from yantrikdb_mcp import tools


class _Ctx:
    def __init__(self, db):
        self.request_context = type("R", (), {"lifespan_context": {"lazy": type("L", (), {"db": db})()}})()


class NewEngine:
    def __init__(self):
        self.calls = []

    def run_maintenance_cycle(self, run_think=True, burn_down_conflicts=True,
                              prune_triggers=True, max_pending_triggers=64,
                              recalibrate_importance=True, backfill_entities=True,
                              auto_relate=True, max_auto_relate_edges=500,
                              split_oversized=False, split_min_chars=1500,
                              repair_artifacts=False, dry_run=False,
                              run_consolidation=False):
        self.calls.append((run_think, run_consolidation))
        return "{}"

    def forget(self, rid, erase=True):
        self.calls.append((rid, erase))
        return True


class OldEngine:
    def __init__(self):
        self.calls = []

    def run_maintenance_cycle(self, run_think=True, burn_down_conflicts=True,
                              prune_triggers=True, max_pending_triggers=64,
                              recalibrate_importance=True, backfill_entities=True,
                              auto_relate=True, max_auto_relate_edges=500,
                              split_oversized=False, split_min_chars=1500,
                              repair_artifacts=False, dry_run=False):
        self.calls.append(run_think)
        return "{}"

    def forget(self, rid):
        self.calls.append(rid)
        return True


def _cycle(db, **kw):
    tools.think(maintenance_cycle=True, dry_run=False, ctx=_Ctx(db), **kw)
    return db.calls


def test_merging_is_off_by_default():
    assert inspect.signature(tools.think).parameters["run_consolidation"].default is False


def test_the_cycle_still_scans_for_conflicts_without_merging():
    assert _cycle(NewEngine()) == [(True, False)]


def test_the_cycle_merges_when_asked():
    assert _cycle(NewEngine(), run_consolidation=True) == [(True, True)]


def test_on_an_older_engine_the_cycle_leaves_think_out_rather_than_merge():
    assert _cycle(OldEngine()) == [False]
    assert _cycle(OldEngine(), run_consolidation=True) == [True]


def test_forget_erases():
    db = NewEngine()
    tools.forget(rid="a", ctx=_Ctx(db))
    assert db.calls == [("a", True)]


def test_a_replaced_record_keeps_its_text_where_the_engine_can():
    new, old = NewEngine(), OldEngine()
    assert tools._forget_keep_text(new, "a") and tools._forget_keep_text(old, "a")
    assert new.calls == [("a", False)]
    assert old.calls == ["a"]


# ── Against the installed engine ─────────────────────────────────────


@pytest.fixture
def db():
    import yantrikdb

    engine = yantrikdb.YantrikDB.with_default(":memory:")
    for i in range(12):
        engine.record(f"Alice Moreau met Bob Tanner at the harbour, visit {i}",
                      memory_type="episodic")
    yield engine
    engine.close()


def test_default_think_and_cycle_merge_nothing(db):
    out = json.loads(tools.think(ctx=_Ctx(db)))
    assert out["consolidation_count"] == 0
    tools.think(maintenance_cycle=True, dry_run=False, ctx=_Ctx(db))
    assert db.stats()["consolidated_memories"] == 0


def test_think_merges_on_request(db):
    out = json.loads(tools.think(run_consolidation=True, ctx=_Ctx(db)))
    assert out["consolidation_count"] > 0
    assert db.stats()["consolidated_memories"] > 0


def test_replacing_a_skill_keeps_the_old_version(db, monkeypatch):
    if "erase" not in inspect.signature(db.forget).parameters:
        pytest.skip("engine before 0.31: forget never erases")
    rid = db.record("the old skill body")
    assert tools._forget_keep_text(db, rid)
    assert db.get(rid)["text"] == "the old skill body"
    gone = db.record("a password that must go")
    tools.forget(rid=gone, ctx=_Ctx(db))
    assert (db.get(gone) or {}).get("text", "") == ""
