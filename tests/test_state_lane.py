"""Public and deterministic tests for the opt-in current-state block."""

import json
from types import SimpleNamespace

import pytest

from yantrikdb_mcp import state_lane
from yantrikdb_mcp.embedder import load_engine
from yantrikdb_mcp.tools import recall


class Scores:
    def __init__(self):
        self.calls = []

    def score(self, query, docs):
        self.calls.append((query, docs))
        return [6.0 if "atlas" in query.lower() else -6.0 for _ in docs]


@pytest.fixture
def lane(tmp_path, monkeypatch):
    db = load_engine(str(tmp_path / "synthetic.db"), model_name="bundled")
    try:
        if not hasattr(db, "fact_keys"):
            pytest.skip("needs indexed named facts")
        model = Scores()
        monkeypatch.setenv("YANTRIKDB_STATE_LANE", "on")
        monkeypatch.setattr(state_lane, "encoder", lambda: model)
        ctx = SimpleNamespace(request_context=SimpleNamespace(lifespan_context={"lazy": SimpleNamespace(db=db)}))
        yield db, model, ctx
    finally:
        db.close()


def _put(db, value, key="atlas/owner", **kw):
    return db.record(value, metadata={"fact_key": key}, **kw)


def _ask(ctx, query="Who owns Atlas?", **kw):
    return json.loads(recall(query, ctx=ctx, skip_reinforce=True, **kw))


def test_updated_n_times_and_forgotten(lane):
    db, model, ctx = lane
    rid = _put(db, "Alice")
    for i in range(8):
        successor = _put(db, f"Owner {i}")
        db.link(successor, rid, "supersedes")
        rid = successor
    result = _ask(ctx)
    assert next(iter(result)) == "current_state"
    row, = result["current_state"]
    assert set(row) == {"key", "value", "as_of", "rid"}
    assert (row["key"], row["value"], row["rid"]) == ("atlas/owner", "Owner 7", rid)
    assert row["as_of"].endswith("Z")
    assert model.calls[0][1] == ["atlas owner. Owner 7"]
    assert db.get(rid)["access_count"] == 0
    db.forget(rid)
    assert "current_state" not in _ask(ctx)


def test_independent_of_evidence_and_no_intent_router(lane):
    db, model, ctx = lane
    rid = _put(db, "Nadia")
    for i in range(5):
        db.record(f"Atlas ownership meeting minutes {i}")
    result = _ask(ctx, "Atlas ownership meeting minutes", top_k=1)
    assert rid not in [r["rid"] for r in result["results"]]
    assert result["current_state"][0]["rid"] == rid
    assert "current_state" not in _ask(ctx, "How do I plant tulips?")
    assert len(model.calls) == 2


def test_off_and_no_match_preserve_bytes(lane, monkeypatch):
    db, model, ctx = lane
    _put(db, "Billy")

    def read():
        return recall("Atlas", skip_reinforce=True, ctx=ctx)

    monkeypatch.delenv("YANTRIKDB_STATE_LANE")
    before = read()
    assert "current_state" not in before and not model.calls
    monkeypatch.setenv("YANTRIKDB_STATE_LANE", "off")
    assert read() == before and not model.calls
    monkeypatch.setenv("YANTRIKDB_STATE_LANE", "on")
    out = json.loads(read())
    assert out.pop("current_state")
    assert json.dumps(out) == before
    monkeypatch.setattr(model, "score", lambda q, docs: [state_lane.MIN_LOGIT - .01])
    assert read() == before
    monkeypatch.setattr(state_lane, "encoder", lambda: None)
    assert read() == before


def test_scope_history_and_filters(lane):
    db, _, ctx = lane
    _put(db, "Default")
    _put(db, "Elsewhere", namespace="team", domain="work", source="document")
    assert _ask(ctx)["current_state"][0]["value"] == "Default"
    assert _ask(ctx, namespace="team", domain="work")["current_state"][0]["value"] == "Elsewhere"
    for kw in ({"domain": "general"}, {"source": "user"}, {"memory_type": "semantic"},
               {"since": "1d"}, {"include_superseded": True}):
        assert "current_state" not in _ask(ctx, namespace="team", **kw)


def test_cleared_and_divergent_heads_are_omitted(lane):
    db, model, ctx = lane
    _put(db, "Alex")
    _put(db, "Maya")
    db.record("cleared", metadata={"fact_key": "work/atlas/status", "work": {"cleared": True}})
    assert "current_state" not in _ask(ctx)
    assert not model.calls


@pytest.mark.parametrize("mutation", ["forget", "replace"])
def test_write_during_scoring(lane, monkeypatch, mutation):
    db, model, ctx = lane
    rid = _put(db, "Old")

    def change(query, docs):
        if mutation == "forget":
            db.forget(rid)
        else:
            db.link(_put(db, "New"), rid, "supersedes")
        return [9.0]

    monkeypatch.setattr(model, "score", change)
    assert "current_state" not in _ask(ctx)


def test_top_three_and_bounded_batch(lane, monkeypatch):
    db, model, ctx = lane
    for i in range(12):
        _put(db, f"Value {i}", key=f"atlas/field{i}")
    docs_seen = []

    def scores(query, docs):
        docs_seen.extend(docs)
        return [float("nan"), 4, 5, 0, 6, 1, 9, -3]

    monkeypatch.setattr(model, "score", scores)
    block = _ask(ctx)["current_state"]
    assert len(docs_seen) == state_lane.MAX_PAIRS == 8
    assert [row["value"] for row in block] == [docs_seen[i].split(". ")[1] for i in (6, 4, 2)]
