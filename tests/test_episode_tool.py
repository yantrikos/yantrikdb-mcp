"""Exercise the opt-in MCP recall modes without network or model downloads."""

import json
from types import SimpleNamespace

import pytest

from yantrikdb_mcp import tools
from yantrikdb_mcp._compat import ToolError
from yantrikdb_mcp.http_backend import HttpBackend


def recall(db, **overrides):
    ctx = SimpleNamespace(request_context=SimpleNamespace(
        lifespan_context={"lazy": SimpleNamespace(db=db)},
    ))
    params = dict(query="Which exhibit did Maya book?", namespace="team",
                  episode="session", ctx=ctx)
    return json.loads(tools.recall(**{**params, **overrides}))


@pytest.mark.parametrize("invalid", [
    {"episode": None, "episode_tokens": 50}, {"episode_tokens": 0},
    {"namespace": None}, {"episode": "auto"}, {"include_superseded": True},
    {"refine_from": "original"}, {"include_consolidated": True}, {"order": "recency"},
    {"min_score_ratio": .9}, {"top_k": 0}, {"since": "nan"},
])
def test_invalid_options_never_dispatch(invalid):
    with pytest.raises(ToolError):
        recall(object(), **invalid)


@pytest.fixture
def encoding(monkeypatch):
    pytest.importorskip("yantrikdb.episode")
    pytest.importorskip("nltk")
    tiktoken = pytest.importorskip("tiktoken")
    monkeypatch.setattr(tiktoken, "get_encoding", lambda _: SimpleNamespace(encode_ordinary=list))


def test_embedded_episode_respects_time_and_projection(encoding):
    from yantrikdb import YantrikDB

    db = YantrikDB.with_default(":memory:")
    try:
        for i, (ns, stamp) in enumerate([("team", 1000.), ("other", 1000.), ("team", 2000.)]):
            db.record("Maya: I chose the exhibit.", namespace=ns, created_at=stamp,
                      metadata={"speaker": "Maya", "turn_index": i, "session_id": "S", "hidden": 1})
        out = recall(db, since="999", until="1001")
        assert out["episode"] == "session" and out["count"] == 1
        assert out["results"][0]["speaker"] == "Maya"
        assert out["results"][0]["turn_index"] == 0
        assert out["results"][0]["created_at_unix"] == 1000
        assert "hidden" not in json.dumps(out)
        assert "confidence" not in out
        limited = recall(db, since="999", until="1001", episode_tokens=4)
        assert limited["results"] == [] and limited["episode_tokens"] == 4
    finally:
        db.close()


def test_exact_episode_timestamp_round_trips_fractional_hit(encoding):
    from yantrikdb import YantrikDB

    db = YantrikDB.with_default(":memory:")
    try:
        for stamp in (1000., 1000.125, 1000.25):
            db.record(f"Maya: I booked the exhibit at {stamp}.", namespace="team",
                      created_at=stamp, metadata={"speaker": "Maya"})
        first = recall(db, since="999", until="1001")
        stamp = next(r["created_at_unix"] for r in first["results"] if r["created_at_unix"] == 1000.125)
        out = recall(db, since=str(stamp), until=str(stamp))
        assert [r["created_at_unix"] for r in out["results"]] == [stamp]
        assert out["time_window"]["exact_unix"] == stamp
    finally:
        db.close()


def test_exact_http_timestamp_uses_one_search(encoding, monkeypatch):
    db = HttpBackend(["http://unused.invalid"], "")
    calls = []

    def post(path, body):
        calls.append(body["time_window"])
        return {"episode_version": 1, "results": [dict(row(i), created_at=1000.125) for i in range(40)]}

    monkeypatch.setattr(db, "_post", post)
    out = recall(db, since="1970-01-01T00:16:40.125Z", until="1000.125")
    assert calls == [(1000.125, 1000.125)]
    assert out["time_window"]["exact_unix"] == 1000.125


@pytest.mark.parametrize("mode,start,end", [(None, "1000", "1000"), ("session", "1001", "1000")])
def test_reject_reversed_or_non_episode_empty_window(mode, start, end):
    with pytest.raises(ToolError, match="empty time window"):
        recall(object(), episode=mode, since=start, until=end)


def row(i):
    return dict(rid=str(i), text="Rin: Miscellaneous inventory shelf count", memory_type="episodic",
                namespace="team", source="user", domain="art", current_status="active",
                created_at=1000. if i == 0 else 2000.,
                metadata=dict(speaker="Rin", session_id="log", turn_index=i))


@pytest.mark.parametrize("with_note", [False, True])
def test_http_episode_uses_only_the_candidate_route(encoding, monkeypatch, with_note):
    db = HttpBackend(["http://unused.invalid"], "")
    calls = []

    def post(path, body):
        calls.append(body)
        assert path == "/v1/recall/episode-candidates"
        assert body["source"] == "user" and body["domain"] == "art"
        assert body["namespace"] == "team" and body["memory_type"] == "episodic"
        rows = []
        if len(calls) == 1:
            rows = [row(i) for i in range(40)]
            rows[0].update(text="Rin: Which exhibit?", metadata=dict(
                speaker="Rin", session_id="trip", turn_index=0))
            if with_note:
                # A dated note with a session position has no speaker, so it
                # must stay visible without consuming either timestamp search.
                rows[7]["metadata"] = {}
                rows[1].update(created_at=1500., metadata=dict(session_id="notes", turn_index=0))
                rows[0], rows[1] = rows[1], rows[0]
        elif len(calls) == 2:
            rows = [dict(row(40), text="Maya: Hall C.", created_at=1000., metadata=dict(
                speaker="Maya", session_id="trip", turn_index=1, hidden="omit"))]
        return {"episode_version": 1, "results": rows}

    monkeypatch.setattr(db, "_post", post)
    out = recall(db, since="999", until="2001", domain="art", source="user", memory_type="episodic")
    assert [c["time_window"] for c in calls] == [(999., 2001.), (1000., 1000.), (2000., 2000.)]
    assert out["count"] == 8
    if with_note:
        assert out["results"][0]["rid"] == "1"
        assert out["results"][7]["rid"] == "7"
        assert "speaker" not in out["results"][7]
    assert any(item["text"] == "Maya: Hall C." for item in out["results"])
    assert "hidden" not in json.dumps(out)


@pytest.mark.parametrize("reply", [
    {}, {"results": []}, {"episode_version": 1, "results": [dict(row(1), namespace="other")]},
    {"episode_version": 1, "results": [dict(row(1), current_status="superseded")]},
    {"episode_version": 1, "results": [dict(row(1), created_at=5000.)]},
])
def test_reject_unsupported_or_out_of_scope_response(reply, encoding, monkeypatch):
    db = HttpBackend(["http://unused.invalid"], "")
    monkeypatch.setattr(db, "_post", lambda *args: reply)
    with pytest.raises(ToolError):
        recall(db, since="999", until="2001")
