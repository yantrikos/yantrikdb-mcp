"""Exercise the opt-in MCP recall modes without network or model downloads."""

import json
import math
from datetime import datetime, timezone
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


def test_retried_transcript_positions_keep_distinct_episode_ids(encoding):
    from yantrikdb import YantrikDB

    db = YantrikDB.with_default(":memory:")
    try:
        ctx = SimpleNamespace(request_context=SimpleNamespace(
            lifespan_context={"lazy": SimpleNamespace(db=db)},
        ))

        def store(position):
            body = "Which exhibit?" if position == 0 else "I chose the river exhibit."
            author = "Jo" if position == 0 else "Maya"
            return json.loads(tools.remember(
                text=f"{author}: {body}", namespace="team", memory_type="episodic",
                metadata={"session_id": "art-72", "turn_index": position, "speaker": author},
                created_at="2026-11-01T06:30:00Z", idempotency_key=f"import:art-72:{position}",
                ctx=ctx,
            ))["rid"]

        first = [store(0), store(1)]
        assert store(1) == first[1]
        third = store(2)
        assert third not in first
        assert db.stats()["active_memories"] == 3
        result = recall(db, episode_day="2026-11-01", episode_timezone="America/Chicago")
        assert first[0] in {row["rid"] for row in result["results"]}
        assert any(row["rid"] in (first[1], third) for row in result["results"])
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


def stamp(text):
    return datetime.fromisoformat(text).replace(tzinfo=timezone.utc).timestamp()


@pytest.mark.parametrize("day,zone,lower,upper", [
    ("2026-03-08", "America/Chicago", "2026-03-08T06:00:00", "2026-03-09T05:00:00"),
    ("2026-11-01", "America/Chicago", "2026-11-01T05:00:00", "2026-11-02T06:00:00"),
    ("2024-02-29", None, "2024-02-29T00:00:00", "2024-03-01T00:00:00"),
    ("2026-01-01", "Asia/Kathmandu", "2025-12-31T18:15:00", "2026-01-01T18:15:00"),
])
def test_local_day_http_bounds(encoding, monkeypatch, day, zone, lower, upper):
    db = HttpBackend(["http://unused.invalid"], "")
    requests = []

    def post(path, body):
        requests.append(body)
        return {"episode_version": 1, "results": [dict(row(0), created_at=stamp(lower))]}

    monkeypatch.setattr(db, "_post", post)
    out = recall(db, episode_day=day, episode_timezone=zone)
    assert len(requests) == 1
    assert requests[0]["time_window"] == (stamp(lower), math.nextafter(stamp(upper), -math.inf))
    assert out["time_window"] == {"since": lower + "Z", "until_exclusive": upper + "Z",
                                  "day": day, "timezone": zone or "UTC"}


def test_embedded_day_excludes_next_midnight(encoding):
    from yantrikdb import YantrikDB

    db = YantrikDB.with_default(":memory:")
    try:
        lo, hi = stamp("2026-11-01T05:00:00"), stamp("2026-11-02T06:00:00")
        for t in (lo - 1, lo, lo + 86400, hi - 0.001, hi):
            db.record(f"Maya exhibit {t}", namespace="team", created_at=t)
        result = recall(db, episode_day="2026-11-01", episode_timezone="America/Chicago")
        assert sorted(h["created_at_unix"] for h in result["results"]) == [lo, lo + 86400, hi - 0.001]
    finally:
        db.close()


@pytest.mark.parametrize("overrides", [
    {"episode": None}, {"since": "1d"}, {"until": "2026-03-09"},
    {"episode_day": None, "episode_timezone": "UTC"}, {"episode_day": "2026-02-29"},
    {"episode_day": "2026-3-8"}, {"episode_day": "2026-03-08T00:00"},
    {"episode_timezone": ""}, {"episode_timezone": "Invalid/Zone"},
    {"episode_day": "2011-12-30", "episode_timezone": "Pacific/Apia"},
    {"episode_day": "9999-12-31"},
])
def test_invalid_day_never_dispatches(overrides):
    with pytest.raises(ToolError, match="episode_day|episode_timezone"):
        recall(object(), **{"episode_day": "2026-03-08", **overrides})


@pytest.mark.parametrize("query,expected", [
    ("What did we discuss yesterday?", "2026-03-08"),
    ("What did I tell you yesterday about my plans?", "2026-03-08"),
    ("In yesterday’s chat, what did Maya book?", "2026-03-08"),
    ("What did we talk about today?", "2026-03-09"),
    ("What did we discuss on 2024-02-29?", "2024-02-29"),
    ("What did we discuss last Monday?", "2026-03-02"),
    ("What did we discuss 3 days ago?", "2026-03-06"),
    ("What did I buy yesterday?", None),
    ("What did we discuss about yesterday's exhibit?", None),
    ("What did we discuss yesterday and today?", None),
    ("What did we discuss yesterday or last week?", None),
    ("What did we discuss yesterday's schedule for?", None),
    ("What happened on 2026-02-10?", None),
    ("What did we discuss on 2026-02-10 through 2026-02-12?", None),
    ("What did we discuss on 2026-02-10T11:00:00Z?", None),
    ("What did we discuss since yesterday?", None),
    ("What did we discuss the day before yesterday?", None),
    ("What happened in the chat?", None),
])
def test_infer_conversation_day_only(query, expected):
    from yantrikdb_mcp.episodes import resolve_day

    assert resolve_day("auto", query, "America/Chicago", now=stamp("2026-03-09T06:00:00")) == expected


def test_relative_date_uses_local_calendar():
    from yantrikdb_mcp.episodes import resolve_day

    now = stamp("2026-01-01T02:00:00")
    assert resolve_day("today", "", "America/Chicago", now=now) == "2025-12-31"
    assert resolve_day("yesterday", "", "UTC", now=now) == "2025-12-31"
    assert resolve_day("yesterday", "", "America/Chicago", now=now) == "2025-12-30"
    with pytest.raises(ToolError, match="episode_day"):
        resolve_day("9999999999999 days ago", "", "UTC", now=now)


def test_inferred_day_keeps_only_the_target_conversation(encoding):
    from yantrikdb import YantrikDB

    db = YantrikDB.with_default(":memory:")
    try:
        lo = stamp("2026-11-01T05:00:00")
        hi = stamp("2026-11-02T06:00:00")
        for n, t in enumerate([lo - 1, lo, hi - 1, hi]):
            db.record(f"Exhibit discussed on the calendar {n}", namespace="team", created_at=t)
        args = dict(query="What did we discuss on 2026-11-01?", episode_timezone="America/Chicago")
        inferred = recall(db, episode_day="auto", **args)
        explicit = recall(db, episode_day="2026-11-01", **args)
        assert inferred["results"] == explicit["results"]
        assert sorted(h["created_at_unix"] for h in inferred["results"]) == [lo, hi - 1]
    finally:
        db.close()


def test_inferred_day_http_and_fallback(encoding, monkeypatch):
    db = HttpBackend(["http://unused.invalid"], "")
    requests = []

    def post(path, body):
        requests.append(body)
        return {"episode_version": 1, "results": []}

    monkeypatch.setattr(db, "_post", post)
    query = "What did we discuss on 2026-11-01?"
    out = recall(db, query=query, episode_day="auto", episode_timezone="America/Chicago")
    assert out["inferred_day"] == out["time_window"]["day"] == "2026-11-01"
    assert requests[0]["time_window"] == (stamp("2026-11-01T05:00:00"),
                                           math.nextafter(stamp("2026-11-02T06:00:00"), -math.inf))
    assert len(requests) == 1
    ordinary = recall(db, query=query)
    assert "time_window" not in requests[1] and "inferred_day" not in ordinary
    skipped = recall(db, query="When was yesterday's exhibit?", episode_day="auto")
    assert skipped["inferred_day"] is None and "time_window" not in requests[2]
    with pytest.raises(ToolError, match="episode_timezone"):
        recall(db, query="no date", episode_day="auto", episode_timezone="Invalid/Zone")
    with pytest.raises(ToolError, match="episode_day"):
        recall(db, query="What did we discuss on 2026-02-30?", episode_day="auto")
    assert len(requests) == 3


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


@pytest.mark.parametrize("top_k,expected", [(6, 6), (8, 8), (10, 10), (12, 12), (40, 12)])
def test_extended_http_respects_top_k_and_original_prefix(encoding, monkeypatch, top_k, expected):
    db = HttpBackend(["http://unused.invalid"], "")
    calls = []

    def post(path, body):
        calls.append((path, body))
        hits = [dict(row(i), text=f"Rin: Exhibit plan {i}", created_at=1000.) for i in range(20)]
        return {"episode_version": 1, "results": hits}

    monkeypatch.setattr(db, "_post", post)
    opts = dict(since="999", until="1001", top_k=top_k)
    prior = recall(db, **opts)
    out = recall(db, episode="extended", **opts)
    assert out["episode"] == "extended" and out["count"] == expected
    assert out["results"][:8] == prior["results"]
    assert len(calls) == 2 and calls[0] == calls[1]
    assert calls[0][0] == "/v1/recall/episode-candidates"
    limited = recall(db, episode="extended", episode_tokens=180, **opts)
    assert sum(len(r["text"]) for r in limited["results"]) <= 180


def test_extended_requires_engine_support_only_when_requested(encoding, monkeypatch):
    import yantrikdb.episode

    monkeypatch.setattr(yantrikdb.episode, "recall_episode", lambda *args, **kwargs: [])
    assert recall(object())["count"] == 0
    with pytest.raises(ToolError, match="newer"):
        recall(object(), episode="extended")


@pytest.mark.parametrize("opts", [
    {"episode_keep_tokens": 1}, {"episode_keep_tokens": 6, "episode_tokens": 5},
    {"episode_keep_tokens": 0, "episode_tokens": 8},
    {"episode_keep_tokens": False, "episode_tokens": 8},
    {"episode_keep_tokens": 3.2, "episode_tokens": 8},
    {"episode_keep_tokens": 1, "episode_tokens": 8, "episode": None},
])
def test_keep_tokens_invalid_before_dispatch(opts):
    with pytest.raises(ToolError, match="episode_"):
        recall(object(), **opts)


@pytest.mark.parametrize("mode", ["session", "paired", "speaker", "extended"])
def test_keep_tokens_preserves_http_prefix_and_scope(encoding, monkeypatch, mode):
    db = HttpBackend(["http://unused.invalid"], "")
    calls = []

    def post(path, body):
        calls.append((path, body))
        rows = [dict(row(i), text=text, created_at=1000.) for i, text in
                enumerate(["first", "a longer turn", "yes", "here"])]
        return {"episode_version": 1, "results": rows}

    monkeypatch.setattr(db, "_post", post)
    opts = dict(episode=mode, since="999", until="1001")
    small = recall(db, episode_tokens=12, **opts)
    ordinary = recall(db, episode_tokens=18, **opts)
    assert [x["rid"] for x in ordinary["results"]] == ["0", "1"]
    assert "episode_keep_tokens" not in ordinary
    larger = recall(db, episode_tokens=25, episode_keep_tokens=12, **opts)
    assert [x["rid"] for x in larger["results"]] == ["0", "2", "3", "1"]
    assert larger["results"][:3] == small["results"]
    assert larger["episode_keep_tokens"] == 12 and larger["episode_tokens"] == 25
    assert len(calls) == 3 and calls[0] == calls[1] == calls[2]
    assert calls[0][1]["time_window"] == (999., 1001.)


def test_keep_tokens_rejects_unsupported_engines(encoding, monkeypatch):
    import yantrikdb.episode

    monkeypatch.setattr(yantrikdb.episode, "recall_episode", lambda *args, **kwargs: [])
    with pytest.raises(ToolError, match="episode_keep_tokens"):
        recall(object(), episode_tokens=272, episode_keep_tokens=240)


@pytest.mark.parametrize("settings,base,limit", [
    ({}, 240, 304),
    ({"episode_tokens": 80}, 80, 80),
    ({"episode_keep_tokens": 80, "episode_tokens": 125}, 80, 125),
])
def test_adaptive_http_preserves_prefix_and_echoes_actual_limits(encoding, monkeypatch, settings, base, limit):
    db = HttpBackend(["http://unused.invalid"], "")
    calls = []

    def post(path, body):
        calls.append((path, body))
        rows = [dict(row(i), text=f"Rin: Exhibit plan {i} " + "x" * 20, created_at=1000.)
                for i in range(16)]
        return {"episode_version": 1, "results": rows}

    monkeypatch.setattr(db, "_post", post)
    opts = dict(query="Which exhibit did Rin book?", since="999", until="1001", top_k=12)
    before = recall(db, episode_tokens=base, **opts)
    out = recall(db, episode="adaptive", **settings, **opts)
    assert out["episode_keep_tokens"] == base and out["episode_tokens"] == limit
    assert out["results"][:before["count"]] == before["results"]
    assert out["count"] <= 8 and sum(len(r["text"]) for r in out["results"]) <= limit
    if limit > base:
        assert out["count"] > before["count"]
    assert len(calls) == 2 and calls[0] == calls[1]


def test_adaptive_requires_matching_engine(encoding, monkeypatch):
    import yantrikdb.episode

    monkeypatch.setattr(yantrikdb.episode, "recall_episode", lambda *args, **kwargs: [])
    with pytest.raises(ToolError, match="newer"):
        recall(object(), episode="adaptive")


@pytest.mark.parametrize("top_k,expected", [(6, 6), (10, 10), (12, 12), (30, 12)])
def test_adaptive_extended_respects_adaptive_prefix_and_total_text(encoding, monkeypatch, top_k, expected):
    db = HttpBackend(["http://unused.invalid"], "")
    calls = []

    def post(path, body):
        calls.append((path, body))
        rows = [dict(row(i), text=f"Rin: Exhibit plan {i}", created_at=1000.) for i in range(20)]
        return {"episode_version": 1, "results": rows}

    monkeypatch.setattr(db, "_post", post)
    opts = dict(query="Which exhibit did Rin book?", since="999", until="1001", top_k=top_k)
    base = recall(db, episode="adaptive", **opts)
    out = recall(db, episode="adaptive_extended", **opts)
    assert out["results"][:base["count"]] == base["results"]
    assert out["count"] == expected
    assert out["episode_tokens"] == 304 and out["episode_keep_tokens"] == 240
    limited = recall(db, episode="adaptive_extended", episode_tokens=90, episode_keep_tokens=60, **opts)
    assert sum(len(r["text"]) for r in limited["results"]) <= 90
    assert len(calls) == 3 and calls[0] == calls[1] == calls[2]


def test_adaptive_extended_requires_combination_support(encoding, monkeypatch):
    import yantrikdb.episode

    def old_engine(*args, adaptive=False, extended=False, keep_text_tokens=None, **opts):
        assert adaptive and extended
        raise ValueError("adaptive and extended cannot be combined")

    monkeypatch.setattr(yantrikdb.episode, "recall_episode", old_engine)
    with pytest.raises(ToolError, match="newer"):
        recall(object(), episode="adaptive_extended")
