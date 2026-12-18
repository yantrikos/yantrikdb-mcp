"""`temporal(action="as_of", ...)` — the MCP surface for time-travel recall.

The engine's `recall_as_of` takes a unix float and NOTHING else; an ISO string
raises a bare `TypeError: argument 'as_of': must be real number, not str`. An
agent asked "what did we know on 2026-08-01" will reach for the date string
every single time, so this layer parses the forms an agent actually produces
and, on failure, returns an error that TEACHES the grammar instead of leaking
a type error the model cannot act on.
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone

import pytest

from yantrikdb_mcp._compat import ToolError
from yantrikdb_mcp.tools import _parse_timestamp as _parse_as_of, temporal


# ── the parser ───────────────────────────────────────────────────────


def test_parses_iso_date_as_utc_midnight():
    ts = _parse_as_of("2026-08-01")
    assert datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%d") == "2026-08-01"


@pytest.mark.parametrize("s", ["2026-08-01T14:30:00Z", "2026-08-01T14:30:00+00:00",
                               "2026-08-01T14:30:00"])
def test_parses_iso_datetimes_including_bare_Z(s):
    """`fromisoformat` rejects a trailing Z on older Pythons, and a NAIVE
    stamp must be read as UTC — server-local time would make the same query
    mean different things on different hosts."""
    dt = datetime.fromtimestamp(_parse_as_of(s), timezone.utc)
    assert (dt.year, dt.month, dt.day, dt.hour) == (2026, 8, 1, 14)


@pytest.mark.parametrize("rel,secs", [("7d", 604800), ("24h", 86400),
                                      ("30m", 1800), ("90s", 90)])
def test_relative_ages_look_backwards(rel, secs):
    """"7d" means seven days AGO, not seven days from the epoch."""
    assert abs((time.time() - secs) - _parse_as_of(rel)) < 5


def test_accepts_unix_number_and_numeric_string():
    assert _parse_as_of(1785898500) == 1785898500.0
    assert _parse_as_of("1785898500") == 1785898500.0


def test_unparseable_input_names_every_accepted_form():
    """A rejection must teach the grammar — otherwise the agent's next attempt
    is another guess."""
    with pytest.raises(ToolError) as e:
        _parse_as_of("last tuesday")
    msg = str(e.value)
    for hint in ("2026-08-01", "unix", "7d"):
        assert hint in msg, f"error should mention {hint!r}; got: {msg}"


# ── the tool surface ─────────────────────────────────────────────────


class _Ctx:
    """Minimal stand-in for the MCP request context."""

    def __init__(self, db):
        self.request_context = type("R", (), {"lifespan_context": {"lazy": type("L", (), {"db": db})()}})()


@pytest.fixture
def ctx(tmp_path):
    import os

    os.environ.setdefault("YANTRIKDB_EMBEDDER", "bundled")
    from yantrikdb_mcp.embedder import load_engine

    db = load_engine(str(tmp_path / "asof.db"), model_name="bundled")
    yield _Ctx(db)
    try:
        db.close()
    except AttributeError:
        pass


def test_as_of_requires_query_and_as_of(ctx):
    with pytest.raises(ToolError, match="query"):
        temporal(action="as_of", as_of="2026-08-01", ctx=ctx)
    with pytest.raises(ToolError, match="as_of"):
        temporal(action="as_of", query="anything", ctx=ctx)


def test_rejects_unknown_action(ctx):
    with pytest.raises(ToolError, match="as_of"):
        temporal(action="sideways", ctx=ctx)


@pytest.mark.skipif(
    not hasattr(__import__("yantrikdb").YantrikDB, "recall_as_of"),
    reason="engine lacks recall_as_of — pre-v0.12",
)
def test_as_of_end_to_end_excludes_later_writes(ctx):
    db = ctx.request_context.lifespan_context["lazy"].db
    db.record("Tool-level probe: port is 8420", namespace="tl")
    time.sleep(1.1)
    cut = time.time()
    time.sleep(1.1)
    db.record("Tool-level probe: port is 9000", namespace="tl")

    out = json.loads(temporal(action="as_of", query="tool-level probe port",
                              as_of=str(cut), namespace="tl", ctx=ctx))
    blob = json.dumps(out["results"])
    assert "8420" in blob and "9000" not in blob, (
        "the tool must not surface memories recorded after as_of"
    )
    # The response states its own filtering so an empty/short result is not
    # misread as "nothing was ever known".
    assert "as_of" in out and "note" in out
    assert out["count"] == len(out["results"])


def test_as_of_labels_replaced_plan_and_current_recall_hides_it(ctx):
    from yantrikdb_mcp.tools import recall

    db = ctx.request_context.lifespan_context["lazy"].db
    old = db.record("Team dinner at museum", namespace="plans", created_at=1700000000.)
    new = db.record("Team dinner cancelled", namespace="plans", created_at=1700000200.)
    db.link(new, old, "supersedes")
    args = dict(query="team dinner", namespace="plans", ctx=ctx)
    ordinary = json.loads(recall(**args))["results"]
    assert [r["rid"] for r in ordinary] == [new]
    assert "current_status" not in ordinary[0]
    history = json.loads(recall(include_superseded=True, **args))["results"]
    indexed = {r["rid"]: r for r in history}
    assert indexed[old]["current_status"] == "superseded"
    assert indexed[old]["superseded_by"] == new
    assert indexed[new]["current_status"] == "active"
    rows = json.loads(temporal(action="as_of", as_of="1700000100", **args))["results"]
    assert [r["rid"] for r in rows] == [old]
    assert rows[0]["current_status"] == "superseded"
    assert rows[0]["superseded_by"] == new


def test_as_of_explains_restored_text_and_respects_forgetting(ctx):
    db = ctx.request_context.lifespan_context["lazy"].db
    rid = db.record("Demo room 42", namespace="demo", created_at=1700000000.)
    db.correct(rid, "Typo", new_text="Demo room 24")
    args = dict(action="as_of", query="demo room", as_of="1700000100",
                namespace="demo", ctx=ctx)
    row, = json.loads(temporal(**args))["results"]
    assert row["text"] == "Demo room 42"
    assert row["current_status"] == "active"
    assert any(reason.startswith("as_of:") for reason in row["why_retrieved"])
    db.forget(rid)
    assert json.loads(temporal(**args))["results"] == []


def test_history_preserves_http_status_and_leaves_missing_status_unknown(monkeypatch):
    from yantrikdb_mcp.http_backend import HttpBackend
    from yantrikdb_mcp.tools import recall

    backend = HttpBackend(server_urls=["http://localhost:7438"], token="test")
    rows = [{"rid": "old", "text": "meeting", "current_status": "superseded",
             "superseded_by": "new", "score": 0.8},
            {"rid": "legacy", "text": "meeting", "score": 0.8}]
    monkeypatch.setattr(backend, "_post", lambda *args: {"results": rows})
    monkeypatch.setattr("yantrikdb_mcp.tools._maintenance_debt", lambda _: None)
    for history in (True, False):
        result = json.loads(recall(query="meeting", include_superseded=history,
                                   ctx=_Ctx(backend)))["results"]
        assert result[0]["current_status"] == "superseded"
        assert result[0]["superseded_by"] == "new"
        assert "current_status" not in result[1]
        assert "superseded_by" not in result[1]
