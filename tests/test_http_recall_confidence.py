"""HTTP fallback metadata must describe the records that reach the caller."""

from unittest.mock import Mock

import pytest

from yantrikdb_mcp.http_backend import HttpBackend


@pytest.fixture
def backend():
    db = HttpBackend(server_urls=["http://localhost:7438"], token="test")
    db._post = Mock(return_value={
        "results": [
            {"rid": "seen", "score": 0.92, "created_at": 100},
            {"rid": "new", "score": 0.42, "created_at": 200},
        ],
        "confidence": 0.85,
        "hints": [{"suggestion": "based on the original result set"}],
    })
    return db


@pytest.mark.parametrize("seen,expected", [
    (["seen", "seen"], ["new"]),
    (["seen", "new"], []),
])
def test_refine_recomputes_confidence_after_exclusion(backend, seen, expected):
    result = backend.recall_refine(
        original_query_embedding=None, refinement_text="next",
        original_rids=seen, top_k=1, namespace="project",
    )
    assert [r["rid"] for r in result["results"]] == expected
    assert result["confidence"] == (0.42 if expected else 0.0)
    assert result["hints"] == []
    body = backend._post.call_args.args[1]
    assert body["top_k"] == 1 + len(set(seen))
    assert body["namespace"] == "project"


@pytest.mark.parametrize("window,confidence", [((200, 200), 0.42), ((300, 400), 0.0)])
def test_old_server_time_filter_drops_stale_metadata(backend, window, confidence):
    result = backend.recall_with_response(query="next", time_window=window)
    assert result["confidence"] == confidence
    assert result["hints"] == []


def test_preserve_metadata_when_no_rows_removed(backend):
    result = backend.recall_with_response(query="next", time_window=(100, 200))
    assert result["confidence"] == 0.85
    assert result["hints"] == backend._post.return_value["hints"]


def test_refine_truncation_alone_invalidates_overfetch_metadata(backend):
    result = backend.recall_refine(
        original_query_embedding=None, refinement_text="next",
        original_rids=["absent"], top_k=1,
    )
    assert [r["rid"] for r in result["results"]] == ["seen"]
    assert result["confidence"] == 0.92
    assert result["hints"] == []
