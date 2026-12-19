"""Reject invalid bounds before dispatch and resolve relative ages against one clock."""

from types import SimpleNamespace

import pytest

from yantrikdb_mcp import tools
from yantrikdb_mcp._compat import ToolError


class NoRead:
    def recall(self, **kwargs):
        pytest.fail("invalid bounds reached recall")

    def recall_with_response(self, **kwargs):
        pytest.fail("invalid bounds reached recall_with_response")

    def list_memories(self, **kwargs):
        pytest.fail("invalid bounds reached the chronological scan")


def call(mode, **bounds):
    ctx = SimpleNamespace(request_context=SimpleNamespace(
        lifespan_context={"lazy": SimpleNamespace(db=NoRead())},
    ))
    if mode == "recall":
        return tools.recall("meeting", ctx=ctx, **bounds)
    return tools.temporal(action="range", query="meeting" if mode == "query" else None,
                          ctx=ctx, **bounds)


@pytest.mark.parametrize("mode", ["recall", "range", "query"])
@pytest.mark.parametrize("field,value", [
    ("since", "NaN"), ("since", "-Infinity"), ("until", "1e999"),
    ("until", "1e30"), ("until", ""),
])
def test_invalid_bound_never_reaches_backend(mode, field, value):
    bounds = {"since": "7d", "until": "1d", field: value}
    with pytest.raises(ToolError, match=field):
        call(mode, **bounds)


@pytest.mark.parametrize("mode", ["recall", "range", "query"])
def test_equivalent_relative_ages_are_an_empty_window(monkeypatch, mode):
    ticks = iter([1_800_000_000, 1_800_000_001])
    monkeypatch.setattr(tools, "time", SimpleNamespace(time=lambda: next(ticks)))
    with pytest.raises(ToolError, match="empty time window"):
        call(mode, since="7d", until="168h")


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -(10**400), "9" * 400 + "w"])
def test_invalid_timestamp_reports_which_field(value):
    with pytest.raises(ToolError, match="as_of"):
        tools._parse_timestamp(value)
