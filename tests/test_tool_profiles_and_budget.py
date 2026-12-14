"""Tool profiles (core/full) + the schema budget gate.

BUDGET GATE (sol-converged): tools/list schema is a fixed per-session cost
paid by every client before any call. This test freezes it — growth fails CI
until the budget literal below is raised in the same diff, which IS the
review. On failure it prints per-tool attribution so the offender is obvious.

PROFILE GATE: `core` must advertise exactly the 10 golden-path tools the
INSTRUCTIONS choreography uses — intact tools, no aliases. `full` (default)
must advertise all 19 so no existing deployment silently loses surface.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

def _engine_has_packs() -> bool:
    """Feature probe (never a version parse) — mirrors tools._pack_engine_supported."""
    try:
        from yantrikdb import YantrikDB
    except ImportError:
        return False
    return hasattr(YantrikDB, "install_pack") and hasattr(YantrikDB, "mounted_packs")


_ENGINE_HAS_PACKS = _engine_has_packs()

CORE_TOOLS = {
    "remember", "recall", "correct", "forget", "session",
    "memory", "think", "graph", "conflict", "procedure",
}
FULL_TOOLS = CORE_TOOLS | {
    "temporal", "category", "personality", "trigger", "stats",
    "conversation", "task", "gaps", "skill",
    # v0.24.0: `atlas` exports this store's Memory Atlas (a static page) and
    # serves it on 127.0.0.1; read-only, embedded mode only, full profile.
    "atlas",
    # v0.11.0: registers only when the ENGINE carries the pack substrate
    # (feature-probed). Guarded below so this suite stays green on a v0.10
    # engine, where the tool is deliberately absent rather than broken.
    *(("pack",) if _ENGINE_HAS_PACKS else ()),
}

# ── budget ───────────────────────────────────────────────────────────
# Raising this number is allowed ONLY as a reviewed, explained diff.
# Baseline set 2026-07-17 on the v0.10.0 branch after the capability-
# activation guidance (chain_head / why_retrieved / include_gaps) and the
# v0.10 args (idempotency_key, include_superseded, capture) landed.
#
# 43_000 -> 45_500 on the v0.11.0 branch (REVIEWED): the `pack` tool adds
# 2,317 chars of schema for the engine's new signed-memory-bundle substrate
# — 9 actions whose docstring has to carry the trust model (down-weighted
# ranking, inspect-before-install, signature posture) because a mis-trusted
# pack silently rewrites what the agent believes. The headroom above the
# measured 43,289 is deliberately small so the NEXT addition also has to be
# argued for. `core` profile is unaffected — pack is specialist-tier.
#
# 45_500 -> 46_800 on the v0.13.0 branch (REVIEWED, two reasons):
#
# (1) `temporal` gains `as_of` + `query` for engine v0.12 time-travel recall.
#     The gate fired at 46,080 and the discretionary prose was trimmed first
#     (temporal 1,846 -> 1,351); what remains is the irreducible cost of two
#     params plus the accepted-timestamp grammar. That grammar EARNS its
#     chars: the engine takes a unix float only, so an agent that guesses
#     "2026-08-01" burns a whole call on a TypeError it cannot act on.
#
# (2) THIS GATE IS PYTHON-VERSION SENSITIVE, which the old number hid.
#     Same commit, same tools: 43,813 on py3.13 but 46,080 on py3.10/3.12 —
#     ~1,700 chars of difference in how the JSON schema for `str | None`
#     unions is rendered. The budget must clear the LARGEST supported
#     interpreter, not the one a developer happens to run, or CI fails on a
#     diff that looked fine locally (exactly what happened here).
#     Follow-up worth doing: measure per-interpreter rather than assuming one
#     number fits all, so this ceiling stops drifting with the Python matrix.
#
# (3) v0.18.0 lands at 46,812 on py3.10/3.12 (over by 12): the chars are the
#     honest-refusal descriptions on get-by-rid and recall_feedback — the
#     tools that previously returned "Memory not found" / a false "recorded"
#     receipt for backend gaps. A description that stops an agent from
#     retrying a rid that was never the problem earns its 12 chars.
#
# 46_900 -> 48_600 (REVIEWED): time-window retrieval — recall gains
#     since/until and temporal gains "range" (+ its since/until). Measured
#     48,342 on py3.12 after prose trims; the residual is four `str | None`
#     params (fat anyOf renders on py3.10/3.12) plus the routing sentences.
#     Those sentences ARE the fix: the live failure was recall answering
#     "in what order did tonight's releases ship" with six-month-old
#     keyword matches while six in-window memories retrieved zero — an
#     agent that is never told period questions route to range/since-until
#     re-creates that failure on every deictic query it makes.
# 48_600 -> 48_800 (REVIEWED): recall gains `order`. The parameter was
#     DOCUMENTED as engine behaviour since #46 and was not a parameter of
#     this tool at all, so `order="recency"` was silently ignored and
#     returned relevance order — verified on the live store, where ordered
#     and unordered calls came back byte-identical. Measured 46,640 on
#     py3.13 and ~48,592 on py3.10 after trimming the prose to two lines;
#     the ceiling moves 200 so the next honest addition is not decided by
#     eight characters. And the trap in note (2) caught us AGAIN: py3.10
#     renders ~1,950 chars more than py3.13 for identical code, so the
#     local suite passed while CI failed — which is why that follow-up
#     (measure per-interpreter) is still the right fix.
# 48_800 -> 49_300 (REVIEWED): remember gains `claims` for engine 0.19's
#     cooperative claims. The engine infers only a few relation shapes on
#     its own; every other fact an agent wants tracked (contradiction,
#     succession, multi-hop) has to be STATED, and an agent that is never
#     told the parameter exists never states one — so the five docstring
#     lines are the feature, not decoration. Measured 49,129 on py3.10
#     after trimming from ten lines; one `list[dict] | None` param.
# 49_300 -> 49_700 (REVIEWED): remember gains `event_time` — the temporal
#     tag. Measured 49,600 on py3.10 after trimming the prose to four
#     lines; ~300 of the residual is the `str | None` anyOf rendering on
#     py3.10/3.12 (note 2 above), the rest is the one sentence that tells
#     an agent WHY to set it (an older fact becomes a predecessor, not a
#     contradiction) — without that sentence the parameter is never used.
# 49_700 -> 51_000 on the v0.24.0 branch (REVIEWED): the `atlas` tool adds
# ~1,300 chars (after trimming its description) for the Memory Atlas export;
# the previous total sat 100 chars under the budget on the CI SDK, so any
# addition needed a raise. Measured on the CI matrix, not locally: the CI
# SDK renders the same schema ~4% larger than the local one.
# 51_000 -> 51_700 (REVIEWED): `session` gains the working set — actions
# "capsule" and "checkin" and their two params (`line`, `fields`). Measured
# on py3.10 with mcp 1.30 and 2.x alike: 50,847 on main, 51,448 with the
# change (+601; py3.13: 48,827 -> 49,404). The prose was cut to four lines
# first; the rest is two `X | None` params. A new tool was the alternative
# and costs more: the actions ride on the tool every client already loads.
SCHEMA_BUDGET_CHARS = 51_700


def _rpc(proc, method, params, mid):
    proc.stdin.write((json.dumps({"jsonrpc": "2.0", "id": mid, "method": method, "params": params}) + "\n").encode())
    proc.stdin.flush()
    while True:
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError(proc.stderr.read().decode("utf-8", errors="replace"))
        s = line.decode("utf-8", errors="replace").strip()
        if not s:
            continue
        try:
            msg = json.loads(s)
        except json.JSONDecodeError:
            continue
        if msg.get("id") == mid:
            return msg


def _list_tools(profile: str | None, tmp_path):
    env = {
        **os.environ,
        "YANTRIKDB_DB_PATH": str(tmp_path / "prof.db"),
        "YANTRIKDB_EMBEDDER": "bundled",
        "PYTHONIOENCODING": "utf-8",
    }
    env.pop("YANTRIKDB_TOOL_PROFILE", None)
    if profile is not None:
        env["YANTRIKDB_TOOL_PROFILE"] = profile
    p = subprocess.Popen(
        [sys.executable, "-m", "yantrikdb_mcp"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env,
    )
    try:
        _rpc(p, "initialize", {"protocolVersion": "2024-11-05", "capabilities": {},
                               "clientInfo": {"name": "profiles", "version": "0"}}, 1)
        p.stdin.write(b'{"jsonrpc":"2.0","method":"notifications/initialized"}\n')
        p.stdin.flush()
        r = _rpc(p, "tools/list", {}, 2)
        return r["result"]["tools"]
    finally:
        p.stdin.close()
        try:
            p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            p.kill()


def test_full_profile_is_default_and_complete(tmp_path):
    names = {t["name"] for t in _list_tools(None, tmp_path)}
    assert names == FULL_TOOLS, (
        f"default (full) profile drifted: missing={FULL_TOOLS - names}, "
        f"unexpected={names - FULL_TOOLS}"
    )


def test_core_profile_is_exactly_the_golden_path(tmp_path):
    names = {t["name"] for t in _list_tools("core", tmp_path)}
    assert names == CORE_TOOLS, (
        f"core profile drifted: missing={CORE_TOOLS - names}, "
        f"unexpected={names - CORE_TOOLS}"
    )


def test_unknown_profile_falls_back_to_full(tmp_path):
    names = {t["name"] for t in _list_tools("experimental-nonsense", tmp_path)}
    assert names == FULL_TOOLS, "unknown profile must fail OPEN to full, with a warning"


def test_schema_budget_is_frozen(tmp_path):
    tools = _list_tools(None, tmp_path)
    sizes = []
    total = 0
    for t in tools:
        blob = json.dumps({"name": t["name"], "description": t.get("description"),
                           "inputSchema": t.get("inputSchema")})
        sizes.append((len(blob), t["name"]))
        total += len(blob)
    attribution = "\n".join(f"  {n:>7,}  {name}" for n, name in sorted(sizes, reverse=True))
    assert total <= SCHEMA_BUDGET_CHARS, (
        f"tools/list schema is {total:,} chars — over the {SCHEMA_BUDGET_CHARS:,} "
        f"budget. Every char here is paid per-session by EVERY client. Either "
        f"trim the growth or raise SCHEMA_BUDGET_CHARS in this diff with a "
        f"one-line justification.\nPer-tool attribution:\n{attribution}"
    )
