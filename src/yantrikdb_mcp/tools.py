"""MCP tool implementations for YantrikDB cognitive memory engine."""

import json
import logging
import os
import re
import sys
import threading
import time
from pathlib import Path

from ._compat import Context, ToolAnnotations, ToolError
from .reranker import reranker_attached
from .server import mcp

log = logging.getLogger("yantrikdb.mcp.tools")


# ── Tool profiles (v0.10.0) ──
# The full tools/list schema costs ~9.8k tokens per session on every client
# BEFORE any call is made. The `core` profile advertises only the 10
# golden-path tools the injected INSTRUCTIONS choreography uses (cold-start
# digest, recall/remember/correct capture, chain_head current-value, graph
# relate, procedure surface/learn, think + conflict wrap-up, forget) —
# a ~36% schema reduction. Design per the sol-converged verdict: profiles
# expose FEWER INTACT tools; no mergers, no renamed aliases (aliases erase
# the savings), no router meta-tool (destroys permission-UI honesty).
# Default is `full` so no existing deployment loses tools silently; `core`
# is opt-in via YANTRIKDB_TOOL_PROFILE=core.
_PROFILE = os.environ.get("YANTRIKDB_TOOL_PROFILE", "full").strip().lower()
if _PROFILE not in ("core", "full"):
    log.warning("Unknown YANTRIKDB_TOOL_PROFILE=%r — using 'full'", _PROFILE)
    _PROFILE = "full"


def _specialist_tool(**kw):
    """Decorator for tools advertised only in the `full` profile.

    In the `core` profile the function is left unregistered — the tool
    simply doesn't appear in tools/list, so agents can't half-see it.
    (Honest surface: absent beats advertised-but-degraded.)"""
    if _PROFILE == "core":
        return lambda fn: fn
    return mcp.tool(**kw)


def _get_db(ctx: Context):
    """Get the YantrikDB instance from the lifespan context."""
    if ctx is None:
        raise ToolError("Tool context not available — is the server running?")
    lc = ctx.request_context.lifespan_context
    lazy = lc["lazy"]
    return lazy.db


def _err(msg, **extra):
    """Soft error — valid call but nothing to return (not found, empty results)."""
    return json.dumps({"error": msg, **extra})


def _translate_idempotency_error(e: Exception, key: str) -> str | None:
    """Translate v0.10 engine idempotency failures into agent-actionable MCP
    errors. Branch on TYPE (PR #107), never message regex. Returns None when
    the exception isn't idempotency-related (caller re-raises).

    The (InvalidIdempotencyKey, ValueError) pairing is core's recorded
    decision: InvalidIdempotencyKey is an ENGINE verdict about the key;
    the bare ValueError is the WRAPPER's capability refusal on a
    python-fallback (ONNX/multilingual) embedder — a host-config error,
    typed deliberately differently. Both mean "this call, as configured,
    cannot be keyed" and both must name the fix, not just the symptom."""
    import yantrikdb

    conflict_cls = getattr(yantrikdb, "IdempotencyConflict", None)
    invalid_cls = getattr(yantrikdb, "InvalidIdempotencyKey", None)
    if conflict_cls is not None and isinstance(e, conflict_cls):
        # Claim-resolution territory — usually same key with DIFFERENT
        # payload. The message carries the existing rid; surface it.
        return _err(
            f"idempotency conflict on key {key!r}: {e}. Same key must carry "
            f"the same text — use a new key for new content, or drop the key "
            f"to record unconditionally.",
            idempotency_key=key,
        )
    if (invalid_cls is not None and isinstance(e, invalid_cls)) or isinstance(e, ValueError):
        backend = os.environ.get("YANTRIKDB_EMBEDDER", "auto")
        return _err(
            f"idempotency_key not usable here: {e}. Keys require the engine "
            f"embedder (bundled) backend; this server runs "
            f"YANTRIKDB_EMBEDDER={backend!r}. Drop the key, or run the "
            f"bundled backend for exactly-once writes.",
            idempotency_key=key,
        )
    return None


def _iso_utc(ts: float | int) -> str:
    """Unix seconds -> "2026-03-14T09:21:07Z".

    Recall hits carry timestamps so a caller can tell "March" from "today"
    without arithmetic — see the created_at note in recall(). Seconds
    precision: sub-second detail costs characters on every hit and no agent
    reasons over it.
    """
    from datetime import datetime, timezone

    return datetime.fromtimestamp(float(ts), timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_timestamp(
    value: str | float | int, *, field: str = "as_of", now: float | None = None,
) -> float:
    """Turn an agent-supplied instant into the unix float the engine requires.

    `db.recall_as_of()` takes a unix timestamp and NOTHING else — an ISO string
    raises a bare `TypeError: argument 'as_of': must be real number, not str`.
    An agent asked for "what did we know on 2026-08-01" will reach for the
    date string every time, so the MCP layer absorbs that instead of forwarding
    a type error the model cannot act on.

    Accepted, in the order an agent is likely to try them:
      "2026-08-01"              date (UTC midnight)
      "2026-08-01T14:30:00Z"    ISO datetime, Z or +00:00 or naive (assumed UTC)
      "7d" / "24h" / "30m"      relative — that long BEFORE now
      1785898500 / "1785898500" unix seconds

    Raises ToolError naming every accepted form — a parse failure must teach
    the caller the grammar, not just report a rejection.
    """
    from datetime import datetime, timezone

    def checked(seconds: float | int) -> float:
        # The response echoes UTC dates. Reject invalid or unrenderable
        # bounds before an engine read can change access counts.
        try:
            ts = float(seconds)
            datetime.fromtimestamp(ts, timezone.utc)
        except (ValueError, OverflowError, OSError) as exc:
            raise ToolError(f"{field} must be a finite timestamp in the supported UTC range") from exc
        return ts

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return checked(value)

    s = str(value).strip()
    if not s:
        raise ToolError(f"{field} is empty — give a date, ISO datetime, relative age, or unix timestamp")

    # Relative: "7d" / "24h" / "30m" / "90s" = that long ago.
    m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*([smhdw])", s, re.IGNORECASE)
    if m:
        n = float(m.group(1))
        mult = {"s": 1, "m": 60, "h": 3600, "d": 86400, "w": 604800}[m.group(2).lower()]
        return checked((time.time() if now is None else now) - n * mult)

    # Bare unix timestamp (as a string).
    try:
        seconds = float(s)
    except ValueError:
        pass
    else:
        return checked(seconds)

    # ISO date / datetime. Normalise the trailing Z that fromisoformat rejects
    # on older Pythons, and treat a naive timestamp as UTC rather than local —
    # server-local time would make the same query mean different things on
    # different hosts.
    iso = s[:-1] + "+00:00" if s.endswith(("Z", "z")) else s
    try:
        dt = datetime.fromisoformat(iso)
    except ValueError:
        raise ToolError(
            f"could not parse {field}={value!r}. Use a date (2026-08-01), an ISO "
            f"datetime (2026-08-01T14:30:00Z), a relative age (7d / 24h / 30m), "
            f"or a unix timestamp."
        )
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return checked(dt.timestamp())


def _parse_window(
    since: str | None, until: str | None, *, allow_exact: bool = False,
) -> tuple[float, float]:
    """Resolve both endpoints at one instant, even when the clock advances."""
    now = time.time()
    start = _parse_timestamp(since, field="since", now=now) if since is not None else 0.0
    end = _parse_timestamp(until, field="until", now=now) if until is not None else now
    if allow_exact and since is not None and until is not None and start == end:
        return start, end
    if start >= end:
        raise ToolError(
            f"empty time window: since ({_iso_utc(start)}) is not before "
            f"until ({_iso_utc(end)})"
        )
    return start, end


# ── v0.10.0 response-shaping helpers ──
# Token optimization: engine responses carry full-precision floats and,
# occasionally, null fields that cost tokens on every call without helping
# the agent. These helpers shape a response before serialization.
#
# DELIBERATELY NOT a recursive float-rounder: timestamps, thresholds,
# calibration weights, user-supplied values, and mutation receipts are
# contract data that must not be silently truncated (and in HTTP-cluster
# mode the raw value is NOT re-derivable client-side). Rounding is applied
# per-field, explicitly, only to display-oriented ranking values.

_FLOAT_ROUND_PLACES = 3


def _prune_nulls(d: dict, keys: tuple[str, ...]) -> dict:
    """Drop ONLY the named keys when their value is None. Scoped by an
    explicit allowlist — a field is prunable only when "absent" carries the
    same meaning as "null" for that field (e.g. `emotional_state`). Fields
    where null is semantically load-bearing (`active_session`,
    `narrative_head`, mutation receipts) must never be passed here."""
    return {k: v for k, v in d.items() if not (k in keys and v is None)}


# Recall result fields where null == absent (safe to prune).
_RECALL_PRUNABLE_NULLS = ("emotional_state",)


# ── maintenance-debt surfacing ──
# In a reactive deployment the calling LLM is the only scheduler there is:
# nothing else will ever run think(). Waiting to be ASKED about maintenance
# debt means it is never seen, so the debt is surfaced inside tool responses
# — the one guaranteed channel. DATA plus a suggestion, no urgency prose:
# a measured experiment showed authority-flavored header text flips agent
# behavior sideways; flat facts land, exhortation backfires.
#
# Contract: engine `db.maintenance_debt()` -> {writes_since_think: int,
# last_think_at: float|None, open_conflicts: int, pending_triggers: int}.
# hasattr-guarded: on an engine (or the HTTP backend) without the method,
# ALL of this silently no-ops — graceful degradation, no pin bump.
#
# Module-level state is per-PROCESS. In stdio mode that is one session per
# process, exactly the scope we want. In stateless streamable-http mode a
# process serves per-connection state — a nudge may re-fire once per fresh
# connection, which is acceptable (the debt is real either way).
_NUDGE_STATE = {
    # armed=True: the next threshold crossing surfaces immediately.
    "armed": True,
    # over-threshold remembers since the last surfaced nudge.
    "since_last": 0,
    # last open_conflicts value surfaced through ANY response (recall delta
    # or think's post-run debt). Starts at 0 so a quiet store stays quiet;
    # a transition back TO 0 still surfaces (the agent saw a nonzero).
    "conflicts_surfaced": 0,
}


def _int_env(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw)
    except ValueError:
        log.warning("%s=%r is not an int — using %d", name, raw, default)
        return default


def _maintenance_debt(db) -> dict | None:
    """Best-effort read of the engine's maintenance-debt counters.

    Returns None when the running engine predates the method (the entire
    feature then no-ops) or when the probe itself fails — surfacing is
    opportunistic and must never fail the call it rides on.
    """
    if not hasattr(db, "maintenance_debt"):
        return None
    try:
        debt = db.maintenance_debt()
    except Exception as e:  # noqa: BLE001 — a debt probe must not fail a write
        log.debug("maintenance_debt() probe failed: %s: %s", type(e).__name__, e)
        return None
    return debt if isinstance(debt, dict) else None


def _attach_write_debt(db, payload: dict) -> dict:
    """After a successful remember(): attach a `maintenance` object when
    write debt has crossed the nudge threshold.

    Rate limit (in-process): surface on the FIRST crossing, then at most
    every YANTRIKDB_THINK_NUDGE_EVERY subsequent remembers (default 10)
    while still over threshold. Dropping below threshold — or a completed
    think() — rearms the first-crossing nudge.
    """
    threshold = _int_env("YANTRIKDB_THINK_NUDGE_THRESHOLD", 50)
    if threshold <= 0:  # 0 disables
        return payload
    debt = _maintenance_debt(db)
    if debt is None:
        return payload
    writes = debt.get("writes_since_think")
    if not isinstance(writes, int) or writes < threshold:
        # Below threshold: rearm so the next crossing surfaces immediately.
        _NUDGE_STATE["armed"] = True
        _NUDGE_STATE["since_last"] = 0
        return payload
    if _NUDGE_STATE["armed"]:
        fire = True
    else:
        _NUDGE_STATE["since_last"] += 1
        fire = _NUDGE_STATE["since_last"] >= max(1, _int_env("YANTRIKDB_THINK_NUDGE_EVERY", 10))
    if fire:
        _NUDGE_STATE["armed"] = False
        _NUDGE_STATE["since_last"] = 0
        payload["maintenance"] = {
            "writes_since_think": writes,
            "last_think_at": debt.get("last_think_at"),
            "open_conflicts": debt.get("open_conflicts"),
            "suggest": "think()",
        }
    return payload


def _attach_conflict_delta(db, payload: dict) -> dict:
    """Recall metadata: surface `open_conflicts` ONLY when the count differs
    from the last value this process surfaced (including transitions to 0).
    Top-level metadata, never per-result, never prose."""
    debt = _maintenance_debt(db)
    if debt is None:
        return payload
    oc = debt.get("open_conflicts")
    if isinstance(oc, int) and oc != _NUDGE_STATE["conflicts_surfaced"]:
        payload["open_conflicts"] = oc
        _NUDGE_STATE["conflicts_surfaced"] = oc
    return payload


def _refresh_after_think(db, payload: dict) -> dict:
    """After a completed think/maintenance pass: rearm the write-debt nudge
    (the pass is the very thing the nudge asks for) and include the POST-run
    debt so the caller sees the debt actually cleared — a nudge whose effect
    is never visible teaches the agent that think() does nothing."""
    _NUDGE_STATE["armed"] = True
    _NUDGE_STATE["since_last"] = 0
    debt = _maintenance_debt(db)
    if debt is not None:
        payload["maintenance_debt"] = {
            "writes_since_think": debt.get("writes_since_think"),
            "last_think_at": debt.get("last_think_at"),
            "open_conflicts": debt.get("open_conflicts"),
            "pending_triggers": debt.get("pending_triggers"),
        }
        oc = debt.get("open_conflicts")
        if isinstance(oc, int):
            # The think response itself just surfaced the count.
            _NUDGE_STATE["conflicts_surfaced"] = oc
    return payload


# ── 1. remember ──


def _remember_impl(
    text: str | None = None,
    memory_type: str = "semantic",
    importance: float = 0.5,
    domain: str = "general",
    source: str = "user",
    valence: float = 0.0,
    metadata: dict | None = None,
    namespace: str = "default",
    certainty: float = 0.8,
    emotional_state: str | None = None,
    memories: list[dict] | None = None,
    summary: str | None = None,
    idempotency_key: str | None = None,
    created_at: str | None = None,
    claims: list[dict] | None = None,
    event_time: str | None = None,
    updates: str | None = None,
    key: str | None = None,
    ctx: Context = None,
) -> str:
    """Store one or more memories in persistent cognitive memory.

    WHEN TO USE: Call proactively whenever the conversation reveals something
    worth remembering — decisions, preferences, facts about people, project context.
    Do NOT store ephemeral task details, code snippets, or git-derivable info.

    SINGLE:  remember(text="User prefers dark mode", domain="preference", importance=0.7)
    BATCH:   remember(memories=[{"text": "Alice is DevOps lead", "domain": "people"}, ...])
    DRAFT:   remember(summary="...long end-of-session summary...") — v0.8.0+ engine
             atomizes the summary into linked semantic facts; useful for the
             end-of-session auto-capture pattern.

    IMPORTANCE: 0.8-1.0 critical decisions | 0.5-0.7 useful context | 0.3-0.5 background

    Args:
        text: Memory text (for single memory). Be specific and searchable.
        memory_type: "semantic" (facts), "episodic" (events), "procedural" (how-to).
        importance: 0.0-1.0. Higher = remembered longer.
        domain: "work", "preference", "architecture", "people", "infrastructure", "health", "finance", "general".
        source: "user", "inference", "document", "system".
        valence: Emotional tone (-1.0 to 1.0). 0.0 neutral.
        metadata: Optional key-value pairs.
        namespace: For per-project isolation.
        certainty: Confidence 0.0-1.0.
        emotional_state: joy, frustration, excitement, concern, neutral.
        memories: List of memory dicts for batch.
        summary: For draft mode — long summary that the engine atomizes.
        idempotency_key: v0.10 engine — makes the write exactly-once: retrying
            with the same key + same text returns the SAME rid with no second
            write; same key + different text is an error. Engine-embedder
            (bundled) backend only. On batch, the key scopes per item as
            "{key}:{index}" if the atomic batch path is unavailable.
        created_at: v0.14 engine — BACKDATE the memory to when it was actually
            true, not when you imported it. Use for backfill (chat logs,
            migrations). Without it every imported memory stamps "now", which
            makes temporal(action="as_of") report history that never happened
            and flattens staleness/decay. Same formats as as_of:
            "2026-08-01", "2026-08-01T14:30:00Z", "7d" (ago), or unix seconds.
            Omit for anything learned in the present conversation.
        claims: v0.19 engine — facts this memory states, as [{"subject",
            "relation", "object"}]; state one for any fact you want tracked
            (contradiction, succession, multi-hop). Subject and object must
            occur in the text, relation is snake_case; ungrounded ones are
            reported back, not stored. Batch items take their own "claims".
            A claim may carry "valid_from"/"valid_to" (created_at formats).
        event_time: when the memory is ABOUT, not when written (created_at
            formats). Time-travel recall reads it and every claim on the
            memory inherits it as valid_from, so an older fact is the
            predecessor of a newer one, not its contradiction.
    """
    db = _get_db(ctx)

    if updates is not None and (summary is not None or memories):
        raise ToolError(
            "updates= applies to a single memory (text=). Nothing was recorded: "
            "store each changed fact with its own remember(text=..., updates=<rid>)."
        )
    if key is not None and (summary is not None or memories):
        raise ToolError(
            "key= names a single memory (text=). Nothing was recorded: store each "
            "named fact with its own remember(text=..., key=...)."
        )
    if key is not None and updates is not None:
        raise ToolError(
            "Pass key= or updates=, not both. Nothing was recorded. key= already "
            "replaces the fact's current version."
        )

    # Stated claims (v0.19 engine). Refused BEFORE any write on an engine
    # that cannot ground them: recording the text and dropping the claims
    # would report "recorded" for facts the caller asked to have tracked.
    batch_claims = any(m.get("claims") for m in (memories or []) if isinstance(m, dict))
    if (claims or batch_claims) and not hasattr(db, "attach_claims"):
        return _err(
            "claims= needs attach_claims on this backend: embedded engine "
            "v0.19+ (not yet available over the HTTP backend). Nothing was "
            "recorded — re-run without claims, or upgrade the engine; "
            "recording the text alone would silently drop the facts you asked "
            "to have tracked.",
            required_engine="0.19.0",
        )

    # Backdating (v0.14 engine). Refused loudly rather than dropped on an
    # engine that can't honour it: silently stamping "now" on a memory the
    # caller explicitly dated would corrupt exactly the thing backdating
    # exists to protect — temporal(action="as_of") would then report a
    # history that never happened. Agreement #6.
    created_at_ts = None
    if created_at is not None:
        created_at_ts = _parse_timestamp(created_at, field="created_at")
        import inspect as _inspect

        try:
            _supported = "created_at" in _inspect.signature(db.record).parameters
        except (ValueError, TypeError):
            _supported = False
        if not _supported:
            return _err(
                "created_at (backdating) needs engine v0.14+; this server runs an "
                "older engine. Re-run without created_at to record at the current "
                "time, or upgrade the engine — recording silently at 'now' would "
                "make time-travel recall misreport when this was true.",
                required_engine="0.14.0",
            )

    # Draft mode (v0.8.0+) — engine atomizes a summary into linked facts
    if summary is not None:
        if not summary.strip():
            raise ToolError("summary must be non-empty when provided")
        result = db.draft_memories_from_summary(summary.strip(), namespace=namespace, domain=domain)
        return json.dumps(_attach_write_debt(
            db, result if isinstance(result, dict) else {"drafted": result}))

    # Batch mode — uses record_batch() (v0.9.0) under the hood for one-shot insert
    if memories:
        valid_types = ("semantic", "episodic", "procedural")
        inputs = []
        for i, mem in enumerate(memories):
            # key= and updates= replace a fact's current version. The batch
            # path cannot apply either, and dropping them would record an
            # unnamed copy that recall returns beside the old version. Every
            # item is checked here, before anything is written.
            for single_only in ("key", "updates"):
                if mem.get(single_only) is not None:
                    raise ToolError(
                        f"memories[{i}].{single_only} is not supported in a batch. "
                        "Nothing was recorded: store each named or replacing fact "
                        f"with its own remember(text=..., {single_only}=...)."
                    )
            t = (mem.get("text") or "").strip()
            if not t:
                raise ToolError(f"memories[{i}].text must be non-empty")
            mt = mem.get("memory_type", "semantic")
            if mt not in valid_types:
                raise ToolError(f"memories[{i}].memory_type must be one of {valid_types}, got '{mt}'")
            inputs.append({
                "text": t,
                "memory_type": mt,
                "importance": max(0.0, min(1.0, mem.get("importance", 0.5))),
                "valence": max(-1.0, min(1.0, mem.get("valence", 0.0))),
                "metadata": _with_event_time(mem.get("metadata", {}), mem.get("event_time", event_time)),
                "namespace": mem.get("namespace", namespace),
                "certainty": max(0.0, min(1.0, mem.get("certainty", 0.8))),
                "domain": mem.get("domain", "general"),
                "source": mem.get("source", "user"),
                "emotional_state": mem.get("emotional_state"),
            })
            # Per-item backdating wins over the call-level default, so a
            # single import can carry each memory's own original timestamp.
            item_created = mem.get("created_at")
            if item_created is not None:
                inputs[-1]["created_at"] = _parse_timestamp(
                    item_created, field=f"memories[{i}].created_at")
            elif created_at_ts is not None:
                inputs[-1]["created_at"] = created_at_ts

        # A KEYED batch must not take the record_batch happy path: the
        # engine requires caller-supplied embeddings for keyed batch items
        # (the digest includes the vector), and the old code silently
        # dropped the keys here — so the documented "{key}:{index}"
        # exactly-once contract held ONLY on the fallback loop, and a
        # retried batch double-wrote every item on the common path. The
        # per-item loop below (engine-embedded keyed writes) IS the
        # correct keyed path.
        #
        # Same rule for per-item created_at on backends whose record()
        # cannot honor it: single-mode refuses loudly (the v0.14 guard);
        # letting batch items slip through would stamp "now" on backfilled
        # history — precisely the corruption that guard exists to refuse.
        import inspect as _inspect

        try:
            _rec_takes_created_at = (
                "created_at" in _inspect.signature(db.record).parameters
            )
        except (ValueError, TypeError):
            _rec_takes_created_at = False
        batch_has_created_at = any(m.get("created_at") is not None for m in inputs)
        if batch_has_created_at and not _rec_takes_created_at:
            raise ToolError(
                "memories[].created_at requires an engine/backend whose "
                "record() accepts created_at (engine >= 0.14 embedded); "
                "this backend would silently stamp 'now' on backfilled "
                "history. Remove per-item created_at or upgrade."
            )
        item_claims = [_claims_with_windows(m.get("claims")) or None for m in memories]
        if hasattr(db, "record_batch") and not idempotency_key:
            try:
                results = db.record_batch(inputs)
                if isinstance(results, list):
                    out = {"rids": results, "count": len(results), "status": "recorded"}
                    reports = _attach_item_claims(db, results, item_claims)
                    if reports:
                        out["claims"] = reports
                    return json.dumps(_attach_write_debt(db, out))
            except Exception as e:
                # Fall through to the per-item loop — but never silently:
                # if record_batch partially wrote before failing, an unkeyed
                # loop re-records those items. With a caller-supplied
                # idempotency_key the loop below keys each item
                # "{key}:{index}" (core's contracted design), so the retry
                # dedupes instead of double-writing.
                log.warning(
                    "record_batch failed (%s: %s) — falling back to per-item "
                    "loop for %d memories%s",
                    type(e).__name__, e, len(inputs),
                    " (keyed per-item — retry-safe)" if idempotency_key
                    else "; duplicates possible if the batch partially committed",
                )

        results = []
        for i, mem in enumerate(inputs):
            item_kwargs = dict(
                memory_type=mem["memory_type"],
                importance=mem["importance"],
                valence=mem["valence"],
                metadata=mem["metadata"],
                namespace=mem["namespace"],
                certainty=mem["certainty"],
                domain=mem["domain"],
                source=mem["source"],
                emotional_state=mem["emotional_state"],
            )
            if idempotency_key:
                item_kwargs["idempotency_key"] = f"{idempotency_key}:{i}"
            if mem.get("created_at") is not None:
                item_kwargs["created_at"] = mem["created_at"]
            try:
                rid = db.record(mem["text"], **item_kwargs)
            except Exception as e:
                if idempotency_key:
                    translated = _translate_idempotency_error(e, f"{idempotency_key}:{i}")
                    if translated is not None:
                        return translated
                raise
            results.append(rid)
        out = {"rids": results, "count": len(results), "status": "recorded"}
        reports = _attach_item_claims(db, results, item_claims)
        if reports:
            out["claims"] = reports
        return json.dumps(_attach_write_debt(db, out))

    # Single mode
    if not text or not text.strip():
        # Dogfood finding: an agent that passes the memory body under a
        # wrong parameter name (content=/message=/body=) has it silently
        # dropped by schema validation and lands here — so name the likely
        # cause, not just the symptom.
        raise ToolError(
            "text must be non-empty. The memory body goes in the `text` "
            "parameter (content=/message=/body= are not recognized and are "
            "silently dropped). For batch use memories=[...], for "
            "end-of-session capture use summary=."
        )
    text = text.strip()

    importance = max(0.0, min(1.0, importance))
    valence = max(-1.0, min(1.0, valence))
    certainty = max(0.0, min(1.0, certainty))

    valid_types = ("semantic", "episodic", "procedural")
    if memory_type not in valid_types:
        raise ToolError(f"memory_type must be one of {valid_types}, got '{memory_type}'")

    record_kwargs = dict(
        memory_type=memory_type, importance=importance, valence=valence,
        metadata=_with_event_time(metadata, event_time), namespace=namespace, certainty=certainty,
        domain=domain, source=source, emotional_state=emotional_state,
    )
    if idempotency_key:
        record_kwargs["idempotency_key"] = idempotency_key
    if created_at_ts is not None:
        record_kwargs["created_at"] = created_at_ts

    # Succession (updates=): every check runs before the write, so a refusal
    # records nothing. The resolved head is stamped in metadata so the
    # engine's reify_supersedes_links() can rebuild the link if the process
    # dies between the write and the link.
    succession = None
    if updates is not None:
        succession = _plan_succession(db, updates.strip(), namespace, created_at_ts,
                                      record_kwargs["metadata"], text=text,
                                      keyed=bool(idempotency_key))
        if isinstance(succession, str):
            return succession
        record_kwargs["metadata"]["supersedes"] = succession["stamp"]
    # Named fact (key=): the same succession, with the current version found
    # by name instead of by rid. Every check runs before the write. One
    # writer per key in this process: reading the current version(s), the
    # write and the links run under the lock session(action="checkin") uses.
    if key is not None:
        from .working_set import fact_key_lock

        with fact_key_lock(namespace, key):
            keyed_plan = _plan_keyed(db, key, namespace, created_at_ts,
                                     record_kwargs["metadata"], text=text,
                                     keyed=bool(idempotency_key))
            if isinstance(keyed_plan, str):
                return keyed_plan
            record_kwargs["metadata"]["fact_key"] = keyed_plan["key"]
            if keyed_plan["stamp"] is not None:
                record_kwargs["metadata"]["supersedes"] = keyed_plan["stamp"]
            return _record_and_link(db, text, record_kwargs, idempotency_key, claims,
                                    keyed_plan=keyed_plan)
    return _record_and_link(db, text, record_kwargs, idempotency_key, claims,
                            succession=succession)


def _record_and_link(db, text: str, record_kwargs: dict, idempotency_key, claims,
                     succession=None, keyed_plan=None) -> str:
    """Single-mode remember's write: record, then the succession or keyed
    links, then stated claims."""
    try:
        rid = db.record(text, **record_kwargs)
    except Exception as e:
        if idempotency_key:
            translated = _translate_idempotency_error(e, idempotency_key)
            if translated is not None:
                return translated
        raise
    out = {"rid": rid, "status": "recorded"}
    if succession is not None:
        out.update(_apply_succession(db, rid, succession))
    if keyed_plan is not None:
        out.update(_apply_keyed(db, rid, keyed_plan))
    if claims:
        out["claims"] = _claims_report(db.attach_claims(rid, _claims_with_windows(claims)))
    return json.dumps(_attach_write_debt(db, out))


# ── remember(updates=<rid>): succession, behind YANTRIKDB_MCP_UPDATES=1 ──
#
# "The world changed" is a new record plus a `supersedes` link to the
# current version, not an in-place edit: the new record gets its own
# created_at (ranking reads it), the old one keeps its vector and text for
# history and as-of recall, and the link is retractable
# (graph(action="record_unlink")). correct() stays for records that were
# WRONG. Design: Fable, 2026-12-04.

_UPDATES_ENABLED = os.environ.get("YANTRIKDB_MCP_UPDATES", "").strip().lower() in ("1", "true", "yes")

# A target longer than this is treated as a multi-topic note: hiding the
# whole record would hide its other facts, so it gets a non-hiding
# `advances` link instead. A proxy, to be tuned from the length of labelled
# stale records; a record already in a chain counts as a fact either way.
_FACT_MAX_CHARS = 600
_CHAIN_CAP = 1000


def _successors(db, rid: str) -> list:
    return [r["rid"] for r in (db.linked_records(rid, direction="inbound", link_type="supersedes") or [])]


def _predecessors(db, rid: str) -> list:
    return [r["rid"] for r in (db.linked_records(rid, direction="outbound", link_type="supersedes") or [])]


def _chain_head(db, rid: str):
    """Follow `supersedes` successors from rid to the current version.
    Returns (head, None) or (None, problem)."""
    cur, seen = rid, {rid}
    for _ in range(_CHAIN_CAP):
        nxt = _successors(db, cur)
        if not nxt:
            return cur, None
        if len(nxt) > 1:
            return None, (f"{cur} has {len(nxt)} active successors ({', '.join(nxt)}); "
                          "the chain is forked, so there is no single current version to update")
        cur = nxt[0]
        if cur in seen:
            return None, f"the supersedes chain from {rid} loops at {cur}"
        seen.add(cur)
    return None, f"the supersedes chain from {rid} is longer than {_CHAIN_CAP} versions"


def _plan_succession(db, target: str, namespace: str, created_at_ts, metadata: dict,
                     text: str | None = None, keyed: bool = False):
    """Resolve and check an updates= target before anything is written.
    Returns a plan dict, or an _err() string (nothing was recorded)."""
    needed = ("link", "linked_records", "get", "status_read_policy")
    missing = [m for m in needed if not hasattr(db, m)]
    if missing:
        return _err(
            "updates= needs record links on this backend (embedded engine; "
            f"missing: {', '.join(missing)}). Nothing was recorded.",
            required_engine="0.10.0")
    if not target:
        raise ToolError("updates= must be the rid of the memory this one replaces")
    if not db.status_read_policy():
        return _err(
            "updates= is refused on this store: it runs the legacy read policy, so a "
            "supersedes link would hide nothing and recall would keep returning both "
            "versions. Nothing was recorded. Operator: check verify_chains(), then "
            "set_status_read_policy(True) on the engine.")
    head, problem = _chain_head(db, target)
    if problem:
        return _err(f"updates= {problem}. Nothing was recorded.", updates=target)
    rec = db.get(head)
    if rec is None:
        return _err(f"updates= target {target!r} not found. Nothing was recorded.", updates=target)
    status = rec.get("consolidation_status")
    if status not in (None, "active"):
        return _err(f"updates= resolved {target} to {head}, which is {status}; "
                    "there is no current version to replace. Nothing was recorded. "
                    "Record the new fact without updates=.", updates=target, head=head)
    if rec.get("namespace") != namespace:
        return _err(f"updates= target {head} is in namespace {rec.get('namespace')!r}, "
                    f"this memory in {namespace!r}. A version must live in the same "
                    "namespace as the one it replaces. Nothing was recorded.",
                    updates=target, head=head)
    head_created = rec.get("created_at")
    if created_at_ts is not None and head_created is not None and created_at_ts < head_created:
        return _err("updates= refused: created_at is earlier than the current version "
                    f"{head}, and an older record cannot replace a newer one. "
                    "Nothing was recorded.", updates=target, head=head)
    new_event = (metadata or {}).get("event_time_max")
    head_event = (rec.get("metadata") or {}).get("event_time_max")
    if new_event is not None and head_event is not None and new_event < head_event:
        return _err("updates= refused: event_time is earlier than the current version's "
                    f"({head}). Nothing was recorded.", updates=target, head=head)
    head_text = rec.get("text") or ""
    if keyed and head != target and text is not None and head_text == text:
        # A keyed retry: the earlier attempt wrote this record and linked
        # it, so it is now the head. Stamp what that attempt stamped, so the
        # engine sees the same payload and returns the same rid instead of
        # an idempotency conflict.
        stamp = (rec.get("metadata") or {}).get("supersedes", head)
        return {"target": target, "head": head, "stamp": stamp, "link_type": "supersedes",
                "preview": head_text[:120], "chars": len(head_text)}
    in_chain = head != target or bool(_predecessors(db, head))
    link_type = "supersedes" if (in_chain or len(head_text) <= _FACT_MAX_CHARS) else "advances"
    return {"target": target, "head": head, "stamp": head, "link_type": link_type,
            "preview": head_text[:120], "chars": len(head_text)}


def _apply_succession(db, rid: str, plan: dict) -> dict:
    """Link the new record to the planned head and report what happened.
    The record is already written, so a failure is reported, never raised."""
    head, link_type = plan["head"], plan["link_type"]
    if rid == head:
        # An idempotent retry returned the record an earlier call wrote and
        # linked; that record is now the head.
        prev = _predecessors(db, rid)
        return {"supersedes": prev[0] if prev else None, "status": "already_recorded"}
    out = {}
    for attempt in (1, 2):
        try:
            db.link(rid, head, link_type)
            break
        except Exception as e:  # noqa: BLE001 - reported to the caller below
            if attempt == 1 and "supersede conflict" in str(e).lower():
                # Lost a race: another writer replaced the head after we
                # resolved it. Follow the chain once more.
                new_head, problem = _chain_head(db, head)
                if problem is None and new_head not in (head, rid):
                    out["resolved_from_race"] = head
                    head = new_head
                    continue
            return {"link_error": str(e),
                    "hint": ("The memory was recorded but not linked. Link it with "
                             f"graph(action='record_link', source_rid='{rid}', "
                             f"target_rid='{head}', link_type='{link_type}').")}
    if link_type == "supersedes":
        out["supersedes"] = head
        out["replaced_preview"] = plan["preview"]
    else:
        out["advances"] = head
        out["warning"] = (f"{head} is a {plan['chars']}-character note, so it stays visible "
                          "(linked as `advances`, not hidden). Store the changed fact as its "
                          "own short memory, and pass that memory's rid to updates= next time.")
    if plan["target"] != head:
        out["resolved_from"] = plan["target"]
    return out


# ── remember(key=...): named facts (engine 0.28, schema v56) ──
#
# A key is a stable name the writer gives one fact ("ct128/engine-version").
# The engine stores it in metadata.fact_key and an indexed column, and
# fact_key_heads(key, namespace) returns the version(s) nothing supersedes.
# A keyed write supersedes every head it finds, so two writers that raced
# are merged by the next write. Design: Fable, 2026-12-04, slice 2.


def _plan_keyed(db, key: str, namespace: str, created_at_ts, metadata: dict,
                text: str, keyed: bool = False):
    """Find the named fact's current version(s) and check the write before
    anything is recorded. Returns a plan dict, or an _err() string."""
    if not hasattr(db, "fact_key_heads"):
        return _err("key= needs named facts on this backend (embedded engine 0.28+, "
                    "fact_key_heads). Nothing was recorded.", required_engine="0.28.0")
    missing = [m for m in ("link", "get", "status_read_policy") if not hasattr(db, m)]
    if missing:
        return _err("key= needs record links on this backend (missing: "
                    f"{', '.join(missing)}). Nothing was recorded.", required_engine="0.28.0")
    if not db.status_read_policy():
        return _err(
            "key= is refused on this store: it runs the legacy read policy, so a new "
            "version would not hide the old one and recall would return both. Nothing "
            "was recorded. Operator: check verify_chains(), then "
            "set_status_read_policy(True) on the engine.")
    try:
        heads = list(db.fact_key_heads(key, namespace))
    except ValueError as e:
        raise ToolError(f"key= {e}. Nothing was recorded.") from e
    canonical = key.strip().lower()
    declared = (metadata or {}).get("fact_key")
    if declared is not None and str(declared).strip().lower() != canonical:
        raise ToolError(f"key={key!r} and metadata.fact_key={declared!r} disagree. "
                        "Nothing was recorded. Pass the name once, as key=.")
    if len(text) > _FACT_MAX_CHARS:
        return _err(f"key= names one fact, and this memory is {len(text)} characters "
                    f"(the limit is {_FACT_MAX_CHARS}). Nothing was recorded. Store the "
                    "fact on its own as a short memory, and keep the longer note unnamed.",
                    key=canonical)
    plan = {"key": canonical, "namespace": namespace, "heads": heads, "stamp": None,
            "preview": None}
    if not heads:
        return plan
    newest = db.get(heads[0]) or {}
    newest_text = newest.get("text") or ""
    if keyed and newest_text == text:
        # A keyed retry: the earlier attempt wrote this record, so it is now
        # a head. Stamp what that attempt stamped, so the engine sees the
        # same payload and returns the same rid instead of a conflict.
        plan["stamp"] = (newest.get("metadata") or {}).get("supersedes")
        return plan
    for head in heads:
        rec = newest if head == heads[0] else (db.get(head) or {})
        head_created = rec.get("created_at")
        if created_at_ts is not None and head_created is not None and created_at_ts < head_created:
            return _err(f"key= refused: created_at is earlier than the current version {head}, "
                        "and an older record cannot replace a newer one. Nothing was recorded.",
                        key=canonical, head=head)
        new_event = (metadata or {}).get("event_time_max")
        head_event = (rec.get("metadata") or {}).get("event_time_max")
        if new_event is not None and head_event is not None and new_event < head_event:
            return _err(f"key= refused: event_time is earlier than the current version's "
                        f"({head}). Nothing was recorded.", key=canonical, head=head)
    plan["stamp"] = heads[0]
    plan["preview"] = newest_text[:120]
    return plan


def _apply_keyed(db, rid: str, plan: dict) -> dict:
    """Supersede every head the plan found (and any a racing writer added
    since). The record is already written, so failures are reported."""
    out = {"key": plan["key"]}
    if not plan["heads"]:
        return out
    if plan["heads"] == [rid]:
        # An idempotent retry returned the record an earlier call wrote and
        # linked; it is still the only current version.
        out["status"] = "already_recorded"
        return out
    linked, errors, tried = [], [], {rid}

    def _link_all(targets):
        for head in targets:
            if head in tried:
                continue
            tried.add(head)
            try:
                db.link(rid, head, "supersedes")
                linked.append(head)
            except Exception as e:  # noqa: BLE001 - reported to the caller below
                if "supersede conflict" not in str(e).lower():
                    errors.append((head, str(e)))
                # A conflict means another writer replaced this head after we
                # read it; the re-read below links to its successor instead.

    _link_all(plan["heads"])
    # Lost a race (or another writer added a version meanwhile): every
    # version still current besides this one is superseded too.
    _link_all(db.fact_key_heads(plan["key"], plan["namespace"]))
    if linked:
        out["supersedes"] = linked[0]
        if len(linked) > 1:
            out["also_supersedes"] = linked[1:]
        if linked[0] == plan["stamp"] and plan["preview"] is not None:
            out["replaced_preview"] = plan["preview"]
    if errors:
        out["link_error"] = "; ".join(f"{h}: {msg}" for h, msg in errors)
        out["hint"] = ("The memory was recorded but not linked to every earlier version. "
                       f"Write the fact again with key={plan['key']!r} to merge them, or "
                       f"link with graph(action='record_link', source_rid='{rid}', "
                       f"target_rid='{errors[0][0]}', link_type='supersedes').")
    return out


def _version_chain(db, rid: str) -> list:
    """The supersedes chain rid belongs to, newest first: each version's rid,
    created_at, first line, and whether it is the current one. Empty when rid
    is in no chain (or the backend has no record links)."""
    if not hasattr(db, "linked_records"):
        return []
    head, problem = _chain_head(db, rid)
    if problem or (head == rid and not _predecessors(db, rid)):
        return []
    chain, cur, seen = [], head, set()
    while cur and cur not in seen and len(chain) < _CHAIN_CAP:
        seen.add(cur)
        rec = db.get(cur) or {}
        chain.append({
            "rid": cur,
            "created_at": rec.get("created_at"),
            "first_line": (rec.get("text") or "").split("\n", 1)[0][:120],
            "current": cur == head,
        })
        prev = _predecessors(db, cur)
        cur = prev[0] if prev else None
    return chain


_REMEMBER_ANNOTATIONS = ToolAnnotations(title="Remember", readOnlyHint=False, destructiveHint=False, idempotentHint=False, openWorldHint=False)

_UPDATES_DOC = """        updates: The rid of the memory this one REPLACES because the world
            changed (a new reading, a new status, a new version). The new
            memory is linked as its successor and recall stops returning the
            old one; history keeps it. Pass any rid in the chain: the server
            follows it to the current version. Use correct() instead when the
            old memory was WRONG. Single memory only; same namespace.
        key: A stable name for a fact that changes ("ct128/engine-version";
            lowercase letters, digits, . _ / -). The new memory replaces the
            fact's current version, found by name; memory(action="chain_head",
            key=...) returns it. One short fact (600 chars max). Single
            memory only: a memories=[...] item with key or updates is refused.
"""


if _UPDATES_ENABLED:
    def remember(
        text: str | None = None,
        memory_type: str = "semantic",
        importance: float = 0.5,
        domain: str = "general",
        source: str = "user",
        valence: float = 0.0,
        metadata: dict | None = None,
        namespace: str = "default",
        certainty: float = 0.8,
        emotional_state: str | None = None,
        memories: list[dict] | None = None,
        summary: str | None = None,
        idempotency_key: str | None = None,
        created_at: str | None = None,
        claims: list[dict] | None = None,
        event_time: str | None = None,
        updates: str | None = None,
        key: str | None = None,
        ctx: Context = None,
    ) -> str:
        return _remember_impl(
            text=text, memory_type=memory_type, importance=importance, domain=domain,
            source=source, valence=valence, metadata=metadata, namespace=namespace,
            certainty=certainty, emotional_state=emotional_state, memories=memories,
            summary=summary, idempotency_key=idempotency_key, created_at=created_at,
            claims=claims, event_time=event_time, updates=updates, key=key, ctx=ctx)

    remember.__doc__ = _remember_impl.__doc__.rstrip() + "\n" + _UPDATES_DOC
else:
    def remember(
        text: str | None = None,
        memory_type: str = "semantic",
        importance: float = 0.5,
        domain: str = "general",
        source: str = "user",
        valence: float = 0.0,
        metadata: dict | None = None,
        namespace: str = "default",
        certainty: float = 0.8,
        emotional_state: str | None = None,
        memories: list[dict] | None = None,
        summary: str | None = None,
        idempotency_key: str | None = None,
        created_at: str | None = None,
        claims: list[dict] | None = None,
        event_time: str | None = None,
        ctx: Context = None,
    ) -> str:
        return _remember_impl(
            text=text, memory_type=memory_type, importance=importance, domain=domain,
            source=source, valence=valence, metadata=metadata, namespace=namespace,
            certainty=certainty, emotional_state=emotional_state, memories=memories,
            summary=summary, idempotency_key=idempotency_key, created_at=created_at,
            claims=claims, event_time=event_time, ctx=ctx)

    remember.__doc__ = _remember_impl.__doc__

remember = mcp.tool(annotations=_REMEMBER_ANNOTATIONS)(remember)


def _with_event_time(metadata: dict | None, event_time) -> dict:
    """Stamp the record's temporal tag: metadata event_time_min/max, which
    the engine persists as columns and reads for as_of recall and for the
    validity window of every claim on the memory."""
    meta = dict(metadata or {})
    if event_time is not None and event_time != "":
        ts = _parse_timestamp(event_time, field="event_time")
        meta.setdefault("event_time_min", ts)
        meta.setdefault("event_time_max", ts)
    return meta


def _claims_with_windows(claims: list | None) -> list | None:
    """Turn "valid_from"/"valid_to" on a claim from an agent-supplied instant
    into the unix float the engine takes; other keys pass through."""
    if not claims:
        return claims
    out = []
    for c in claims:
        if not isinstance(c, dict):
            out.append(c)
            continue
        c = dict(c)
        for k in ("valid_from", "valid_to"):
            if c.get(k) not in (None, ""):
                c[k] = _parse_timestamp(c[k], field=k)
        out.append(c)
    return out


def _claims_report(report: dict) -> dict:
    """Shape the engine's attach_claims report: a count for what landed, the
    full rejected list (with reasons) because that is what the caller acts on."""
    return {
        "accepted": len(report.get("accepted", [])),
        "rejected": report.get("rejected", []),
    }


def _attach_item_claims(db, rids: list, item_claims: list) -> dict:
    """Per-item claims for a batch; keyed by index so a rejection names the item."""
    reports = {}
    for i, (rid, cl) in enumerate(zip(rids, item_claims)):
        if cl:
            reports[str(i)] = _claims_report(db.attach_claims(rid, cl))
    return reports


# ── 2. recall ──


def _decision_status(row: dict, *, history: bool = False) -> dict:
    """Keep ordinary active hits compact. Older backends may omit status."""
    fields = {}
    status = row.get("current_status")
    if status and (history or status != "active"):
        fields["current_status"] = status
    if row.get("superseded_by"):
        fields["superseded_by"] = row["superseded_by"]
    return fields


def _historical_hit(row: dict) -> dict:
    hit = {key: row.get(key) for key in ("rid", "text", "importance", "created_at")}
    hit.update(_decision_status(row, history=True))
    reasons = [why for why in row.get("why_retrieved") or []
               if isinstance(why, str) and why.startswith("as_of:")]
    if reasons:
        hit["why_retrieved"] = reasons
    return hit


@mcp.tool(annotations=ToolAnnotations(title="Recall", readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False))
def recall(
    query: str,
    top_k: int = 10,
    memory_type: str | None = None,
    domain: str | None = None,
    source: str | None = None,
    namespace: str | None = None,
    include_consolidated: bool = False,
    include_superseded: bool = False,
    expand_entities: bool = True,
    min_score_ratio: float | None = None,
    order: str | None = None,
    since: str | None = None,
    until: str | None = None,
    refine_from: str | None = None,
    refine_exclude: list[str] | None = None,
    skip_reinforce: bool = False,
    ctx: Context = None,
    episode: str | None = None,
    episode_tokens: int | None = None,
    episode_day: str | None = None,
    episode_timezone: str | None = None,
    episode_keep_tokens: int | None = None,
) -> str:
    """Search memories by semantic similarity, or refine low-confidence results.

    MODES:
    - **Search** (default): recall("project architecture decisions")
    - **Refine**: recall("PostgreSQL vs MySQL decision", refine_from="database choice", refine_exclude=["rid1"])

    ORDER: "recency" | "first_mention" (alias "chronological") |
    "certainty". Re-sorts the top_k already found; hints omitted.
    WHEN TO USE: conversation start (summarize the user's first message); when
    the user references past decisions, people, preferences, or "last time";
    when unsure about something the user assumes you know. Refine when first
    confidence < 0.5. After USING a recalled memory, reinforce it via
    memory(action="feedback", rid=..., feedback="relevant").
    For "what is the CURRENT/latest X", prefer memory(action="chain_head") —
    similarity favors the most-similar revision, not the newest.
    For "what happened <period>, in what order" ("tonight", "this week")
    use temporal(action="range") or since/until here — those words name the
    time frame, not the content; bare similarity cannot see the window.

    TRUST SIGNALS: each hit's `why_retrieved` may carry staleness warnings
    ("aged", "rarely confirmed", "superseded by a newer record"). Treat
    flagged hits as weak evidence — prefer fresher results or chain_head,
    and note the flag if you act on one anyway.

    Args:
        query: Short natural language sentence (5-10 words). NOT a keyword list. One question per call.
        top_k: Max results (default 10). 3-5 for focused, 10-20 for broad.
        memory_type: Filter: "semantic", "episodic", "procedural".
        domain: Filter: "work", "preference", "architecture", "people", etc.
        source: Filter: "user", "inference", "document", "system".
        namespace: Filter by namespace.
        include_consolidated: Include merged memories.
        include_superseded: v0.10 — recall EXCLUDES superseded records by
            default (current-by-default). Set True only for history /
            archaeology over a revision chain. When available, current_status
            and superseded_by identify replaced records and their successors.
        expand_entities: Use knowledge graph boosting (default True).
        min_score_ratio: Drop hits scoring below this fraction of the TOP hit
            (0.8 = keep only near-as-good matches). Semantic search always
            returns top_k, even when one result is relevant and the rest are
            noise; this trims the tail instead of making you judge it.
        since: Only memories from this instant on — "2026-08-01",
            "2026-08-01T14:30:00Z", "6h"/"7d" (ago), or unix seconds.
            Filters BEFORE ranking: top_k is chosen inside the window.
        until: Window end (same formats; default now). Alone = up to then.
        refine_from: Original query text. The new query refines it. With since
            or until, the date bounds apply to creation time. Older embedded
            engines without this capability reject the combination.
        refine_exclude: Memory IDs to exclude when refining.
        episode: English turns in one explicit namespace. paired uses adjacent
            replies, session also searches two session times, speaker uses those
            times without borrowing terms. Max 8. extended adds up to four turns
            to session (top_k=12, up to 512 extra text tokens). adaptive keeps a
            240-token session prefix and fills open slots with strong matches up to
            304 tokens. Max 8. adaptive_extended adds up to four more matches
            within that same total cap (top_k=12). No reinforcement or entity expansion.
            For an exact creation time, set since and until to the same created_at_unix
            string. A bare since or until date means midnight UTC.
        episode_day: YYYY-MM-DD, today, yesterday, N days ago, last Monday, or auto.
            Auto uses explicit English chat dates, otherwise searches all days. Excludes since/until.
        episode_timezone: IANA timezone for episode_day, e.g. America/Chicago. Default UTC.
        episode_tokens: Optional total episode text budget. Skips turns that do not fit.
        episode_keep_tokens: Pack this smaller cap first, then add turns up to episode_tokens.
        skip_reinforce: Don't count the hits as accessed (for hooks, audits, evals).
    """
    db = _get_db(ctx)

    # Time window, parsed up front so a bad instant fails loudly before any
    # engine call. The probe that motivated this: recall("in what order did
    # tonight's releases ship") returned six-month-old records while six
    # in-window memories written hours earlier scored zero — and passing
    # since/until to the old schema was SILENTLY DROPPED by validation, the
    # worst of the three behaviors (honored > rejected > swallowed).
    time_window: tuple[float, float] | None = None
    if episode_day is not None:
        if episode is None or since is not None or until is not None:
            raise ToolError("episode_day requires an episode mode and cannot combine with since or until")
        from .episodes import day_window, resolve_day

        zone = "UTC" if episode_timezone is None else episode_timezone
        resolved_day = resolve_day(episode_day, query, zone)
        if resolved_day is not None:
            time_window = day_window(resolved_day, zone)
    elif episode_timezone is not None:
        raise ToolError("episode_timezone requires episode_day")
    elif since is not None or until is not None:
        ts_since, ts_until = _parse_window(since, until, allow_exact=episode is not None)
        if refine_from:
            # Older engines reject the keyword. Generic **kwargs backends
            # may silently ignore it, so require an explicit parameter.
            from inspect import signature
            try:
                supports_window = "time_window" in signature(db.recall_refine).parameters
            except (AttributeError, TypeError, ValueError):
                supports_window = False
            if not supports_window:
                raise ToolError(
                    "This backend cannot apply since/until with refine_from. "
                    "Upgrade the engine or use a dated recall without refinement."
                )
        time_window = (ts_since, ts_until)

    # Pre-v0.10 feedback calls used query="" with feedback_rid — that param
    # moved to memory(action="feedback") and schema validation now drops it,
    # which would land here as a bare empty search. Name the migration.
    if (not query or not query.strip()) and not refine_from:
        raise ToolError(
            "query must be non-empty. (Recall feedback moved to "
            "memory(action='feedback', rid=..., feedback='relevant'|"
            "'irrelevant') in v0.10 — recall is now read-only.)"
        )

    if episode_tokens is not None and (episode is None or type(episode_tokens) is not int or episode_tokens < 1):
        raise ToolError("episode_tokens requires an episode mode and a positive integer")
    if episode_keep_tokens is not None and (
            type(episode_keep_tokens) is not int or episode_tokens is None
            or not 1 <= episode_keep_tokens <= episode_tokens):
        raise ToolError("episode_keep_tokens must be between 1 and the supplied episode_tokens cap")
    if episode is not None:
        if (refine_from is not None or refine_exclude is not None or include_consolidated
                or include_superseded or order is not None or min_score_ratio is not None):
            raise ToolError("episode cannot combine with history, refinement, order or score cutoff")
        if top_k < 1:
            raise ToolError("episode needs a positive top_k")
        if episode in ("adaptive", "adaptive_extended"):
            if episode_tokens is None:
                episode_tokens = 304
            if episode_keep_tokens is None:
                episode_keep_tokens = min(240, episode_tokens)
        from .episodes import episode_hits

        hits = episode_hits(db, episode, query, namespace, memory_type, domain, source,
                            time_window, episode_tokens, episode_keep_tokens)
        items = []
        limit = 12 if episode in ("extended", "adaptive_extended") else 8
        for row in hits[:min(top_k, limit)]:
            item = {k: row[k] for k in ("rid", "text", "type", "current_status")}
            item["created_at"] = _iso_utc(row["created_at"])
            item["created_at_unix"] = row["created_at"]
            meta = row.get("metadata")
            if isinstance(meta, dict):
                for key in ("speaker", "session_id", "turn_index"):
                    if isinstance(meta.get(key), str) or (key == "turn_index" and type(meta.get(key)) is int):
                        item[key] = meta[key]
            items.append(item)
        out = {"episode": episode, "count": len(items), "results": items}
        if episode_tokens is not None:
            out["episode_tokens"] = episode_tokens
        if episode_keep_tokens is not None:
            out["episode_keep_tokens"] = episode_keep_tokens
        if episode_day is not None and episode_day.strip().casefold() == "auto":
            out["inferred_day"] = resolved_day
        if episode_day is not None and time_window is not None:
            import math

            out["time_window"] = {
                "day": resolved_day, "timezone": zone, "since": _iso_utc(time_window[0]),
                "until_exclusive": _iso_utc(math.nextafter(time_window[1], math.inf)),
            }
        elif time_window is not None:
            out["time_window"] = {"since": _iso_utc(time_window[0]), "until": _iso_utc(time_window[1])}
            if time_window[0] == time_window[1]:
                out["time_window"]["exact_unix"] = time_window[0]
        return json.dumps(out)

    # skip_reinforce: refused where it can't be honoured, never ignored. A
    # caller that asked not to touch access counts and got them bumped
    # would skew exactly the ranking signal it was trying to leave alone.
    reinforce_kw = {}
    if skip_reinforce:
        if refine_from:
            raise ToolError("skip_reinforce cannot be combined with refine_from: the engine's "
                            "refine path has no such option")
        import inspect as _inspect

        for _m in ("recall", "recall_with_response"):
            try:
                _ok = "skip_reinforce" in _inspect.signature(getattr(db, _m)).parameters
            except (AttributeError, ValueError, TypeError):
                _ok = False
            if not _ok:
                return _err("skip_reinforce needs the embedded engine; this backend "
                            f"({type(db).__name__}) would count the hits as accessed "
                            "anyway. Nothing was read.")
        reinforce_kw = {"skip_reinforce": True}

    # Refine mode
    if refine_from:
        original_emb = db.embed(refine_from)
        response = db.recall_refine(
            original_query_embedding=original_emb, refinement_text=query,
            original_rids=refine_exclude or [], top_k=top_k,
            namespace=namespace, domain=domain, source=source,
            **({"time_window": time_window} if time_window is not None else {}),
        )
        items = [
            {"rid": r["rid"], "text": r["text"], "type": r["type"],
             "score": round(r["score"], 4),
             "importance": round(r["importance"], _FLOAT_ROUND_PLACES),
             "created_at": r["created_at"], **_decision_status(r)}
            for r in response["results"]
        ]
        hints = [
            {"hint_type": h["hint_type"], "suggestion": h["suggestion"], "related_entities": h["related_entities"]}
            for h in response["hints"]
        ]
        out = {
            "count": len(items), "results": items,
            "confidence": round(response["confidence"], 4), "hints": hints,
        }
        if time_window is not None:
            out["time_window"] = {"since": _iso_utc(time_window[0]),
                                  "until": _iso_utc(time_window[1])}
        return json.dumps(_attach_conflict_delta(db, out))

    # ORDER re-sorts the final top_k: "relevance" (default), "certainty",
    # "recency", or "first_mention" (ascending; "chronological" is an alias).
    #
    # Only row-level `db.recall()` implements it — `db.recall_with_response()`,
    # the default path here, does not. Rather than accept the argument and let
    # it do nothing on the common path (the failure this fixes: `order` was not
    # a parameter at all, so passing it was silently ignored), an explicit
    # order routes through `db.recall()`, which is the same escape hatch
    # `include_superseded` already uses. The cost is the hints envelope, which
    # that path does not produce; that is stated rather than hidden.
    _ORDERS = ("relevance", "certainty", "recency", "first_mention", "chronological")
    if order is not None:
        if order not in _ORDERS:
            raise ToolError(
                f"order must be one of {', '.join(_ORDERS)} (got {order!r})")
        if refine_from:
            raise ToolError("order is not supported when refining; refine first, then recall with order")

    # Opt-in rerank (YANTRIKDB_RERANK=on attaches one at start). Not with
    # min_score_ratio: that cutoff is relative to the engine score, and the
    # reranked order no longer follows it, so the cut would drop arbitrary
    # hits. The engine refuses the combination too.
    has_reranker = reranker_attached(db)
    rerank_kw = {"rerank": True} if (has_reranker and min_score_ratio is None) else {}

    # Search mode (default)
    if include_superseded or (order is not None and order != "relevance"):
        # recall_with_response has no include_superseded flag (gap reported
        # to core 2026-07-17) — the archaeology path goes through db.recall,
        # which returns the same per-item fields minus the hints envelope.
        rows = db.recall(
            query=query, top_k=top_k, memory_type=memory_type,
            include_consolidated=include_consolidated,
            expand_entities=expand_entities,
            namespace=namespace, domain=domain, source=source,
            include_superseded=include_superseded,
            order=order,
            time_window=time_window,
            **rerank_kw,
            **reinforce_kw,
        )
        response = {
            "results": rows or [],
            "confidence": max((r.get("score", 0.0) for r in rows or []), default=0.0),
            "hints": [],
        }
    else:
        response = db.recall_with_response(
            query=query, top_k=top_k, memory_type=memory_type,
            include_consolidated=include_consolidated, expand_entities=expand_entities,
            namespace=namespace, domain=domain, source=source,
            time_window=time_window,
            **rerank_kw,
            **reinforce_kw,
        )
    # Relative score cutoff, applied CLIENT-SIDE on purpose.
    #
    # Engine v0.13 added `min_score_ratio=` to row-level db.recall(), but NOT
    # to db.recall_with_response() — the path this tool takes by default. Using
    # the engine param would make the filter work only when
    # include_superseded=True, i.e. a parameter that silently does nothing on
    # the common path. Absent beats advertised-but-inert (agreement #6).
    #
    # Filtering here is equivalent, not an approximation: verified against
    # engine 0.13.4 at ratios 0.5 / 0.8 / 0.95 — identical result sets, because
    # the engine also filters after ranking rather than backfilling to top_k.
    # Client-side additionally works on ANY engine >= our floor and on the
    # HTTP cluster backend, neither of which carries the new kwarg.
    filtered_by_ratio = 0
    if min_score_ratio is not None:
        if not 0.0 < min_score_ratio <= 1.0:
            raise ToolError("min_score_ratio must be > 0 and <= 1 (e.g. 0.8)")
        rows_in = response.get("results") or []
        top = max((r.get("score", 0.0) for r in rows_in), default=0.0)
        if top > 0:
            kept = [r for r in rows_in if r.get("score", 0.0) >= min_score_ratio * top]
            filtered_by_ratio = len(rows_in) - len(kept)
            response["results"] = kept

    items = []
    for r in response["results"]:
        item = {
            "rid": r["rid"], "text": r["text"], "type": r["type"],
            # A1: round importance — engine emits a raw temporal-decay float
            # like 0.8955510184601201; three places is well past what any
            # agent reasons over. score stays at 4 (ranking granularity).
            "score": round(r["score"], 4),
            "importance": round(r["importance"], _FLOAT_ROUND_PLACES),
            "why_retrieved": r["why_retrieved"],
            "emotional_state": r.get("emotional_state"),
        }
        item.update(_decision_status(r, history=include_superseded))
        # Named facts: a hit that is a version of a named fact carries its
        # key, so the caller can pass it straight back to remember(key=).
        hit_md = r.get("metadata")
        if isinstance(hit_md, dict) and isinstance(hit_md.get("fact_key"), str):
            item["key"] = hit_md["fact_key"]
        # created_at — reported by yantrikdb-core 2026-08-12 as dropped by this
        # projection, and it is the highest-value field we were discarding.
        #
        # recall ranks by SIMILARITY, not time. This same layer emits a hint
        # saying exactly that ("for the exact latest entry use chain_head")
        # while withholding the timestamps a caller needs to act on it — the
        # ranking was both wrong AND unauditable. Core's measured case: rank 1
        # was a March blob claiming "v0.1.0", rank 2 was that day's correct
        # record. With dates visible the caller picks correctly DESPITE the
        # imperfect ranking. One field turns an unrecoverable failure into a
        # recoverable one.
        #
        # Emitted as ISO-8601 UTC rather than the raw float: "2026-03-14T…" is
        # instantly comparable to "today" by a reader that does no arithmetic,
        # which is the entire point. Raw epoch seconds are preserved alongside
        # for callers doing real comparisons.
        created = r.get("created_at")
        if created is not None:
            item["created_at"] = _iso_utc(created)
            item["created_at_unix"] = round(float(created), 3)
        # similarity — core's minimum ask for the scores breakdown. This is
        # what actually EXPLAINS a ranking; `score` is the blended value, so
        # two hits can share a score for entirely different reasons. Prose
        # (why_retrieved) stays ALONGSIDE the numbers, never instead of them.
        scores = r.get("scores") or {}
        if "similarity" in scores:
            item["similarity"] = round(scores["similarity"], 4)
        if r.get("rerank_score") is not None:
            item["rerank_score"] = round(r["rerank_score"], 4)
        # A3: prune only the allowlisted safe null (emotional_state).
        items.append(_prune_nulls(item, _RECALL_PRUNABLE_NULLS))
    hints = [
        {"hint_type": h["hint_type"], "suggestion": h["suggestion"]}
        for h in response["hints"]
    ]
    out = {
        "count": len(items), "results": items,
        "confidence": round(response["confidence"], 4),
        "hints": hints,
    }
    if time_window is not None:
        # Echoed so the caller can SEE the filter was applied — the failure
        # mode this replaces was a window silently ignored, which is
        # indistinguishable from a window honored over a dense corpus.
        out["time_window"] = {"since": _iso_utc(time_window[0]),
                              "until": _iso_utc(time_window[1])}
    # Say so when the cutoff dropped hits. Otherwise a filtered result reads
    # like "the substrate barely knows this", and the agent's next move is a
    # broader re-query it doesn't need — or a wrong conclusion about coverage.
    if filtered_by_ratio:
        out["filtered_by_min_score_ratio"] = filtered_by_ratio
    rerank_block = _rerank_block(response, has_reranker, bool(rerank_kw))
    if rerank_block:
        out["rerank"] = rerank_block
    return json.dumps(_attach_conflict_delta(db, out))


_FALLBACK_STAMP = "rerank fallback, plain recall order: "
_RERANKED_STAMP = re.compile(r"^reranked by (.+) \(engine rank ")
# The engine's timeline rule (a "now"/"latest" query gets its head newest
# first) stamps each row it moved.
_TIMELINE_STAMP = re.compile(
    r'^timeline: the query asks for the current state \("(.+?)"\), so the top (\d+) '
)


def _rerank_block(response: dict, attached: bool, requested: bool) -> dict | None:
    """What the rerank stage did, for the caller to see. `recall_with_response`
    carries the engine's report; the row path (`order=` / `include_superseded`)
    returns rows only, so the block is read off their `why_retrieved` stamps.
    When a reranker is attached but this call skipped it (min_score_ratio),
    say so rather than look identical to a server without one. `timeline`
    appears only when the engine's timeline rule fired."""
    if not attached:
        return None
    if not requested:
        return {"applied": False, "skipped": "min_score_ratio"}
    report = response.get("rerank")
    if report:
        block = {"model": report["model"], "applied": report["applied"],
                 "pool": report["pool"], "ms": round(report["ms"], 1)}
        if report.get("fallback"):
            block["fallback"] = report["fallback"]
        if report.get("timeline"):
            block["timeline"] = report["timeline"]
        return block
    block = {"applied": False}
    for row in response.get("results") or []:
        for why in row.get("why_retrieved") or []:
            m = _RERANKED_STAMP.match(why)
            t = _TIMELINE_STAMP.match(why)
            if m:
                block.update(applied=True, model=m.group(1))
            elif t:
                # Rows the rule left in place carry no stamp, so this path
                # knows the rule fired only when it moved something.
                timeline = block.setdefault(
                    "timeline", {"trigger": t.group(1), "window": int(t.group(2)), "moved": 0})
                timeline["moved"] += 1
            elif why.startswith(_FALLBACK_STAMP):
                block["fallback"] = why[len(_FALLBACK_STAMP):]
    return block


# ── 3. forget ──


@mcp.tool(annotations=ToolAnnotations(title="Forget", readOnlyHint=False, destructiveHint=True, idempotentHint=True, openWorldHint=False))
def forget(
    rid: str | None = None,
    rids: list[str] | None = None,
    ctx: Context = None,
) -> str:
    """Permanently forget (tombstone) one or more memories.

    WHEN TO USE: When the user explicitly asks to forget something, or when a memory
    is clearly wrong and correction isn't appropriate. Prefer `correct` over `forget`
    when the memory just needs updating.

    Args:
        rid: Single memory ID to forget.
        rids: List of memory IDs to forget (batch mode).
    """
    if not rid and not rids:
        raise ToolError("rid or rids required")

    db = _get_db(ctx)
    if rids:
        forgotten = 0
        for r in rids:
            if db.forget(r):
                forgotten += 1
        return json.dumps({"forgotten": forgotten, "total": len(rids)})

    result = db.forget(rid)
    return json.dumps({"rid": rid, "forgotten": result})


# ── 4. correct ──


@mcp.tool(annotations=ToolAnnotations(title="Correct", readOnlyHint=False, destructiveHint=True, idempotentHint=False, openWorldHint=False))
def correct(
    rid: str,
    reason: str,
    new_text: str | None = None,
    new_importance: float | None = None,
    new_valence: float | None = None,
    metadata_merge: dict | None = None,
    ctx: Context = None,
) -> str:
    """Correct an existing memory in-place with a revision-history entry
    (engine v0.7.20+, Issue #47).

    WHEN TO USE: When the user corrects a recalled fact.
    - "Actually, we're using Python 3.12, not 3.11" → correct the memory.

    Preserves history via an append-only revision entry keyed on `reason`.
    Entity relationships stay attached to the same rid (in-place mutation,
    not a tombstone+new-rid dance).

    Args:
        rid: The memory ID to correct.
        reason: **Required** — why the correction was made. Non-empty.
            Recorded on the revision-history entry so future recall +
            audit can reconstruct why the memory changed.
        new_text: Optional new text (pass None to keep existing).
        new_importance: Optional updated importance (0.0-1.0).
        new_valence: Optional updated valence (-1.0 to 1.0).
        metadata_merge: Optional dict to merge into existing metadata
            (None = keep as-is).
    """
    if not reason or not reason.strip():
        raise ToolError("reason must be non-empty")
    if new_text is not None and not new_text.strip():
        raise ToolError("new_text may be omitted, but if provided must be non-empty")

    db = _get_db(ctx)
    try:
        result = db.correct(
            rid,
            reason.strip(),
            new_text=(new_text.strip() if new_text else None),
            metadata_merge=metadata_merge,
            new_importance=new_importance,
            new_valence=new_valence,
        )
    except Exception as e:
        return _err(str(e), rid=rid)
    # v0.7.20+ mutates in place: corrected_rid == rid. Return both for
    # backward-compatible response shape.
    return json.dumps({
        "rid": result.get("corrected_rid") or rid,
        "corrected_rid": result.get("corrected_rid") or rid,
        "original_rid": result.get("original_rid") or rid,
        "reason": reason.strip(),
    })


# ── 5. think ──


@mcp.tool(annotations=ToolAnnotations(title="Think", readOnlyHint=False, destructiveHint=False, idempotentHint=False, openWorldHint=False))
def think(
    run_consolidation: bool = True,
    run_conflict_scan: bool = True,
    run_pattern_mining: bool = False,
    consolidation_time_window_days: float = 7.0,
    consolidation_limit: int = 5,
    maintenance_cycle: bool = False,
    last_cycle_only: bool = False,
    dry_run: bool | None = None,
    burn_down_conflicts: bool = True,
    prune_triggers_too: bool = True,
    max_pending_triggers: int = 64,
    recalibrate_importance: bool = True,
    backfill_entities: bool = True,
    auto_relate_in_cycle: bool = True,
    max_auto_relate_edges: int = 500,
    split_oversized: bool = False,
    split_min_chars: int = 1500,
    repair_artifacts: bool = False,
    maintenance_op: str | None = None,
    ctx: Context = None,
) -> str:
    """Run incremental cognitive maintenance — processes a small batch per call.

    DESIGNED TO BE CALLED OFTEN: Each call processes ~5 memories (configurable).
    Running regularly (e.g. at end of conversation) gradually maintains the
    entire database without blocking. Safe to call frequently.

    MODES:
    - Default: incremental think() — consolidation + conflict scan + (optional)
      pattern mining on a small batch.
    - maintenance_cycle=True: run the v0.9.0 autonomous-hygiene "sleep cycle" —
      think + burn-down-conflicts + prune-triggers + recalibrate-importance +
      backfill-entities + auto-relate (+ optional split_oversized + repair_artifacts).
    - last_cycle_only=True: just fetch the last persisted maintenance-cycle
      summary (read-only, no work performed).
    - maintenance_op="backfill_entities"|"rebuild_vec_index"|"rebuild_graph_index":
      run ONE targeted index-maintenance op and return. (Moved here from
      stats in v0.10 so stats could become read-only.)

    Args:
        run_consolidation: Merge similar memories (default on).
        run_conflict_scan: Detect contradictions (default on).
        run_pattern_mining: Mine cross-domain patterns (default off, slow).
        consolidation_time_window_days: Only consolidate memories within this
            window (default 7 days).
        consolidation_limit: Batch size — max memories to process per call
            (default 5). Keep small for fast returns.
        maintenance_cycle: Run the full autonomous hygiene cycle instead.
        last_cycle_only: Just fetch the last cycle summary (read-only).
        dry_run: For maintenance_cycle — preview without persisting changes.
        burn_down_conflicts / prune_triggers_too / max_pending_triggers /
        recalibrate_importance / backfill_entities / auto_relate_in_cycle /
        max_auto_relate_edges / split_oversized / split_min_chars /
        repair_artifacts: Maintenance-cycle knobs.
    """
    db = _get_db(ctx)

    # Targeted index-maintenance op (moved from stats in v0.10)
    if maintenance_op is not None:
        valid_ops = ("backfill_entities", "rebuild_vec_index", "rebuild_graph_index")
        if maintenance_op not in valid_ops:
            raise ToolError(f"maintenance_op must be one of {valid_ops}")
        t0 = time.time()
        if maintenance_op == "backfill_entities":
            result = db.backfill_memory_entities()
        elif maintenance_op == "rebuild_vec_index":
            db.rebuild_vec_index()
            result = "ok"
        else:
            db.rebuild_graph_index()
            result = "ok"
        elapsed_ms = round((time.time() - t0) * 1000, 1)
        return json.dumps({"action": maintenance_op, "result": result, "elapsed_ms": elapsed_ms})

    # last_cycle_only — read-only short-circuit
    if last_cycle_only:
        last = db.last_maintenance_cycle()
        return json.dumps({"last_maintenance_cycle": last})

    # Full v0.9.0 maintenance cycle
    # dry_run semantics after the 2026-08-15 incident: None (the default)
    # means "preview" for the maintenance cycle — the safe default — and is
    # simply absent for incremental think, which has no dry form. An
    # EXPLICIT dry_run=True on an incremental think is a caller who believes
    # they are previewing a pass that would actually mutate (consolidation
    # merges, conflict scan writes rows): refuse loudly, never run wet
    # under a preview-shaped call.
    if dry_run is True and not maintenance_cycle and not last_cycle_only and not maintenance_op:
        raise ToolError(
            "dry_run applies only to maintenance_cycle=True. A plain think() "
            "pass has no dry form (consolidation and conflict scanning both "
            "write). Call think(maintenance_cycle=True, dry_run=True) for a "
            "preview, or omit dry_run to acknowledge the mutation."
        )
    effective_dry = True if dry_run is None else dry_run

    if maintenance_cycle:
        result = db.run_maintenance_cycle(
            run_think=run_consolidation,
            burn_down_conflicts=burn_down_conflicts,
            prune_triggers=prune_triggers_too,
            max_pending_triggers=max_pending_triggers,
            recalibrate_importance=recalibrate_importance,
            backfill_entities=backfill_entities,
            auto_relate=auto_relate_in_cycle,
            max_auto_relate_edges=max_auto_relate_edges,
            split_oversized=split_oversized,
            split_min_chars=split_min_chars,
            repair_artifacts=repair_artifacts,
            # THE 2026-08-15 INCIDENT LINE. This parameter was accepted,
            # documented ("preview without persisting"), defaulted True — and
            # never passed. A "dry" call auto-resolved 15 conflicts and
            # tombstoned 13 live records on the production store (restored
            # same day, metadata.restored_from). Requires engine >= the build
            # carrying MaintenanceCycleConfig.dry_run; older engines raise
            # TypeError here rather than silently running wet, which is the
            # correct failure.
            dry_run=effective_dry,
        )
        return json.dumps(_refresh_after_think(
            db, {"maintenance_cycle": result if isinstance(result, dict) else {"result": result}}))

    # Default incremental think()
    config = {
        "run_consolidation": run_consolidation,
        "run_conflict_scan": run_conflict_scan,
        "run_pattern_mining": run_pattern_mining,
        "consolidation_time_window_days": consolidation_time_window_days,
        "consolidation_limit": consolidation_limit,
        "min_active_memories": 5,
    }
    result = db.think(config)
    # Also fetch patterns since they're often needed right after think
    pattern_list = db.get_patterns(status="active", limit=10)
    triggers = [
        {"trigger_type": t["trigger_type"], "reason": t["reason"],
         "urgency": t["urgency"], "suggested_action": t["suggested_action"]}
        for t in result["triggers"]
    ]
    return json.dumps(_refresh_after_think(db, {
        "triggers": triggers,
        "consolidation_count": result["consolidation_count"],
        "conflicts_found": result["conflicts_found"],
        "patterns_new": result["patterns_new"],
        "patterns_updated": result["patterns_updated"],
        "expired_triggers": result["expired_triggers"],
        "duration_ms": round(result["duration_ms"], 2),
        "patterns": pattern_list[:5] if pattern_list else [],
    }))


# ── 6. memory ──


@mcp.tool(annotations=ToolAnnotations(title="Memory", readOnlyHint=False, destructiveHint=False, idempotentHint=False, openWorldHint=False))
def memory(
    action: str,
    rid: str | None = None,
    importance: float | None = None,
    limit: int = 50,
    offset: int = 0,
    domain: str | None = None,
    memory_type: str | None = None,
    namespace: str | None = None,
    sort_by: str = "created_at",
    text_contains: str | None = None,
    feedback: str | None = None,
    feedback_query: str | None = None,
    feedback_score: float | None = None,
    feedback_rank: int | None = None,
    key: str | None = None,
    ctx: Context = None,
) -> str:
    """Manage individual memories: get, list, search, update importance, archive,
    hydrate, relevance feedback, a chain's or named fact's current value, history.

    ACTIONS:
    - "get":               Retrieve a single memory by rid.
    - "list":              Browse memories with filters.
    - "search":            Keyword substring search.
    - "update_importance": Change a memory's importance score.
    - "archive":           Move to cold storage.
    - "hydrate":           Restore archived memory.
    - "feedback":          Relevance feedback on a recalled memory
                           (needs rid + feedback="relevant"|"irrelevant").
                           Call after USING a recalled memory; it tunes future
                           retrieval.
    - "chain_head":        The CURRENT value of a chain-shaped namespace
                           (narrative / decision / config chains). Use this —
                           not recall — for "what is the current/latest X":
                           similarity search favors the most-similar revision,
                           chain_head returns the newest.
    - "history":           Revision history for a single rid (needs rid).

    Args:
        See action docs above. Also:
        namespace: For chain_head: the chain-shaped namespace.
        key: For chain_head: a fact's name, as given to remember(key=).
        rid: Required for history/feedback — the record acted on.
        feedback: For feedback — "relevant" or "irrelevant".
        feedback_query: For feedback — the query that surfaced the memory.
        feedback_score / feedback_rank: For feedback — retrieval context.
    """
    valid = ("get", "list", "search", "update_importance", "archive", "hydrate",
             "feedback", "chain_head", "history")
    if action not in valid:
        raise ToolError(f"action must be one of {valid}")

    if action == "feedback":
        if not rid:
            raise ToolError("rid required for feedback")
        if feedback not in ("relevant", "irrelevant"):
            raise ToolError("feedback must be 'relevant' or 'irrelevant'")
        db = _get_db(ctx)
        db.recall_feedback(
            rid=rid, feedback=feedback, query_text=feedback_query or None,
            score_at_retrieval=feedback_score, rank_at_retrieval=feedback_rank,
        )
        return json.dumps({"rid": rid, "feedback": feedback, "status": "recorded"})

    db = _get_db(ctx)

    if action == "get":
        if not rid:
            raise ToolError("rid required for get")
        mem = db.get(rid)
        if mem is None:
            return _err("Memory not found", rid=rid)
        return json.dumps({
            "rid": mem["rid"], "text": mem["text"], "type": mem["type"],
            "importance": mem["importance"], "valence": mem["valence"],
            "created_at": mem["created_at"], "last_access": mem["last_access"],
            "consolidation_status": mem["consolidation_status"],
            "storage_tier": mem["storage_tier"], "metadata": mem["metadata"],
            "certainty": mem["certainty"], "domain": mem["domain"],
            "source": mem["source"], "emotional_state": mem["emotional_state"],
        })

    if action == "list":
        limit = max(1, min(200, limit))
        result = db.list_memories(limit=limit, offset=max(0, offset), domain=domain,
                                  memory_type=memory_type, namespace=namespace, sort_by=sort_by)
        items = [
            {"rid": m["rid"], "type": m["type"], "text": m["text"],
             "importance": m["importance"], "domain": m["domain"],
             "created_at": m["created_at"], "namespace": m["namespace"]}
            for m in result["memories"]
        ]
        return json.dumps({"count": len(items), "total": result["total"], "offset": result["offset"], "memories": items})

    if action == "search":
        if not text_contains or not text_contains.strip():
            raise ToolError("text_contains required for search")
        needle = text_contains.strip().lower()
        limit = max(1, min(200, limit))
        # Fetch in pages and filter client-side
        matched = []
        scan_offset = 0
        batch_size = 200
        while len(matched) < limit:
            result = db.list_memories(limit=batch_size, offset=scan_offset, domain=domain,
                                      memory_type=memory_type, namespace=namespace, sort_by="created_at")
            if not result["memories"]:
                break
            for m in result["memories"]:
                if needle in m["text"].lower():
                    matched.append({
                        "rid": m["rid"], "type": m["type"], "text": m["text"],
                        "importance": m["importance"], "domain": m["domain"],
                        "created_at": m["created_at"]})
                    if len(matched) >= limit:
                        break
            scan_offset += batch_size
            if scan_offset >= result["total"]:
                break
        return json.dumps({"count": len(matched), "query": text_contains, "memories": matched})

    if action == "update_importance":
        if not rid:
            raise ToolError("rid required")
        if importance is None:
            raise ToolError("importance required")
        mem = db.get(rid)
        if mem is None:
            return _err("Memory not found", rid=rid)
        # Engine v0.7.20+ signature: reason is required + first positional
        # after rid; new_text is optional (we keep the existing text here
        # since this action only mutates importance).
        result = db.correct(
            rid,
            f"Importance adjusted from {mem['importance']} to {importance}",
            new_importance=max(0.0, min(1.0, importance)),
        )
        corrected_rid = result.get("corrected_rid") or rid
        return json.dumps({"rid": corrected_rid, "old_importance": mem["importance"],
                           "new_importance": importance, "status": "updated"})

    if action == "archive":
        if not rid:
            raise ToolError("rid required")
        archived = db.archive(rid)
        if not archived:
            return _err(f"Memory '{rid}' not found or already archived")
        return json.dumps({"archived": rid, "status": "cold"})

    if action == "hydrate":
        if not rid:
            raise ToolError("rid required")
        hydrated = db.hydrate(rid)
        if not hydrated:
            return _err(f"Memory '{rid}' not found or already hot")
        return json.dumps({"hydrated": rid, "status": "hot"})

    if action == "chain_head" and key:
        return _keyed_head(db, key, namespace or "default")

    if action == "chain_head":
        if not namespace:
            raise ToolError("namespace (or key) required for chain_head")
        head = db.chain_head(namespace)
        if head is None:
            return _err(f"no chain head in namespace {namespace!r}", namespace=namespace)
        return json.dumps(head if isinstance(head, dict) else {"head": head})

    if action == "history":
        if not rid:
            raise ToolError("rid required for history")
        revs = db.history(rid)
        out = {"rid": rid, "count": len(revs or []), "revisions": revs or []}
        chain = _version_chain(db, rid)
        if chain:
            out["chain"] = chain
        return json.dumps(out)


def _keyed_head(db, key: str, namespace: str) -> str:
    """memory(action="chain_head", key=...): the named fact's current version."""
    if not hasattr(db, "fact_key_heads"):
        return _err("chain_head with key= needs named facts (embedded engine 0.28+).",
                    required_engine="0.28.0")
    try:
        heads = list(db.fact_key_heads(key, namespace))
    except ValueError as e:
        raise ToolError(f"key= {e}") from e
    canonical = key.strip().lower()
    if not heads:
        return _err(f"no current memory is named {canonical!r} in namespace {namespace!r}",
                    key=canonical, namespace=namespace)
    rec = db.get(heads[0]) or {}
    out = {"key": canonical, "rid": heads[0], "text": rec.get("text"),
           "namespace": namespace}
    created = rec.get("created_at")
    if created is not None:
        out["created_at"] = _iso_utc(created)
    if len(heads) > 1:
        out["other_current"] = heads[1:]
        out["note"] = (f"{len(heads)} versions are current (two writers raced). The "
                       f"newest is shown; the next remember(key={canonical!r}) merges them.")
    return json.dumps(out)


# ── 7. graph ──


@mcp.tool(annotations=ToolAnnotations(title="Graph", readOnlyHint=False, destructiveHint=False, idempotentHint=False, openWorldHint=False))
def graph(
    action: str,
    entity: str | None = None,
    target: str | None = None,
    relationship: str = "related_to",
    weight: float = 1.0,
    rid: str | None = None,
    pattern: str | None = None,
    limit: int = 20,
    days: float = 90.0,
    namespace: str | None = None,
    # v0.9.0: record-to-record link primitives + auto_relate
    source_rid: str | None = None,
    target_rid: str | None = None,
    link_type: str | None = None,
    direction: str = "both",
    dry_run: bool = True,
    max_edges: int = 500,
    query: str | None = None,
    top_k: int = 10,
    expand_links: int = 1,
    ctx: Context = None,
) -> str:
    """Knowledge graph operations — entity relationships, memory↔entity links,
    record-to-record links, co-occurrence auto-relate, and link-expanded recall.

    ACTIONS:
    - "relate":           Entity↔entity relationship (legacy).
    - "edges":            Get all relationships for entity.
    - "link":             Link a memory (rid) to an entity (legacy).
    - "search":           Find entities by pattern.
    - "profile":          Rich entity profile.
    - "depth":            How deeply the system knows an entity.
    - "auto_relate":      v0.8.0 — co-occurrence-driven edge backfill.
                          Set dry_run=False to persist.
    - "record_link":      v0.9.0 — add a record-to-record link
                          (needs source_rid + target_rid + link_type).
    - "record_unlink":    v0.9.0 — remove a record-to-record link.
    - "linked_records":   v0.9.0 — traverse links from rid (direction =
                          "outbound" | "inbound" | "both", optional link_type filter).
    - "recall_with_links": v0.9.0 — semantic recall with N-hop link expansion.

    Args:
        action: One of the actions above.
        entity / target / relationship / weight / rid / pattern / limit /
        days / namespace: Legacy entity-graph args.
        source_rid / target_rid / link_type: For record_link / record_unlink.
        direction: For linked_records — "outbound" / "inbound" / "both".
        dry_run: For auto_relate — preview without persisting.
        max_edges: For auto_relate — cap edges proposed/created.
        query: For recall_with_links — natural language search.
        top_k: For recall_with_links — max seed results.
        expand_links: For recall_with_links — hop budget for traversal.
    """
    valid = ("relate", "edges", "link", "search", "profile", "depth",
             "auto_relate", "record_link", "record_unlink",
             "linked_records", "recall_with_links")
    if action not in valid:
        raise ToolError(f"action must be one of {valid}")

    db = _get_db(ctx)

    if action == "relate":
        if not entity or not target:
            raise ToolError("entity and target required for relate")
        edge_id = db.relate(entity, target, relationship, weight)
        return json.dumps({"edge_id": edge_id, "source": entity, "target": target, "relationship": relationship})

    if action == "edges":
        if not entity:
            raise ToolError("entity required")
        edges = db.get_edges(entity)
        items = [{"edge_id": e["edge_id"], "src": e["src"], "dst": e["dst"],
                  "rel_type": e["rel_type"], "weight": e["weight"]} for e in edges]
        return json.dumps({"entity": entity, "count": len(items), "edges": items})

    if action == "link":
        if not rid or not entity:
            raise ToolError("rid and entity required for link")
        try:
            db.link_memory_entity(rid, entity)
            return json.dumps({"rid": rid, "entity": entity, "linked": True})
        except Exception as e:
            return _err(str(e), rid=rid, entity=entity)

    if action == "search":
        if not pattern:
            raise ToolError("pattern required for search")
        entities = db.search_entities(pattern=pattern, limit=limit)
        items = [{"name": e["name"], "type": e.get("entity_type"),
                  "mention_count": e.get("mention_count", 0)} for e in entities]
        return json.dumps({"pattern": pattern, "count": len(items), "entities": items})

    if action == "profile":
        if not entity:
            raise ToolError("entity required")
        profile = db.entity_profile(entity, days, namespace)
        return json.dumps(profile)

    if action == "depth":
        if not entity:
            raise ToolError("entity required")
        depth = db.relationship_depth(entity, namespace)
        return json.dumps(depth)

    if action == "auto_relate":
        result = db.auto_relate(dry_run=dry_run, max_edges=max_edges)
        return json.dumps(result if isinstance(result, dict) else {"result": result})

    if action == "record_link":
        if not source_rid or not target_rid:
            raise ToolError("source_rid and target_rid required for record_link")
        # Creation keeps its default; None here means "unspecified", which
        # for a CREATE is related_to (the old param-level default).
        eff_link_type = link_type or "related_to"
        link_id = db.link(source_rid, target_rid, eff_link_type)
        return json.dumps({
            "link_id": link_id, "source_rid": source_rid,
            "target_rid": target_rid, "link_type": eff_link_type,
        })

    if action == "record_unlink":
        if not source_rid or not target_rid:
            raise ToolError("source_rid and target_rid required for record_unlink")
        removed = db.unlink(source_rid, target_rid, link_type or "related_to")
        return json.dumps({"removed": removed})

    if action == "linked_records":
        if not rid:
            raise ToolError("rid required for linked_records")
        if direction not in ("outbound", "inbound", "both"):
            raise ToolError("direction must be 'outbound', 'inbound', or 'both'")
        # Filter semantics fixed: None = all types; an EXPLICIT value —
        # including "related_to", the most common type and previously
        # indistinguishable from the default and silently unfiltered —
        # now actually filters.
        rows = db.linked_records(rid, direction=direction, link_type=link_type)
        return json.dumps({"rid": rid, "direction": direction, "count": len(rows or []), "linked": rows or []})

    if action == "recall_with_links":
        if not query:
            raise ToolError("query required for recall_with_links")
        result = db.recall_with_links(
            query=query, top_k=top_k, expand_links=expand_links,
            namespace=namespace,
        )
        return json.dumps(result if isinstance(result, dict) else {"results": result})


# ── 8. conflict ──


@mcp.tool(annotations=ToolAnnotations(title="Conflict", readOnlyHint=False, destructiveHint=True, idempotentHint=False, openWorldHint=False))
def conflict(
    action: str = "list",
    conflict_id: str | None = None,
    status: str | None = None,
    strategy: str | None = None,
    winner_rid: str | None = None,
    new_text: str | None = None,
    resolution_note: str | None = None,
    new_type: str | None = None,
    limit: int = 10,
    dry_run: bool = True,
    ctx: Context = None,
) -> str:
    """Manage memory conflicts (contradictions) — list, resolve, dismiss,
    reclassify, or batch-burn-down the unambiguous ones (v0.8.0+).

    ACTIONS:
    - "list":        List conflicts. Optional status filter.
    - "get":         Get single conflict by conflict_id.
    - "resolve":     Resolve with strategy: "keep_a"/"keep_b"/"keep_both"/"merge"/"dismiss".
    - "reclassify":  Reclassify conflict type.
    - "auto_resolve": v0.8.0 — burn down unambiguous conflicts in one pass.
                     Set dry_run=False to actually persist.

    Args:
        action: "list", "get", "resolve", "reclassify", "auto_resolve".
        conflict_id / status / strategy / winner_rid / new_text / resolution_note /
        new_type / limit: see action docs above.
        dry_run: For auto_resolve — preview without persisting.
    """
    valid = ("list", "get", "resolve", "reclassify", "auto_resolve")
    if action not in valid:
        raise ToolError(f"action must be one of {valid}")

    db = _get_db(ctx)

    if action == "auto_resolve":
        result = db.auto_resolve_conflicts(dry_run=dry_run)
        return json.dumps(result if isinstance(result, dict) else {"result": result})

    if action == "list":
        conflict_list = db.get_conflicts(status=status, limit=limit)
        items = [
            {"conflict_id": c["conflict_id"], "conflict_type": c["conflict_type"],
             "priority": c["priority"], "status": c["status"],
             "memory_a": c["memory_a"], "memory_b": c["memory_b"],
             "entity": c["entity"], "detection_reason": c["detection_reason"]}
            for c in conflict_list
        ]
        return json.dumps({"count": len(items), "conflicts": items})

    # auto_resolve already handled above; remaining actions require conflict_id
    if not conflict_id:
        raise ToolError("conflict_id required")

    if action == "get":
        c = db.get_conflict(conflict_id)
        if not c:
            return _err(f"Conflict not found: {conflict_id}")
        return json.dumps(c)

    if action == "resolve":
        valid_strategies = ("keep_a", "keep_b", "keep_both", "merge", "dismiss")
        if strategy not in valid_strategies:
            raise ToolError(f"strategy must be one of {valid_strategies}")
        if strategy == "merge" and (not new_text or not new_text.strip()):
            raise ToolError("new_text required for merge strategy")
        try:
            if strategy == "dismiss":
                db.dismiss_conflict(conflict_id, note=resolution_note)
                return json.dumps({"conflict_id": conflict_id, "strategy": "dismiss", "dismissed": True})
            result = db.resolve_conflict(conflict_id, strategy, winner_rid=winner_rid,
                                         new_text=new_text, resolution_note=resolution_note)
        except Exception as e:
            return _err(str(e), conflict_id=conflict_id)
        return json.dumps({
            "conflict_id": result["conflict_id"], "strategy": result["strategy"],
            "winner_rid": result.get("winner_rid"),
            "loser_tombstoned": result.get("loser_tombstoned", False),
            "new_memory_rid": result.get("new_memory_rid"),
        })

    if action == "reclassify":
        if not new_type:
            raise ToolError("new_type required for reclassify")
        result = db.reclassify_conflict(conflict_id, new_type)
        return json.dumps(result)


# ── 9. trigger ──


@_specialist_tool(annotations=ToolAnnotations(title="Trigger", readOnlyHint=False, destructiveHint=False, idempotentHint=True, openWorldHint=False))
def trigger(
    action: str = "pending",
    trigger_id: str | None = None,
    trigger_type: str | None = None,
    limit: int = 10,
    dry_run: bool = True,
    max_pending: int = 64,
    ctx: Context = None,
) -> str:
    """Manage proactive triggers + v0.8.0 bounded-backlog pruning.

    ACTIONS:
    - "pending":     Get pending triggers (default).
    - "history":     View past triggers.
    - "acknowledge": Mark trigger as seen.
    - "deliver":     Mark as shown to user.
    - "act":         Mark as acted upon.
    - "dismiss":     Dismiss as irrelevant.
    - "prune":       v0.8.0 — expire overdue triggers + evict oldest when over
                     `max_pending`. Set dry_run=False to actually persist.

    Args:
        action: One of the actions above.
        trigger_id: Required for acknowledge/deliver/act/dismiss.
        trigger_type: Filter by type (for pending/history).
        limit: Max results.
        dry_run: For prune — preview without persisting.
        max_pending: For prune — soft cap on the pending backlog (default 64).
    """
    valid = ("pending", "history", "acknowledge", "deliver", "act", "dismiss", "prune")
    if action not in valid:
        raise ToolError(f"action must be one of {valid}")

    db = _get_db(ctx)

    if action == "prune":
        result = db.prune_triggers(dry_run=dry_run, max_pending=max_pending)
        return json.dumps(result if isinstance(result, dict) else {"result": result})

    if action == "pending":
        trigger_list = db.get_pending_triggers(limit=limit)
        # The docstring promises trigger_type filters pending too (history
        # already passes it); pending silently ignored it. Filter here —
        # client-side, so older engines behave identically.
        if trigger_type:
            trigger_list = [t for t in trigger_list
                            if t.get("trigger_type") == trigger_type]
        items = [
            {"trigger_id": t["trigger_id"], "trigger_type": t["trigger_type"],
             "urgency": t.get("urgency"), "reason": t.get("reason"),
             "suggested_action": t.get("suggested_action"), "source_rids": t.get("source_rids")}
            for t in trigger_list
        ]
        return json.dumps({"count": len(items), "triggers": items})

    if action == "history":
        trigger_list = db.get_trigger_history(trigger_type=trigger_type, limit=limit)
        items = [
            {"trigger_id": t["trigger_id"], "trigger_type": t["trigger_type"],
             "reason": t.get("reason"), "status": t.get("status")}
            for t in trigger_list
        ]
        return json.dumps({"count": len(items), "triggers": items})

    # Lifecycle actions
    if not trigger_id:
        raise ToolError("trigger_id required")
    action_map = {
        "acknowledge": db.acknowledge_trigger,
        "deliver": db.deliver_trigger,
        "act": db.act_on_trigger,
        "dismiss": db.dismiss_trigger,
    }
    result = action_map[action](trigger_id)
    return json.dumps({"trigger_id": trigger_id, "action": action, "result": result})


# ── 10. session ──


@mcp.tool(annotations=ToolAnnotations(title="Session", readOnlyHint=False, destructiveHint=False, idempotentHint=False, openWorldHint=False))
def session(
    action: str,
    session_id: str | None = None,
    namespace: str = "default",
    client_id: str = "default",
    metadata: dict | None = None,
    summary: str | None = None,
    domain: str = "general",
    limit: int = 10,
    abandon_stale_hours: float | None = None,
    narrative_namespace: str | None = None,
    scope: str | None = None,
    include_gaps: bool = False,
    max_gaps: int = 5,
    max_decisions: int = 8,
    max_conflicts: int = 5,
    max_triggers: int = 5,
    snippet_chars: int = 240,
    line: str | None = None,
    fields: dict | None = None,
    ctx: Context = None,
) -> str:
    """Session lifecycle — start, end, history, active check, stale cleanup,
    and the v0.9.0 boot-time digest.

    ACTIONS:
    - "start":   Begin a new session. Returns session_id.
    - "end":     End a TRACKED session (needs session_id). Returns stats.
                 This closes session bookkeeping — it does NOT capture memories.
    - "capture": Segment a free-text session summary into atomic candidate
                 memories (needs summary; NO session_id — it operates on the
                 text, not on tracked-session state). Returns drafted rids.
                 Use at end of substantial work so the session leaves a trace.
    - "history": View past sessions.
    - "active":  Check if there's a running session.
    - "abandon_stale": Clean up orphaned sessions older than abandon_stale_hours.
    - "digest":  One-call boot-time briefing (v0.9.0) — narrative chain head,
                 open decisions/conflicts/triggers, top stale memories.
                 Call this at conversation start instead of N separate recalls.
                 Set include_gaps=True to fold known-unknowns (frequently-asked,
                 poorly-answered queries) into the briefing — the active-learning
                 loop. Set scope to filter content aggregates to one namespace
                 for a per-tenant digest.
    - "capsule": The working set: status/next/blocker per line of work, <=300
                 tokens (line= shows that line first).
    - "checkin": Update it in one call: fields={"<line>/<field>": "value"};
                 null clears a field, {"<line>": null} closes the line.

    Args:
        action: "start", "end", "capture", "history", "active", "abandon_stale",
            "digest", "capsule", "checkin".
        session_id: For end.
        namespace: Memory namespace.
        client_id: Client identifier.
        metadata: For start — optional dict.
        summary: For end — optional closing note. For capture — REQUIRED,
            the session summary to segment into memories.
        domain: For capture — domain stamped on drafted memories.
        limit: For history.
        abandon_stale_hours: For abandon_stale — max age in hours.
        narrative_namespace: For digest — namespace for the narrative chain.
        scope: For digest — filter content aggregates to one namespace
            (per-tenant isolation); omit for a whole-DB digest.
        include_gaps: For digest — fold top knowledge gaps into the briefing.
        max_gaps: For digest — cap on gaps surfaced when include_gaps=True.
        max_decisions / max_conflicts / max_triggers: For digest — surface caps.
        snippet_chars: For digest — text-snippet length per item.
        line / fields: For capsule / checkin.
    """
    valid = ("start", "end", "capture", "history", "active", "abandon_stale", "digest",
             "capsule", "checkin")
    if action not in valid:
        raise ToolError(f"action must be one of {valid}")

    db = _get_db(ctx)

    if action == "capsule":
        return _capsule_impl(db, namespace, line)

    if action == "checkin":
        return _checkin_impl(db, namespace, fields)

    if action == "start":
        sid = db.session_start(namespace, client_id, metadata or {})
        return json.dumps({"session_id": sid})

    if action == "end":
        if not session_id:
            raise ToolError(
                "session_id required — 'end' closes a TRACKED session. To "
                "capture a summary into memories (no session_id), use "
                "action='capture'."
            )
        result = db.session_end(session_id, summary)
        return json.dumps(result)

    if action == "capture":
        # Server ruling (2026-07-17): capture ≠ tracking-end. Capture
        # segments a summary STRING into candidate facts — no session_id
        # exists to look up. Same engine call as remember(summary=);
        # exposed here so end-of-session choreography lives on `session`.
        if not summary or not summary.strip():
            raise ToolError("summary required for capture")
        result = db.draft_memories_from_summary(
            summary.strip(), namespace=namespace, domain=domain,
        )
        # Normalize cross-backend: embedded returns {"drafted": [...]},
        # the HTTP gateway returns {"drafted": [...], "count": N}. Agents
        # get one shape either way.
        if not isinstance(result, dict):
            result = {"drafted": result}
        result.setdefault("count", len(result.get("drafted") or []))
        return json.dumps(result)

    if action == "history":
        sessions = db.session_history(namespace, client_id, limit)
        return json.dumps(sessions)

    if action == "active":
        active = db.active_session(namespace, client_id)
        return json.dumps({"active_session": active})

    if action == "abandon_stale":
        hours = abandon_stale_hours or 24.0
        count = db.session_abandon_stale(max_age_hours=hours)
        return json.dumps({"abandoned_sessions": count, "max_age_hours": hours})

    if action == "digest":
        # scope / include_gaps / max_gaps are the server v0.8.27 (and newer
        # embedded engine) additions. Older embedded engines don't accept
        # them, so pass them only when the caller opted in, and fall back to
        # the base keyword set on TypeError rather than failing the digest.
        digest_kwargs = dict(
            narrative_namespace=narrative_namespace,
            max_decisions=max_decisions,
            max_conflicts=max_conflicts,
            max_triggers=max_triggers,
            snippet_chars=snippet_chars,
        )
        extra_kwargs = {}
        if scope:
            extra_kwargs["scope"] = scope
        if include_gaps:
            extra_kwargs["include_gaps"] = True
            extra_kwargs["max_gaps"] = max_gaps
        dropped_params: list[str] = []
        try:
            digest = db.session_digest(**digest_kwargs, **extra_kwargs)
        except TypeError:
            if not extra_kwargs:
                raise
            dropped_params = sorted(extra_kwargs)
            log.warning(
                "session_digest: backend rejected %s — retrying without them "
                "(engine predates the scope/include_gaps surface)",
                dropped_params,
            )
            digest = db.session_digest(**digest_kwargs)
        # The engine returns the digest as a JSON STRING. Passing it through
        # untouched produced a double-encoded `{"digest": "{\"...\":...}"}`
        # envelope — the agent had to JSON-parse a string field to read the
        # briefing (measured in the v0.10.0 design review). Decode it here so
        # the client receives a first-class object.
        if isinstance(digest, str):
            try:
                digest = json.loads(digest)
            except json.JSONDecodeError:
                return json.dumps({"digest": digest})
        if not isinstance(digest, dict):
            digest = {"digest": digest}
        if dropped_params:
            # Honest surface: the agent asked for capabilities this engine
            # predates. Without this note, include_gaps=True silently yields
            # a digest with no knowledge_gaps and the agent can't tell
            # "no gaps exist" from "gaps weren't computed".
            digest["unsupported_params"] = dropped_params
            digest["unsupported_note"] = (
                "engine predates these digest params; they were ignored"
            )
        return json.dumps(digest)


def _capsule_impl(db, namespace: str, line: str | None) -> str:
    """session(action="capsule"): render the working set, LLM-free."""
    from . import working_set as ws

    try:
        profile = ws.load_profile()
    except ws.WorkingSetError as e:
        return _err(str(e))
    try:
        heads, read = ws.read_work_heads(db, namespace)
    except ws.Unsupported as e:
        return _err(str(e), required_engine="0.28.0")
    text, info = ws.render(heads, profile, focus=line)
    out = {"capsule": text, "namespace": namespace, **info, **read,
           "profile": profile.source}
    if not text:
        names = "/".join(f.name for f in profile.fields)
        out["note"] = ("No line of work has state yet. Declare one with "
                       'session(action="checkin", fields={"<line>/status": "..."}) '
                       f"(fields: {names}).")
    return json.dumps(out)


def _checkin_impl(db, namespace: str, fields) -> str:
    """session(action="checkin"): write several work/<line>/<field> facts.

    The whole request is validated before anything is written. Each item
    then runs under a per-key lock: read the current head(s), skip an
    unchanged value, write, supersede every head (a keyed write's usual
    succession). On a failure the remaining items are left unattempted.
    There is no compare-and-set against the head a caller was shown: within
    one server process the lock makes this the single writer; a second
    process writing the same keys can still race, and two heads then render
    as DISPUTED until the next check-in merges them."""
    from . import working_set as ws

    try:
        profile = ws.load_profile()
        items = ws.validate_checkin(fields, profile)
    except ws.WorkingSetError as e:
        raise ToolError(f"{e}. Nothing was written.") from e
    if not hasattr(db, "fact_key_heads"):
        return _err("checkin needs named facts (embedded engine 0.28+). Nothing was written.",
                    required_engine="0.28.0")
    missing = [m for m in ("link", "get", "status_read_policy") if not hasattr(db, m)]
    if missing:
        return _err(f"checkin needs record links (missing: {', '.join(missing)}). "
                    "Nothing was written.", required_engine="0.28.0")
    if not db.status_read_policy():
        return _err("checkin is refused on this store: it runs the legacy read policy, so a "
                    "new value would not hide the old one. Nothing was written. Operator: "
                    "check verify_chains(), then set_status_read_policy(True) on the engine.")
    results, failed = [], False
    for item in items:
        res = {"handle": item.handle, "key": item.key}
        if failed:
            res["status"] = "unattempted"
            results.append(res)
            continue
        try:
            with ws.fact_key_lock(namespace, item.key):
                res.update(_checkin_one(db, namespace, item))
        except Exception as e:  # noqa: BLE001 - reported per item
            res.update(status="failed", error=f"{type(e).__name__}: {e}")
        failed = res["status"] == "failed"
        results.append(res)
    counts = {}
    for r in results:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    return json.dumps({"namespace": namespace, "results": results, **counts})


def _checkin_one(db, namespace: str, item) -> dict:
    from . import working_set as ws

    heads = list(db.fact_key_heads(item.key, namespace))
    if len(heads) == 1:
        current, cleared = ws.head_value(db.get(heads[0]) or {})
        if (item.value is None and cleared) or (
                item.value is not None and not cleared and current == item.value):
            return {"status": "unchanged", "rid": heads[0]}
    if not heads and item.value is None:
        return {"status": "unchanged", "note": "nothing to clear"}
    text, metadata = ws.checkin_record(item)
    plan = _plan_keyed(db, item.key, namespace, None, metadata, text=text)
    if isinstance(plan, str):
        return {"status": "failed", "error": json.loads(plan).get("error")}
    metadata["fact_key"] = plan["key"]
    if plan["stamp"] is not None:
        metadata["supersedes"] = plan["stamp"]
    rid = db.record(text, memory_type="semantic", importance=0.6, namespace=namespace,
                    domain="work", source="user", metadata=metadata)
    out = {"status": "committed", "rid": rid}
    applied = _apply_keyed(db, rid, plan)
    applied.pop("key", None)
    applied.pop("replaced_preview", None)
    out.update(applied)
    if len(heads) > 1:
        out["merged"] = len(heads)
    return out


# ── 11. temporal ──


@_specialist_tool(annotations=ToolAnnotations(title="Temporal", readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False))
def temporal(
    action: str,
    days: float = 30.0,
    limit: int = 20,
    namespace: str | None = None,
    query: str | None = None,
    as_of: str | None = None,
    since: str | None = None,
    until: str | None = None,
    ctx: Context = None,
) -> str:
    """Find stale or upcoming memories, recall the past, or scan a time window.

    ACTIONS:
    - "stale": Important memories not accessed recently.
    - "upcoming": Memories with approaching deadlines/events.
    - "as_of": Time-travel recall — excludes anything recorded after `as_of`,
               so you see the belief held then, not today's. Engine v0.12+.
    - "range": Everything in a time window, oldest first — the surface for
               "what happened tonight / this week, in what order". Period
               and sequence questions are SET queries over a window;
               similarity search cannot answer them — route them here.

    Args:
        action: "stale", "upcoming", "as_of", or "range".
        days: Inactivity threshold (stale) or look-ahead window (upcoming).
        limit: Max results.
        namespace: Optional filter.
        query: Search text (required for "as_of"; optional for "range":
               given = relevance-selected within the window, omitted =
               the window's newest `limit` records).
        as_of: Past instant (required for "as_of"): "2026-08-01",
               "2026-08-01T14:30:00Z", "7d"/"24h" (ago), or unix seconds.
        since: Window start (required for "range"), same formats as as_of.
        until: Window end for "range" — defaults to now.
    """
    if action not in ("stale", "upcoming", "as_of", "range"):
        raise ToolError("action must be 'stale', 'upcoming', 'as_of', or 'range'")

    db = _get_db(ctx)

    if action == "range":
        if not since:
            raise ToolError(
                'range requires `since` — the window start (e.g. "6h", '
                '"2026-08-16", "2026-08-16T00:00:00Z", or unix seconds)'
            )
        ts_since, ts_until = _parse_window(since, until)
        if query and query.strip():
            # Relevance decides WHICH `limit` records when the window holds
            # more than fit; the window decides the candidate set; time
            # decides presentation. All three roles stated in the output.
            rows = db.recall(
                query=query, top_k=limit, namespace=namespace,
                time_window=(ts_since, ts_until),
            ) or []
            selection = "relevance-selected within the window"
        else:
            # Pure window scan: page the created_at-descending listing and
            # stop at the first record older than the window. Newest `limit`
            # kept — for a window smaller than `limit` that is the complete
            # window.
            rows, truncated, scan_offset = [], False, 0
            batch = 200
            while True:
                try:
                    page = db.list_memories(limit=batch, offset=scan_offset,
                                            namespace=namespace, sort_by="created_at")
                except NotImplementedError:
                    # HTTP cluster mode has no listing endpoint yet. Refuse
                    # with the working alternative rather than half-answer.
                    raise ToolError(
                        "range without `query` needs a listing scan, which the "
                        "HTTP cluster transport does not support yet — pass a "
                        "`query` (relevance-selected within the window) or run "
                        "in embedded mode."
                    )
                mems = page.get("memories") or []
                if not mems:
                    break
                older_reached = False
                for m in mems:
                    ca = float(m.get("created_at") or 0.0)
                    if ca > ts_until:
                        continue
                    if ca < ts_since:
                        older_reached = True
                        break
                    if len(rows) >= limit:
                        truncated = True
                        older_reached = True
                        break
                    rows.append(m)
                if older_reached:
                    break
                scan_offset += batch
                if scan_offset >= page.get("total", 0):
                    break
            selection = ("newest %d of a larger window — narrow the window or raise limit"
                         % limit) if truncated else "complete window"
        rows = sorted(rows, key=lambda m: float(m.get("created_at") or 0.0))
        return json.dumps({
            "since": _iso_utc(ts_since),
            "until": _iso_utc(ts_until),
            "count": len(rows),
            "order": "chronological (oldest first)",
            "selection": selection,
            "results": [
                {"rid": m.get("rid"), "text": m.get("text"),
                 "type": m.get("type"),
                 "importance": round(float(m.get("importance") or 0.0), _FLOAT_ROUND_PLACES),
                 "created_at": _iso_utc(m["created_at"]) if m.get("created_at") else None,
                 "created_at_unix": round(float(m.get("created_at") or 0.0), 3)}
                for m in rows if isinstance(m, dict)
            ],
        })

    if action == "as_of":
        if not query or not query.strip():
            raise ToolError("as_of requires `query` — the text to search for at that point in time")
        if not as_of:
            raise ToolError(
                "as_of requires `as_of` — the past instant to look back to "
                '(e.g. "2026-08-01", "2026-08-01T14:30:00Z", "7d", or a unix timestamp)'
            )
        if not hasattr(db, "recall_as_of"):
            # Honest surface (agreement #6): name the requirement, don't
            # silently fall back to a present-day recall that would answer a
            # DIFFERENT question than the one asked.
            return _err(
                "time-travel recall needs engine v0.12+; this server runs an older "
                "engine. Upgrade the engine, or use recall() for present-day results "
                "(note: that answers a different question).",
                required_engine="0.12.0",
            )
        ts = _parse_timestamp(as_of, field="as_of")
        rows = db.recall_as_of(ts, query=query, top_k=limit, namespace=namespace)
        return json.dumps({
            "as_of": as_of,
            "as_of_unix": round(ts, 3),
            "count": len(rows or []),
            # Stated explicitly so the agent doesn't read an empty/short result
            # as "nothing was ever known about this".
            "note": ("Only memories recorded at or before as_of are included. "
                     "Text reflects that time. current_status and superseded_by describe "
                     "the record today, when available."),
            "results": [
                _historical_hit(m)
                for m in (rows or []) if isinstance(m, dict)
            ],
        })

    if action == "stale":
        memories = db.stale(days, limit, namespace)
        return json.dumps([
            {"rid": m["rid"], "text": m["text"], "importance": m["importance"],
             "days_since_access": (time.time() - m.get("last_access", time.time())) / 86400}
            for m in memories
        ])

    memories = db.upcoming(days, limit, namespace)
    return json.dumps([
        {"rid": m["rid"], "text": m["text"], "importance": m["importance"],
         "due_at": m.get("due_at"), "temporal_kind": m.get("temporal_kind")}
        for m in memories
    ])


# ── 12. procedure ──


@mcp.tool(annotations=ToolAnnotations(title="Procedure", readOnlyHint=False, destructiveHint=False, idempotentHint=False, openWorldHint=False))
def procedure(
    action: str,
    text: str | None = None,
    query: str | None = None,
    rid: str | None = None,
    domain: str = "general",
    task_context: str = "",
    effectiveness: float = 0.5,
    outcome: float | None = None,
    top_k: int = 5,
    namespace: str | None = None,
    ctx: Context = None,
) -> str:
    """Procedural memory — learn, surface, and reinforce strategies.

    ACTIONS:
    - "learn": Store a procedure (needs text). What worked in a specific context.
    - "surface": Find relevant procedures (needs query). Returns ranked by effectiveness.
    - "reinforce": Update effectiveness (needs rid + outcome 0.0-1.0).

    EXAMPLES:
    - procedure(action="learn", text="For this repo, always run tests before committing", domain="work")
    - procedure(action="surface", query="how to handle code review in this repo")
    - procedure(action="reinforce", rid="abc", outcome=0.9)

    Args:
        action: "learn", "surface", "reinforce".
        text: Procedure description (for learn).
        query: What you're about to do (for surface).
        rid: Procedure ID (for reinforce).
        domain: Task domain.
        task_context: What kind of task (for learn).
        effectiveness: Initial effectiveness 0.0-1.0 (for learn).
        outcome: How well it worked 0.0-1.0 (for reinforce).
        top_k: Max results (for surface).
        namespace: Namespace.
    """
    if action not in ("learn", "surface", "reinforce"):
        raise ToolError("action must be 'learn', 'surface', or 'reinforce'")

    db = _get_db(ctx)

    if action == "learn":
        if not text or not text.strip():
            raise ToolError("text required")
        rid = db.record_procedural(text, None, domain, task_context, effectiveness, namespace or "default")
        return json.dumps({"rid": rid, "type": "procedural", "effectiveness": effectiveness})

    if action == "surface":
        if not query:
            raise ToolError("query required")
        emb = db.embed(query)
        results = db.surface_procedural(emb, query, domain if domain != "general" else None, top_k, namespace)
        return json.dumps([
            {"rid": r["rid"], "text": r["text"], "score": r["score"],
             "importance": r["importance"], "certainty": r.get("certainty", 0.5)}
            for r in results
        ])

    if action == "reinforce":
        if not rid:
            raise ToolError("rid required")
        if outcome is None:
            raise ToolError("outcome required (0.0-1.0)")
        result = db.reinforce_procedural(rid, outcome)
        return json.dumps({"rid": rid, "reinforced": result, "outcome": outcome})


# ── 13. category ──


@_specialist_tool(annotations=ToolAnnotations(title="Category", readOnlyHint=False, destructiveHint=True, idempotentHint=False, openWorldHint=False))
def category(
    action: str = "list",
    category_name: str | None = None,
    members: list[list] | None = None,
    source: str = "llm_suggested",
    ctx: Context = None,
) -> str:
    """Substitution categories for conflict detection — list, inspect, teach, or reset.

    ACTIONS:
    - "list": Show all categories with member counts.
    - "members": Show members of a specific category (needs category_name).
    - "learn": Teach new members (needs category_name + members as [[token, confidence], ...]).
    - "reset": Reset category to seed state (needs category_name).

    EXAMPLES:
    - category() → list all categories
    - category(action="members", category_name="databases")
    - category(action="learn", category_name="databases", members=[["tidb", 0.35]])
    - category(action="reset", category_name="editors_tools")

    Args:
        action: "list", "members", "learn", "reset".
        category_name: Required for members/learn/reset.
        members: For learn: [[token, confidence], ...].
        source: For learn: "llm_suggested", "user_confirmed", "seed".
    """
    valid = ("list", "members", "learn", "reset")
    if action not in valid:
        raise ToolError(f"action must be one of {valid}")

    db = _get_db(ctx)

    if action == "list":
        cats = db.substitution_categories()
        return json.dumps(cats)

    if not category_name:
        raise ToolError("category_name required")

    if action == "members":
        mems = db.substitution_members(category_name)
        return json.dumps({"category": category_name, "count": len(mems), "members": mems})

    if action == "learn":
        if not members:
            raise ToolError("members required as [[token, confidence], ...]")
        member_tuples = [(m[0], float(m[1])) for m in members]
        count = db.learn_category_members(category_name, member_tuples, source)
        return json.dumps({"category": category_name, "new_members": count, "source": source})

    if action == "reset":
        removed = db.reset_category_to_seed(category_name)
        return json.dumps({"category": category_name, "members_removed": removed})


# ── 14. personality ──


@_specialist_tool(annotations=ToolAnnotations(title="Personality", readOnlyHint=False, destructiveHint=False, idempotentHint=True, openWorldHint=False))
def personality(
    action: str = "get",
    trait_name: str | None = None,
    score: float | None = None,
    recompute: bool = False,
    ctx: Context = None,
) -> str:
    """AI personality traits derived from memory patterns.

    ACTIONS:
    - "get": Get current personality profile. Use recompute=True to refresh.
    - "set": Set a trait manually (needs trait_name + score).

    Traits: warmth, depth, energy, attentiveness (0.0-1.0).

    Args:
        action: "get" or "set".
        trait_name: For set: warmth, depth, energy, attentiveness.
        score: For set: 0.0-1.0.
        recompute: For get: re-derive from memory patterns first.
    """
    if action not in ("get", "set"):
        raise ToolError("action must be 'get' or 'set'")

    db = _get_db(ctx)

    if action == "get":
        if recompute:
            profile = db.derive_personality()
        else:
            profile = db.get_personality()
        return json.dumps(profile)

    if not trait_name or score is None:
        raise ToolError("trait_name and score required for set")
    updated = db.set_personality_trait(trait_name, score)
    return json.dumps({"trait": trait_name, "score": score, "updated": updated})


# ── 15. stats ──


@_specialist_tool(annotations=ToolAnnotations(title="Stats", readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False))
def stats(
    action: str = "stats",
    namespace: str | None = None,
    max_rids: int = 100,
    ctx: Context = None,
) -> str:
    """Engine statistics, health check, learned weights, privacy/leak audit,
    and skill substrate counts. Read-only — index maintenance moved to
    think(maintenance_op=...) in v0.10.

    ACTIONS:
    - "stats":       Detailed memory statistics (default).
    - "health":      Quick health check with latency.
    - "weights":     Show adapted recall scoring weights.
    - "audit_leak":  v0.8.0 windowed leak-candidate audit — surfaces recent
                     records that may have leaked sensitive content. Use for
                     privacy review.
    - "skill_outcomes": v0.9.0 — total skill outcomes recorded in the durable
                        timeline.

    Args:
        action: One of the actions above.
        namespace: Filter for stats.
        max_rids: For audit_leak — max candidate rids to inspect.
    """
    valid = ("stats", "health", "weights", "audit_leak", "skill_outcomes")
    if action == "maintenance":
        raise ToolError(
            "maintenance moved to think(maintenance_op="
            "'backfill_entities'|'rebuild_vec_index'|'rebuild_graph_index') "
            "in v0.10 — stats is now read-only."
        )
    if action not in valid:
        raise ToolError(f"action must be one of {valid}")

    db = _get_db(ctx)

    if action == "stats":
        from .skill_security import COUNTERS, config as security_config
        result = db.stats(namespace=namespace)
        result["procedural"] = db.procedural_stats(namespace=namespace)
        # D4 — skill substrate counters + frozen config snapshot. Lets
        # operators query "are we under attack?" without parsing the
        # audit log.
        result["skill_substrate"] = {
            "counters": COUNTERS.snapshot(),
            "config": security_config().snapshot(),
        }
        return json.dumps(result)

    if action == "health":
        t0 = time.time()
        s = db.stats()
        latency_ms = round((time.time() - t0) * 1000, 1)
        return json.dumps({
            "status": "ok", "latency_ms": latency_ms,
            "active_memories": s.get("active_memories", 0),
            "total_entities": s.get("entities", 0),
            "open_conflicts": s.get("open_conflicts", 0),
        })

    if action == "weights":
        weights = db.learned_weights()
        return json.dumps(weights)

    if action == "audit_leak":
        report = db.audit_leak_candidates(max_rids=max_rids)
        return json.dumps(report if isinstance(report, dict) else {"audit": report})

    if action == "skill_outcomes":
        return json.dumps({"skill_outcomes_total": db.skill_outcome_count()})


# ── 16. skill ──


def _list_skill_memories(db, *, limit: int = 200):
    """Normalize `list_memories` to a flat list of memory dicts.

    Engine returns `{"memories": [...], "total": N, "offset": K}` for the
    embedded path; HTTP backend may return either shape depending on the
    server endpoint. Defensive enough to handle both.
    """
    raw = db.list_memories(limit=limit, namespace=SKILL_NAMESPACE_CONST) or {}
    if isinstance(raw, dict):
        return list(raw.get("memories") or [])
    return list(raw)


def _find_skill_rid_by_id(db, skill_id: str) -> str | None:
    for h in _list_skill_memories(db, limit=500):
        meta = (h.get("metadata") if isinstance(h, dict) else getattr(h, "metadata", None)) or {}
        if meta.get("skill_id") == skill_id:
            return h.get("rid") if isinstance(h, dict) else getattr(h, "rid", None)
    return None


# Module-level constant so the helpers above can reference it without
# importing inside the hot path of every skill() invocation.
SKILL_NAMESPACE_CONST = "skill_substrate"


def _skill_writes_enabled() -> bool:
    """Thin wrapper over skill_security.gate_open() that preserves the
    bool-returning shape for tests. Use `skill_security.gate_open()`
    directly when you need the reason-if-closed string."""
    from .skill_security import gate_open

    is_open, _reason = gate_open()
    return is_open


@_specialist_tool(annotations=ToolAnnotations(title="Skill", readOnlyHint=False, destructiveHint=False, idempotentHint=False, openWorldHint=False))
def skill(
    action: str,
    skill_id: str | None = None,
    body: str | None = None,
    skill_type: str | None = None,
    applies_to: list[str] | None = None,
    triggers: list[str] | None = None,
    on_conflict: str = "reject",
    version: str | None = None,
    supersedes: str | None = None,
    query: str | None = None,
    top_k: int = 5,
    succeeded: bool | None = None,
    note: str | None = None,
    limit: int = 20,
    ctx: Context = None,
) -> str:
    """Substrate-native agent skill catalog — define, surface, record outcomes.

    Skills are structured catalog entries (`skill_id`, `applies_to`, `body`,
    `type`) — different from loose how-to memories (use `procedure` for those).
    Writes go to the `skill_substrate` namespace so every yantrikdb consumer
    (this MCP, yantrikdb-hermes-plugin, Lane B SDK, WisePick) sees the same
    catalog.

    Schema-validated at write time:
    - skill_id: lowercase dot-separated segments, e.g. "workflow.git.commit_clean"
    - body: 50–5000 chars
    - applies_to: 1–10 lowercase_underscore identifiers (no hyphens)
    - skill_type: one of procedure | reference | lesson | pattern | rule

    ACTIONS:
    - "define":  Create a skill (needs skill_id, body, skill_type, applies_to).
    - "surface": Find relevant skills (needs query). Returns ranked by score.
    - "outcome": Append a use outcome (needs skill_id, succeeded).
    - "get":     Fetch a single skill by id.
    - "list":    Catalog browse (filter by applies_to / skill_type).

    EXAMPLE: skill(action="define", skill_id="workflow.git.commit_clean",
    body="Before commit: run pytest + lint...", skill_type="procedure",
    applies_to=["git", "release"]) — then surface(query=...) before similar
    work, and outcome(skill_id=..., succeeded=True/False) after using one.

    Args:
        action: "define", "surface", "outcome", "get", "list".
        skill_id: Dot-separated id (for define/get/outcome).
        body: Skill body, 50–5000 chars (for define).
        skill_type: procedure|reference|lesson|pattern|rule (for define).
        applies_to: Non-empty identifier list ≤10 entries (for define;
            optional filter for surface/list).
        triggers: Optional list of trigger phrases (for define).
        on_conflict: "reject" (default) or "replace" if skill_id exists.
        version: Optional semver-shaped version string.
        supersedes: Optional skill_id this one replaces.
        query: Natural-language search (for surface).
        top_k: Max results for surface.
        succeeded: Outcome boolean (for outcome).
        note: Optional outcome note.
        limit: Max results for list.
    """
    from .skill_content_scanner import scan_body, scanner_report
    from .skill_security import (
        PENDING_NAMESPACE,
        COUNTERS,
        audit_event,
        author_attribution,
        body_sha256,
        check_cross_origin_replace,
        check_namespace_allowed,
        check_rate_limit,
        check_supersedes_integrity,
        config as security_config,
        gate_open,
        should_route_to_review,
        verify_body_hash,
    )
    from .skill_validation import (
        OUTCOME_NAMESPACE,
        SKILL_NAMESPACE,
        SKILL_TYPES,
        validate_skill_define_args,
        validate_skill_id,
    )

    if action not in ("define", "surface", "outcome", "get", "list"):
        raise ToolError(
            "action must be 'define', 'surface', 'outcome', 'get', or 'list'"
        )

    # Resolve a session_id for rate limiting + audit attribution. The
    # MCP client doesn't expose its own identity, but we can take the
    # request_id off the lifespan context if available, falling back
    # to the OS user as a last resort.
    session_id = None
    if ctx is not None:
        try:
            session_id = getattr(ctx.request_context, "request_id", None)
        except Exception:
            session_id = None
    session_id = session_id or "default"

    # ── Gate (C1 + C2 + base) ──
    # v0.8.1 (issue #8): define/replace use the strict YANTRIKDB_SKILLS_WRITE_ENABLED
    # gate; outcome uses the lighter YANTRIKDB_OUTCOMES_WRITE_ENABLED (default
    # true). `gate_open(action)` dispatches.
    if action in ("define", "outcome"):
        is_open, reason = gate_open(action)
        if not is_open:
            COUNTERS.reject_define(reason="gate_closed") if action == "define" else COUNTERS.reject_outcome("gate_closed")
            audit_event({
                "event": "reject",
                "action": action,
                "reason": "gate_closed",
                "detail": reason,
                "skill_id": skill_id,
                "session_id": session_id,
            })
            raise ToolError(
                f"action='{action}' refused by skill-writes gate. {reason}"
            )

        # ── D2 rate limit ──
        try:
            check_rate_limit(session_id)
        except ValueError as e:
            COUNTERS.reject_define("rate_limit") if action == "define" else COUNTERS.reject_outcome("rate_limit")
            audit_event({
                "event": "reject",
                "action": action,
                "reason": "rate_limit",
                "detail": str(e),
                "skill_id": skill_id,
                "session_id": session_id,
            })
            raise ToolError(str(e)) from e

    db = _get_db(ctx)

    # ── define ──
    if action == "define":
        if applies_to is None:
            applies_to = []

        # Order matters: schema first (cheap, deterministic), then B1
        # namespace, then content scanning (A1-A5), then B4 supersedes,
        # then existence/conflict (which requires DB I/O).
        try:
            # Define keeps its old default; None means "unspecified", which
            # for a DEFINE is procedure. The param-level default previously
            # leaked into surface/list, where an EXPLICIT procedure filter
            # was indistinguishable from the default and silently disabled.
            skill_type = skill_type or "procedure"
            validate_skill_define_args(skill_id or "", body or "", skill_type, applies_to)
        except ValueError as e:
            COUNTERS.reject_define("schema")
            audit_event({"event": "reject", "action": "define", "reason": "schema",
                         "detail": str(e), "skill_id": skill_id, "session_id": session_id})
            raise ToolError(str(e)) from e

        if on_conflict not in ("reject", "replace"):
            raise ToolError("on_conflict must be 'reject' or 'replace'")

        # B1 — namespace allowlist
        try:
            check_namespace_allowed(skill_id or "")
        except ValueError as e:
            COUNTERS.reject_define("namespace_not_allowed")
            audit_event({"event": "reject", "action": "define", "reason": "namespace_not_allowed",
                         "detail": str(e), "skill_id": skill_id, "session_id": session_id})
            raise ToolError(str(e)) from e

        # A1-A5 — content scanning. Capture the full report for audit
        # before raising, so we can record which scanners flagged.
        try:
            scan_body(body or "")
        except ValueError as e:
            report = scanner_report(body or "")
            flagged = [k for k, v in report.items() if v]
            COUNTERS.reject_define(f"content_scan:{flagged[0] if flagged else 'unknown'}")
            audit_event({
                "event": "reject", "action": "define", "reason": "content_scan",
                "scanners": flagged, "detail": str(e),
                "skill_id": skill_id, "session_id": session_id,
            })
            raise ToolError(str(e)) from e

        # Find any existing skill with this id (for both conflict resolution
        # AND for B3 cross-origin checks AND for B4 supersedure lookup).
        existing_meta: dict | None = None
        existing_rid: str | None = None
        try:
            for h in _list_skill_memories(db, limit=500):
                m = (h.get("metadata") if isinstance(h, dict) else getattr(h, "metadata", None)) or {}
                if m.get("skill_id") == skill_id:
                    existing_meta = m
                    existing_rid = h.get("rid") if isinstance(h, dict) else getattr(h, "rid", None)
                    break
        except Exception:
            existing_meta = None
            existing_rid = None

        # B4 — supersedes integrity (look up the superseded skill's metadata)
        superseded_meta: dict | None = None
        if supersedes:
            for h in _list_skill_memories(db, limit=500):
                m = (h.get("metadata") if isinstance(h, dict) else getattr(h, "metadata", None)) or {}
                if m.get("skill_id") == supersedes:
                    superseded_meta = m
                    break
            try:
                check_supersedes_integrity(supersedes, skill_id or "", superseded_meta)
            except ValueError as e:
                COUNTERS.reject_define("supersedes_integrity")
                audit_event({"event": "reject", "action": "define", "reason": "supersedes_integrity",
                             "detail": str(e), "skill_id": skill_id, "supersedes": supersedes,
                             "session_id": session_id})
                raise ToolError(str(e)) from e

        # on_conflict handling + B3 cross-origin check
        if existing_rid is not None:
            if on_conflict == "reject":
                COUNTERS.reject_define("on_conflict_reject")
                audit_event({"event": "reject", "action": "define", "reason": "on_conflict_reject",
                             "skill_id": skill_id, "session_id": session_id})
                raise ToolError(
                    f"skill {skill_id!r} already exists (on_conflict='reject'). "
                    "Use on_conflict='replace' or pick a new skill_id."
                )
            # replace: enforce B3 first
            try:
                check_cross_origin_replace(existing_meta, security_config().author_origin)
            except ValueError as e:
                COUNTERS.reject_define("cross_origin_replace")
                audit_event({"event": "reject", "action": "define", "reason": "cross_origin_replace",
                             "detail": str(e), "skill_id": skill_id, "session_id": session_id})
                raise ToolError(str(e)) from e
            try:
                db.forget(existing_rid)
            except Exception as e:
                raise ToolError(f"on_conflict='replace' failed to tombstone {existing_rid}: {e}") from e

        # G — review queue routing
        target_namespace = SKILL_NAMESPACE
        routed_to_review = False
        if should_route_to_review(skill_type, supersedes):
            target_namespace = PENDING_NAMESPACE
            routed_to_review = True

        clean_body = (body or "").strip()

        # B2 + E1 + E2 — author attribution, content hash, origin stamp
        attribution = author_attribution(session_id=session_id)
        metadata: dict = {
            "record_type": "skill",
            "skill_id": skill_id,
            "skill_type": skill_type,
            "applies_to": list(applies_to),
            "source": "mcp",
            "body_sha256": body_sha256(clean_body),
            **attribution,  # session_id, os_user, hostname, wall_clock, author_origin, audit_nonce
        }
        if triggers:
            metadata["triggers"] = list(triggers)
        if version:
            metadata["version"] = version
        if supersedes:
            metadata["supersedes_skill_id"] = supersedes
        if routed_to_review:
            metadata["pending_review"] = True

        rid = db.record(
            clean_body,
            memory_type="procedural",
            importance=0.7,
            valence=0.0,
            metadata=metadata,
            namespace=target_namespace,
            certainty=0.9,
            domain="skill",
            source="user",
            emotional_state=None,
        )

        if routed_to_review:
            COUNTERS.queue_for_review()
        else:
            COUNTERS.accept_define()

        audit_event({
            "event": "accept" if not routed_to_review else "queued_for_review",
            "action": "define",
            "skill_id": skill_id,
            "skill_type": skill_type,
            "applies_to": list(applies_to),
            "namespace": target_namespace,
            "body_sha256": metadata["body_sha256"],
            "body_length": len(clean_body),
            "audit_nonce": attribution["audit_nonce"],
            "session_id": session_id,
            "supersedes": supersedes,
            "replaced": existing_rid is not None,
            "config_snapshot": security_config().snapshot() if security_config().audit_log_path else None,
        })

        return json.dumps({
            "rid": rid, "skill_id": skill_id, "stored": True,
            "replaced": existing_rid is not None,
            "pending_review": routed_to_review,
            "namespace": target_namespace,
        })

    # ── surface ──
    if action == "surface":
        if not query or not query.strip():
            raise ToolError("query required for action='surface'")
        if applies_to is not None and not isinstance(applies_to, list):
            raise ToolError("applies_to must be a list")
        if skill_type and skill_type not in SKILL_TYPES:
            raise ToolError(f"skill_type {skill_type!r} not in {sorted(SKILL_TYPES)}")

        # Reads only see the LIVE catalog, never the pending-review queue.
        # The pending queue is operator-only (use `skill(action="list",
        # namespace_hint="pending")` via a future tool extension or
        # query the DB directly).
        response = db.recall_with_response(
            query=query.strip(), top_k=top_k, namespace=SKILL_NAMESPACE,
        )
        items = []
        tampered_skipped = 0
        for r in (response.get("results") or []):
            meta = r.get("metadata") or {}
            if meta.get("record_type") != "skill":
                continue
            # E1 — verify body hash. If stored hash and current body
            # disagree, the body was tampered with out-of-band. Skip
            # the result and log it; do not surface possibly-poisoned
            # content to the caller.
            if not verify_body_hash(r.get("text", ""), meta.get("body_sha256")):
                tampered_skipped += 1
                audit_event({
                    "event": "tamper_detected",
                    "action": "surface",
                    "skill_id": meta.get("skill_id"),
                    "rid": r.get("rid"),
                    "session_id": session_id,
                })
                continue
            if applies_to:
                skill_applies = set(meta.get("applies_to") or [])
                if not (set(applies_to) & skill_applies):
                    continue
            if skill_type:
                if meta.get("skill_type") != skill_type:
                    continue
            items.append({
                "rid": r["rid"],
                "skill_id": meta.get("skill_id"),
                "skill_type": meta.get("skill_type"),
                "applies_to": meta.get("applies_to", []),
                "triggers": meta.get("triggers", []),
                "version": meta.get("version"),
                "author_origin": meta.get("author_origin"),
                "body": r["text"],
                "score": round(r.get("score", 0.0), 4),
            })
        out: dict = {
            "count": len(items),
            "results": items,
            "confidence": round(response.get("confidence", 0.0), 4),
        }
        if tampered_skipped:
            out["tampered_skipped"] = tampered_skipped
        return json.dumps(out)

    # ── outcome ──
    if action == "outcome":
        if not skill_id:
            raise ToolError("skill_id required for action='outcome'")
        try:
            validate_skill_id(skill_id)
        except ValueError as e:
            COUNTERS.reject_outcome("schema")
            audit_event({"event": "reject", "action": "outcome", "reason": "schema",
                         "detail": str(e), "skill_id": skill_id, "session_id": session_id})
            raise ToolError(str(e)) from e
        if succeeded is None:
            raise ToolError("succeeded (bool) required for action='outcome'")

        # D3 — outcome.note is bounded + scanned (same A1/A2/A4 risk as
        # body content; A3 URLs would be too restrictive on notes so
        # we keep the env-var gate; A5 is skipped for short notes).
        if note is not None:
            if not isinstance(note, str):
                raise ToolError("note must be a string")
            if len(note) > 500:
                COUNTERS.reject_outcome("note_too_long")
                audit_event({"event": "reject", "action": "outcome", "reason": "note_too_long",
                             "skill_id": skill_id, "note_length": len(note),
                             "session_id": session_id})
                raise ToolError(f"note length {len(note)} exceeds 500-char cap [D3]")
            try:
                from .skill_content_scanner import scan_body as _scan
                _scan(note, is_outcome_note=True)
            except ValueError as e:
                COUNTERS.reject_outcome("note_content_scan")
                audit_event({"event": "reject", "action": "outcome", "reason": "note_content_scan",
                             "detail": str(e), "skill_id": skill_id, "session_id": session_id})
                raise ToolError(str(e)) from e

        parts = [f"outcome: skill={skill_id} succeeded={bool(succeeded)}"]
        if note:
            parts.append(f"note: {note}")
        outcome_body = "\n".join(parts)

        attribution = author_attribution(session_id=session_id)
        meta_out: dict = {
            "record_type": "skill_outcome",
            "skill_id": skill_id,
            "succeeded": bool(succeeded),
            "source": "mcp",
            **attribution,
        }
        if note:
            meta_out["note"] = note

        rid = db.record(
            outcome_body,
            memory_type="episodic",
            importance=0.5,
            valence=0.0,
            metadata=meta_out,
            namespace=OUTCOME_NAMESPACE,
            certainty=1.0,
            domain="skill_outcome",
            source="system",
            emotional_state=None,
        )

        COUNTERS.record_outcome()
        audit_event({
            "event": "accept", "action": "outcome",
            "skill_id": skill_id, "succeeded": bool(succeeded),
            "note_present": note is not None, "rid": rid,
            "audit_nonce": attribution["audit_nonce"],
            "session_id": session_id,
        })
        return json.dumps({"rid": rid, "skill_id": skill_id, "recorded": True})

    # ── get ──
    if action == "get":
        if not skill_id:
            raise ToolError("skill_id required for action='get'")
        try:
            validate_skill_id(skill_id)
        except ValueError as e:
            raise ToolError(str(e)) from e
        for h in _list_skill_memories(db, limit=500):
            meta = (h.get("metadata") if isinstance(h, dict) else getattr(h, "metadata", None)) or {}
            if meta.get("skill_id") != skill_id:
                continue
            body_text = h.get("text") if isinstance(h, dict) else getattr(h, "text", None)
            # E1 — tamper check on direct lookup too.
            if not verify_body_hash(body_text or "", meta.get("body_sha256")):
                audit_event({
                    "event": "tamper_detected", "action": "get",
                    "skill_id": skill_id,
                    "rid": h.get("rid") if isinstance(h, dict) else getattr(h, "rid", None),
                    "session_id": session_id,
                })
                return _err(
                    f"skill {skill_id!r} body hash mismatch — possible tampering. "
                    "Refusing to surface. See audit log for details.",
                    skill_id=skill_id,
                )
            return json.dumps({
                "rid": h.get("rid") if isinstance(h, dict) else getattr(h, "rid", None),
                "skill_id": skill_id,
                "skill_type": meta.get("skill_type"),
                "applies_to": meta.get("applies_to", []),
                "triggers": meta.get("triggers", []),
                "version": meta.get("version"),
                "author_origin": meta.get("author_origin"),
                "wall_clock_at_define": meta.get("wall_clock_at_define"),
                "body": body_text,
            })
        return _err(f"skill {skill_id!r} not found", skill_id=skill_id)

    # ── list ──
    if action == "list":
        rows = _list_skill_memories(db, limit=max(1, min(500, limit * 5)))
        items = []
        for h in rows:
            meta = (h.get("metadata") if isinstance(h, dict) else getattr(h, "metadata", None)) or {}
            if meta.get("record_type") != "skill":
                continue
            if applies_to:
                skill_applies = set(meta.get("applies_to") or [])
                if not (set(applies_to) & skill_applies):
                    continue
            if skill_type:
                if meta.get("skill_type") != skill_type:
                    continue
            items.append({
                "rid": h.get("rid") if isinstance(h, dict) else getattr(h, "rid", None),
                "skill_id": meta.get("skill_id"),
                "skill_type": meta.get("skill_type"),
                "applies_to": meta.get("applies_to", []),
                "version": meta.get("version"),
                "author_origin": meta.get("author_origin"),
            })
            if len(items) >= limit:
                break
        return json.dumps({"count": len(items), "results": items})

    raise ToolError(f"unreachable: action={action!r}")



# ── 17. gaps ──


@_specialist_tool(annotations=ToolAnnotations(title="Gaps", readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False))
def gaps(
    min_count: int = 3,
    max_avg_top_score: float = 0.4,
    limit: int = 20,
    ctx: Context = None,
) -> str:
    """Surface knowledge gaps — frequently-asked, poorly-answered queries
    (v0.9.0 engine demand log).

    The substrate logs every recall and tracks how often each query is asked
    + what top scores it surfaces. `knowledge_gaps()` returns the queries
    that are asked often but answered poorly — the substrate's "known
    unknowns". Use this to drive proactive learning: when the agent sees a
    gap, it can ask the user, fetch info, or note the limitation.

    Args:
        min_count: Only surface queries asked at least this many times.
        max_avg_top_score: Only surface queries whose best recall score
            averages below this (lower = poorer answer).
        limit: Max gaps to return.
    """
    db = _get_db(ctx)
    rows = db.knowledge_gaps(min_count=min_count, max_avg_top_score=max_avg_top_score, limit=limit)
    return json.dumps({"count": len(rows or []), "gaps": rows or []})


# ── 18. conversation ──


@_specialist_tool(annotations=ToolAnnotations(title="Conversation", readOnlyHint=False, destructiveHint=True, idempotentHint=False, openWorldHint=False))
def conversation(
    action: str,
    namespace: str = "default",
    role: str | None = None,
    content: str | None = None,
    max_turns: int = 10,
    limit: int = 10,
    ctx: Context = None,
) -> str:
    """Bounded encrypted working-memory ring buffer for raw conversation
    turns (v0.9.0 engine conversation primitive).

    Unlike `remember` (which stores extracted semantic memories), this stores
    verbatim turns — useful for short-horizon working memory, e.g. "what
    exactly did the user say two messages ago". The ring is bounded per
    namespace; oldest turns evict when `max_turns` is exceeded.

    ACTIONS:
    - "record":  Append a turn (needs role + content).
    - "recent":  Retrieve last N turns, oldest-first.
    - "clear":   Drop the buffer for a namespace.

    Args:
        action: "record" | "recent" | "clear".
        namespace: Ring buffer namespace (separate buffers per agent / topic).
        role: "user" | "assistant" | "system" | "tool" — caller's choice.
        content: The verbatim turn text.
        max_turns: Ring size at record time (default 10).
        limit: How many recent turns to return.
    """
    if action not in ("record", "recent", "clear"):
        raise ToolError("action must be 'record', 'recent', or 'clear'")
    db = _get_db(ctx)

    if action == "record":
        if not role or not content:
            raise ToolError("role and content required for action='record'")
        db.record_turn(namespace, role, content, max_turns=max_turns)
        return json.dumps({"recorded": True, "namespace": namespace, "role": role})

    if action == "recent":
        turns = db.recent_turns(namespace, limit=limit) or []
        return json.dumps({"count": len(turns), "namespace": namespace, "turns": turns})

    if action == "clear":
        removed = db.clear_turns(namespace)
        return json.dumps({"namespace": namespace, "removed": removed})

    raise ToolError(f"unreachable: action={action!r}")


# ── 19. task ──


@_specialist_tool(annotations=ToolAnnotations(title="Task", readOnlyHint=False, destructiveHint=True, idempotentHint=False, openWorldHint=False))
def task(
    action: str,
    namespace: str = "default",
    title: str | None = None,
    priority: str | None = None,
    parent_id: str | None = None,
    task_id: str | None = None,
    status: str | None = None,
    ctx: Context = None,
) -> str:
    """Substrate-backed task / chore store (v0.9.0 engine).

    A thin general-purpose to-do tracker baked into yantrikdb — survives
    sessions, lives next to memories so future agents see open tasks at
    session_digest time.

    ACTIONS:
    - "add":    Create a task (needs title; optional priority + parent_id).
    - "get":    Fetch one task by id.
    - "list":   List tasks in a namespace, optionally filtered by status.
    - "update": Update status and/or priority (needs task_id).
    - "delete": Delete a task (needs task_id).

    PRIORITY: "low" | "medium" | "high" — priority-ordered in `list`.
    STATUS:   typically "open" | "doing" | "done" | "blocked".

    Args:
        action: "add" | "get" | "list" | "update" | "delete".
        namespace: Per-project / per-agent isolation.
        title: Task description (for add).
        priority: "low" | "medium" | "high" (for add / update).
        parent_id: Optional parent task id (for add — sub-task tree).
        task_id: Task id (for get / update / delete).
        status: Filter (for list) or new value (for update).
    """
    if action not in ("add", "get", "list", "update", "delete"):
        raise ToolError("action must be 'add', 'get', 'list', 'update', or 'delete'")
    db = _get_db(ctx)

    if action == "add":
        if not title or not title.strip():
            raise ToolError("title required for action='add'")
        # priority defaults at the ADD site now. The old param-level
        # default "medium" leaked into action="update": updating only
        # status silently RESET a high/low task to medium — a field the
        # caller never passed, mutated.
        eff_priority = priority or "medium"
        tid = db.task_add(namespace, title.strip(), priority=eff_priority, parent_id=parent_id)
        return json.dumps({"task_id": tid, "title": title.strip(), "priority": eff_priority})

    if action == "get":
        if not task_id:
            raise ToolError("task_id required for action='get'")
        row = db.task_get(task_id)
        if row is None:
            return _err(f"task {task_id!r} not found", task_id=task_id)
        return json.dumps(row)

    if action == "list":
        rows = db.task_list(namespace, status=status) or []
        return json.dumps({"count": len(rows), "namespace": namespace, "tasks": rows})

    if action == "update":
        if not task_id:
            raise ToolError("task_id required for action='update'")
        if status is None and priority is None:
            raise ToolError("at least one of status / priority required for action='update'")
        existed = db.task_update(task_id, status=status, priority=priority)
        return json.dumps({"task_id": task_id, "updated": existed})

    if action == "delete":
        if not task_id:
            raise ToolError("task_id required for action='delete'")
        removed = db.task_delete(task_id)
        return json.dumps({"task_id": task_id, "removed": removed})

    raise ToolError(f"unreachable: action={action!r}")


# ── 20. pack (v0.11.0 — signed portable memory bundles) ──
# Registers ONLY when the ENGINE actually carries the pack substrate
# (feature probe, not a version parse — same gating rule as the contract
# suites). On a v0.10 engine the tool is simply absent rather than present
# and failing on every call: absent beats advertised-but-degraded
# (agreement #6). Specialist-tier, so `core` profile stays lean.
#
# Read actions (list/inspect/publishers) are always safe. WRITE actions
# (install/uninstall/mount/unmount/trust/untrust) mutate what the agent
# will recall as fact and are gated behind YANTRIKDB_ENABLE_PACK_WRITES=1:
# importing a third party's memories into a user's substrate is an
# operator decision, not an agent-initiated one.

_PACK_WRITES = os.environ.get("YANTRIKDB_ENABLE_PACK_WRITES", "").strip().lower() in (
    "1", "true", "yes",
)
_PACK_READ_ACTIONS = ("list", "inspect", "publishers", "embedder_identity")
_PACK_WRITE_ACTIONS = (
    "install", "uninstall", "mount", "unmount", "unmount_all", "trust", "untrust",
)


def _pack_engine_supported() -> bool:
    """True when the loaded engine exposes the v0.11 pack surface."""
    try:
        from yantrikdb import YantrikDB
    except ImportError:  # pragma: no cover - engine always present in practice
        return False
    return hasattr(YantrikDB, "install_pack") and hasattr(YantrikDB, "mounted_packs")


def _translate_pack_error(e: Exception, path_or_id: str) -> str | None:
    """Translate v0.11 typed pack failures into agent-actionable MCP errors.

    Branch on TYPE (never message regex), same discipline as
    _translate_idempotency_error. Returns None when the exception isn't
    pack-related so the caller re-raises unchanged."""
    import yantrikdb

    mismatch = getattr(yantrikdb, "PackEmbedderMismatch", None)
    already = getattr(yantrikdb, "PackAlreadyMounted", None)
    badsig = getattr(yantrikdb, "PackSignatureInvalid", None)

    if mismatch is not None and isinstance(e, mismatch):
        # The engine's own message is unusually good here (it explains the
        # shared-query-encoding failure mode) — pass it through, then name
        # the fix rather than restating the symptom.
        return _err(
            f"pack embedder mismatch for {path_or_id!r}: {e} "
            f"FIX: re-seal the pack on a host running this database's embedder "
            f"(see pack(action='embedder_identity')), or ask the publisher for a "
            f"build matching it. Mounting across embedding spaces returns "
            f"plausible-looking but meaningless recalls.",
            pack=path_or_id,
        )
    if already is not None and isinstance(e, already):
        return _err(
            f"pack {path_or_id!r} is already mounted — nothing to do. "
            f"Use pack(action='list') to see what is mounted, or "
            f"pack(action='unmount', pack_id=...) first to re-mount from a "
            f"different file.",
            pack=path_or_id,
        )
    if badsig is not None and isinstance(e, badsig):
        return _err(
            f"pack signature invalid for {path_or_id!r}: {e}. The file does not "
            f"match the signature its publisher claims — treat it as tampered "
            f"or truncated and re-download from the publisher.",
            pack=path_or_id,
        )
    return None


if _pack_engine_supported():

    @_specialist_tool(annotations=ToolAnnotations(title="Pack", readOnlyHint=False, destructiveHint=True, idempotentHint=False, openWorldHint=False))
    def pack(
        action: str,
        path: str | None = None,
        pack_id: str | None = None,
        pubkey: str | None = None,
        label: str | None = None,
        allow_unverified_embedder: bool = False,
        ctx: Context = None,
    ) -> str:
        """Signed, portable memory bundles — inspect, install, and trust packs.

        A pack is a sealed corpus another agent or vendor published. Mounted
        pack memories are recallable alongside your own but are DOWN-WEIGHTED
        (tier_multiplier < 1.0): what the user told you locally always
        outranks imported knowledge.

        READ ACTIONS (always available):
        - "list":        Installed + mounted packs (id, name, origin, trust, rows).
        - "inspect":     Read a pack file's manifest WITHOUT installing it.
                         path=<file>. Shows origin, signature, embedder, rows —
                         always inspect before you install.
        - "publishers":  Public keys this database trusts.
        - "embedder_identity": This database's embedding fingerprint. A pack
                         must be sealed against a matching space to mount.

        WRITE ACTIONS (operator-gated; set YANTRIKDB_ENABLE_PACK_WRITES=1):
        - "install":     Install + mount a pack. path=<file>.
        - "uninstall":   Remove a pack and its rows. pack_id=<id>.
        - "mount"/"unmount"/"unmount_all": Session-scoped mount control.
        - "trust":       Trust a publisher key. pubkey=<hex>, label=<name>.
        - "untrust":     Revoke a publisher key. pubkey=<hex>.

        Args:
            action: One of the read/write actions above.
            path: Pack file path (inspect / install / mount).
            pack_id: Pack identifier, e.g. "origin@1.0.0" (uninstall / unmount).
            pubkey: Publisher public key hex (trust / untrust).
            label: Human label for a trusted publisher (trust).
            allow_unverified_embedder: Mount despite an unverified embedder.
                Does NOT override a hard dimension mismatch.
        """
        valid = _PACK_READ_ACTIONS + _PACK_WRITE_ACTIONS
        if action not in valid:
            raise ToolError(f"action must be one of {', '.join(valid)}")
        if action in _PACK_WRITE_ACTIONS and not _PACK_WRITES:
            raise ToolError(
                f"pack action {action!r} is disabled on this server. Installing "
                f"or trusting a pack imports third-party memories into the "
                f"user's substrate — an operator decision. Enable with "
                f"YANTRIKDB_ENABLE_PACK_WRITES=1. Read actions "
                f"({', '.join(_PACK_READ_ACTIONS)}) remain available."
            )

        db = _get_db(ctx)
        target = path or pack_id or pubkey or ""

        try:
            if action == "list":
                return json.dumps({
                    "installed": db.installed_packs(),
                    "mounted": db.mounted_packs(),
                })

            if action == "inspect":
                if not path:
                    raise ToolError("path required for action='inspect'")
                man = db.read_pack_manifest(path)
                if not man:
                    return _err(f"no readable pack manifest at {path!r}")
                # Surface the trust posture explicitly: an unsigned pack is
                # installable but carries no publisher guarantee, and the
                # agent must be able to say so before recommending install.
                man = dict(man)
                man["trust_note"] = (
                    "signed by publisher — verify the key via "
                    "pack(action='publishers')"
                    if man.get("signed")
                    else "UNSIGNED — no publisher guarantee; provenance rests "
                         "entirely on where you obtained this file"
                )
                return json.dumps(man, default=str)

            if action == "publishers":
                return json.dumps({"trusted_publishers": db.trusted_publishers()})

            if action == "embedder_identity":
                ident = db.embedder_identity()
                if ident is None:
                    return json.dumps({
                        "embedder_identity": None,
                        "note": "not yet adopted — this database has not embedded "
                                "anything. It adopts on first write.",
                    })
                return json.dumps({"embedder_identity": ident})

            if action == "install":
                if not path:
                    raise ToolError("path required for action='install'")
                installed_id = db.install_pack(path)
                mounted = [m for m in db.mounted_packs() if m.get("pack_id") == installed_id]
                return json.dumps({
                    "installed": installed_id,
                    "mounted": mounted[0] if mounted else None,
                })

            if action == "uninstall":
                if not pack_id:
                    raise ToolError("pack_id required for action='uninstall'")
                before = (db.stats() or {}).get("active_memories")
                removed = db.uninstall_pack(pack_id)
                after = (db.stats() or {}).get("active_memories")
                # Zero-residue is the trust property: report it, don't assume it.
                return json.dumps({
                    "pack_id": pack_id,
                    "removed": removed,
                    "active_memories_before": before,
                    "active_memories_after": after,
                })

            if action == "mount":
                if not path:
                    raise ToolError("path required for action='mount'")
                db.mount_pack(path, allow_unverified_embedder=allow_unverified_embedder)
                return json.dumps({"mounted": db.mounted_packs()})

            if action == "unmount":
                if not pack_id:
                    raise ToolError("pack_id required for action='unmount'")
                db.unmount_pack(pack_id)
                return json.dumps({"unmounted": pack_id, "mounted": db.mounted_packs()})

            if action == "unmount_all":
                db.unmount_all_packs()
                return json.dumps({"unmounted_all": True, "mounted": db.mounted_packs()})

            if action == "trust":
                if not pubkey:
                    raise ToolError("pubkey required for action='trust'")
                db.trust_publisher(pubkey, label=label)
                return json.dumps({"trusted": pubkey, "label": label,
                                   "trusted_publishers": db.trusted_publishers()})

            if action == "untrust":
                if not pubkey:
                    raise ToolError("pubkey required for action='untrust'")
                db.untrust_publisher(pubkey)
                return json.dumps({"untrusted": pubkey,
                                   "trusted_publishers": db.trusted_publishers()})

        except ToolError:
            raise
        except Exception as e:  # typed pack errors -> actionable MCP errors
            translated = _translate_pack_error(e, target)
            if translated is not None:
                return translated
            raise

        raise ToolError(f"unreachable: action={action!r}")


# ── 21. admin (operator-gated, cluster mode) ──
# Registers ONLY when an operator sets YANTRIKDB_ENABLE_ADMIN_TOOLS=1 —
# absent beats advertised-but-degraded (agreement #6), and cluster
# maintenance behind a master token is not an agent-facing default.

if os.environ.get("YANTRIKDB_ENABLE_ADMIN_TOOLS", "").strip().lower() in ("1", "true", "yes"):

    @mcp.tool(annotations=ToolAnnotations(title="Admin", readOnlyHint=False, destructiveHint=False, idempotentHint=False, openWorldHint=False))
    def admin(
        action: str,
        tenant: str | None = None,
        split_oversized: bool = False,
        repair_artifacts: bool = False,
        ctx: Context = None,
    ) -> str:
        """Cluster maintenance operations (operator-gated; master token).

        ACTIONS:
        - "maintenance_run":    Run a maintenance cycle server-side.
                                tenant=<db> for one DB, omit for all.
        - "maintenance_status": Worker/tenant maintenance status.

        Cluster (YANTRIKDB_SERVER_URL) only — in embedded mode use
        think(maintenance_cycle=True) instead; the engine is in-process.

        Args:
            action: "maintenance_run" or "maintenance_status".
            tenant: Optional single-tenant scope.
            split_oversized / repair_artifacts: Heavy passes (run only).
        """
        if action not in ("maintenance_run", "maintenance_status"):
            raise ToolError("action must be 'maintenance_run' or 'maintenance_status'")
        if not os.environ.get("YANTRIKDB_SERVER_URL", "").strip():
            raise ToolError(
                "admin is cluster-only. In embedded mode the engine is "
                "in-process — use think(maintenance_cycle=True)."
            )
        db = _get_db(ctx)
        if action == "maintenance_run":
            result = db.maintenance_run(
                tenant=tenant, split_oversized=split_oversized,
                repair_artifacts=repair_artifacts,
            )
        else:
            result = db.maintenance_status(tenant=tenant)
        return json.dumps(result if isinstance(result, dict) else {"result": result})


# ── Atlas (v0.24.0) ──
#
# Export this store's Memory Atlas (shipped in the engine package as
# yantrikdb/atlas/export_atlas.py + index.html) and serve it on localhost,
# so "show me my memory" becomes one call and a link.
#
# The exporter runs as a CHILD PROCESS, by ABSOLUTE SCRIPT PATH, on purpose:
# it reads the store with Python's sqlite3, and a second SQLite library may
# never open the store inside the engine's own process (CONCURRENCY.md
# rule 9 in the engine repo). It is invoked as a script rather than with
# `-m yantrikdb.atlas...` so the child never imports the `yantrikdb`
# package, whose __init__ loads the native engine module. From a separate
# process the read is safe: read-only, and the exporter refuses if the
# file changes while it reads.

_atlas_servers: dict[str, tuple[object, str]] = {}  # resolved out_dir -> (httpd, url)
_atlas_lock = threading.Lock()


def _atlas_exporter_path() -> Path | None:
    """Absolute path of the engine package's exporter script, or None when
    the installed engine predates it. `find_spec` on the top-level package
    does not execute it (and in this process it is already imported)."""
    import importlib.util

    try:
        spec = importlib.util.find_spec("yantrikdb")
    except (ImportError, ValueError):
        return None
    for loc in (spec.submodule_search_locations or []) if spec else []:
        p = Path(loc) / "atlas" / "export_atlas.py"
        if p.is_file():
            return p
    return None


def _atlas_serve_available() -> bool:
    import importlib.util

    try:
        return importlib.util.find_spec("yantrikdb.atlas.serve") is not None
    except (ImportError, ValueError):
        return False


def _atlas_store_path() -> Path:
    if os.environ.get("YANTRIKDB_SERVER_URL", "").strip():
        raise ToolError(
            "atlas needs an embedded store: it reads the .db file next to this "
            "server, and cluster mode (YANTRIKDB_SERVER_URL) has no local file. "
            "Run `yantrikdb atlas <path/to/store.db>` on a node instead."
        )
    p = Path(os.environ.get("YANTRIKDB_DB_PATH", str(Path.home() / ".yantrikdb" / "memory.db")))
    if not p.is_file():
        raise ToolError(f"no store file at {p} — nothing to export yet")
    return p


def _run_exporter(cmd: list[str]):
    """Run the exporter command; separated so tests can stand it in."""
    import subprocess

    return subprocess.run(cmd, capture_output=True, text=True, timeout=600)


def _serve_dir(out_dir: Path, port: int) -> str:
    """Serve the export directory through the engine package's allowlist
    server (`yantrikdb.atlas.serve`): exactly index.html, data.json and
    export-report.json, no listings, no symlink escapes — the same code the
    `yantrikdb atlas` CLI uses, so the two cannot drift. One server per
    directory for the life of this process."""
    from yantrikdb.atlas.serve import serve_in_background

    key = str(out_dir.resolve())
    with _atlas_lock:
        if key in _atlas_servers:
            return _atlas_servers[key][1]
        httpd, url = serve_in_background(out_dir, port)
        _atlas_servers[key] = (httpd, url)
        return url


@_specialist_tool(annotations=ToolAnnotations(title="Atlas", readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False))
def atlas(
    action: str = "export",
    out_dir: str | None = None,
    port: int = 0,
    label: str | None = None,
    open_browser: bool = False,
    ctx: Context = None,
) -> str:
    """Export this store's Memory Atlas (a static page: every memory, its
    entity links, claims, revision history and tasks) and serve it on
    127.0.0.1. Read-only; nothing leaves the machine.

    ACTIONS:
    - "export": (default) export and serve; returns the local URL, the
      output directory and the exporter's report. Re-running refreshes the
      files under the same URL.
    - "status": the atlas servers this process is running.

    Args:
        out_dir: Output directory (default `<store>.atlas/` beside the store).
        port: Local port (0 = free one).
        label: Provenance label shown in the page header.
        open_browser: Also open the URL in the browser.

    Embedded mode only (cluster mode: use the `yantrikdb atlas` CLI on a
    node). Needs an engine that ships yantrikdb/atlas/.
    """
    if action not in ("export", "status"):
        raise ToolError("action must be 'export' or 'status'")
    if action == "status":
        with _atlas_lock:
            servers = [{"out_dir": k, "url": v[1]} for k, v in _atlas_servers.items()]
        return json.dumps({"servers": servers})

    store = _atlas_store_path()
    script = _atlas_exporter_path()
    if script is None or not _atlas_serve_available():
        raise ToolError(
            "this engine package does not ship the atlas exporter and server "
            "(yantrikdb/atlas/). Upgrade yantrikdb to a release that includes them, "
            "or run examples/memory_atlas/export_atlas.py from the engine repository."
        )
    from yantrikdb.atlas.serve import atlas_out_dir

    try:
        # Never the store's directory; never an existing directory that is
        # not already an atlas export (nothing unrelated overwritten or served).
        out = atlas_out_dir(Path(out_dir) if out_dir else store.with_name(store.name + ".atlas"), store)
    except ValueError as e:
        raise ToolError(str(e))
    cmd = [sys.executable, str(script), "--stores", str(store), "--out", str(out)]
    if label:
        cmd += ["--label", label]
    try:
        proc = _run_exporter(cmd)
    except Exception as e:  # timeout, interpreter missing — never a traceback to the agent
        raise ToolError(f"atlas export did not run: {type(e).__name__}: {e}")
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-3:]
        raise ToolError("atlas export failed: " + (" | ".join(tail) if tail else "no output"))

    report: dict = {}
    report_path = out / "export-report.json"
    if report_path.is_file():
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
        except ValueError:
            report = {"unreadable": str(report_path)}

    url = _serve_dir(out, port)
    if open_browser:
        import webbrowser

        try:
            webbrowser.open(url)
        except Exception:  # headless host; the URL is still returned
            pass
    return json.dumps({"url": url, "out_dir": str(out), "store": str(store), "report": report})
