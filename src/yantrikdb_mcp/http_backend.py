"""HTTP backend — proxies MCP tool calls to a YantrikDB HTTP cluster.

When YANTRIKDB_SERVER_URL is set (e.g. "http://192.168.4.140:7438,http://192.168.4.141:7438"),
the MCP server forwards all operations to the cluster via HTTP instead of using
the embedded engine.  Leader auto-discovery handles Raft failovers transparently.

Not every embedded-backend method has a corresponding HTTP endpoint yet. The
methods that don't raise `RemoteUnsupportedError` with a clear hint, instead
of an opaque `AttributeError`. See yantrikdb-mcp issue #2 for context.
"""

import json
import logging
import time
from urllib.parse import urljoin

import requests

log = logging.getLogger("yantrikdb.mcp.http")


def _recall_response(response: dict, items: list[dict]) -> dict:
    """Keep server metadata only when local filtering left every row intact."""
    changed = len(items) != len(response.get("results", []))
    # HTTP has no local engine scorer. Use the existing best-score fallback
    # when server confidence or hints describe a different result set.
    confidence = (
        max((r.get("score", 0.0) for r in items), default=0.0)
        if changed or "confidence" not in response
        else response["confidence"]
    )
    return {
        "results": items,
        "confidence": confidence,
        "hints": [] if changed else response.get("hints", []),
    }


def _within(created_at, window: tuple) -> bool:
    """True when a row's created_at falls inside [since, until].

    A row with NO created_at fails the window: for a time-window query,
    "recorded at an unknown time" is not "recorded inside the window", and
    admitting it would smuggle unfiltered rows past the filter.
    """
    if created_at is None:
        return False
    try:
        ts = float(created_at)
    except (TypeError, ValueError):
        return False
    return window[0] <= ts <= window[1]


class RemoteUnsupportedError(NotImplementedError):
    """Raised when a method is not yet exposed over the HTTP transport.

    Using NotImplementedError as the base means tool handlers that catch it
    can render a friendly message; raw `except Exception` callers also see a
    sensible class name in tracebacks.
    """

    def __init__(self, method: str, hint: str = "") -> None:
        msg = (
            f"{method!r} is not supported when YANTRIKDB_SERVER_URL points at a "
            f"remote cluster — the embedded backend exposes it but the HTTP "
            f"transport does not yet have a corresponding endpoint."
        )
        if hint:
            msg = f"{msg}\nHint: {hint}"
        msg = (
            f"{msg}\nWorkaround: run yantrikdb-mcp in embedded mode "
            f"(unset YANTRIKDB_SERVER_URL) or open an issue at "
            f"https://github.com/yantrikos/yantrikdb-mcp/issues."
        )
        super().__init__(msg)
        self.method = method


class HttpBackend:
    """Drop-in replacement for the embedded YantrikDB engine that forwards to HTTP API.

    Implements the same method signatures that tools.py calls on the db object,
    so `_get_db(ctx)` can return this transparently.
    """

    def __init__(self, server_urls: list[str], token: str, timeout: int = 15):
        self._nodes = server_urls
        self._token = token
        self._leader: str | None = None
        self._timeout = timeout
        self._session = requests.Session()
        self._session.headers["Content-Type"] = "application/json"
        if token:
            self._session.headers["Authorization"] = f"Bearer {token}"

    # ── leader discovery ────────────────────────────────────────────

    def _find_leader(self) -> str:
        """Query /v1/health on each node, return the one that accepts writes."""
        for node in self._nodes:
            try:
                r = self._session.get(f"{node}/v1/health", timeout=3)
                if r.ok:
                    data = r.json()
                    if data.get("cluster", {}).get("accepts_writes", False):
                        self._leader = node
                        return node
            except Exception:
                continue
        # No leader found — fall back to first node (might be single-node)
        # or the last known leader
        if self._leader:
            return self._leader
        self._leader = self._nodes[0]
        return self._leader

    def _url(self, path: str) -> str:
        """Get full URL for an API path, discovering leader if needed."""
        if not self._leader:
            self._find_leader()
        return f"{self._leader}{path}"

    def _post(self, path: str, body: dict, retries: int = 2) -> dict:
        """POST to the leader with auto-retry on 503 (leader failover)."""
        for attempt in range(retries + 1):
            try:
                r = self._session.post(self._url(path), json=body, timeout=self._timeout)
                if r.status_code == 503:
                    # Leader may have flipped — rediscover
                    log.warning("503 from %s, rediscovering leader...", self._leader)
                    self._leader = None
                    self._find_leader()
                    continue
                r.raise_for_status()
                return r.json()
            except requests.exceptions.ConnectionError:
                self._leader = None
                self._find_leader()
                if attempt == retries:
                    raise
        return {}

    def _get(self, path: str, params: dict | None = None, retries: int = 2) -> dict:
        """GET from the leader with auto-retry on 503."""
        for attempt in range(retries + 1):
            try:
                r = self._session.get(self._url(path), params=params, timeout=self._timeout)
                if r.status_code == 503:
                    self._leader = None
                    self._find_leader()
                    continue
                r.raise_for_status()
                return r.json()
            except requests.exceptions.ConnectionError:
                self._leader = None
                self._find_leader()
                if attempt == retries:
                    raise
        return {}

    def _get_optional(self, path: str, params: dict | None = None,
                      retries: int = 2) -> dict | None:
        """GET where a 404 is an EXPECTED empty result, not an error.

        Used by chain-head / current-value style endpoints where "no such
        thing yet" is a normal branch the caller handles, returning None
        instead of raising `requests.HTTPError`. All other non-2xx statuses
        (and 503-driven leader rediscovery) behave exactly like `_get`.
        """
        for attempt in range(retries + 1):
            try:
                r = self._session.get(self._url(path), params=params, timeout=self._timeout)
                if r.status_code == 503:
                    self._leader = None
                    self._find_leader()
                    continue
                if r.status_code == 404:
                    return None
                r.raise_for_status()
                return r.json()
            except requests.exceptions.ConnectionError:
                self._leader = None
                self._find_leader()
                if attempt == retries:
                    raise
        return {}

    # ── methods called by tools.py ──────────────────────────────────

    def record(self, text: str, *, memory_type="semantic", importance=0.5,
               valence=0.0, metadata=None, namespace="default", certainty=0.8,
               domain="general", source="user", emotional_state=None,
               idempotency_key=None, **_kw) -> str:
        # Honest surface (ecosystem agreement #6): the HTTP gateway hasn't
        # wired idempotency keys yet — forwarding one would be silently
        # dropped server-side, which is worse than refusing. Raise so the
        # tool layer's translator names the limitation to the agent.
        if idempotency_key:
            raise ValueError(
                "idempotency_key is not supported over the HTTP cluster "
                "backend yet (/v1/remember has no key field); retry without "
                "the key or use embedded mode for exactly-once writes"
            )
        body = {
            "text": text,
            "memory_type": memory_type,
            "importance": importance,
            "valence": valence,
            "metadata": metadata or {},
            "namespace": namespace,
            "certainty": certainty,
            "domain": domain,
            "source": source,
        }
        if emotional_state:
            body["emotional_state"] = emotional_state
        result = self._post("/v1/remember", body)
        return result.get("rid", "")

    def recall_with_response(self, *, query: str, top_k: int = 10,
                             memory_type=None, include_consolidated=False,
                             expand_entities=True, namespace=None,
                             domain=None, source=None,
                             time_window: tuple | None = None) -> dict:
        body: dict = {"query": query, "top_k": top_k}
        # These two were accepted and silently dropped — recall(
        # expand_entities=...) / include_consolidated=True did nothing on
        # cluster while working embedded. Forward both; a server that
        # ignores unknown body fields behaves exactly as before, one that
        # honors them now honors the caller.
        body["include_consolidated"] = include_consolidated
        body["expand_entities"] = expand_entities
        if memory_type:
            body["memory_type"] = memory_type
        if namespace:
            body["namespace"] = namespace
        if domain:
            body["domain"] = domain
        if source:
            body["source"] = source
        if time_window:
            # Forwarded for servers that will honor it; POST-FILTERED below
            # for those that don't, because a window silently unapplied
            # returns out-of-window rows as if they were in-window — the
            # exact failure the parameter exists to fix. Until the server
            # wires it, cluster callers get reduced in-window depth (the
            # top_k is relevance-picked before the client filter), never
            # wrong rows.
            body["time_window"] = [time_window[0], time_window[1]]
        result = self._post("/v1/recall", body)
        # Adapt server response to match embedded engine format
        items = []
        for r in result.get("results", []):
            if time_window and not _within(r.get("created_at"), time_window):
                continue
            items.append({
                "rid": r.get("rid", ""),
                "text": r.get("text", ""),
                "type": r.get("memory_type", "semantic"),
                "score": r.get("score", 0.0),
                "importance": r.get("importance", 0.5),
                "created_at": r.get("created_at", 0),
                "why_retrieved": r.get("why_retrieved", []),
                "current_status": r.get("current_status"),
                "superseded_by": r.get("superseded_by"),
            })
        return _recall_response(result, items)

    def recall(self, *, query: str, top_k: int = 10, memory_type=None,
               include_consolidated=False, expand_entities=True,
               namespace=None, domain=None, source=None,
               include_superseded: bool = False,
               time_window: tuple | None = None, **_kw) -> list:
        """Row-level recall (embedded `db.recall` parity) — used by the
        tool layer's include_superseded archaeology path. Forwards
        include_superseded to /v1/recall (yantrikdb-server wires the param
        in its v0.10 leg; older servers ignore it, which the tool layer
        surfaces via the why_retrieved/superseded_by fields being absent
        rather than silently — the row shape itself is identical)."""
        body: dict = {"query": query, "top_k": top_k}
        # These two were accepted and silently dropped — recall(
        # expand_entities=...) / include_consolidated=True did nothing on
        # cluster while working embedded. Forward both; a server that
        # ignores unknown body fields behaves exactly as before, one that
        # honors them now honors the caller.
        body["include_consolidated"] = include_consolidated
        body["expand_entities"] = expand_entities
        if memory_type:
            body["memory_type"] = memory_type
        if namespace:
            body["namespace"] = namespace
        if domain:
            body["domain"] = domain
        if source:
            body["source"] = source
        if include_superseded:
            body["include_superseded"] = True
        if time_window:
            # Same forward-plus-post-filter contract as recall_with_response
            # (see the comment there). This param must NOT fall into **_kw:
            # a swallowed window returns out-of-window rows as in-window.
            body["time_window"] = [time_window[0], time_window[1]]
        result = self._post("/v1/recall", body)
        rows = []
        for r in result.get("results", []):
            if time_window and not _within(r.get("created_at"), time_window):
                continue
            rows.append({
                "rid": r.get("rid", ""),
                "text": r.get("text", ""),
                "type": r.get("memory_type", "semantic"),
                "score": r.get("score", 0.0),
                "importance": r.get("importance", 0.5),
                "created_at": r.get("created_at", 0),
                "why_retrieved": r.get("why_retrieved", []),
                "current_status": r.get("current_status"),
                "superseded_by": r.get("superseded_by"),
                "disputed_with": r.get("disputed_with", []),
            })
        return rows

    def forget(self, rid: str) -> bool:
        result = self._post("/v1/forget", {"rid": rid})
        return result.get("found", False)

    def correct(self, rid: str, reason: str, *,
                new_text: str | None = None,
                new_importance=None, new_valence=None,
                metadata_merge: dict | None = None) -> dict:
        """Engine v0.7.20+ correct signature (Issue #47): reason is required,
        `correction_note` is gone, `new_text` is now optional. HTTP backend
        mirrors the embedded shape."""
        if not reason or not reason.strip():
            raise ValueError("reason must be non-empty")
        body: dict = {"rid": rid, "reason": reason}
        if new_text is not None:
            body["new_text"] = new_text
        if new_importance is not None:
            body["new_importance"] = new_importance
        if new_valence is not None:
            body["new_valence"] = new_valence
        if metadata_merge:
            body["metadata_merge"] = metadata_merge
        return self._post("/v1/correct", body)

    def think(self, config=None) -> "ThinkResult":
        # The config arrives as a plain DICT from tools.py. The old code did
        # getattr() on it — which never finds dict keys — AND looked up
        # "run_conflicts"/"run_patterns" where the dict carries
        # "run_conflict_scan"/"run_pattern_mining". Net effect: EVERY
        # restraint flag a caller passed was silently discarded and a
        # cluster think() always ran full consolidation. Same incident shape
        # as the maintenance dry_run: the caller's restraint dropped at a
        # boundary that swallowed the difference.
        body = {}
        if config:
            get = config.get if isinstance(config, dict) else (
                lambda k, d=None: getattr(config, k, d))
            for dict_key, wire_key in [
                ("run_consolidation", "run_consolidation"),
                ("run_conflict_scan", "run_conflicts"),
                ("run_pattern_mining", "run_patterns"),
                ("run_personality", "run_personality"),
                ("consolidation_limit", "consolidation_limit"),
                ("consolidation_time_window_days", "consolidation_time_window_days"),
                ("min_active_memories", "min_active_memories"),
                ("max_triggers", "max_triggers"),
            ]:
                v = get(dict_key)
                if v is not None:
                    body[wire_key] = v
        result = self._post("/v1/think", body)
        return _ThinkResult(result)

    def relate(self, src: str, dst: str, rel_type: str, weight: float = 1.0) -> str:
        body = {"src": src, "dst": dst, "rel_type": rel_type, "weight": weight}
        result = self._post("/v1/relate", body)
        return result.get("edge_id", "")

    def get_edges(self, entity: str) -> list:
        result = self._post("/v1/graph", {"action": "query", "entity": entity})
        edges = result.get("edges", [])
        return [_Edge(e) for e in edges]

    def get_conflicts(self, status=None, priority=None, entity=None,
                      conflict_type=None, limit=20) -> list:
        # Server may accept query-string filters; pass them through best-effort.
        params: dict = {}
        if status:
            params["status"] = status
        if priority:
            params["priority"] = priority
        if entity:
            params["entity"] = entity
        if conflict_type:
            params["conflict_type"] = conflict_type
        if limit:
            params["limit"] = limit
        result = self._get("/v1/conflicts", params=params or None)
        conflicts = result.get("conflicts", [])
        # Client-side filter belt-and-braces in case the server didn't honor a param
        if status:
            conflicts = [c for c in conflicts if c.get("status") == status]
        if priority:
            conflicts = [c for c in conflicts if c.get("priority") == priority]
        if entity:
            conflicts = [c for c in conflicts if c.get("entity") == entity]
        if conflict_type:
            conflicts = [c for c in conflicts if c.get("conflict_type") == conflict_type]
        # Return plain dicts — tools.py uses subscript access (c["..."]).
        # Embedded backend also returns dicts; HttpBackend used to wrap in
        # _Conflict, which broke `conflict(action="list")` with a
        # `'_Conflict' object is not subscriptable` error. (issue #2)
        return list(conflicts[:limit])

    def get_conflict(self, conflict_id: str):
        """Get a single conflict by id. Server has no /v1/conflicts/{id} GET
        today, so we filter the list response. Returns plain dict or None."""
        all_conf = self._get("/v1/conflicts").get("conflicts", [])
        for c in all_conf:
            if c.get("conflict_id") == conflict_id:
                return c
        return None

    def resolve_conflict(self, conflict_id: str, strategy: str,
                         winner_rid=None, new_text=None,
                         resolution_note=None, note=None) -> "_ResolveResult":
        body: dict = {"strategy": strategy}
        if winner_rid:
            body["winner_rid"] = winner_rid
        if new_text:
            body["new_text"] = new_text
        # Accept both kw spellings for cross-backend compat
        rn = resolution_note if resolution_note is not None else note
        if rn:
            body["resolution_note"] = rn
        # Server route is /v1/conflicts/{id}/resolve, NOT /v1/conflicts/resolve
        result = self._post(f"/v1/conflicts/{conflict_id}/resolve", body)
        return _ResolveResult(result)

    def dismiss_conflict(self, conflict_id: str, note=None) -> bool:
        body: dict = {"strategy": "dismiss"}
        if note:
            body["resolution_note"] = note
        self._post(f"/v1/conflicts/{conflict_id}/resolve", body)
        return True

    def reclassify_conflict(self, *args, **kw) -> "_ResolveResult":
        # No dedicated reclassify endpoint yet; closest path is resolve with a
        # custom strategy. Until the server exposes one, raise the clear
        # not-supported error so callers can degrade gracefully.
        raise self._not_supported(
            "reclassify_conflict",
            hint="Use embedded mode or file a feature request for "
                 "POST /v1/conflicts/{id}/reclassify."
        )

    def stats(self, namespace=None) -> "_Stats":
        params = {"namespace": namespace} if namespace else None
        result = self._get("/v1/stats", params=params)
        # tools.py uses both subscript access (result["procedural"] = ...)
        # and dict ops (s.get("active_memories", 0)) on this return value.
        # Wrap in _Stats which subclasses dict for those ops while still
        # exposing attribute-style access for legacy callers.  See
        # yantrikos/yantrikdb-mcp#2 follow-up.
        return _Stats(result)

    def get(self, rid: str):
        """Get a single memory by RID."""
        # Was a stub returning None — every rid then reported "Memory not
        # found", blaming the rid instead of the backend, and
        # update_importance (which pre-reads) failed with the same lie.
        raise RemoteUnsupportedError(
            "get-by-rid is not exposed by the HTTP API yet; this is a "
            "backend limitation, not a missing memory."
        )

    def get_beliefs_above(self, min_confidence: float) -> list:
        return []

    def get_patterns(self, pattern_type=None, status=None, limit=10) -> list:
        return []

    def recall_feedback(self, *, rid, feedback, query_text=None,
                        score_at_retrieval=None, rank_at_retrieval=None):
        # Was `pass` — tools.py then reported {"status": "recorded"}: a
        # false receipt for a write into the void, and the retrieval-tuning
        # loop silently never learned on cluster. Absent beats
        # advertised-but-inert (agreement #6).
        raise RemoteUnsupportedError(
            "recall_feedback is not exposed by the HTTP API yet; feedback "
            "was NOT recorded. Run against an embedded engine to tune "
            "retrieval, or upgrade the server when the endpoint ships."
        )

    def recall_refine(self, *, original_query_embedding, refinement_text,
                      original_rids, top_k, namespace=None, domain=None, source=None,
                      time_window: tuple | None = None):
        # Degraded refine: no server endpoint yet, so this is a plain recall
        # — but the ONE thing refine promises its caller is "not the hits I
        # just rejected", and the old fallback returned exactly those. Over-
        # fetch and filter the excluded rids client-side; the embedding-space
        # refinement math stays unavailable until the endpoint ships.
        excluded = set(original_rids or [])
        result = self.recall_with_response(
            query=refinement_text, top_k=top_k + len(excluded),
            namespace=namespace, domain=domain, source=source,
            time_window=time_window,
        )
        if excluded and isinstance(result, dict):
            kept = [r for r in result.get("results", [])
                    if r.get("rid") not in excluded]
            return _recall_response(result, kept[:top_k])
        return result

    def embed(self, text: str):
        return None  # Not needed for HTTP backend recall_refine fallback

    def get_personality(self, recompute=False) -> dict:
        result = self._get("/v1/personality")
        return result

    def session_end(self, session_id: str, summary: str | None = None) -> dict:
        """End an active session. Maps to DELETE /v1/sessions/{id}."""
        body: dict = {}
        if summary:
            body["summary"] = summary
        # _post supports POST; for DELETE we use the session directly
        url = self._url(f"/v1/sessions/{session_id}")
        r = self._session.delete(url, json=body, timeout=self._timeout)
        r.raise_for_status()
        return r.json() if r.content else {}

    # ── stubs for methods without HTTP endpoints today ──────────────
    # Each raises RemoteUnsupportedError with a clear pointer. This replaces
    # the previous behaviour of `AttributeError: 'HttpBackend' object has no
    # attribute '<method>'` (issue #2). Add real impls as endpoints land.

    @staticmethod
    def _not_supported(method: str, hint: str = "") -> RemoteUnsupportedError:
        return RemoteUnsupportedError(method, hint)

    # All stubs accept *args, **kw defensively.  The tool layer in tools.py
    # injects positional args and kwargs (notably `namespace`) that don't
    # match the embedded backend's signatures cleanly.  A v0.5.1 stub like
    # `def procedural_stats(self)` would TypeError on an unexpected kwarg
    # before it could raise the friendlier RemoteUnsupportedError —
    # exactly the @acidport regression report on stats(action="stats")
    # in yantrikos/yantrikdb-mcp#2 follow-up.

    def procedural_stats(self, *args, **kw) -> dict:
        raise self._not_supported(
            "procedural_stats",
            hint="No /v1/stats sub-endpoint for procedural state today."
        )

    def archive(self, *args, **kw) -> bool:
        raise self._not_supported("archive")

    def hydrate(self, *args, **kw) -> bool:
        raise self._not_supported("hydrate")

    def list_memories(self, *args, **kw) -> list:
        raise self._not_supported("list_memories",
                                  hint="Use recall_with_response with a broad query.")

    def derive_personality(self, *args, **kw) -> dict:
        raise self._not_supported("derive_personality")

    def get_pending_triggers(self, *args, **kw) -> list:
        raise self._not_supported("get_pending_triggers")

    def get_trigger_history(self, *args, **kw) -> list:
        raise self._not_supported("get_trigger_history")

    def entity_profile(self, *args, **kw) -> dict:
        raise self._not_supported("entity_profile")

    def search_entities(self, *args, **kw) -> list:
        raise self._not_supported("search_entities")

    def relationship_depth(self, *args, **kw) -> int:
        raise self._not_supported("relationship_depth")

    def link_memory_entity(self, *args, **kw):
        raise self._not_supported("link_memory_entity")

    def backfill_memory_entities(self, *args, **kw):
        raise self._not_supported("backfill_memory_entities")

    def rebuild_graph_index(self, *args, **kw):
        raise self._not_supported("rebuild_graph_index")

    def rebuild_vec_index(self, *args, **kw):
        raise self._not_supported("rebuild_vec_index")

    def record_procedural(self, *args, **kw):
        raise self._not_supported("record_procedural")

    def reinforce_procedural(self, *args, **kw):
        raise self._not_supported("reinforce_procedural")

    def learn_category_members(self, *args, **kw):
        raise self._not_supported("learn_category_members")

    def reset_category_to_seed(self, *args, **kw):
        raise self._not_supported("reset_category_to_seed")

    def learned_weights(self, *args, **kw):
        raise self._not_supported(
            "learned_weights",
            hint="Adapted recall scoring weights aren't exposed over HTTP "
                 "yet; embedded mode has them at db.learned_weights()."
        )

    def session_history(self, *args, **kw) -> list:
        raise self._not_supported("session_history")

    def session_abandon_stale(self, *args, **kw):
        raise self._not_supported("session_abandon_stale")

    def active_session(self, *args, **kw):
        raise self._not_supported("active_session",
                                  hint="POST /v1/sessions to start a session; "
                                       "track session_id client-side.")

    def session_start(self, *args, **kw) -> dict:
        """Start a session — POST /v1/sessions. Real implementation."""
        body = dict(kw)
        if args and isinstance(args[0], dict):
            body.update(args[0])
        return self._post("/v1/sessions", body)

    # Stubs for the other methods tools.py invokes that have no /v1
    # endpoint yet. Each accepts arbitrary args/kwargs so the tool
    # layer's argument injection doesn't TypeError before the friendly
    # RemoteUnsupportedError fires.

    def set_personality_trait(self, *args, **kw):
        raise self._not_supported("set_personality_trait")

    def stale(self, *args, **kw) -> list:
        raise self._not_supported("stale",
                                  hint="Server-side stale-memory listing isn't "
                                       "exposed over HTTP yet.")

    def substitution_categories(self, *args, **kw) -> list:
        raise self._not_supported("substitution_categories")

    def substitution_members(self, *args, **kw) -> list:
        raise self._not_supported("substitution_members")

    def surface_procedural(self, *args, **kw) -> list:
        raise self._not_supported("surface_procedural",
                                  hint="Procedural-memory surfacing is "
                                       "embedded-only today.")

    def upcoming(self, *args, **kw) -> list:
        raise self._not_supported("upcoming",
                                  hint="Trigger-upcoming listing isn't "
                                       "exposed over HTTP yet.")

    # ── v0.12 engine surface — time-travel recall ───────────────────

    def recall_as_of(self, as_of, query=None, query_embedding=None,
                     top_k: int = 10, namespace=None, memory_type=None, **_kw):
        """REFUSED over HTTP until the cluster advertises the capability.

        This is deliberately NOT forwarded as an extra param on /v1/recall.
        `as_of` changes WHICH QUESTION is being answered: a server that does
        not implement it would ignore the field and return TODAY's memories,
        so an agent asking "what did we know on 2026-08-01" would receive
        present-day belief presented as historical fact — a confident wrong
        answer, which is strictly worse than an error.

        That is the same call made for `idempotency_key` on this backend
        (agreement #6: never silently degrade). Contrast `include_superseded`,
        which IS forwarded: an older server ignoring it returns the same row
        shape, merely without the archaeology — a mild, self-evident
        degradation rather than a changed question.

        Flip this to a real /v1/recall?as_of=... call once the server
        advertises it (e.g. via a capability flag on /v1/health), exactly as
        planned for the idempotency-key forward.
        """
        raise self._not_supported(
            "recall_as_of",
            "time-travel recall is embedded-mode only for now. Forwarding it "
            "blind would let a server that ignores `as_of` answer with today's "
            "memories as though they were the past. Use embedded mode "
            "(unset YANTRIKDB_SERVER_URL) for as_of queries.",
        )

    # ── v0.8.0 / v0.9.0 engine surface — stubs until /v1/* lands ────
    # The engine v0.8.0/v0.9.0 added 25 new methods (tiering, demand,
    # conversation, tasks, hygiene primitives, link primitives,
    # session_digest, audit_leak, skill_outcome_count, draft_from_summary,
    # record_batch). The HTTP server's /v1/* surface lags; tools.py
    # invokes these via the embedded path. Cluster-mode callers get a
    # clear RemoteUnsupportedError instead of AttributeError, with a
    # pointer to the embedded fallback or the relevant tracking issue.

    def session_digest(self, *, narrative_namespace=None, scope=None,
                       include_gaps=False, max_gaps=5, max_decisions=8,
                       max_conflicts=5, max_triggers=5, snippet_chars=240,
                       **_kw) -> dict:
        """Boot-time briefing — GET /v1/session/digest (server v0.8.27+).

        Mirrors the embedded `db.session_digest()` keyword surface. The
        embedded engine returns a JSON string; the HTTP gateway returns a
        first-class JSON object, so the tool layer's `isinstance(digest, str)`
        decode is a no-op on this path — both backends land the agent on a
        dict either way.
        """
        params: dict = {
            "max_decisions": max_decisions,
            "max_conflicts": max_conflicts,
            "max_triggers": max_triggers,
            "snippet_chars": snippet_chars,
        }
        if narrative_namespace:
            params["namespace"] = narrative_namespace
        if scope:
            params["scope"] = scope
        if include_gaps:
            params["include_gaps"] = "true"
            params["max_gaps"] = max_gaps
        return self._get("/v1/session/digest", params=params)

    def knowledge_gaps(self, *, min_count=2, max_avg_top_score=0.5,
                       limit=10, namespace=None, **_kw) -> list:
        """Known-unknowns — GET /v1/insights/gaps (server v0.8.27+).

        Returns the `gaps` list to match the embedded `db.knowledge_gaps()`
        shape the tool layer expects (it wraps the list in `{count, gaps}`
        itself). Server defaults (min_count=2, max_avg_top_score=0.5,
        limit=10) are mirrored here."""
        params: dict = {
            "min_count": min_count,
            "max_avg_top_score": max_avg_top_score,
            "limit": limit,
        }
        if namespace:
            params["namespace"] = namespace
        result = self._get("/v1/insights/gaps", params=params)
        return result.get("gaps", [])

    def record_turn(self, *args, **kw):
        raise self._not_supported("record_turn",
                                  hint="v0.9.0 conversation ring buffer is embedded-only today.")

    def recent_turns(self, *args, **kw) -> list:
        raise self._not_supported("recent_turns",
                                  hint="v0.9.0 conversation ring buffer is embedded-only today.")

    def clear_turns(self, *args, **kw) -> int:
        raise self._not_supported("clear_turns",
                                  hint="v0.9.0 conversation ring buffer is embedded-only today.")

    def task_add(self, *args, **kw) -> str:
        raise self._not_supported("task_add",
                                  hint="v0.9.0 task store is embedded-only today.")

    def task_get(self, *args, **kw):
        raise self._not_supported("task_get",
                                  hint="v0.9.0 task store is embedded-only today.")

    def task_list(self, *args, **kw) -> list:
        raise self._not_supported("task_list",
                                  hint="v0.9.0 task store is embedded-only today.")

    def task_update(self, *args, **kw) -> bool:
        raise self._not_supported("task_update",
                                  hint="v0.9.0 task store is embedded-only today.")

    def task_delete(self, *args, **kw) -> bool:
        raise self._not_supported("task_delete",
                                  hint="v0.9.0 task store is embedded-only today.")

    def run_maintenance_cycle(self, *args, **kw) -> dict:
        raise self._not_supported(
            "run_maintenance_cycle",
            hint="v0.9.0 autonomous hygiene cycle is embedded-only today.",
        )

    def last_maintenance_cycle(self, *args, **kw):
        raise self._not_supported("last_maintenance_cycle")

    def audit_leak_candidates(self, *args, **kw) -> dict:
        raise self._not_supported("audit_leak_candidates")

    def auto_relate(self, *args, **kw) -> dict:
        raise self._not_supported("auto_relate")

    def auto_resolve_conflicts(self, *args, **kw) -> dict:
        raise self._not_supported("auto_resolve_conflicts")

    def chain_head(self, namespace: str, *_args, **_kw):
        """Current value of a revision chain — GET /v1/current?namespace=.

        This is the supersession-aware "what is the latest X" query that
        similarity search cannot answer at any k (measured RAG 0.00 vs
        substrate 0.78-1.00). Returns the head record as a plain dict to
        match the embedded `db.chain_head()` shape, or None for an
        empty/unknown chain (the server's 404 — an EXPECTED branch the tool
        layer renders as "no chain head", not an error).
        """
        if not namespace or not str(namespace).strip():
            raise ValueError("namespace required for chain_head")
        result = self._get_optional("/v1/current", params={"namespace": namespace})
        if not result or not result.get("found"):
            return None
        return result.get("record")

    def history(self, *args, **kw) -> list:
        raise self._not_supported("history")

    def linked_records(self, *args, **kw) -> list:
        raise self._not_supported("linked_records")

    def recall_with_links(self, *args, **kw) -> dict:
        raise self._not_supported("recall_with_links")

    def link(self, *args, **kw) -> str:
        raise self._not_supported("link",
                                  hint="Record-to-record link primitive is embedded-only today.")

    def unlink(self, *args, **kw) -> bool:
        raise self._not_supported("unlink",
                                  hint="Record-to-record link primitive is embedded-only today.")

    def prune_triggers(self, *args, **kw) -> dict:
        raise self._not_supported("prune_triggers")

    def skill_outcome_count(self, *args, **kw) -> int:
        raise self._not_supported("skill_outcome_count")

    def record_batch(self, *args, **kw) -> list:
        raise self._not_supported(
            "record_batch",
            hint="HTTP backend doesn't have /v1/memories/batch yet; "
                 "tools.py falls back to a per-item loop transparently.",
        )

    def draft_memories_from_summary(self, summary: str, *, namespace="default",
                                    domain="general", **_kw) -> dict:
        """End-of-session capture — POST /v1/session/end (server v0.8.27+).

        Distinct from the tracking-end (DELETE /v1/sessions/{id}, see
        `session_end`): this segments a summary STRING into atomic candidate
        facts, no session_id involved. Server ruling 2026-07-17 — the two
        operations share the phrase "session end" but must never converge.
        Returns {"drafted": [rid...], "count": N}."""
        body: dict = {"summary": summary}
        if namespace:
            body["namespace"] = namespace
        if domain:
            body["domain"] = domain
        return self._post("/v1/session/end", body)

    # ── attach_claims: DELIBERATELY ABSENT, not a raising stub ───────
    # tools.remember() probes `hasattr(db, "attach_claims")` BEFORE writing
    # and refuses the whole call (required_engine 0.19.0) when it is
    # missing, so no memory is ever recorded with its stated claims
    # dropped. A stub would pass that probe, record the text, then raise.
    # Add the real method when the server exposes claims over /v1.

    # ── maintenance_debt: DELIBERATELY ABSENT, not a raising stub ────
    # The tool layer probes `hasattr(db, "maintenance_debt")` before every
    # opportunistic debt read (remember/recall/think surfacing) and silently
    # no-ops when the method is missing — absence IS the graceful-degradation
    # contract. A RemoteUnsupportedError stub here would pass the hasattr
    # probe and turn every write into a raise-and-swallow. Future server
    # endpoint: GET /v1/maintenance/debt — implement it as a real method
    # (never a fake returning zeros: fabricated "no debt" would suppress
    # nudges on a cluster that genuinely needs a think pass).

    # ── operator/admin surface (MASTER token, server v0.8.27+) ──────

    def maintenance_run(self, *, tenant=None, split_oversized=False,
                        repair_artifacts=False, **_kw) -> dict:
        """POST /v1/admin/maintenance/run — master-token only. ?tenant runs
        one DB, omitted = all. 409 on a non-write-accepting node."""
        path = "/v1/admin/maintenance/run"
        if tenant:
            path += f"?tenant={tenant}"
        body: dict = {}
        if split_oversized:
            body["split_oversized"] = True
        if repair_artifacts:
            body["repair_artifacts"] = True
        return self._post(path, body)

    def maintenance_status(self, *, tenant=None, **_kw) -> dict:
        """GET /v1/admin/maintenance/status — master-token only."""
        params = {"tenant": tenant} if tenant else None
        return self._get("/v1/admin/maintenance/status", params=params)

    # ── v0.11.0 pack substrate — refused, not stubbed-silent ────────
    # Packs are LOCAL-FILE operations: sealing, signing, and mounting all
    # act on a file path on the machine running the engine. In cluster
    # mode the engine is on the server, so a path the agent can see is
    # NOT a path the engine can open — forwarding one would either fail
    # obscurely or, worse, mount whatever unrelated file sits at that
    # path server-side. These refuse loudly and name the fix (agreement
    # #6: never silently degrade). Publisher-trust and embedder-identity
    # are engine-state, so they become real calls the day the server
    # exposes /v1/packs/*; until then they refuse for the same reason.

    def _pack_unsupported(self, method: str):
        return self._not_supported(
            method,
            "Packs are local-file operations and the engine runs on the "
            "cluster in remote mode — a client-side path is not resolvable "
            "server-side. Manage packs from an embedded-mode server "
            "(unset YANTRIKDB_SERVER_URL) that owns the pack files.",
        )

    def install_pack(self, *args, **kw):
        raise self._pack_unsupported("install_pack")

    def uninstall_pack(self, *args, **kw):
        raise self._pack_unsupported("uninstall_pack")

    def mount_pack(self, *args, **kw):
        raise self._pack_unsupported("mount_pack")

    def unmount_pack(self, *args, **kw):
        raise self._pack_unsupported("unmount_pack")

    def unmount_all_packs(self, *args, **kw):
        raise self._pack_unsupported("unmount_all_packs")

    def installed_packs(self, *args, **kw) -> list:
        raise self._pack_unsupported("installed_packs")

    def mounted_packs(self, *args, **kw) -> list:
        raise self._pack_unsupported("mounted_packs")

    def read_pack_manifest(self, *args, **kw) -> dict:
        raise self._pack_unsupported("read_pack_manifest")

    def trust_publisher(self, *args, **kw):
        raise self._pack_unsupported("trust_publisher")

    def untrust_publisher(self, *args, **kw):
        raise self._pack_unsupported("untrust_publisher")

    def trusted_publishers(self, *args, **kw) -> list:
        raise self._pack_unsupported("trusted_publishers")

    def embedder_identity(self, *args, **kw):
        raise self._not_supported(
            "embedder_identity",
            "The cluster owns the embedding space; the client cannot read "
            "its fingerprint. Query the server's own health/stats surface.",
        )

    def close(self):
        self._session.close()


# ── Adapter classes to match embedded engine return types ───────────
#
# All wrappers subclass dict so that callers in tools.py can use BOTH
# subscript access (r["field"]) and attribute access (r.field).
# Default fields are seeded so attribute access never KeyErrors when
# the server omits a field. This contract is enforced by the
# test_backend_parity test.


class _DictWrapper(dict):
    """Base for adapter classes — dict-and-attribute-compatible."""

    _DEFAULTS: tuple = ()

    def __init__(self, d: dict | None = None):
        super().__init__(d or {})
        for k, default in self._DEFAULTS:
            self.setdefault(k, default)

    def __getattr__(self, name: str):
        try:
            return self[name]
        except KeyError as e:
            raise AttributeError(name) from e


class _ThinkResult(_DictWrapper):
    _DEFAULTS = (
        ("triggers", []),
        ("consolidation_count", 0),
        ("conflicts_found", 0),
        ("patterns_new", 0),
        ("patterns_updated", 0),
        ("duration_ms", 0),
    )

    def __init__(self, d: dict | None = None):
        # Server returns "consolidations" (count); embedded uses
        # "consolidation_count". Normalise so callers can read either.
        d = dict(d or {})
        if "consolidation_count" not in d and "consolidations" in d:
            d["consolidation_count"] = d["consolidations"]
        super().__init__(d)


class _Edge(_DictWrapper):
    _DEFAULTS = (
        ("edge_id", ""),
        ("src", ""),
        ("dst", ""),
        ("rel_type", ""),
        ("weight", 1.0),
    )


class _Conflict(_DictWrapper):
    _DEFAULTS = (
        ("conflict_id", ""),
        ("conflict_type", ""),
        ("priority", ""),
        ("status", ""),
        ("memory_a", ""),
        ("memory_b", ""),
        ("entity", ""),
        ("detection_reason", ""),
        ("detected_at", ""),
        # legacy alias used by some callers
        ("consolidation_status", ""),
    )

    def __init__(self, d: dict | None = None):
        d = dict(d or {})
        # Mirror status into legacy alias for backwards compat
        if "consolidation_status" not in d and "status" in d:
            d["consolidation_status"] = d["status"]
        super().__init__(d)


class _ResolveResult(_DictWrapper):
    _DEFAULTS = (
        ("winner_rid", None),
        ("loser_tombstoned", False),
        ("new_memory_rid", None),
    )


class _Stats(dict):
    """Dict-and-attribute-compatible stats view.

    yantrikos/yantrikdb-mcp#2 (v0.5.1) shipped a fix for `_Conflict` not
    being subscriptable but missed the same problem in `_Stats`. The
    stats() tool in tools.py uses BOTH:
      result = db.stats(...)
      result["procedural"] = ...        # subscript-set
      s.get("active_memories", 0)       # dict-method
      s.active_memories                 # attribute (legacy)

    Subclassing dict gives subscript + dict-methods for free, and the
    __getattr__ override keeps existing attribute-style callers working.
    """

    _DEFAULT_FIELDS = (
        "active_memories", "consolidated_memories", "tombstoned_memories",
        "archived_memories", "edges", "entities",
        "open_conflicts", "resolved_conflicts",
        "pending_triggers", "active_patterns",
        "scoring_cache_entries", "vec_index_entries",
    )

    def __init__(self, d: dict | None = None):
        super().__init__(d or {})
        # Ensure documented fields always exist so attribute access
        # never KeyErrors on a fresh server.
        for f in self._DEFAULT_FIELDS:
            self.setdefault(f, 0)

    def __getattr__(self, name: str):
        try:
            return self[name]
        except KeyError as e:
            raise AttributeError(name) from e
