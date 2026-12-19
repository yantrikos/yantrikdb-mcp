"""An optional, independently retrieved view of current named facts."""

from __future__ import annotations

import logging
import math
import os
import re
from datetime import datetime, timezone
from functools import lru_cache
from heapq import nlargest

from .reranker import PRESCREEN_MODEL, PRESCREEN_ONNX, OnnxCrossEncoder
from .working_set import head_value

log = logging.getLogger(__name__)

# Bound the indexed read and the expensive part separately. No journal scan.
MAX_KEYS = 512
MAX_PAIRS = 8
MIN_LOGIT = 2.0


def enabled() -> bool:
    return os.environ.get("YANTRIKDB_STATE_LANE", "").strip().lower() == "on"


@lru_cache(maxsize=1)
def encoder() -> OnnxCrossEncoder | None:
    # This model has its own score scale. Never attach it to the evidence engine.
    try:
        return OnnxCrossEncoder(PRESCREEN_MODEL, onnx_file=PRESCREEN_ONNX,
                                max_length=96, window_head=16)
    except Exception as exc:  # noqa: BLE001 - optional native runtimes have distinct exceptions
        log.warning("Current state disabled until restart (encoder unavailable: %s)", type(exc).__name__)
        return None


def _candidates(db, query, namespace, hits):
    # Evidence can nominate a paraphrase, but even a key with no ordinary
    # recall hit competes on both its name and value. Never infer intent.
    ranks = {hit["rid"]: -i for i, hit in enumerate(hits)}
    terms = set(re.findall(r"[^\W_]+", query.casefold()))
    page = db.fact_keys("", namespace=namespace, limit=MAX_KEYS)
    for entry in page["keys"]:
        # Concurrent writers can leave multiple live heads. Do not
        # manufacture a single answer until a subsequent write merges them.
        if len(entry["heads"]) != 1:
            continue
        head = entry["heads"][0]
        value, cleared = head_value(head)
        if cleared or not value or not value.strip():
            continue
        key = entry["key"]
        name = re.sub(r"[./_-]+", " ", key)
        doc = f"{name}. {value}"
        overlap = len(terms.intersection(re.findall(r"[^\W_]+", doc.casefold())))
        rid = head["rid"]
        priority = (overlap, rid in ranks, ranks.get(rid, 0), head["created_at"])
        yield priority, key, head, value, doc


def current_state(db, query, namespace, hits, *, memory_type=None, domain=None, source=None):
    """Never let an unavailable optional lane suppress normal results."""
    if not all(hasattr(db, method) for method in ("fact_keys", "fact_key_heads", "broken_links")):
        return []
    try:
        ns = namespace if namespace is not None else "default"
        pairs = nlargest(MAX_PAIRS, _candidates(db, query, ns, hits), key=lambda row: row[0])
        if not pairs:
            return []
        model = encoder()
        if model is None:
            return []
        scores = model.score(query, [p[-1] for p in pairs])
        valid = ((score, pair) for score, pair in zip(scores, pairs, strict=True)
                 if math.isfinite(score) and score >= MIN_LOGIT)
        ranked = sorted(valid, key=lambda row: row[0], reverse=True)
        block = []
        for _, (_, key, head, value, _) in ranked:
            # A replacement or forget can land during inference. Check both
            # the record and the live head now, even when evidence is empty.
            rid = head["rid"]
            rec = db.get(rid)
            if not rec or rec.get("namespace") != ns or rec.get("consolidation_status") != "active":
                continue
            if any(want is not None and rec.get(field) != want for field, want in (
                ("type", memory_type), ("domain", domain), ("source", source)
            )):
                continue
            # Forgetting the latest record breaks its outgoing supersedes
            # edge. The index can then expose its predecessor as a live head.
            if any(link["link_type"] == "supersedes" for link in db.broken_links(rid, "inbound")):
                continue
            if head_value(rec) != (value, False) or list(db.fact_key_heads(key, ns)) != [rid]:
                continue
            when = datetime.fromtimestamp(rec["created_at"], timezone.utc)
            block.append({"key": key, "value": value, "as_of": when.strftime("%Y-%m-%dT%H:%M:%SZ"),
                          "rid": rid})
            if len(block) == 3:
                break
        return block
    except Exception as exc:  # noqa: BLE001 - evidence must survive backend and inference failures
        log.warning("Current state unavailable for this recall (%s)", type(exc).__name__)
        return []
