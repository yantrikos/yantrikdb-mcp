"""An optional, independently retrieved view of current named facts."""

from __future__ import annotations

import logging
import math
import os
import re
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from heapq import nlargest

from .reranker import PRESCREEN_MODEL, PRESCREEN_ONNX, OnnxCrossEncoder
from .working_set import head_value

log = logging.getLogger(__name__)

# Bound the indexed read and the expensive part separately. No journal scan.
MAX_KEYS = 512
MAX_PAIRS = 8
MIN_LOGIT = 2.0
STALE_AFTER = timedelta(days=30)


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


# Only key names establish the subject. A value can mention a different
# machine or field, even verbatim, without being a fact about it.
_WORD = re.compile(r"[^\W\d_]+|\d+")
_FILLER = {
    "a", "an", "the", "my", "our", "is", "are", "was", "were", "do", "does", "did",
    "what", "which", "who", "when", "where", "how", "of", "for", "to", "in", "at",
    "on", "by", "now", "current", "currently", "latest", "please", "tell", "me",
}
# A qualifier can veto a candidate, never admit one. Keep infrastructure
# identifiers and sensitive fields literal even if the value mentions them.
_EXPLICIT = {
    "password", "passphrase", "username", "token", "secret", "key", "credential",
    "port", "address", "hostname", "url", "endpoint", "phone", "email",
    "production", "staging", "development", "test", "budget", "cost", "price",
}
_VARIANTS = {
    "prod": "production", "dev": "development", "docs": "documentation",
    "owns": "owner", "ownership": "owner", "owned": "owner",
    "hosted": "hosting", "version": "release",
}


def _subject(text: str) -> tuple[set[str], list[str]]:
    terms = set()
    numbers = []
    for word in _WORD.findall(text.casefold()):
        if word.isdecimal():
            numbers.append(word)
        elif word not in _FILLER:
            if word.endswith("s") and word[:-1] in _EXPLICIT:
                word = word[:-1]
            terms.add(_VARIANTS.get(word, word))
    return terms, numbers


def _matches(subject: tuple[set[str], list[str]], key: str) -> bool:
    terms, numbers = subject
    name, ids = _subject(key)
    # Require IDs in order, including repeated numbers. A value mentioning
    # the requested ID cannot qualify a different machine.
    if numbers != ids or not terms or not name:
        return False
    if (terms & _EXPLICIT) - name:
        return False
    # Require a key anchor, but leave paraphrases to the cross-encoder.
    # Compare simple plurals without rewriting proper names ending in s.
    anchors = terms - _EXPLICIT or terms
    return bool(anchors & name) or any(t.endswith("s") and t[:-1] in name for t in anchors)


def _candidates(db, query, namespace, hits):
    # Evidence rank breaks ties between eligible keys. A high-scoring
    # journal entry cannot nominate a different subject.
    ranks = {hit["rid"]: -i for i, hit in enumerate(hits)}
    terms = set(re.findall(r"[^\W_]+", query.casefold()))
    subject = _subject(query)
    page = db.fact_keys("", namespace=namespace, limit=MAX_KEYS)
    for entry in page["keys"]:
        # Concurrent writers can leave multiple live heads. Do not
        # manufacture a single answer until a subsequent write merges them.
        if len(entry["heads"]) != 1 or not _matches(subject, entry["key"]):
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
        cutoff = datetime.now(timezone.utc) - STALE_AFTER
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
            row = {"key": key, "value": value, "as_of": when.strftime("%Y-%m-%dT%H:%M:%SZ"),
                   "rid": rid}
            if when < cutoff:
                row["stale"] = True
            block.append(row)
            if len(block) == 3:
                break
        return block
    except Exception as exc:  # noqa: BLE001 - evidence must survive backend and inference failures
        log.warning("Current state unavailable for this recall (%s)", type(exc).__name__)
        return []
