"""Operator diagnostic for similar named facts. Never run on the recall path."""

from __future__ import annotations

import re
from collections import defaultdict


def duplicate_key_report(db, namespace: str = "default", *, prefix: str = "", limit: int = 1000) -> dict:
    """Suggest groups for human review from one bounded fact index snapshot.

    Ignore word order, separators and common recency modifiers. Keep numeric
    identifiers in order. Do not emit values, guess authority or merge facts.
    """
    page = db.fact_keys(prefix, namespace=namespace, limit=limit)
    groups: dict[tuple, list[str]] = defaultdict(list)
    for entry in page["keys"]:
        key = entry["key"]
        tokens = re.findall(r"[a-z]+|[0-9]+", key.lower())
        words = sorted(t for t in tokens if t.isalpha() and t not in {"latest", "current"})
        if not words:
            continue
        numbers = tuple(t for t in tokens if t.isdecimal())
        groups[(tuple(words), numbers)].append(key)
    return {
        "namespace": namespace,
        "prefix": prefix,
        "scanned": len(page["keys"]),
        "truncated": page["truncated"],
        "possible_duplicates": sorted(sorted(keys) for keys in groups.values() if len(keys) > 1),
    }
