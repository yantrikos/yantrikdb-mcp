"""Optional episode recall over embedded or authenticated HTTP candidate reads."""

from ._compat import ToolError
from .http_backend import HttpBackend


_WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
_ISO = r"[0-9]{4}-[0-9]{2}-[0-9]{2}"
_RELATIVE = r"today|yesterday|[0-9]{1,6} days? ago|last (?:" + "|".join(_WEEKDAYS) + r")"


def _timezone(name):
    from datetime import timezone
    from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

    try:
        return timezone.utc if name == "UTC" else ZoneInfo(name)
    except (TypeError, ValueError, ZoneInfoNotFoundError, OSError) as exc:
        raise ToolError("episode_timezone must be an available IANA timezone such as America/Chicago") from exc


def _conversation_cue(query):
    """Require an explicit link to the conversation. Decline ambiguous or quoted cues."""
    import re

    text = " ".join(query.casefold().replace("’", "'").split())
    if re.search(r'["“”‘]|\b(?:or|and|through|until|since|between|except|not)\b', text):
        return None
    matches = list(re.finditer(rf"\b(?:{_ISO}|{_RELATIVE})\b", text))
    if len(matches) != 1:
        return None
    cue = matches[0]
    before, after = text[:cue.start()], text[cue.end():]
    if (re.fullmatch(r"(?:(?:in|from|during) )?", before)
            and re.match(r"'s (?:chat|conversation|discussion)\b", after)):
        return cue.group()
    if (re.fullmatch(r"(?:what did (?:we (?:discuss|talk about)|i (?:tell|ask) you|you tell me)"
                     r"|what (?:we discussed|i told you)|(?:in |from |during )?(?:our|the) "
                     r"(?:chat|conversation|discussion)) (?:on )?", before)
            and re.fullmatch(r"[?.!]*| (?:about|regarding) .+|, .+", after)):
        return cue.group()
    return None


def resolve_day(value: str, query: str, zone_name: str, *, now=None) -> str | None:
    """Resolve relative days in the requested zone. Only auto may abstain."""
    import re
    from datetime import datetime, timedelta

    zone = _timezone(zone_name)
    if not isinstance(value, str):
        raise ToolError("episode_day must be a date or a supported relative day")
    token = value.strip().casefold()
    if token == "auto":
        token = _conversation_cue(query)
        if token is None:
            return None
    if re.fullmatch(_ISO, token):
        return token  # day_window validates the calendar date before dispatch.
    if not re.fullmatch(_RELATIVE, token):
        raise ToolError("episode_day expects YYYY-MM-DD, today, yesterday, N days ago, last weekday or auto")
    today = datetime.now(zone).date() if now is None else datetime.fromtimestamp(now, zone).date()
    if token.startswith("last "):
        weekday = _WEEKDAYS.index(token[5:])
        offset = (today.weekday() - weekday) % 7 or 7
    elif token in ("today", "yesterday"):
        offset = int(token == "yesterday")
    else:
        offset = int(token.split()[0])
    try:
        return (today - timedelta(days=offset)).isoformat()
    except OverflowError as exc:
        raise ToolError("episode_day is outside the supported calendar") from exc


def day_window(day: str, zone_name: str) -> tuple[float, float]:
    """Convert a local date to the engine's inclusive creation-time bounds."""
    import math
    import re
    from datetime import date, datetime, time, timedelta, timezone

    if not isinstance(day, str) or not re.fullmatch(_ISO, day):
        raise ToolError("episode_day must be YYYY-MM-DD")
    zone = _timezone(zone_name)
    try:
        local = date.fromisoformat(day)
        # Adjacent local midnights can be 23 or 25 hours apart. Use the
        # earlier occurrence if a midnight repeats.
        start = datetime.combine(local, time.min, zone).timestamp()
        stop = datetime.combine(local + timedelta(days=1), time.min, zone).timestamp()
        if start >= stop or datetime.fromtimestamp(start, zone).date() != local:
            raise ValueError("skipped day")
        # Check both response endpoints before dispatch, including year boundaries.
        datetime.fromtimestamp(start, timezone.utc)
        datetime.fromtimestamp(stop, timezone.utc)
    except (OverflowError, OSError, ValueError) as exc:
        raise ToolError("episode_day must be a valid, representable day in episode_timezone") from exc
    return start, math.nextafter(stop, -math.inf)


class _HttpEpisodes:
    def __init__(self, backend):
        self.backend = backend

    def embed(self, query):
        return None  # The server embeds queries with its own model.

    def recall(self, *, query, query_embedding, top_k, namespace, time_window, domain,
               memory_type, source, skip_reinforce, expand_entities, certainty_min,
               event_after, event_before):
        if (top_k != 40 or query_embedding is not None or not skip_reinforce or expand_entities
                or any(v is not None for v in (certainty_min, event_after, event_before))):
            raise ToolError("Unsupported HTTP episode query")
        body = {"query": query, "namespace": namespace}
        for key, value in (("memory_type", memory_type), ("source", source),
                           ("domain", domain), ("time_window", time_window)):
            if value is not None:
                body[key] = value
        reply = self.backend._post("/v1/recall/episode-candidates", body)
        if (not isinstance(reply, dict) or reply.get("episode_version") != 1
                or not isinstance(reply.get("results"), list)):
            raise ToolError("Invalid episode response. Check server support and availability.")
        rows = []
        for hit in reply["results"]:
            if (not isinstance(hit, dict) or hit.get("namespace") != namespace
                    or hit.get("current_status") != "active" or hit.get("superseded_by")
                    or any(hit.get(k) != body[k] for k in ("domain", "memory_type", "source") if k in body)):
                raise ToolError("Unexpected episode result outside request scope")
            rows.append(dict(hit, type=hit["memory_type"]))
        return rows


def episode_hits(db, mode, query, namespace, memory_type, domain, source, time_window, token_limit,
                 keep_tokens=None):
    if mode not in ("paired", "session", "speaker", "extended", "adaptive", "adaptive_extended"):
        raise ToolError("episode must be paired, session, speaker, extended, adaptive or adaptive_extended")
    if not namespace or not namespace.strip():
        raise ToolError("episode needs an explicit namespace")
    try:
        import tiktoken
        from yantrikdb.episode import recall_episode

        encoding = tiktoken.get_encoding("cl100k_base")
        backend = _HttpEpisodes(db) if isinstance(db, HttpBackend) else db
        features = {}
        if mode in ("adaptive", "adaptive_extended"):
            features["adaptive"] = True
        if mode in ("extended", "adaptive_extended"):
            features["extended"] = True
        if features or keep_tokens is not None:
            from inspect import signature

            params = signature(recall_episode).parameters
            if "adaptive" in features and "adaptive" not in params:
                raise ToolError("Adaptive episodes require a newer yantrikdb.episode engine")
            if keep_tokens is not None and "keep_text_tokens" not in params:
                raise ToolError("episode_keep_tokens requires a newer yantrikdb.episode engine")
            if "extended" in features and "extended" not in params:
                raise ToolError("Extended episodes require a newer yantrikdb.episode engine")
        return recall_episode(
            backend, query, namespace=namespace, time_window=time_window, memory_type=memory_type,
            domain=domain, source=source, use_context=mode != "speaker",
            search_session_times=mode != "paired",
            **features,
            **({"keep_text_tokens": keep_tokens} if keep_tokens is not None else {}),
            **({"max_text_tokens": token_limit} if token_limit is not None else {}),
            count_tokens=lambda text: len(encoding.encode_ordinary(text)),
        )
    except ImportError as exc:
        raise ToolError("Episode recall needs an engine with yantrikdb.episode, nltk and tiktoken") from exc
    except ToolError:
        raise
    except Exception as exc:
        if (mode == "adaptive_extended" and isinstance(exc, ValueError)
                and str(exc) == "adaptive and extended cannot be combined"):
            raise ToolError("adaptive_extended requires a newer yantrikdb.episode engine") from exc
        # Keep connection details and raw response bodies out of tool errors.
        raise ToolError("Episode recall failed. Check the backend, episode endpoint and tokenizer.") from exc
