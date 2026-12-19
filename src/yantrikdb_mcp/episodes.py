"""Optional episode recall over embedded or authenticated HTTP candidate reads."""

from ._compat import ToolError
from .http_backend import HttpBackend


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


def episode_hits(db, mode, query, namespace, memory_type, domain, source, time_window, token_limit):
    if mode not in ("paired", "session", "speaker"):
        raise ToolError("episode must be paired, session or speaker")
    if not namespace or not namespace.strip():
        raise ToolError("episode needs an explicit namespace")
    try:
        import tiktoken
        from yantrikdb.episode import recall_episode

        encoding = tiktoken.get_encoding("cl100k_base")
        backend = _HttpEpisodes(db) if isinstance(db, HttpBackend) else db
        return recall_episode(
            backend, query, namespace=namespace, time_window=time_window, memory_type=memory_type,
            domain=domain, source=source, use_context=mode != "speaker",
            search_session_times=mode != "paired",
            **({"max_text_tokens": token_limit} if token_limit is not None else {}),
            count_tokens=lambda text: len(encoding.encode_ordinary(text)),
        )
    except ImportError as exc:
        raise ToolError("Episode recall needs an engine with yantrikdb.episode, nltk and tiktoken") from exc
    except ToolError:
        raise
    except Exception as exc:
        # Keep connection details and raw response bodies out of tool errors.
        raise ToolError("Episode recall failed. Check the backend, episode endpoint and tokenizer.") from exc
