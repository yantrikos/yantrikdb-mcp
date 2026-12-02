"""Opt-in cross-encoder rerank for the recall tool.

The engine (yantrikdb >= the release with `set_reranker`) can reorder its own
candidate pool with a reranker the host attaches. This module supplies one:
a cross-encoder on ONNX Runtime + tokenizers, the same stack as the `[onnx]`
embedder extra, so it adds no new dependency and no torch.

Why: measured 2026-11-30 on a 10.7k-record production clone with 100
hand-labeled probes, the gold record was usually in the engine's top 100 but
not its top 5; ranking was the bottleneck and no tuning knob moved it.
ms-marco-MiniLM-L6-v2 over the engine's top 50 lifted why/when probes from
8/15 to 12/15 and the exact-wording census MRR@10 from 0.958 to 0.998.

Speed: by default the int8 export of the model is used and each pair is
capped at 256 tokens (short records are scored whole; a long one by its
head). Measured 2026-12-01 on the same pools on a 2-core container: 1.4 s to
score 50 records against 3.3 s for full precision at 512 tokens, with 19
paired wins / 2 losses against plain recall over 80 probes (20 / 2 at full
size). Scoring a long record by its best-matching window instead of its
head was measured too and was worse.

Off by default. Turn it on with:

    YANTRIKDB_RERANK=on                      # or 1 / true / yes
    YANTRIKDB_RERANK_MODEL=<hf repo id>      # default cross-encoder/ms-marco-MiniLM-L6-v2
    YANTRIKDB_RERANK_ONNX=<file in repo>     # default: the int8 file for this CPU
    YANTRIKDB_RERANK_MAX_TOKENS=<n>          # default 256 (query + record)
    YANTRIKDB_RERANK_POOL=<n>                # read by the engine; default 50

The model must publish `tokenizer.json` and an ONNX export on the Hugging
Face Hub (downloaded once into the HF cache). When the int8 file for this CPU
is not published, `onnx/model.onnx` (full precision) is used.
"""
from __future__ import annotations

import logging
import os
import platform

from .onnx_runtime import session_options

log = logging.getLogger("yantrikdb.mcp.reranker")

DEFAULT_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
_TRUTHY = {"1", "on", "true", "yes"}
# The query is clipped before tokenizing so truncation only ever cuts the
# document (strategy "only_second"); a query this long is not a query.
_MAX_QUERY_CHARS = 1000
DEFAULT_MAX_TOKENS = 256
FULL_PRECISION = "onnx/model.onnx"
# Per-CPU int8 exports, as sentence-transformers publishes them.
_INT8 = {
    "x86_64": "onnx/model_quint8_avx2.onnx",
    "amd64": "onnx/model_quint8_avx2.onnx",
    "arm64": "onnx/model_qint8_arm64.onnx",
    "aarch64": "onnx/model_qint8_arm64.onnx",
}


def default_onnx_file(machine: str | None = None) -> str:
    """The int8 export for this CPU architecture, or full precision when
    there is none for it."""
    machine = (machine if machine is not None else platform.machine()).lower()
    return _INT8.get(machine, FULL_PRECISION)


def _variant(onnx_file: str) -> str:
    return "fp32" if onnx_file == FULL_PRECISION else "int8" if "int8" in onnx_file else onnx_file


def _fetch(repo: str, filename: str) -> str:
    """The HF cache first (no network), then a download: the same order the
    ONNX embedder uses, so a server with a warm cache starts offline."""
    from huggingface_hub import hf_hub_download

    try:
        return hf_hub_download(repo, filename, local_files_only=True)
    except Exception:  # noqa: BLE001 - any cache miss falls through to the network
        return hf_hub_download(repo, filename)


def relevance_from_logits(logits):
    """One relevance logit per row. Single-output models (ms-marco
    cross-encoders) give it directly; two-class models give
    [irrelevant, relevant], whose log-odds is the difference."""
    logits = logits.reshape(logits.shape[0], -1)
    if logits.shape[1] == 1:
        return logits[:, 0]
    if logits.shape[1] == 2:
        return logits[:, 1] - logits[:, 0]
    raise ValueError(
        f"reranker model has {logits.shape[1]} outputs per pair; "
        "expected 1 (relevance logit) or 2 (irrelevant, relevant)"
    )


class OnnxCrossEncoder:
    """`score(query, docs) -> list[float]`: one raw logit per doc."""

    def __init__(self, repo: str = DEFAULT_MODEL, onnx_file: str | None = None,
                 max_length: int = DEFAULT_MAX_TOKENS, batch_size: int = 16):
        import numpy as np
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self._np = np
        onnx_file = onnx_file or default_onnx_file()
        try:
            model = _fetch(repo, onnx_file)
        except Exception as e:  # the repo may not publish this export, or it is unreachable
            if onnx_file == FULL_PRECISION:
                raise
            log.warning("%s: could not load %s (%s); using %s, about 2x slower",
                        repo, onnx_file, e, FULL_PRECISION)
            onnx_file = FULL_PRECISION
            model = _fetch(repo, onnx_file)
        self.onnx_file = onnx_file
        self.max_length = max_length
        # Names the variant too: the score scale and order depend on it.
        self.name = f"{repo.split('/')[-1]}@{_variant(onnx_file)}-{max_length}"
        tok = Tokenizer.from_file(_fetch(repo, "tokenizer.json"))
        tok.enable_truncation(max_length=max_length, strategy="only_second")
        tok.enable_padding()
        sess = ort.InferenceSession(model, sess_options=session_options(ort),
                                    providers=["CPUExecutionProvider"])
        self._bind(tok, sess, batch_size)

    def _bind(self, tokenizer, session, batch_size: int) -> None:
        self._tok = tokenizer
        self._sess = session
        self._inputs = {i.name for i in session.get_inputs()}
        self._batch = batch_size

    def score(self, query: str, docs: list[str]) -> list[float]:
        np = self._np
        query = query[:_MAX_QUERY_CHARS]
        out = np.empty(len(docs), dtype=np.float32)
        # Shortest first, so each padded batch wastes little.
        order = sorted(range(len(docs)), key=lambda i: len(docs[i]))
        for start in range(0, len(order), self._batch):
            idx = order[start:start + self._batch]
            enc = self._tok.encode_batch([(query, docs[i]) for i in idx])
            feed = {
                "input_ids": np.array([e.ids for e in enc], dtype=np.int64),
                "attention_mask": np.array([e.attention_mask for e in enc], dtype=np.int64),
            }
            if "token_type_ids" in self._inputs:
                feed["token_type_ids"] = np.array([e.type_ids for e in enc], dtype=np.int64)
            logits = np.asarray(self._sess.run(None, feed)[0])
            out[idx] = relevance_from_logits(logits)
        return out.tolist()


def rerank_requested() -> bool:
    return os.environ.get("YANTRIKDB_RERANK", "").strip().lower() in _TRUTHY


def attach_reranker(db) -> str | None:
    """Attach the configured reranker to `db` when YANTRIKDB_RERANK asks for
    one. Returns the model name attached, or None.

    Never fails server start: an engine without `set_reranker` (older
    yantrikdb, or the HTTP cluster backend), a missing `[onnx]` extra, or a
    model that cannot be fetched is logged and recall stays plain.
    """
    if not rerank_requested():
        return None
    if not hasattr(db, "set_reranker"):
        log.warning("YANTRIKDB_RERANK is set but this engine has no set_reranker "
                    "(needs a newer yantrikdb, embedded backend); recall stays plain")
        return None
    repo = os.environ.get("YANTRIKDB_RERANK_MODEL", "").strip() or DEFAULT_MODEL
    onnx_file = os.environ.get("YANTRIKDB_RERANK_ONNX", "").strip() or None
    try:
        max_tokens = int(os.environ.get("YANTRIKDB_RERANK_MAX_TOKENS", "").strip() or DEFAULT_MAX_TOKENS)
        if not 32 <= max_tokens <= 512:
            raise ValueError(f"YANTRIKDB_RERANK_MAX_TOKENS={max_tokens} is outside 32..512")
        reranker = OnnxCrossEncoder(repo, onnx_file=onnx_file, max_length=max_tokens)
        db.set_reranker(reranker)
    except ImportError as e:
        log.warning("YANTRIKDB_RERANK needs the [onnx] extra (%s); recall stays plain", e)
        return None
    except Exception as e:  # noqa: BLE001 - startup must not fail on an optional feature
        log.warning("could not attach reranker %s: %s; recall stays plain", repo, e)
        return None
    log.info("recall reranker attached: %s", reranker.name)
    return reranker.name


def reranker_attached(db) -> bool:
    has = getattr(db, "has_reranker", None)
    try:
        return bool(has()) if callable(has) else False
    except Exception:  # noqa: BLE001 - a closed store reports no reranker
        return False
