"""Opt-in cross-encoder rerank for the recall tool.

The engine (yantrikdb >= the release with `set_reranker`) can reorder its own
candidate pool with a reranker the host attaches. This module supplies one:
a cross-encoder on ONNX Runtime + tokenizers, the same stack as the `[onnx]`
embedder extra, so it adds no new dependency and no torch.

Why: measured 2026-11-30 on a 10.7k-record production clone with 100
hand-labeled probes, the gold record was usually in the engine's top 100 but
not its top 5; ranking was the bottleneck and no tuning knob moved it.
ms-marco-MiniLM-L6-v2 over the engine's top 50 lifted why/when probes from
8/15 to 12/15 and the exact-wording census MRR@10 from 0.958 to 0.998, at
about 1.4 s per recall on a desktop CPU.

Off by default. Turn it on with:

    YANTRIKDB_RERANK=on                      # or 1 / true / yes
    YANTRIKDB_RERANK_MODEL=<hf repo id>      # default cross-encoder/ms-marco-MiniLM-L6-v2
    YANTRIKDB_RERANK_POOL=<n>                # read by the engine; default 50

The model must publish `onnx/model.onnx` and `tokenizer.json` on the
Hugging Face Hub (downloaded once into the HF cache).
"""
from __future__ import annotations

import logging
import os

log = logging.getLogger("yantrikdb.mcp.reranker")

DEFAULT_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
_TRUTHY = {"1", "on", "true", "yes"}
# The query is clipped before tokenizing so truncation only ever cuts the
# document (strategy "only_second"); a query this long is not a query.
_MAX_QUERY_CHARS = 1000


def _fetch(repo: str, filename: str) -> str:
    """The HF cache first (no network), then a download: the same order the
    ONNX embedder uses, so a server with a warm cache starts offline."""
    from huggingface_hub import hf_hub_download

    try:
        return hf_hub_download(repo, filename, local_files_only=True)
    except Exception:  # noqa: BLE001 - any cache miss falls through to the network
        return hf_hub_download(repo, filename)


_SYS_CPU = "/sys/devices/system/cpu"


def physical_cores(allowed, sys_cpu: str = _SYS_CPU) -> int:
    """Physical cores among the logical CPUs `allowed`: SMT siblings share a
    core, and a second thread on a sibling slows the matmuls down (measured
    on a 16-core / 32-thread desktop: 1.6 s per pool at 16 threads, 4.0 s at
    32). Falls back to the logical count when sysfs topology is unreadable."""
    cores = set()
    for cpu in allowed:
        for name in ("core_cpus_list", "thread_siblings_list"):
            try:
                with open(f"{sys_cpu}/cpu{cpu}/topology/{name}") as f:
                    cores.add(f.read().strip())
                break
            except OSError:
                continue
        else:
            return max(1, len(allowed))
    return max(1, len(cores))


def intra_op_threads() -> int | None:
    """Thread count for ONNX Runtime, or None to keep its default.

    The default (one thread per physical core, each pinned) is right where
    the process may use the whole machine, which is every Windows and macOS
    host. On Linux the process may be confined to some CPUs (an LXC
    container, a cpuset, taskset): there the default sizes for the host and
    its pinning fails (`pthread_setaffinity_np ... Invalid argument`, seen
    on CT128). So on Linux the count is set explicitly, to the physical
    cores among the CPUs this process may run on, which also turns the
    pinning off."""
    if not hasattr(os, "sched_getaffinity"):
        return None
    return physical_cores(sorted(os.sched_getaffinity(0)))


def session_options(ort):
    opts = ort.SessionOptions()
    threads = intra_op_threads()
    if threads is not None:
        opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    return opts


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

    def __init__(self, repo: str = DEFAULT_MODEL, max_length: int = 512, batch_size: int = 16):
        import numpy as np
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self._np = np
        self.name = repo.split("/")[-1]
        model = _fetch(repo, "onnx/model.onnx")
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
    try:
        reranker = OnnxCrossEncoder(repo)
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
