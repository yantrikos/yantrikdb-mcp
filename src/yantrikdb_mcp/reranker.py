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

Speed (measured 2026-12-14): a cross-encoder's cost is pairs x tokens, so
the full model reads fewer of both.

- A prescreen, `cross-encoder/ms-marco-TinyBERT-L2-v2` (full precision,
  about 17x cheaper per token), reads every candidate at 128 tokens (a long
  one by its head plus its best-matching window, as below); the
  full model reads only its YANTRIKDB_RERANK_KEEP (default 8) best and the
  rest follow below them in the prescreen's order (`CascadeReranker`).
  Keeping 5 or 6 lost 1.7-2.5 points of all@5 on LongMemEval (p 0.01-0.10).
- The full model reads 128 tokens per pair. A longer record keeps its first
  32 tokens plus the window of the rest that matches the query best
  (`choose_windows`). Plain 128-token heads lost to 256 on a copy of a real
  store (14 losses / 4 wins, p = 0.031: the answers sat past the first 128
  tokens); windowed 128 scored 8 wins / 5 losses against 256 there. (An
  earlier measurement scored a long record by its best window instead of its
  head and found it worse; this keeps the head and adds the window.)

Against the previous default (the full model, int8, over the whole pool at 256
tokens): LongMemEval-S (500 questions) any@1 92.8 -> 92.6, any@5 98.1 -> 97.4,
all@5 93.2 -> 92.3, all@10 96.0 -> 95.1 (no difference with p < 0.38); the
real-store holdout (200 questions) 62.0% -> 62.0% pass (7 wins / 7 losses).
Rerank-stage p50 / p95 on pools length-matched to the real store: 16-core
desktop 714 / 851 -> 126 / 181 ms, the same desktop pinned to 4 cores
962 / 1,132 -> 167 / 230 ms, a 4-core 2013 Xeon container without AVX2
4,171 / 4,503 -> 545 / 747 ms.

Off by default. Turn it on with:

    YANTRIKDB_RERANK=on                      # or 1 / true / yes
    YANTRIKDB_RERANK_MODEL=<hf repo id>      # default cross-encoder/ms-marco-MiniLM-L6-v2
    YANTRIKDB_RERANK_ONNX=<file in repo>     # default: the int8 file for this CPU
    YANTRIKDB_RERANK_MAX_TOKENS=<n>          # default 128 (query + record), full model
    YANTRIKDB_RERANK_WINDOW=off              # long records by their head only (default on)
    YANTRIKDB_RERANK_KEEP=<n>                # default 8; 0 = the full model reads the whole pool
    YANTRIKDB_RERANK_PRESCREEN_MODEL=<repo>  # default cross-encoder/ms-marco-TinyBERT-L2-v2
    YANTRIKDB_RERANK_POOL=<n>                # read by the engine; default 50

The model must publish `tokenizer.json` and an ONNX export on the Hugging
Face Hub (downloaded once into the HF cache). When the int8 file for this CPU
is not published, `onnx/model.onnx` (full precision) is used. The prescreen
must publish `onnx/model.onnx`; when it cannot be loaded, the full model reads
every candidate (the ranking before the prescreen), with a warning.
"""
from __future__ import annotations

import logging
import math
import os
import platform
import re

from .onnx_runtime import session_options

log = logging.getLogger("yantrikdb.mcp.reranker")

DEFAULT_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
_TRUTHY = {"1", "on", "true", "yes"}
# The query is clipped before tokenizing so truncation only ever cuts the
# document (strategy "only_second"); a query this long is not a query.
_MAX_QUERY_CHARS = 1000
DEFAULT_MAX_TOKENS = 128
FULL_PRECISION = "onnx/model.onnx"
# The prescreen (see CascadeReranker): a 2-layer cross-encoder from the same
# family reads every candidate, and the full model reads only its best `keep`.
PRESCREEN_MODEL = "cross-encoder/ms-marco-TinyBERT-L2-v2"
# Full precision: 17.6 MB, faster than its int8 export on CPUs without AVX2,
# and its scores do not depend on what else is in the batch.
PRESCREEN_ONNX = FULL_PRECISION
# The prescreen reads each record at this cap, long ones by their head plus
# the window that best matches the query, like the full model (measured; not
# tied to YANTRIKDB_RERANK_MAX_TOKENS).
PRESCREEN_TOKENS = 128
DEFAULT_KEEP = 8
MAX_KEEP = 200
# With YANTRIKDB_RERANK_WINDOW on (the default), a record longer than the token
# cap keeps this many head tokens plus the window that best matches the query
# (choose_windows).
WINDOW_HEAD = 32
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

    window_head: int | None = None  # class default: head truncation

    def __init__(self, repo: str = DEFAULT_MODEL, onnx_file: str | None = None,
                 max_length: int = DEFAULT_MAX_TOKENS, batch_size: int = 16,
                 window_head: int | None = None):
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
        # window_head: long records are cut by choose_windows (their head plus
        # the part that matches the query) instead of by plain head truncation.
        self.window_head = window_head
        # Names the variant too: the score scale and order depend on it.
        self.name = f"{repo.split('/')[-1]}@{_variant(onnx_file)}-{max_length}" + (
            f"w{window_head}" if window_head is not None else "")
        tok = Tokenizer.from_file(_fetch(repo, "tokenizer.json"))
        if window_head is None:
            tok.enable_truncation(max_length=max_length, strategy="only_second")
            tok.enable_padding()
        else:
            tok.no_truncation()
            tok.no_padding()
            self._cls, self._sep = tok.token_to_id("[CLS]"), tok.token_to_id("[SEP]")
            self._pad = tok.token_to_id("[PAD]") or 0
            self._terms: dict[int, bool] = {}
        sess = ort.InferenceSession(model, sess_options=session_options(ort),
                                    providers=["CPUExecutionProvider"])
        self._bind(tok, sess, batch_size)

    def _bind(self, tokenizer, session, batch_size: int) -> None:
        self._tok = tokenizer
        self._sess = session
        self._inputs = {i.name for i in session.get_inputs()}
        self._batch = batch_size

    def _is_term(self, i: int) -> bool:
        t = self._terms.get(i)
        if t is None:
            tok = self._tok.id_to_token(i) or ""
            core = tok[2:] if tok.startswith("##") else tok
            t = (bool(re.fullmatch(r"[0-9a-z]+", core)) and core not in _STOPWORDS
                 and len(core) >= (3 if tok.startswith("##") else 2))
            self._terms[i] = t
        return t

    def _score_windows(self, query: str, docs: list[str]) -> list[float]:
        np = self._np
        q = self._tok.encode(query, add_special_tokens=False).ids[:self.max_length // 2]
        room = self.max_length - len(q) - 3
        cut = choose_windows(q, [e.ids for e in self._tok.encode_batch(docs, add_special_tokens=False)],
                             room, self.window_head, self._is_term)
        lens = [len(q) + len(d) + 3 for d in cut]
        out = np.empty(len(docs), dtype=np.float32)
        # Batched like the head path (shortest text first), so an int8 model,
        # whose activation scale is set per batch, scores a record the same way.
        order = sorted(range(len(docs)), key=lambda i: len(docs[i]))
        for start in range(0, len(order), self._batch):
            idx = order[start:start + self._batch]
            width = max(lens[i] for i in idx)
            ids = np.full((len(idx), width), self._pad, dtype=np.int64)
            types = np.zeros((len(idx), width), dtype=np.int64)
            mask = np.zeros((len(idx), width), dtype=np.int64)
            for r, i in enumerate(idx):
                row = [self._cls, *q, self._sep, *cut[i], self._sep]
                ids[r, :len(row)] = row
                types[r, len(q) + 2:len(row)] = 1
                mask[r, :len(row)] = 1
            feed = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in self._inputs:
                feed["token_type_ids"] = types
            out[idx] = relevance_from_logits(np.asarray(self._sess.run(None, feed)[0]))
        return out.tolist()

    def score(self, query: str, docs: list[str]) -> list[float]:
        np = self._np
        query = query[:_MAX_QUERY_CHARS]
        if self.window_head is not None:
            return self._score_windows(query, list(docs)) if docs else []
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


_STOPWORDS = frozenset("""a an the and or but if then else of to in on at by for with from as is are was
were be been being am do does did doing have has had having i me my mine myself we us our ours you your
yours he him his she her hers it its they them their theirs what which who whom whose this that these
those there here when where why how all any both each few more most other some such no nor not only own
same so than too very s t can will just don should now could would shall may might must about above after
again against below between during into through under until up down out off over once further ever also
yet still get got please tell remember recall know""".split())


def choose_windows(query_ids: list[int], docs_ids: list[list[int]], room: int, head: int,
                   is_term: Any, stride: int = 8) -> list[list[int]]:
    """Cut each document's token ids to `room` tokens, keeping the part
    that matches the query.

    A document that fits is kept whole. A longer one keeps its first
    `head` tokens (they say what the record is about) and fills the rest
    with the window of its remaining tokens that holds the most distinct
    query terms, each weighted by its rarity among these documents
    (`log(1 + n / (1 + df))`). Ties go to the earliest window, so a
    document with no query term past its head is cut exactly as plain head
    truncation cuts it. `is_term(id)` says whether a query token counts
    (content words, not stopwords or punctuation).

    Why: heads cut at a small cap lose answers that sit past them (on a real
    store, 128-token heads lost 14 questions to 256-token heads, all on
    records whose answer lay past the first 128 tokens).
    """
    terms = {t for t in query_ids if is_term(t)}
    if not terms:
        return [d[:room] for d in docs_ids]
    n = len(docs_ids)
    df = dict.fromkeys(terms, 0)
    for d in docs_ids:
        for t in terms.intersection(d):
            df[t] += 1
    idf = {t: math.log(1.0 + n / (1.0 + df[t])) for t in terms}
    out = []
    for d in docs_ids:
        if len(d) <= room:
            out.append(d)
            continue
        h = min(head, room)
        w = room - h
        if w <= 0:
            out.append(d[:room])
            continue
        hits = [(p, t) for p, t in enumerate(d) if p >= h and t in idf]
        last = len(d) - w
        starts = list(range(h, last + 1, stride))
        if starts[-1] != last:
            starts.append(last)
        best, best_at, j0 = -1.0, h, 0
        for s in starts:
            while j0 < len(hits) and hits[j0][0] < s:
                j0 += 1
            seen = set()
            j = j0
            while j < len(hits) and hits[j][0] < s + w:
                seen.add(hits[j][1])
                j += 1
            sc = sum(idf[t] for t in seen)
            if sc > best + 1e-9:
                best, best_at = sc, s
        out.append(d[:h] + d[best_at:best_at + w])
    return out


def cascade_split(pre_scores, keep: int) -> tuple[list[int], list[int]]:
    """Which candidates the full cross-encoder reads, and the order of the rest.

    `pre_scores` are the prescreen's, one per candidate, in the engine's
    order. The full model reads the prescreen's `keep` best; the others
    follow in the prescreen's order. Ties keep the engine's order. (Ordering
    the rest by a fusion of engine and prescreen rank was measured too: no
    better, all@5 -1.1 points against -0.8 on LongMemEval-S.)
    """
    by_pre = sorted(range(len(pre_scores)), key=lambda i: (-float(pre_scores[i]), i))
    return by_pre[:keep], by_pre[keep:]


def below(scores: list[float], n: int) -> list[float]:
    """`n` descending scores, all lower than every score in `scores`: the
    engine sorts by score, so the rows they belong to follow the scored ones
    in the order given."""
    floor = (min(scores) if scores else 0.0) - 1.0
    return [floor - 0.01 * (r + 1) for r in range(n)]


class CascadeReranker:
    """`score(query, docs)` in two stages: a small cross-encoder (the
    prescreen) scores every candidate, the full one scores only the
    prescreen's `keep` best, and the rest follow below them
    (`cascade_split`). Returned scores are the full model's logits for the
    ones it read; the rest get placeholders under the lowest of those.
    """

    def __init__(self, prescreen, final, keep: int):
        self.prescreen, self.final, self.keep = prescreen, final, keep
        pre = str(getattr(prescreen, "name", "prescreen")).split("@")[0]
        self.name = f"{final.name}+{pre}>{keep}"
        self._warned = False

    def score(self, query: str, docs: list[str]) -> list[float]:
        docs = list(docs)
        if len(docs) <= self.keep:
            return [float(s) for s in self.final.score(query, docs)]
        try:
            pre = self.prescreen.score(query, docs)
            if len(pre) != len(docs):
                raise ValueError(f"{len(pre)} scores for {len(docs)} documents")
        except Exception as e:  # noqa: BLE001 - the prescreen is an optimisation, not a dependency
            if not self._warned:
                self._warned = True
                log.warning("rerank prescreen failed (%s); scoring every candidate with the full model", e)
            return [float(s) for s in self.final.score(query, docs)]
        top, rest = cascade_split(pre, self.keep)
        top_scores = [float(s) for s in self.final.score(query, [docs[i] for i in top])]
        out = [0.0] * len(docs)
        for i, s in zip(top, top_scores, strict=True):
            out[i] = s
        for i, s in zip(rest, below(top_scores, len(rest)), strict=True):
            out[i] = s
        return out


def _with_prescreen(final):
    """`final` wrapped in a CascadeReranker per YANTRIKDB_RERANK_KEEP, or
    `final` itself when the keep is 0 or the prescreen cannot be loaded."""
    raw = os.environ.get("YANTRIKDB_RERANK_KEEP", "").strip()
    try:
        keep = int(raw) if raw else DEFAULT_KEEP
        if not 0 <= keep <= MAX_KEEP:
            raise ValueError
    except ValueError:
        log.warning("YANTRIKDB_RERANK_KEEP=%r is not 0..%d; using %d", raw, MAX_KEEP, DEFAULT_KEEP)
        keep = DEFAULT_KEEP
    if keep == 0:
        return final
    repo = os.environ.get("YANTRIKDB_RERANK_PRESCREEN_MODEL", "").strip() or PRESCREEN_MODEL
    try:
        pre = OnnxCrossEncoder(repo, onnx_file=PRESCREEN_ONNX, max_length=PRESCREEN_TOKENS,
                                window_head=WINDOW_HEAD)
    except Exception as e:  # noqa: BLE001 - without it, the full model scores everything
        log.warning("could not load the rerank prescreen %s (%s); the full model scores "
                    "every candidate (slower, same ranking as before)", repo, e)
        return final
    return CascadeReranker(pre, final, keep)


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
        window = os.environ.get("YANTRIKDB_RERANK_WINDOW", "on").strip().lower() not in {"0", "off", "false", "no"}
        kw = {"window_head": WINDOW_HEAD} if window else {}
        reranker = _with_prescreen(OnnxCrossEncoder(repo, onnx_file=onnx_file, max_length=max_tokens, **kw))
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
