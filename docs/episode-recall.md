# Episode recall through MCP

Use the optional episode parameter on the existing recall tool to look for a reply whose topic may only be clear from another turn. Leave it unset for ordinary recall. The feature requires the experimental YantrikDB Python package containing `yantrikdb.episode.recall_episode` on the MCP host, including when using a remote server. The MCP `episode` extra supplies nltk and tiktoken. Make the cl100k_base encoding available locally before running offline. The tokenizer may download its dictionary on first use.

For Windows stdio clients with SciPy installed, add `--preload-episodes` to the server arguments if the first episode query hangs. For example, run `python -m yantrikdb_mcp --preload-episodes`. This loads the NLTK stemmer before the stdio reader starts. Ordinary startup keeps optional episode imports lazy.

Use one explicit namespace and trusted metadata on each record. Store the author as speaker, a conversation key as session_id and the original zero-based integer position as turn_index. Preserve gaps from removed turns. The Python session_records helper prepares this format for record_batch. When importing a transcript with a single known timestamp, use it as created_at on every turn. Preserve distinct timestamps when known.

| episode value | Behavior |
| --- | --- |
| paired | One search. Use adjacent turns and first-person cues. |
| session | Also probe up to two session timestamps for immediate neighbors. |
| speaker | Use the same timestamp probes and score turns on their own words and author. |
| extended | Keep the session results and append up to four more turns from the same candidates. |
| adaptive | Keep a smaller session response and use open slots for strong matches. Up to eight turns. |
| adaptive_extended | Keep the adaptive response, then fit up to four additional matches under the same total text limit. |

Example MCP arguments

```json
{
  "query": "Where did Maya book the exhibit?",
  "namespace": "team",
  "episode": "session",
  "since": "2026-01-01",
  "top_k": 8,
  "episode_tokens": 240
}
```

### Adaptive text budget

Use this mode when you want a compact response with room for additional evidence.

```json
{
  "query": "Which venues did Maya consider for the exhibit?",
  "namespace": "team",
  "episode": "adaptive",
  "top_k": 8
}
```

The default first pass packs the ordinary session selection at 240 text tokens. If fewer than eight turns fit, adaptive recall looks through the existing candidate pool for missing topic matches. It considers eligible messages scoring at least 80% of the strongest eligible conversation score, including visible turns when setting that threshold. It appends whole turns in descending score order up to 304 total text tokens. A candidate can come from outside the original eight. The threshold measures relative ranking strength. It cannot estimate the probability that a message answers the question. This mode makes the same searches as session mode.

Set `episode_tokens` for a different ceiling. The starting limit is the smaller of 240 and that ceiling. To set both explicitly, pass `episode_keep_tokens` and `episode_tokens`. The response echoes the effective limits. When the two limits are equal, strong matches can still fill space left over from skipped turns. The first pass stays in front, so a low `top_k` may hide additions. The prefix guarantee assumes the same candidates, order, tokenizer and result limit. If you want to revisit only messages from the original eight, use session mode with both limits.

Adaptive mode needs a local Python engine supporting `recall_episode(..., adaptive=True)`, including for HTTP backends. It uses the same namespace, time and other filters as session mode.

### More messages within the adaptive budget

Use `adaptive_extended` when several short messages might contain different parts of an answer.

```json
{
  "query": "Which venues did Maya consider for the exhibit?",
  "namespace": "team",
  "episode": "adaptive_extended",
  "top_k": 12
}
```

This mode preserves the adaptive results in order for the same candidates, tokenizer and limits. It revisits the pool for up to four more topic matches, including adjacent replies. The additions use conversation score order without the 80% threshold. Each must fit in full, with a per-addition maximum of 256 text tokens. The default **total** remains 304 tokens, including the initial adaptive response. There is no separate 512-token allowance. Metadata and JSON are extra.

The default `top_k` of 10 may hide the last two additions. Set `episode_tokens` and `episode_keep_tokens` as for adaptive mode. Namespace and time filters apply throughout. No extra database call is made. The Python engine on the MCP host must support combining `adaptive=True` and `extended=True` in one call.

### More evidence across conversations

When a question needs evidence from several conversations, try

```json
{
  "query": "Which venues did Maya consider for the exhibit?",
  "namespace": "team",
  "episode": "extended",
  "top_k": 12
}
```

Extended mode requires a Python engine with `recall_episode(..., extended=True)` on the MCP host. It uses the same searches and scope as session mode. It keeps the first eight results in order and can append four whole messages using up to 512 additional text tokens, at most 256 each. The default `top_k` of 10 leaves room for two additions after eight results. The optional `episode_tokens` cap covers the entire response text including additions. Messages skipped for that cap can leave fewer than eight original results.

The selector alternates between conversation scores and candidate order for the requested speaker, using all labelled speakers when none is identified. It can surface a reply without a literal topic match. Check the returned text for relevance. It cannot recover messages missing from the candidate pool. An explicit day or time range still limits every search.

### Retrying a conversation import

For embedded MCP, use one stable `idempotency_key` per original position when calling `remember` individually. Keep that key, the writer, namespace, absolute timestamp and payload unchanged on retry. An example for the second turn follows.

```json
{
  "text": "Maya: I chose the river exhibit.",
  "memory_type": "episodic",
  "namespace": "team",
  "created_at": "2026-11-01T06:30:00Z",
  "metadata": {"session_id": "art-72", "speaker": "Maya", "turn_index": 1},
  "idempotency_key": "import:art-72:1"
}
```

If a retry starts halfway through a transcript, keep the original positions. Repeating the same words at a different position needs a different key. A keyed batch of `memories` derives keys from offsets inside the batch, so only retry that batch with the same order and boundaries. For a Python importer the experimental `yantrikdb.episode.record_session` helper handles overlapping chunks. Use one import method consistently, since it generates its own key format. Existing unkeyed writes remain separate.

### Finding a conversation by local day

Use `episode_day` for the day the conversation was recorded. For example, to retrieve replies from November 1 in Chicago, including both occurrences of 1:30 a.m. when daylight saving ends, pass

```json
{
  "query": "Where did Maya book the exhibit?",
  "namespace": "team",
  "episode": "session",
  "episode_day": "2026-11-01",
  "episode_timezone": "America/Chicago",
  "top_k": 8
}
```

An explicit date uses YYYY-MM-DD. The optional timezone is an IANA name and defaults to UTC. The episode extra includes the tzdata package for systems without a timezone database. Each boundary uses the local offset in effect at that midnight. The response reports `time_window.day`, `timezone`, the inclusive UTC `since` and the exclusive UTC `until_exclusive`. For this example the interval starts at 05:00 UTC and ends the following day at 06:00 UTC. An invalid date, skipped day or unknown timezone produces an error before recall.

Use this filter only with an episode mode. Omit `since` and `until` when using it. The search stays within the requested day even when it finds no match. If the event was discussed on another day, use the conversation date or search without a date filter.

### Relative dates and explicit conversation cues

Pass `episode_day` as `today`, `yesterday`, `3 days ago` or `last Monday` to resolve a day in the requested timezone. Last Monday means the most recent Monday strictly before today, including when today is Monday. These are calendar dates. A rolling 24-hour window uses `since` instead.

For optional English cue recognition, pass

```json
{
  "query": "What did we discuss yesterday about the exhibit?",
  "namespace": "team",
  "episode": "session",
  "episode_day": "auto",
  "episode_timezone": "America/Chicago"
}
```

Auto recognizes a small set of phrases tying a date to a conversation, including “What did we discuss on 2026-11-01?” and “In yesterday's chat, what did I say?” The original question stays intact for ranking. A recognized cue sets `inferred_day` and applies the same window as an explicit day. No matches means an empty result within that day.

When no supported cue is present, auto returns `inferred_day: null` and searches across dates with the other filters unchanged. This includes “What did I buy yesterday?” because the purchase date alone does not tell us when it was discussed. Auto also declines multiple recognized dates. Use a specific day or explicit bounds whenever the date must be enforced. Omitting `episode_day` keeps ordinary episode behavior.

### Revisiting a known time

In episode mode, pass the same explicit value for `since` and `until` to search a single creation instant. For example, use `"since": "1767225600.125", "until": "1767225600.125"`. Copy the full `created_at_unix` from an earlier result. The formatted `created_at` omits fractions of a second. The response echoes the precise instant in `time_window.exact_unix`, including when nothing matches.

An instant works best for transcripts stored with a shared session timestamp. It may include other sessions recorded at the same time. If each message has its own timestamp, use an interval to include neighboring turns. Both bounds are inclusive. A bare date denotes midnight UTC. Use explicit offsets for local times and account for clock changes. The filter applies to when a message was recorded, which can differ from the event it describes. Regular recall and temporal range still require increasing bounds.

The optional positive integer episode_tokens limits the sum of text tokens in the response, using cl100k_base. Messages that do not fit are skipped in selection order. Shorter, later turns can still fit. Metadata, JSON syntax and prompt wrappers are outside the limit. The reply echoes the requested cap. It can contain zero messages when none fits. This option requires an engine build supporting max_text_tokens.

### Increasing the text budget without losing a shorter turn

If a 240-token response looks incomplete, repeat the same episode request with `episode_keep_tokens` set to 240 and `episode_tokens` set to the new total. For example,

```json
{
  "query": "Which venues did Maya consider for the exhibit?",
  "namespace": "team",
  "episode": "session",
  "top_k": 8,
  "episode_keep_tokens": 240,
  "episode_tokens": 272
}
```

The selector packs the ordinary 240-token result first. It then revisits skipped messages in their original order, using the remaining space up to 272 text tokens in total. This prevents an earlier long message from replacing a later short one as the limit grows. If no skipped message fits, the response stays the same. The original mode and `top_k` still limit the number of results. Use `extended` with a higher `top_k` if all eight slots are already occupied.

This two-pass rule applies to paired, speaker, session and extended modes and requires a local Python engine that supports `keep_text_tokens`, including for HTTP backends. It uses the same searches as the chosen mode. Both limits must be positive integers and `episode_keep_tokens` cannot exceed `episode_tokens`. The response echoes both values. The smaller cap describes an ordinary single-pass selection from the current candidates. No earlier request is cached. Changed data, a different order, a smaller `top_k` or chaining successive two-pass calls can change which messages appear.

### Candidate scope

The candidate pool is limited to 40 hits per search. The selector keeps the first three positions and uses the text budget of the first eight, then MCP returns at most min(top_k, 8) in paired, speaker, session and adaptive modes. Extended and adaptive_extended allow min(top_k, 12). It preserves IDs and timestamps for verification. It omits pool-level confidence and hints, which do not describe this selection. Pairing uses consecutive positions by different authors, restricted to a single session. With the mixed-store engine update, notes without a speaker label keep their original slots. They cannot supply conversational context. If all flexible slots are notes, the engine skips the timestamp probes. Earlier episode builds fall back to engine order for the whole pool when one speaker label is missing. Use this for English conversations.

Episode calls always disable entity expansion and reinforcement. They support memory_type, domain, source and creation-time filters. History, consolidated memories, order, refinement and score cutoffs are incompatible. For literal user and assistant author labels, a first-person question is assumed to refer to the user.

HTTP mode requires a server exposing `POST /v1/recall/episode-candidates` version 1. The HTTP server embeds the query with its own model and applies tenant and namespace filters. The MCP host selects the final messages. The additional reads are separate requests, so concurrent changes may be visible between probes. Missing endpoint support fails explicitly. The client never retries an unsupported episode read as ordinary recall.
