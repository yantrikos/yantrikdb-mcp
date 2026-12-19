"""Public, synthetic #72 check. Run with the onnx extra and engine 0.30."""

import json
import math
import os
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

from yantrikdb_mcp import state_lane
from yantrikdb_mcp.embedder import load_engine
from yantrikdb_mcp.tools import recall

# Include short values that only make sense in the context of the fact name.
CASES = [
    ("atlas/owner", "Nadia Chen", "Who owns Atlas now?"),
    ("staging/database-port", "5436", "What is the staging database port?"),
    ("team/weekly-meeting", "We meet on Tuesday mornings.", "When is the weekly team meeting?"),
    ("mercury/release", "Mercury is at version 7.4.", "Which Mercury version is live?"),
    ("support/on-call", "Ben covers support this week.", "Who is on call for support?"),
    ("docs/hosting", "The documentation site runs on Caddy.", "Where are the docs hosted?"),
    ("delta/region", "Delta runs in us-east-2.", "What region is Delta in?"),
    ("billing/currency", "Invoices are paid in euros.", "Which currency is used for billing?"),
    ("office/wifi", "The office wireless network is Harbor.", "What is the office WiFi called?"),
    ("backup/schedule", "Nightly backups run at 03:00 UTC.", "When do backups run?"),
    ("api/timeout", "The API timeout is 30 seconds.", "How long is the API timeout?"),
    ("project/orchid/status", "Orchid is paused pending review.", "What is the status of Orchid?"),
]
UNRELATED = [
    "How do I make sourdough?", "When was the moon landing?", "Which birds migrate?",
    "Where did I buy my bicycle?", "What is the capital of Mongolia?", "When do roses bloom?",
    "How many seats are on the train?", "Who painted the Mona Lisa?", "Why is the sky blue?",
    "What is the best hiking trail?", "How far is the airport?", "What is my favorite color?",
    "When is my dentist appointment?", "What happens during an eclipse?", "What is the tide today?",
    "Who directed my favorite film?", "What shoes did I wear?", "Where is my passport?",
    "What is the boiling point of water?", "Which airline did I book?", "How old is the cat?",
    "Can you translate this into French?", "Why do leaves fall?", "What time does the bakery open?",
]
NEAR = [
    "What is the production database port?", "What is the staging database password?",
    "Who owns Orchid?", "When does the Atlas contract expire?", "What is the office rent?",
    "Which region does Mercury use?", "How many backups do we keep?", "Who owns billing?",
    "What is the API rate limit?", "What day is the monthly team dinner?",
    "What is the docs budget?", "Who was on call last year?",
]


# Aligned with CASES. Check a second phrasing and a missing attribute
# for each subject before adding distractors. These are development probes.
PARAPHRASES = [
    "Who is responsible for Atlas?",
    "Which port should a client use for the staging database?",
    "What day does the team meet each week?",
    "Which release is deployed on Mercury?",
    "Who covers support this week?",
    "What hosts the documentation site?",
    "Where is Delta running?",
    "What currency do we bill in?",
    "Which wireless network should I use at the office?",
    "What's the backup schedule?",
    "How long does an API request wait before timing out?",
    "How is project Orchid going?",
]
MISSING_FIELDS = [
    "What is the Atlas owner's phone number?",
    "What is the staging database username?",
    "Where is the weekly team meeting held?",
    "When did the Mercury release go live?",
    "Who is on call for sales?",
    "What does docs hosting cost?",
    "Which region does Echo run in?",
    "What day do we run billing?",
    "What is the office WiFi password?",
    "How big are the backup files?",
    "What is the API key?",
    "What is the budget of project Orchid?",
]


def wording_check(db):
    """Exercise the state scorer alone, with no tips from the evidence lane."""
    correct = 0
    false_blocks = []
    for (key, _, _), question, missing in zip(CASES, PARAPHRASES, MISSING_FIELDS, strict=True):
        rows = state_lane.current_state(db, question, None, [])
        correct += any(row["key"] == key for row in rows)
        if state_lane.current_state(db, missing, None, []):
            false_blocks.append(missing)
    print("paraphrase target", correct, "/", len(CASES))
    print("missing field", len(false_blocks), "/", len(CASES), false_blocks)


def run(db, repeats):
    ctx = SimpleNamespace(request_context=SimpleNamespace(lifespan_context={"lazy": SimpleNamespace(db=db)}))
    for key, value, _ in CASES:
        db.record(value, metadata={"fact_key": key})
    assert state_lane.encoder() is not None
    wording_check(db)
    for i in range(len(CASES), 128):
        db.record(f"Worker {i} processes shipments for zone {i % 20}.", metadata={"fact_key": f"worker/{i}"})
    for i in range(128, 10000):
        db.record(f"Journal {i}. Warehouse sample {i * 73} was received by truck {i % 57}.")
    assert len(db.fact_keys(limit=512)["keys"]) == 128
    queries = [q for _, _, q in CASES] + UNRELATED + NEAR
    times = {False: [], True: []}
    answers = {}
    for rep in range(-1, repeats):
        for i, query in enumerate(queries):
            for on in ((False, True) if (rep + i) % 2 else (True, False)):
                os.environ["YANTRIKDB_STATE_LANE"] = "on" if on else "off"
                start = time.perf_counter()
                result = recall(query, ctx=ctx, skip_reinforce=True)
                ms = (time.perf_counter() - start) * 1000
                if rep >= 0:
                    times[on].append(ms)
                if on:
                    answers[query] = [r["key"] for r in json.loads(result).get("current_state", [])]
    for key, _, query in CASES:
        print(query, answers[query])
    for name, group in [("unrelated", UNRELATED), ("near", NEAR)]:
        bad = {q: answers[q] for q in group if answers[q]}
        print(name, len(bad), "/", len(group), bad)
    print("target present", sum(key in answers[q] for key, _, q in CASES), "/", len(CASES))
    for on, samples in times.items():
        print("on" if on else "off", len(samples), "p50/p95 ms",
              [round(sorted(samples)[math.ceil(len(samples) * p) - 1], 3) for p in (.50, .95)])


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as root:
        engine = load_engine(str(Path(root) / "public.db"), model_name="bundled")
        try:
            run(engine, repeats=4)
        finally:
            engine.close()
