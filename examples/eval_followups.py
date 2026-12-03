"""Does rewriting follow-up questions help retrieval? Compare query strategies.

    pip install -e ".[neural]"        # optional: adds the MiniLM rows
    python examples/eval_followups.py [--k 3]

30 two-turn conversations over the v2 corpus (examples/data/eval_v2/followups.jsonl):
24 follow-ups ("Do you have a mobile app?" -> "Does it work offline?") and 6 topic
switches, where the second question stands on its own and rewriting it can only hurt.
Each has a hand-written standalone rewrite: the "perfect rewrite" upper bound.

Strategies for the second question's search query:
  raw          - the follow-up alone (no conversation awareness)
  concat       - always prepend the previous question
  heuristic    - HeuristicCondenser: prepend only when it looks like a follow-up
  perfect      - the hand-written standalone question (upper bound)
  claude       - LLMCondenser with Claude (only when ANTHROPIC_API_KEY is set)
"""

import argparse
import importlib.util
import json
import os
from pathlib import Path

from ailab.rag import (
    EvalExample,
    HashingEmbedder,
    HeuristicCondenser,
    HybridRetriever,
    Turn,
    bootstrap_ci,
    chunk_text,
    evaluate_retrieval,
    looks_like_follow_up,
    paired_bootstrap,
)

DATA = Path(__file__).parent / "data" / "eval_v2"

parser = argparse.ArgumentParser()
parser.add_argument("--k", type=int, default=3)
args = parser.parse_args()

rows = [json.loads(line) for line in (DATA / "followups.jsonl").read_text().splitlines() if line.strip()]
chunks = [
    c
    for f in sorted((DATA / "corpus").glob("*.md"))
    for c in chunk_text(f.read_text(), size=400, overlap=60, doc_id=f.stem)
]

heuristic = HeuristicCondenser()
strategies = {
    "raw": lambda r: r["followup"],
    "concat": lambda r: f"{r['first']} {r['followup']}",
    "heuristic": lambda r: heuristic.condense([Turn(r["first"], "")], r["followup"]),
    "perfect": lambda r: r["standalone"],
}
if os.environ.get("ANTHROPIC_API_KEY"):
    from ailab.llm import ClaudeLLM
    from ailab.rag import LLMCondenser

    claude = LLMCondenser(ClaudeLLM(effort="low"))
    strategies["claude"] = lambda r: claude.condense([Turn(r["first"], "")], r["followup"])

retrievers = {"hashing hybrid (API default)": HybridRetriever(HashingEmbedder(), mode="hybrid")}
if importlib.util.find_spec("sentence_transformers"):
    from ailab.rag import SentenceTransformerEmbedder

    retrievers["MiniLM dense"] = HybridRetriever(
        SentenceTransformerEmbedder("sentence-transformers/all-MiniLM-L6-v2"), mode="dense"
    )
for r in retrievers.values():
    r.add(chunks)

flagged = [looks_like_follow_up(r["followup"]) for r in rows]
follow = [f for f, r in zip(flagged, rows, strict=True) if r["tag"] == "follow-up"]
switch = [f for f, r in zip(flagged, rows, strict=True) if r["tag"] == "topic-switch"]
print(f"{len(rows)} conversations ({len(follow)} follow-ups, {len(switch)} topic switches), MRR@{args.k}")
print(
    f"heuristic flags {sum(follow)}/{len(follow)} follow-ups and "
    f"{sum(switch)}/{len(switch)} topic switches as follow-ups\n"
)

for name, retriever in retrievers.items():
    print(name)
    print(f"  {'strategy':<11}{'MRR [95% CI]':>20}{'follow-up':>11}{'switch':>8}")
    scores = {}
    for strategy, make_query in strategies.items():
        examples = [EvalExample(make_query(r), frozenset(r["relevant"]), r["tag"]) for r in rows]
        report = evaluate_retrieval(lambda q, r=retriever: r.retrieve(q, k=args.k * 3), examples, k=args.k)
        scores[strategy] = report.values("mrr")
        mean, lo, hi = bootstrap_ci(scores[strategy])
        fu, sw = report.summary("follow-up")["mrr"], report.summary("topic-switch")["mrr"]
        print(f"  {strategy:<11}{mean:>8.2f} [{lo:.2f}-{hi:.2f}]{fu:>11.2f}{sw:>8.2f}")
    for a, b in (("heuristic", "raw"), ("heuristic", "concat"), ("perfect", "heuristic")):
        diff, p = paired_bootstrap(scores[a], scores[b])
        print(f"  {a} vs {b}: diff {diff:+.3f}, P({a} better) = {p:.2f}")
    print()
