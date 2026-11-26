"""Ask questions over the sample knowledge base.

python examples/rag_demo.py "How do I enable SSO?"
python examples/rag_demo.py --offline
"""

import sys
from pathlib import Path

from _common import get_llm

from ailab.llm import text_response
from ailab.rag import RAGPipeline

question = next((a for a in sys.argv[1:] if not a.startswith("--")), "How do I enable SSO?")
llm = get_llm(
    offline_script=lambda messages, system: text_response(
        "Admins enable SSO under Settings > Security > Single sign-on [1]."
    )
)

rag = RAGPipeline(llm, chunk_size=300, overlap=50, top_k=3)
n = rag.ingest_dir(Path(__file__).parent / "data" / "kb")
print(f"Indexed {n} chunks.\nQ: {question}\n")

answer = rag.query(question)
print(f"A: {answer.text}\n")
print(f"Grounded: {answer.grounded}")
for i, chunk in enumerate(answer.sources, 1):
    print(f"  [{i}] {chunk.id}: {chunk.text[:80]}...")
