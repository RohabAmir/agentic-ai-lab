"""A supervisor delegates to a KB researcher (with a RAG tool) and a writer.

python examples/multi_agent_demo.py "Write a customer FAQ entry about API rate limits"
python examples/multi_agent_demo.py --offline
"""

import sys
from pathlib import Path

from _common import get_llm

from ailab.agents import Agent, Supervisor, tool
from ailab.llm import text_response, tool_response
from ailab.rag import RAGPipeline

task = next(
    (a for a in sys.argv[1:] if not a.startswith("--")), "Write a customer FAQ entry about API rate limits"
)

# Offline script: supervisor -> researcher -> writer -> final answer.
OFFLINE = [
    tool_response(("s1", "delegate_to_researcher", {"brief": "Find the API rate limits per plan."})),
    tool_response(("r1", "search_kb", {"query": "API rate limits per plan"})),
    text_response("Free: 100 req/min; Pro: 1,000 req/min; over-limit requests get HTTP 429."),
    tool_response(("s2", "delegate_to_writer", {"brief": "FAQ entry: Free 100/min, Pro 1,000/min, 429."})),
    text_response("**What are the API limits?** Free: 100/min. Pro: 1,000/min. Over it you get a 429."),
    text_response("**What are the API limits?** Free: 100/min. Pro: 1,000/min. Over it you get a 429."),
]
llm = get_llm(OFFLINE)

kb = RAGPipeline(llm, chunk_size=300, overlap=50)
kb.ingest_dir(Path(__file__).parent / "data" / "kb")


@tool
def search_kb(query: str) -> list:
    """Search the product knowledge base and return the most relevant passages."""
    return [{"id": c.id, "text": c.text} for c in kb.retriever.retrieve(query, k=3)]


researcher = Agent(
    "researcher", llm, "Finds facts in the knowledge base.\nCite chunk ids.", tools=[search_kb]
)
writer = Agent("writer", llm, "Writes clear, friendly customer-facing copy.\nUnder 80 words.")

supervisor = Supervisor(llm, [researcher, writer])
result = supervisor.run(task)

for entry in supervisor.log:
    print(f"--> {entry['worker']}: {entry['brief']}\n<-- {entry['output']}\n")
print("FINAL:\n" + result.output)
