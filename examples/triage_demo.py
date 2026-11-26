"""Run the support-ticket triage automation on a few sample tickets.

python examples/triage_demo.py [--offline]
"""

from pathlib import Path

from _common import get_llm

from ailab.automations import Ticket, TriageDecision, TriageWorkflow
from ailab.llm import text_response
from ailab.rag import RAGPipeline

TICKETS = [
    Ticket("T-101", "Refund for duplicate charge", "I was charged twice this month, can I get a refund?"),
    Ticket("T-102", "CSV export crashes", "Exporting more than 10k rows returns a 500 error."),
    Ticket("T-103", "Locked out after enabling SSO", "Nobody on my team can log in. URGENT."),
]

OFFLINE_DECISIONS = [
    TriageDecision(category="billing", priority="medium", confidence=0.92, summary="Duplicate charge"),
    TriageDecision(category="bug", priority="high", confidence=0.95, summary="CSV export 500 on 10k rows"),
    TriageDecision(category="account", priority="urgent", confidence=0.88, summary="SSO lockout"),
]


def offline_reply(messages, system):
    question = messages[-1]["content"].split("Question:")[-1]
    if "refund" in question.lower():
        return text_response("Refunds are available within 14 days from Settings > Billing > Refunds [1].")
    return text_response("The workspace owner can still log in with a password and adjust SSO [1].")


llm = get_llm(offline_script=offline_reply, parsed=OFFLINE_DECISIONS)
kb = RAGPipeline(llm, chunk_size=300, overlap=50)
kb.ingest_dir(Path(__file__).parent / "data" / "kb")
workflow = TriageWorkflow(llm, kb)

for ticket in TICKETS:
    run = workflow.run(ticket)
    if not run.finished:
        print(f"{ticket.id}: paused for human review ({run.state['decision'].summary}) -> approving")
        run = workflow.approve(run, approved=True)
    d = run.state["decision"]
    print(f"{ticket.id}: {d.category}/{d.priority} path={' -> '.join(run.path)} action={run.state['action']}")
    if run.state.get("reply"):
        print(f"    reply: {run.state['reply']}")
    if run.state.get("issue_title"):
        print(f"    issue: {run.state['issue_title']}")
