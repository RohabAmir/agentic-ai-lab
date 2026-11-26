from ailab.automations import Ticket, TriageDecision, TriageWorkflow
from ailab.llm import ScriptedLLM
from ailab.rag import RAGPipeline


def workflow(decision: TriageDecision, kb_answer: str = "Go to Settings > Security [1].") -> TriageWorkflow:
    kb = RAGPipeline(ScriptedLLM([kb_answer]))
    kb.ingest_text("Enable SSO in Settings > Security. SAML and OIDC are supported.", doc_id="sso")
    return TriageWorkflow(ScriptedLLM(parsed=[decision]), kb)


TICKET = Ticket("T-1", "How do I turn on SSO?", "Where is the SAML setting?")


def test_how_to_ticket_gets_grounded_reply():
    run = workflow(
        TriageDecision(category="how_to", priority="low", confidence=0.9, summary="SSO setup")
    ).run(TICKET)
    assert run.finished and run.state["action"] == "reply"
    assert run.path == ["classify", "draft"]


def test_ungrounded_draft_falls_back_to_escalation():
    run = workflow(
        TriageDecision(category="how_to", priority="low", confidence=0.9, summary="SSO setup"),
        kb_answer="Not sure.",
    ).run(TICKET)
    assert run.state["action"] == "issue" and run.path == ["classify", "draft", "escalate"]


def test_bug_is_escalated():
    run = workflow(
        TriageDecision(category="bug", priority="high", confidence=0.95, summary="Export crashes")
    ).run(TICKET)
    assert run.state["issue_title"] == "[high] Export crashes"


def test_urgent_ticket_pauses_for_human_review():
    wf = workflow(TriageDecision(category="account", priority="urgent", confidence=0.9, summary="Locked out"))
    run = wf.run(TICKET)
    assert not run.finished and run.next_node == "review"
    run = wf.approve(run, approved=True)
    assert run.finished and run.state["action"] == "reply"


def test_rejected_review_escalates():
    wf = workflow(TriageDecision(category="other", priority="low", confidence=0.3, summary="?"))
    run = wf.approve(wf.run(TICKET), approved=False)
    assert run.state["action"] == "issue"
