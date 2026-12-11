"""main_orchestrator.py - Campus Helpdesk orchestrator (FastAPI + LangGraph + CrewAI) on port 8000."""
import asyncio
import json
import os
import re
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Optional, TypedDict

import httpx
import uvicorn
from crewai import LLM, Agent, Crew, Process, Task
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse
from langgraph.graph import END, StateGraph
from pydantic import BaseModel, Field, field_validator

load_dotenv()

SPECIALIST_A2A_URL = os.getenv("SPECIALIST_A2A_URL", "http://localhost:8001").rstrip("/")
CRITIC_A2A_URL = os.getenv("CRITIC_A2A_URL", "http://localhost:8002").rstrip("/")
N8N_APPROVAL_WEBHOOK_URL = os.getenv("N8N_APPROVAL_WEBHOOK_URL", "").strip()
TICKETS_DB_PATH = Path(os.getenv("TICKETS_DB_PATH", "tickets.json"))
VALID_DOMAINS = ["attendance", "exam", "fees", "library"]

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


# =====================================================================
# Shared graph state
# =====================================================================
class TicketState(TypedDict, total=False):
    ticket_id: str
    student_name: str
    student_email: str
    query: str
    category: str  # "policy" | "out_of_scope"
    domains: list[str]
    specialist_report: str
    draft_response: str
    retrieved_chunks: list[dict]
    citations: list[str]
    has_conflict: bool
    missing_evidence: bool
    reviewer_flags: str
    requires_human: bool
    critic_verdict: Literal["SUPPORTED", "CONTRADICTORY", "MISSING_EVIDENCE"]
    critic_confidence: float
    audit_notes: str
    escalate_to_human: bool
    agent_trace: list[dict]
    final_response: str
    status: Literal["PENDING_APPROVAL", "APPROVED", "REJECTED"]
    staff_notes: str
    created_at: str
    reviewed_at: str
    edited_by_staff: bool
    webhook_dispatched: bool


# =====================================================================
# JSON ticket store (thread-safe, atomic writes)
# =====================================================================
_db_lock = threading.Lock()


def _read_db() -> dict:
    if not TICKETS_DB_PATH.exists():
        return {}
    try:
        return json.loads(TICKETS_DB_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def _write_db(db: dict) -> None:
    tmp = TICKETS_DB_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(db, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, TICKETS_DB_PATH)


def save_ticket(ticket: dict) -> None:
    with _db_lock:
        db = _read_db()
        db[ticket["ticket_id"]] = ticket
        _write_db(db)


def get_ticket(ticket_id: str) -> Optional[dict]:
    with _db_lock:
        return _read_db().get(ticket_id)


def list_tickets(status: Optional[str] = None) -> list[dict]:
    with _db_lock:
        tickets = list(_read_db().values())
    if status:
        tickets = [t for t in tickets if t.get("status") == status]
    return sorted(tickets, key=lambda t: t.get("created_at", ""), reverse=True)


# =====================================================================
# CrewAI helpers
# =====================================================================
def build_llm() -> LLM:
    return LLM(
        model=os.getenv("LLM_MODEL", "openai/gpt-4o-mini"),
        api_key=os.getenv("LLM_API_KEY"),
        temperature=0.0,
    )


def run_single_agent(agent: Agent, description: str, expected_output: str) -> str:
    task = Task(description=description, expected_output=expected_output, agent=agent)
    result = Crew(
        agents=[agent], tasks=[task], process=Process.sequential, verbose=False
    ).kickoff()
    return str(getattr(result, "raw", result))


def extract_json(raw: str) -> Optional[dict]:
    cleaned = re.sub(r"```(?:json)?", "", raw).strip()
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        data = json.loads(cleaned[start : end + 1])
        return data if isinstance(data, dict) else None
    except json.JSONDecodeError:
        return None


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


# =====================================================================
# Graph nodes
# =====================================================================
def enquiry_node(state: TicketState) -> TicketState:
    save_ticket(
        {
            **state,
            "status": "PENDING_APPROVAL",
            "created_at": now_iso(),
            "webhook_dispatched": False,
        }
    )
    agent = Agent(
        role="Enquiry Agent",
        goal="Classify student enquiries and identify which college policy domains apply.",
        backstory=(
            "You triage a college helpdesk. You decide whether a question is about "
            "official college policy and which policy documents are relevant."
        ),
        llm=build_llm(),
        allow_delegation=False,
        verbose=False,
    )
    raw = run_single_agent(
        agent,
        description=(
            f"Student query: {state['query']}\n\n"
            f"Valid policy domains: {VALID_DOMAINS}\n"
            "- attendance: attendance percentage, condonation, medical certificates\n"
            "- exam: hall tickets, exam eligibility, exam conduct\n"
            "- fees: tuition, deadlines, late fees\n"
            "- library: borrowing limits, overdue fines\n\n"
            'Classify as "policy" if answerable from college policy documents, '
            'otherwise "out_of_scope". Select ALL relevant domains (a question may '
            "span several, e.g. attendance AND exam).\n"
            'Respond with ONLY JSON: {"category": "policy"|"out_of_scope", "domains": [..]}'
        ),
        expected_output="A single JSON object with category and domains.",
    )
    parsed = extract_json(raw) or {}
    category = parsed.get("category") if parsed.get("category") in ("policy", "out_of_scope") else "policy"
    domains = [d for d in parsed.get("domains", []) if d in VALID_DOMAINS]
    return {
        "category": category,
        "domains": domains,
        "agent_trace": [
            {
                "agent": "Agent 1 - Intake & Orchestrator",
                "input": {"query": state["query"]},
                "output": {"category": category, "domains": domains},
                "passed_to": "Agent 2 - Policy Retrieval & Drafting",
            }
        ],
    }


def a2a_specialist_node(state: TicketState) -> TicketState:
    payload = {
        "jsonrpc": "2.0",
        "id": str(uuid.uuid4()),
        "method": "tasks/send",
        "params": {
            "id": state["ticket_id"],
            "sessionId": state["ticket_id"],
            "message": {
                "role": "user",
                "parts": [
                    {
                        "type": "data",
                        "data": {
                            "query": state["query"],
                            "domains": state.get("domains", []),
                        },
                    }
                ],
            },
        },
    }
    failure = {
        "citations": [],
        "retrieved_chunks": [],
        "has_conflict": False,
        "missing_evidence": True,
    }
    def failure_result(report: str) -> TicketState:
        trace = state.get("agent_trace", [])
        trace.append(
            {
                "agent": "Agent 2 - Policy Retrieval & Drafting",
                "input": {
                    "query": state["query"],
                    "domains": state.get("domains", []),
                },
                "output": {
                    "draft_response": report,
                    "retrieved_chunks": [],
                    "citations": [],
                },
                "passed_to": "Agent 3 - Grounding & Citation Critic",
            }
        )
        return {
            **failure,
            "specialist_report": report,
            "draft_response": report,
            "agent_trace": trace,
        }

    try:
        with httpx.Client(timeout=120.0) as client:
            resp = client.post(f"{SPECIALIST_A2A_URL}/a2a", json=payload)
            resp.raise_for_status()
            body = resp.json()
    except (httpx.HTTPError, ValueError) as e:
        return failure_result(f"Specialist agent unavailable: {e}")

    if "error" in body:
        msg = body["error"].get("message", "unknown error")
        return failure_result(f"Specialist agent error: {msg}")

    result = body.get("result", {})
    parts = result.get("status", {}).get("message", {}).get("parts", [])
    data = next((p.get("data") for p in parts if p.get("type") == "data"), None)
    if not isinstance(data, dict):
        return failure_result("Specialist returned an unreadable response.")

    draft = data.get("draft_response") or data.get("analysis", "")
    evidence = data.get("retrieved_chunks", [])
    if not isinstance(evidence, list):
        evidence = []
    trace = state.get("agent_trace", [])
    trace.append(
        {
            "agent": "Agent 2 - Policy Retrieval & Drafting",
            "input": {"query": state["query"], "domains": state.get("domains", [])},
            "output": {
                "draft_response": draft,
                "retrieved_chunks": evidence,
                "citations": data.get("citations", []),
            },
            "passed_to": "Agent 3 - Grounding & Citation Critic",
        }
    )
    return {
        "specialist_report": draft,
        "draft_response": draft,
        "retrieved_chunks": evidence,
        "citations": data.get("citations", []),
        "has_conflict": bool(data.get("conflicts_detected", False)),
        "missing_evidence": bool(data.get("missing_evidence", False)),
        "agent_trace": trace,
    }


def critic_node(state: TicketState) -> TicketState:
    """Pass Agent 2's draft and retrieved evidence to Agent 3."""
    payload = {
        "query": state["query"],
        "retrieved_chunks": state.get("retrieved_chunks", []),
        "draft_response": state.get("draft_response", ""),
    }
    failure = {
        "critic_verdict": "MISSING_EVIDENCE",
        "critic_confidence": 0.0,
        "audit_notes": "Agent 3 could not audit the draft.",
        "escalate_to_human": True,
        "requires_human": True,
    }
    try:
        with httpx.Client(timeout=120.0) as client:
            resp = client.post(f"{CRITIC_A2A_URL}/audit", json=payload)
            resp.raise_for_status()
            audit = resp.json()
    except (httpx.HTTPError, ValueError) as exc:
        failure["audit_notes"] = f"Agent 3 unavailable: {exc}"
        audit = failure

    verdict = audit.get("verdict")
    if verdict not in {"SUPPORTED", "CONTRADICTORY", "MISSING_EVIDENCE"}:
        verdict = "MISSING_EVIDENCE"
    escalate = verdict != "SUPPORTED"
    trace = state.get("agent_trace", [])
    trace.append(
        {
            "agent": "Agent 3 - Grounding & Citation Critic",
            "input": payload,
            "output": {
                "verdict": verdict,
                "audit_notes": str(audit.get("audit_notes", "")),
                "escalate_to_human": escalate,
            },
        }
    )
    return {
        "critic_verdict": verdict,
        "audit_notes": str(audit.get("audit_notes", "")),
        "escalate_to_human": escalate,
        "requires_human": True,
        "agent_trace": trace,
    }


def route_after_critic(state: TicketState) -> str:
    """Route unsupported drafts to escalation, supported drafts to normal approval."""
    if (
        state.get("critic_verdict") == "SUPPORTED"
        and not state.get("escalate_to_human", False)
    ):
        return "human_approval_node"
    return "human_escalation_node"


def human_approval_node(state: TicketState) -> TicketState:
    """Persist ticket as PENDING_APPROVAL; execution pauses until staff call /review."""
    update: TicketState = {
        "status": "PENDING_APPROVAL",
        "staff_notes": "",
        "created_at": state.get("created_at") or now_iso(),
        "webhook_dispatched": False,
    }
    save_ticket({**state, **update})
    return update


def human_escalation_node(state: TicketState) -> TicketState:
    """Persist unsupported/contradictory drafts for staff correction."""
    flags = []
    if state.get("critic_verdict") == "CONTRADICTORY":
        flags.append("CONTRADICTORY")
    if state.get("critic_verdict") == "MISSING_EVIDENCE":
        flags.append("MISSING_EVIDENCE")
    if state.get("escalate_to_human"):
        flags.append("ESCALATE_TO_HUMAN")
    update: TicketState = {
        "status": "PENDING_APPROVAL",
        "staff_notes": "",
        "created_at": state.get("created_at") or now_iso(),
        "webhook_dispatched": False,
        "reviewer_flags": " | ".join(flags),
        "requires_human": True,
    }
    save_ticket({**state, **update})
    return update


# =====================================================================
# Graph assembly
# =====================================================================
def build_graph():
    g = StateGraph(TicketState)
    g.add_node("enquiry_node", enquiry_node)
    g.add_node("a2a_specialist_node", a2a_specialist_node)
    g.add_node("critic_node", critic_node)
    g.add_node("human_approval_node", human_approval_node)
    g.add_node("human_escalation_node", human_escalation_node)

    g.set_entry_point("enquiry_node")
    g.add_edge("enquiry_node", "a2a_specialist_node")
    g.add_edge("a2a_specialist_node", "critic_node")
    g.add_conditional_edges(
        "critic_node",
        route_after_critic,
        {
            "human_approval_node": "human_approval_node",
            "human_escalation_node": "human_escalation_node",
        },
    )
    g.add_edge("human_approval_node", END)
    g.add_edge("human_escalation_node", END)
    return g.compile()


graph = build_graph()


# =====================================================================
# FastAPI
# =====================================================================
app = FastAPI(title="Campus Helpdesk Orchestrator")
review_lock = asyncio.Lock()


class EnquiryIn(BaseModel):
    student_email: str
    query: str = Field(min_length=3)

    @field_validator("student_email")
    @classmethod
    def valid_email(cls, v: str) -> str:
        v = v.strip()
        if not EMAIL_RE.match(v):
            raise ValueError("invalid email address")
        return v


class QueryIn(BaseModel):
    name: str = Field(min_length=1)
    student_email: str
    question: str = Field(min_length=3)

    @field_validator("student_email")
    @classmethod
    def valid_email(cls, v: str) -> str:
        v = v.strip()
        if not EMAIL_RE.match(v):
            raise ValueError("invalid email address")
        return v


class ReviewIn(BaseModel):
    action: Literal["approve", "reject"]
    edited_response: Optional[str] = None
    staff_notes: Optional[str] = None


@app.get("/", response_class=HTMLResponse)
def campus_helpdesk_frontend() -> HTMLResponse:
    index_path = Path(__file__).with_name("static").joinpath("index.html")
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend not found")
    return HTMLResponse(index_path.read_text(encoding="utf-8"))


async def run_query(student_name: str, student_email: str, query: str) -> dict:
    initial: TicketState = {
        "ticket_id": f"TCK-{uuid.uuid4().hex[:8].upper()}",
        "student_name": student_name.strip(),
        "student_email": student_email,
        "query": query.strip(),
        "domains": [],
        "specialist_report": "",
        "draft_response": "",
        "retrieved_chunks": [],
        "citations": [],
        "has_conflict": False,
        "missing_evidence": False,
        "critic_verdict": "MISSING_EVIDENCE",
        "critic_confidence": 0.0,
        "audit_notes": "",
        "escalate_to_human": True,
        "agent_trace": [],
        "status": "PENDING_APPROVAL",
        "staff_notes": "",
    }
    try:
        # Graph nodes are blocking (CrewAI / sync HTTP); keep the event loop free.
        await asyncio.to_thread(graph.invoke, initial)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Workflow failed: {e}")

    ticket = get_ticket(initial["ticket_id"])
    if ticket is None:
        raise HTTPException(status_code=500, detail="Ticket was not persisted")
    return ticket


@app.post("/enquiry")
async def create_enquiry(body: EnquiryIn) -> dict:
    return await run_query("", body.student_email, body.query)


@app.post("/api/query")
async def api_query(body: QueryIn) -> dict:
    return await run_query(body.name, body.student_email, body.question)


@app.get("/tickets")
def get_tickets(
    status: Optional[Literal["PENDING_APPROVAL", "APPROVED", "REJECTED"]] = Query(default=None),
) -> dict:
    tickets = list_tickets(status)
    return {"count": len(tickets), "tickets": tickets}


@app.get("/api/tickets")
def api_get_tickets(
    status: Optional[Literal["PENDING_APPROVAL", "APPROVED", "REJECTED"]] = Query(default=None),
) -> dict:
    return get_tickets(status)


@app.get("/tickets/{ticket_id}")
def get_single_ticket(ticket_id: str) -> dict:
    ticket = get_ticket(ticket_id)
    if not ticket:
        raise HTTPException(status_code=404, detail="Ticket not found")
    return ticket


@app.post("/tickets/{ticket_id}/review")
async def review_ticket(ticket_id: str, body: ReviewIn) -> dict:
    async with review_lock:
        ticket = get_ticket(ticket_id)
        if not ticket:
            raise HTTPException(status_code=404, detail="Ticket not found")
        if ticket.get("status") != "PENDING_APPROVAL":
            raise HTTPException(
                status_code=409, detail=f"Ticket already {ticket.get('status')}"
            )

        approved = body.action == "approve"
        edited = (body.edited_response or "").strip()
        final_response = (edited or ticket.get("draft_response", "")) if approved else ""
        if approved and not final_response:
            raise HTTPException(status_code=422, detail="No response text to send")

        updated = {
            **ticket,
            "status": "APPROVED" if approved else "REJECTED",
            "staff_notes": (body.staff_notes or "").strip(),
            "final_response": final_response,
            "edited_by_staff": bool(approved and edited and edited != ticket.get("draft_response")),
            "reviewed_at": now_iso(),
        }

        payload = {
            "ticket_id": ticket_id,
            "student_email": updated["student_email"],
            "query": updated["query"],
            "status": updated["status"],
            "send_email": approved,
            "final_response": final_response,
            "citations": updated.get("citations", []),
            "has_conflict": updated.get("has_conflict", False),
            "missing_evidence": updated.get("missing_evidence", False),
            "edited_by_staff": updated["edited_by_staff"],
            "staff_notes": updated["staff_notes"],
            "reviewed_at": updated["reviewed_at"],
        }

        dispatched = False
        if N8N_APPROVAL_WEBHOOK_URL:
            try:
                async with httpx.AsyncClient(timeout=30.0) as client:
                    resp = await client.post(N8N_APPROVAL_WEBHOOK_URL, json=payload)
                    resp.raise_for_status()
                dispatched = True
            except httpx.HTTPError as e:
                # Leave ticket PENDING so staff can safely retry.
                raise HTTPException(status_code=502, detail=f"n8n webhook failed: {e}")

        updated["webhook_dispatched"] = dispatched
        save_ticket(updated)

    return {
        "ticket": updated,
        "webhook_dispatched": dispatched,
        "warning": None if dispatched else "N8N_APPROVAL_WEBHOOK_URL not set; nothing was sent.",
    }


@app.post("/api/tickets/{ticket_id}/review")
async def api_review_ticket(ticket_id: str, body: ReviewIn) -> dict:
    return await review_ticket(ticket_id, body)


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)