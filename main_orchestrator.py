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
from langgraph.graph import END, StateGraph
from pydantic import BaseModel, Field, field_validator

load_dotenv()

SPECIALIST_A2A_URL = os.getenv("SPECIALIST_A2A_URL", "http://localhost:8001").rstrip("/")
N8N_APPROVAL_WEBHOOK_URL = os.getenv("N8N_APPROVAL_WEBHOOK_URL", "").strip()
TICKETS_DB_PATH = Path(os.getenv("TICKETS_DB_PATH", "tickets_db.json"))
VALID_DOMAINS = ["attendance", "exam", "fees", "library"]

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


# =====================================================================
# Shared graph state
# =====================================================================
class TicketState(TypedDict, total=False):
    ticket_id: str
    student_email: str
    query: str
    category: str  # "policy" | "out_of_scope"
    domains: list[str]
    specialist_report: str
    citations: list[str]
    has_conflict: bool
    missing_evidence: bool
    reviewer_flags: str
    requires_human: bool
    draft_response: str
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
    return {"category": category, "domains": domains}


def route_after_enquiry(state: TicketState) -> str:
    """LangGraph routing: skip the specialist for out-of-scope questions."""
    return "reviewer_node" if state.get("category") == "out_of_scope" else "a2a_specialist_node"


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
        "has_conflict": False,
        "missing_evidence": True,
    }
    try:
        with httpx.Client(timeout=120.0) as client:
            resp = client.post(f"{SPECIALIST_A2A_URL}/a2a", json=payload)
            resp.raise_for_status()
            body = resp.json()
    except (httpx.HTTPError, ValueError) as e:
        return {**failure, "specialist_report": f"Specialist agent unavailable: {e}"}

    if "error" in body:
        msg = body["error"].get("message", "unknown error")
        return {**failure, "specialist_report": f"Specialist agent error: {msg}"}

    result = body.get("result", {})
    parts = result.get("status", {}).get("message", {}).get("parts", [])
    data = next((p.get("data") for p in parts if p.get("type") == "data"), None)
    if not isinstance(data, dict):
        return {**failure, "specialist_report": "Specialist returned an unreadable response."}

    return {
        "specialist_report": data.get("analysis", ""),
        "citations": data.get("citations", []),
        "has_conflict": bool(data.get("conflicts_detected", False)),
        "missing_evidence": bool(data.get("missing_evidence", False)),
    }


def reviewer_node(state: TicketState) -> TicketState:
    out_of_scope = state.get("category") == "out_of_scope"
    has_conflict = state.get("has_conflict", False)
    missing = state.get("missing_evidence", False) or out_of_scope

    agent = Agent(
        role="Response Reviewer Agent",
        goal="Draft clear, accurate, cited replies to students and flag policy contradictions for staff.",
        backstory=(
            "You are a careful college administrator. You never invent rules, you "
            "keep citations exactly as given, and you are transparent when circulars "
            "contradict each other or evidence is missing."
        ),
        llm=build_llm(),
        allow_delegation=False,
        verbose=False,
    )
    raw = run_single_agent(
        agent,
        description=(
            f"Student query: {state['query']}\n"
            f"Out of scope for policy documents: {out_of_scope}\n"
            f"Specialist analysis:\n{state.get('specialist_report') or '(none)'}\n"
            f"Citations: {state.get('citations', [])}\n"
            f"Conflicting rules detected: {has_conflict}\n"
            f"Missing evidence: {missing}\n\n"
            "Write a polite, concise email reply to the student.\n"
            "- Keep every citation tag exactly as provided, e.g. [file.pdf, p.1, Section 1: ...].\n"
            "- If rules conflict, explain both rules with their citations and tell the "
            "student that college staff will confirm which applies. Do NOT pick a winner.\n"
            "- If evidence is missing or the query is out of scope, say so plainly and "
            "that staff will follow up. Do not guess.\n"
            "Also write a short internal note for staff listing contradictions or gaps "
            "(empty string if none).\n"
            'Respond with ONLY JSON: {"draft_response": "<string>", "staff_flags": "<string>"}'
        ),
        expected_output="A single JSON object with draft_response and staff_flags.",
    )
    parsed = extract_json(raw)
    if parsed and parsed.get("draft_response"):
        draft = str(parsed["draft_response"]).strip()
        flags = str(parsed.get("staff_flags", "")).strip()
    else:
        draft, flags = raw.strip(), "Reviewer output was unstructured; check carefully."

    citations = state.get("citations", [])
    if citations and not any(c in draft for c in citations):
        draft += "\n\nSources: " + "; ".join(citations)

    auto_flags = []
    if has_conflict:
        auto_flags.append("CONFLICTING RULES across documents")
    if missing:
        auto_flags.append("MISSING EVIDENCE / out of scope")
    reviewer_flags = " | ".join(filter(None, [*auto_flags, flags]))

    return {
        "draft_response": draft,
        "reviewer_flags": reviewer_flags,
        # Staff approval is always required before any email is dispatched.
        "requires_human": True,
    }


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


# =====================================================================
# Graph assembly
# =====================================================================
def build_graph():
    g = StateGraph(TicketState)
    g.add_node("enquiry_node", enquiry_node)
    g.add_node("a2a_specialist_node", a2a_specialist_node)
    g.add_node("reviewer_node", reviewer_node)
    g.add_node("human_approval_node", human_approval_node)

    g.set_entry_point("enquiry_node")
    g.add_conditional_edges(
        "enquiry_node",
        route_after_enquiry,
        {"a2a_specialist_node": "a2a_specialist_node", "reviewer_node": "reviewer_node"},
    )
    g.add_edge("a2a_specialist_node", "reviewer_node")
    g.add_edge("reviewer_node", "human_approval_node")
    g.add_edge("human_approval_node", END)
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


class ReviewIn(BaseModel):
    action: Literal["approve", "reject"]
    edited_response: Optional[str] = None
    staff_notes: Optional[str] = None


@app.post("/enquiry")
async def create_enquiry(body: EnquiryIn) -> dict:
    initial: TicketState = {
        "ticket_id": f"TCK-{uuid.uuid4().hex[:8].upper()}",
        "student_email": body.student_email,
        "query": body.query.strip(),
        "domains": [],
        "specialist_report": "",
        "citations": [],
        "has_conflict": False,
        "missing_evidence": False,
        "draft_response": "",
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


@app.get("/tickets")
def get_tickets(
    status: Optional[Literal["PENDING_APPROVAL", "APPROVED", "REJECTED"]] = Query(default=None),
) -> dict:
    tickets = list_tickets(status)
    return {"count": len(tickets), "tickets": tickets}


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


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)