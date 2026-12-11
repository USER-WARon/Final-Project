"""specialist_a2a_server.py - Policy Specialist agent (A2A JSON-RPC 2.0) on port 8001."""
import json
import os
import re
import uuid
from datetime import datetime, timezone
from urllib.parse import urlparse

import uvicorn
from crewai import LLM, Agent, Crew, Process, Task
from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, ValidationError

from rag_engine import format_citation, format_passage, retrieve_policies

load_dotenv()

SPECIALIST_URL = os.getenv("SPECIALIST_A2A_URL", "http://localhost:8001")
SKILL_ID = "query_college_policies"

DOMAIN_FILES = {
    "attendance": "attendance_rules.pdf",
    "exam": "exam_guidelines.pdf",
    "exams": "exam_guidelines.pdf",
    "fees": "fee_structure.pdf",
    "fee": "fee_structure.pdf",
    "library": "library_rules.pdf",
}
ALL_FILES = sorted(set(DOMAIN_FILES.values()))

# JSON-RPC error codes
PARSE_ERROR, INVALID_REQUEST, METHOD_NOT_FOUND = -32700, -32600, -32601
INVALID_PARAMS, INTERNAL_ERROR = -32602, -32000

app = FastAPI(title="Policy Specialist A2A Server")


# ---------- A2A Agent Card ----------
@app.get("/.well-known/agent.json")
def agent_card() -> dict:
    return {
        "name": "Policy Specialist",
        "description": (
            "Answers college policy questions (attendance, exams, fees, library) "
            "grounded in official documents, with exact citations, and flags "
            "conflicting rules or missing evidence."
        ),
        "url": f"{SPECIALIST_URL}/a2a",
        "version": "1.0.0",
        "provider": {"organization": "Campus Helpdesk"},
        "capabilities": {
            "streaming": False,
            "pushNotifications": False,
            "stateTransitionHistory": False,
        },
        "defaultInputModes": ["text/plain", "application/json"],
        "defaultOutputModes": ["text/plain", "application/json"],
        "skills": [
            {
                "id": SKILL_ID,
                "name": "Query College Policies",
                "description": (
                    "Retrieve and synthesize college policy rules for a student "
                    "query across selected domains, returning cited analysis, "
                    "conflict detection and missing-evidence detection."
                ),
                "tags": ["policy", "attendance", "exams", "fees", "library", "rag"],
                "examples": [
                    "Can I sit the exam with 70% attendance and a medical certificate?",
                    "What is the late fee if I pay tuition two weeks late?",
                ],
                "inputModes": ["text/plain", "application/json"],
                "outputModes": ["application/json"],
            }
        ],
    }


# ---------- Request models ----------
class PolicyQuery(BaseModel):
    query: str = Field(min_length=1)
    domains: list[str] = Field(default_factory=list)


class SpecialistOutput(BaseModel):
    analysis: str
    draft_response: str = ""
    conflicts_detected: bool
    missing_evidence: bool


# ---------- Helpers ----------
class RpcError(Exception):
    def __init__(self, code: int, message: str, data=None):
        self.code, self.message, self.data = code, message, data


def rpc_error(req_id, code: int, message: str, data=None) -> JSONResponse:
    err = {"code": code, "message": message}
    if data is not None:
        err["data"] = data
    return JSONResponse({"jsonrpc": "2.0", "id": req_id, "error": err})


def extract_query(params: dict) -> PolicyQuery:
    """Pull query + domains from the A2A message parts."""
    message = params.get("message")
    if not isinstance(message, dict) or not isinstance(message.get("parts"), list):
        raise RpcError(INVALID_PARAMS, "params.message.parts is required")

    text_chunks: list[str] = []
    data_payload: dict = {}
    for part in message["parts"]:
        if not isinstance(part, dict):
            continue
        kind = part.get("type") or part.get("kind")
        if kind == "text" and isinstance(part.get("text"), str):
            text_chunks.append(part["text"])
        elif kind == "data" and isinstance(part.get("data"), dict):
            data_payload.update(part["data"])

    raw = {
        "query": data_payload.get("query") or " ".join(text_chunks).strip(),
        "domains": data_payload.get("domains") or [],
    }
    try:
        pq = PolicyQuery(**raw)
    except ValidationError as e:
        raise RpcError(INVALID_PARAMS, "Invalid query payload", e.errors(include_url=False))

    unknown = [d for d in pq.domains if d.lower() not in DOMAIN_FILES]
    if unknown:
        raise RpcError(
            INVALID_PARAMS,
            f"Unknown domains: {unknown}. Valid: {sorted(set(DOMAIN_FILES))}",
        )
    return pq


def gather_evidence(pq: PolicyQuery) -> list[dict]:
    allowed = (
        {DOMAIN_FILES[d.lower()] for d in pq.domains} if pq.domains else set(ALL_FILES)
    )
    hits = retrieve_policies(pq.query, top_k=len(ALL_FILES) * 4)
    return [h for h in hits if h["source"] in allowed][:6]


def cite(h: dict) -> str:
    return format_citation(h)


def build_llm() -> LLM:
    return LLM(
        model=os.getenv("LLM_MODEL", "openai/gpt-4o-mini"),
        api_key=os.getenv("LLM_API_KEY"),
        temperature=0.0,
    )


def run_specialist(query: str, evidence: list[dict]) -> SpecialistOutput:
    context = "\n\n".join(format_passage(h) for h in evidence)

    agent = Agent(
        role="Policy Specialist",
        goal="Give accurate, fully cited answers to college policy questions.",
        backstory=(
            "You are a meticulous college policy analyst. You only use the "
            "provided policy excerpts, never invent rules, and always surface "
            "contradictions between documents."
        ),
        llm=build_llm(),
        allow_delegation=False,
        verbose=False,
    )

    task = Task(
        description=(
            f"Student query: {query}\n\n"
            f"Policy excerpts (each begins with its citation tag):\n{context}\n\n"
            "Instructions:\n"
            "1. Answer ONLY from the excerpts above.\n"
            "2. After every factual claim, add the exact citation tag copied "
            "verbatim from the excerpts, e.g. "
            "[attendance_rules.pdf, Page 1, Section 1: Minimum Attendance].\n"
            "3. If two excerpts give contradictory rules for the same situation, "
            "state both with their citations, say they conflict, and set "
            "conflicts_detected=true.\n"
            "4. If the excerpts are empty, incomplete, or contradictory, do not "
            "invent facts. State the exact limitation and set missing_evidence=true.\n"
            "5. Respond with ONLY a JSON object, no markdown fences:\n"
            '{"draft_response": "<string>", "conflicts_detected": <bool>, '
            '"missing_evidence": <bool>}'
        ),
        expected_output="A single JSON object with draft_response, conflicts_detected, missing_evidence.",
        agent=agent,
    )

    result = Crew(
        agents=[agent], tasks=[task], process=Process.sequential, verbose=False
    ).kickoff()
    return parse_output(str(getattr(result, "raw", result)))


def parse_output(raw: str) -> SpecialistOutput:
    cleaned = re.sub(r"```(?:json)?", "", raw).strip()
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(cleaned[start : end + 1])
            if "draft_response" in parsed and "analysis" not in parsed:
                parsed["analysis"] = parsed["draft_response"]
            elif "analysis" in parsed and "draft_response" not in parsed:
                parsed["draft_response"] = parsed["analysis"]
            return SpecialistOutput(**parsed)
        except (json.JSONDecodeError, ValidationError):
            pass
    # Fallback: unstructured output; be conservative about evidence
    return SpecialistOutput(
        analysis=cleaned or "No analysis produced.",
        draft_response=cleaned or "No analysis produced.",
        conflicts_detected=False,
        missing_evidence=True,
    )


def build_task_response(
    req_id,
    task_id: str,
    session_id: str,
    out: SpecialistOutput,
    citations: list[str],
    evidence: list[dict],
) -> dict:
    draft = out.draft_response or out.analysis
    data = {
        "analysis": draft,
        "draft_response": draft,
        "retrieved_chunks": evidence,
        "conflicts_detected": out.conflicts_detected,
        "missing_evidence": out.missing_evidence,
        "citations": citations,
    }
    parts = [
        {"type": "text", "text": draft},
        {"type": "data", "data": data},
    ]
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "result": {
            "id": task_id,
            "sessionId": session_id,
            "status": {
                "state": "completed",
                "message": {"role": "agent", "parts": parts},
                "timestamp": datetime.now(timezone.utc).isoformat(),
            },
            "artifacts": [
                {"name": "policy_analysis", "index": 0, "parts": parts}
            ],
            "metadata": {"skill": SKILL_ID},
        },
    }


# ---------- JSON-RPC endpoint ----------
@app.post("/a2a")
async def a2a_endpoint(request: Request) -> JSONResponse:
    try:
        body = await request.json()
    except Exception:
        return rpc_error(None, PARSE_ERROR, "Parse error: invalid JSON")

    if not isinstance(body, dict):
        return rpc_error(None, INVALID_REQUEST, "Request must be a JSON object")

    req_id = body.get("id")
    if body.get("jsonrpc") != "2.0" or not isinstance(body.get("method"), str):
        return rpc_error(req_id, INVALID_REQUEST, "Invalid JSON-RPC 2.0 request")
    if body["method"] != "tasks/send":
        return rpc_error(req_id, METHOD_NOT_FOUND, f"Method not found: {body['method']}")

    params = body.get("params")
    if not isinstance(params, dict):
        return rpc_error(req_id, INVALID_PARAMS, "params must be an object")

    try:
        pq = extract_query(params)
    except RpcError as e:
        return rpc_error(req_id, e.code, e.message, e.data)

    task_id = str(params.get("id") or uuid.uuid4())
    session_id = str(params.get("sessionId") or uuid.uuid4())

    try:
        evidence = gather_evidence(pq)
        if not evidence:
            out = SpecialistOutput(
                analysis="No relevant policy text was found for this query in the selected documents.",
                draft_response="No relevant policy text was found for this query in the selected documents.",
                conflicts_detected=False,
                missing_evidence=True,
            )
            return JSONResponse(
                build_task_response(req_id, task_id, session_id, out, [], [])
            )

        out = await run_in_threadpool_safe(run_specialist, pq.query, evidence)

        allowed_tags = {cite(h) for h in evidence}
        used = [t for t in sorted(allowed_tags) if t in (out.draft_response or out.analysis)]
        if not used:  # model failed to cite: never present uncited analysis as grounded
            out.missing_evidence = True
            citation_text = "; ".join(sorted(allowed_tags))
            out.draft_response += (
                "\n\n[Warning: no verifiable inline citations were produced; "
                f"treat as unverified.] Cited sources: {citation_text}"
            )
            out.analysis = out.draft_response
            used = sorted(allowed_tags)
        return JSONResponse(
            build_task_response(req_id, task_id, session_id, out, used, evidence)
        )
    except Exception as e:  # noqa: BLE001
        return rpc_error(req_id, INTERNAL_ERROR, "Internal error", str(e))


async def run_in_threadpool_safe(fn, *args):
    """CrewAI kickoff is blocking; keep the event loop free."""
    from starlette.concurrency import run_in_threadpool

    return await run_in_threadpool(fn, *args)


if __name__ == "__main__":
    parsed = urlparse(SPECIALIST_URL)
    uvicorn.run(app, host="0.0.0.0", port=parsed.port or 8001)