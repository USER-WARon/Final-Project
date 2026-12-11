"""Grounding and citation critic FastAPI service on port 8002."""
import json
import os
import re
from urllib.parse import urlparse

import uvicorn
from crewai import LLM, Agent, Crew, Process, Task
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, ValidationError
from typing import Literal

from rag_engine import format_passage

load_dotenv()

CRITIC_URL = os.getenv("CRITIC_A2A_URL", "http://localhost:8002")
app = FastAPI(title="Grounding & Citation Critic")


class CriticRequest(BaseModel):
    query: str = Field(min_length=1)
    retrieved_chunks: list[dict]
    draft_response: str = Field(min_length=1)


class CriticResponse(BaseModel):
    verdict: Literal["SUPPORTED", "CONTRADICTORY", "MISSING_EVIDENCE"]
    audit_notes: str


def build_llm() -> LLM:
    return LLM(
        model=os.getenv("LLM_MODEL", "openai/gpt-4o-mini"),
        api_key=os.getenv("LLM_API_KEY"),
        temperature=0.0,
    )


def parse_critic_output(raw: str) -> CriticResponse:
    cleaned = re.sub(r"```(?:json)?", "", raw).strip()
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(cleaned[start : end + 1])
            verdict = parsed.get("verdict")
            if verdict not in {"SUPPORTED", "CONTRADICTORY", "MISSING_EVIDENCE"}:
                raise ValueError("invalid verdict")
            return CriticResponse(
                verdict=verdict,
                audit_notes=str(parsed.get("audit_notes", "")).strip(),
            )
        except (json.JSONDecodeError, TypeError, ValueError, ValidationError):
            pass

    return CriticResponse(
        verdict="MISSING_EVIDENCE",
        audit_notes="The critic could not produce a valid structured audit.",
    )


def audit_draft(request: CriticRequest) -> CriticResponse:
    evidence = "\n\n".join(format_passage(chunk) for chunk in request.retrieved_chunks)
    if not request.retrieved_chunks:
        return CriticResponse(
            verdict="MISSING_EVIDENCE",
            audit_notes="No retrieved passages were supplied, so every draft claim is unsupported.",
        )

    agent = Agent(
        role="Grounding & Citation Critic",
        goal="Audit every claim in a draft against retrieved policy passages.",
        backstory=(
            "You are a strict evidence auditor. You never assume facts that are "
            "absent from the passages and you require exact page/section citations."
        ),
        llm=build_llm(),
        allow_delegation=False,
        verbose=False,
    )
    task = Task(
        description=(
            f"Student query: {request.query}\n\n"
            f"Retrieved passages:\n{evidence}\n\n"
            f"Draft response:\n{request.draft_response}\n\n"
            "Audit rules:\n"
            "1. Every factual claim must be directly supported by a retrieved passage.\n"
            "2. Every claim must carry a valid exact citation in this format: "
            "[<filename>, Page <page>, Section <section>].\n"
            "3. If evidence contradicts itself for the query, return CONTRADICTORY.\n"
            "4. If evidence is empty, incomplete, or a claim is unsupported/mis-cited, "
            "return MISSING_EVIDENCE.\n"
            "5. Return SUPPORTED only when every claim is directly supported and cited.\n"
            "Respond with ONLY a JSON object:\n"
            '{"verdict":"SUPPORTED|CONTRADICTORY|MISSING_EVIDENCE",'
            '"audit_notes":"..."}'
        ),
        expected_output="A single structured JSON audit object.",
        agent=agent,
    )
    result = Crew(
        agents=[agent], tasks=[task], process=Process.sequential, verbose=False
    ).kickoff()
    return parse_critic_output(str(getattr(result, "raw", result)))


@app.post("/audit", response_model=CriticResponse)
async def audit(request: CriticRequest) -> CriticResponse:
    try:
        from starlette.concurrency import run_in_threadpool

        return await run_in_threadpool(audit_draft, request)
    except (RuntimeError, ValueError, ValidationError) as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Critic audit failed: {exc}",
        ) from exc


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "service": "critic"}


if __name__ == "__main__":
    parsed = urlparse(CRITIC_URL)
    uvicorn.run(app, host="0.0.0.0", port=parsed.port or 8002)
