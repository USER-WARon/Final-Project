# Campus Helpdesk Assistant

A multi-agent helpdesk that answers student policy questions from official college documents, flags conflicting rules, and **never emails a student until staff approve the reply**.

## Problem Statement

Students ask about attendance, exams, fees and the library. Answers live in separate circulars that sometimes **contradict each other** (e.g. the attendance rules allow condonation for 65%-74% with a medical certificate, while the exam guidelines allow no medical exceptions). A wrong auto-reply can cost a student an exam. This system retrieves the exact rules, cites them, detects conflicts or missing evidence, and routes every draft through a human before dispatch.

## Agent Roles

| Agent | Where | Responsibility |
|---|---|---|
| **Agent 1 - Orchestrator** | `main_orchestrator.py` | Creates the ticket, logs the trace, classifies domains, and routes Agent 2/3 results. |
| **Policy Specialist** | `specialist_a2a_server.py` (CrewAI, A2A server) | Retrieves policy chunks via FAISS and writes a grounded draft with exact page/section citations. |
| **Agent 3 - Grounding Critic** | `critic_agent.py` (FastAPI, :8002) | Audits every claim and citation, returning `SUPPORTED`, `CONTRADICTORY`, or `MISSING_EVIDENCE`. |

## Architecture

```
 Student / Form
      |
      v
+-----------+  POST /campus-helpdesk   +---------------------------------------+
|           | -----------------------> |  Orchestrator (FastAPI :8000)         |
|    n8n    |                          |  LangGraph:                           |
|  (:5678)  | <----------------------- |  enquiry -> a2a_specialist -> reviewer|
|           |   ticket (PENDING)       |          -> human_approval            |
|           |                          |  (CrewAI: Enquiry + Reviewer agents)  |
|           |                          +-------------------+-------------------+
|           |                                              | A2A JSON-RPC
|           |                                              | tasks/send
|           |                                              v
|           |                          +---------------------------------------+
|           |                          |  Policy Specialist (FastAPI :8001)    |
|           |                          |  CrewAI agent + /.well-known/agent.json|
|           |                          +-------------------+-------------------+
|           |                                              |
|           |                                              v
|           |                          +---------------------------------------+
|           |                          |  rag_engine.py: FAISS + embeddings    |
|           |                          |  over sample_docs/*.pdf               |
|           |                          +---------------------------------------+
|           |
|           |  POST /campus-approved   Staff -> POST /tickets/{id}/review
|           | <----------------------- (approve | reject, optional edits)
+-----+-----+
      |  APPROVED -> Gmail -> student ; always log outcome
      v
   Student inbox
```

## Project Structure

```
campus-helpdesk/
├── .env.example
├── requirements.txt
├── generate_docs.py
├── rag_engine.py
├── specialist_a2a_server.py
├── main_orchestrator.py
├── static/index.html
├── n8n_workflow.json
├── sample_docs/        # generated
└── tickets.json        # generated at runtime
```

## Setup

Requires Python 3.10-3.12 and n8n (local or Docker).

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
```

Edit `.env`:

```
LLM_API_KEY=<your key>
LLM_MODEL=groq/openai/gpt-oss-20b      # or openai/gpt-4o-mini
EMBEDDING_PROVIDER=huggingface              # or openai (then set OPENAI_API_KEY)
SPECIALIST_A2A_URL=http://localhost:8001
CRITIC_A2A_URL=http://localhost:8002
N8N_APPROVAL_WEBHOOK_URL=http://localhost:5678/webhook/campus-approved
FAISS_INDEX_DIR=faiss_index
```

## Run

From the project root, launch all three agents with one command:

```bash
# Generate the sample policy PDFs (once)
python generate_docs.py

# Re-index PDFs with filename/page/section metadata
python rag_engine.py --reindex

# Start ports 8000, 8001, and 8002
python run_agents.py
```

To re-index and start in one command, use `python run_agents.py --reindex`.
The single-page frontend is available at `http://localhost:8000/`.
Check the specialist: `curl http://localhost:8001/.well-known/agent.json`

### Import the n8n workflow

1. In n8n: **Workflows -> Import from File -> `n8n_workflow.json`**.
2. Open **Send Approved Email** and attach a Gmail OAuth2 credential (or swap in an SMTP node).
3. **Activate** the workflow. Production URLs are then:
   - `POST http://localhost:5678/webhook/campus-helpdesk`
   - `POST http://localhost:5678/webhook/campus-approved`
   (While testing in the editor, use `/webhook-test/...` instead; `N8N_APPROVAL_WEBHOOK_URL` must match whichever you use.)

Notes:
- If n8n runs in **Docker**, change `http://localhost:8000/enquiry` in the *Call Orchestrator* node to `http://host.docker.internal:8000/enquiry`, and set `N8N_APPROVAL_WEBHOOK_URL` to a URL the orchestrator can reach.
- Log files are written by the *Write File* nodes to `/home/node/.n8n-files/` (Docker default). For a local install, change the paths to your `~/.n8n-files/` directory; n8n restricts file access to that folder by default.

## Test Queries

**1. Normal query (library):**

```bash
curl -X POST http://localhost:5678/webhook/campus-helpdesk \
  -H "Content-Type: application/json" \
  -d '{"student_email":"student@example.com","query":"How many books can I borrow, and what is the fine if I return one 3 days late?"}'
```

Expected: domains = `library`, `has_conflict: false`, draft cites `library_rules.pdf` (max 4 books / 14 days, INR 5/day, so INR 15).

**2. Conflicting query (triggers escalation):**

```bash
curl -X POST http://localhost:5678/webhook/campus-helpdesk \
  -H "Content-Type: application/json" \
  -d '{"student_email":"student@example.com","query":"I have 70% attendance and a Dean-approved medical certificate. Can I write the semester exam?"}'
```

Expected: domains = `attendance`, `exam`; `has_conflict: true`; the draft cites both `attendance_rules.pdf` (condonation for 65%-74%) and `exam_guidelines.pdf` (no medical exceptions), does not pick a winner, and `reviewer_flags` highlights the contradiction for staff.

### Staff review

```bash
curl http://localhost:8000/tickets?status=PENDING_APPROVAL

curl -X POST http://localhost:8000/tickets/TCK-XXXXXXXX/review \
  -H "Content-Type: application/json" \
  -d '{"action":"approve","edited_response":"<optional edited reply>","staff_notes":"Confirmed with Dean."}'
```

`approve` triggers the `/campus-approved` webhook, so n8n emails the student and logs the outcome. `reject` logs only and sends nothing. If the webhook call fails, the ticket stays `PENDING_APPROVAL` so staff can retry.

## API Summary

| Endpoint | Purpose |
|---|---|
| `POST /api/query` | Run the three-agent pipeline; returns the ticket |
| `GET /api/tickets[?status=]` | List tickets with agent traces, evidence, and drafts |
| `POST /api/tickets/{id}/review` | Staff approve/reject (+ edit), dispatches to n8n |
| `POST /enquiry` | Legacy orchestrator endpoint |
| `GET /tickets[?status=]` | Legacy ticket-list endpoint |

## Notes

- The sample documents intentionally contain an attendance/exam rule conflict to demonstrate escalation.
- Tickets are stored in `tickets.json`; set `TICKETS_DB_PATH` in `.env` to override.
- LLM output is validated for citations: uncited analysis is marked as missing evidence rather than presented as grounded.