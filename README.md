
# Self-Evaluating Multi-Agent Research Assistant

A serverless, self-evaluating research microservice built with **Python**, **FastAPI**, **Pydantic**, and **Gemini (`gemini-3.8-flash`)** on **Vertex AI**, deployed on **Google Cloud Run** (`europe-west1`) using **Application Default Credentials (ADC)**—with zero hardcoded API keys.

**Live Demo:** https://research-agent-209161055461.europe-west1.run.app

---

## How It Works

Instead of relying on a single LLM prompt, every request runs through a 4-stage pipeline with exponential backoff retries (`503`/`429`) and strict Pydantic schemas:

```text
User / Client API
       │
       ▼
  POST /research
       │
       ├── 1. Plan        ──► Breaks topic into 2–4 sub-questions (ResearchPlan JSON)
       ├── 2. Research    ──► Runs sub-questions in parallel (asyncio.gather + Google Search grounding)
       ├── 3. Synthesize  ──► Drafts an executive brief strictly from gathered findings
       └── 4. Evaluate    ──► LLM-as-a-Judge scores groundedness & completeness (EvalScorecard)
       │
       ▼
  JSON Response / Web UI (Brief + Sources + Scorecard + Telemetry + Download .md)
```

---

## Key Features

- **Zero API Keys (ADC):** Authenticates natively via Cloud Shell locally and Cloud Run's runtime service account in production.
- **Grounded Research:** Enables `GoogleSearch()` grounding in `_research_subquestion` and extracts source URIs from `grounding_metadata`.
- **Automated Quality Gate:** Returns `groundedness_score`, `completeness_score`, `passed`, and `notes` so downstream apps can flag low-confidence outputs for human review.
- **Built-In Telemetry:** Tracks stage-by-stage latency (`stage_ms`), total duration (`total_ms`), and input/output token usage on every run.
- **Interactive Web UI:** Includes one-click sample topics, rendered Markdown, clickable sources, and a **Download `.md`** export button.

---

## Project Structure

```text
research-agent-app/
├── app/
│   ├── main.py            # FastAPI app, 4-stage Gemini pipeline, and Web UI
│   └── schemas.py         # Pydantic request/response and scorecard models
├── sample-project/
│   ├── decision_bot.py    # Reference consumer CLI with quality-gate routing
│   └── requirements.txt
├── Dockerfile             # Cloud Run container (Python 3.12 + Uvicorn)
└── requirements.txt
```

---

## API Endpoints

- `GET /` — Interactive web interface with Markdown brief export.
- `GET /health` — Service health, active model, GCP project, and region.
- `POST /research` — Runs the 4-stage pipeline for `{"topic": "..."}` and returns `plan`, `findings` (with `sources`), `executive_brief`, `eval_scorecard`, and `telemetry`.

---

## Running Locally & Deploying to Cloud Run

### Local (Cloud Shell / ADC)
```bash
pip install -r requirements.txt
export GOOGLE_CLOUD_PROJECT=YOUR_PROJECT_ID
export GOOGLE_CLOUD_LOCATION=global
export GEMINI_MODEL=gemini-3.8-flash
python3 -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

### Deploy to Cloud Run
```bash
gcloud run deploy research-agent \
  --source . \
  --region europe-west1 \
  --project self-evaluating-assistant \
  --allow-unauthenticated \
  --set-env-vars "GOOGLE_CLOUD_PROJECT=YOUR_PROJECT_ID,GOOGLE_CLOUD_LOCATION=global,GEMINI_MODEL=gemini-3.8-flash"
```

---

## Production Integration (`sample-project/`)

`sample-project/decision_bot.py` demonstrates how an internal service or CI workflow consumes `POST /research`:
- Uses a 120s HTTP timeout and checks `eval_scorecard.passed` to route outputs to `approved_briefs/` or `needs_review/`.
- In production, lock down Cloud Run with `--no-allow-unauthenticated` + IAM invoker roles, and swap or pair `GoogleSearch()` with **Vertex AI Search** or internal RAG over company docs.
- For Slack integration, pair a `/research` slash command with an immediate `< 3s` acknowledgment and post the finished brief back to Slack's `response_url`.
