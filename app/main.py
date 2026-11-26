import asyncio
import json
import os
import time
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from google import genai
from google.genai import types

from app.schemas import (
    EvalScorecard,
    Finding,
    ResearchPlan,
    ResearchRequest,
    ResearchResponse,
)

app = FastAPI(title="Self-Evaluating Research Assistant")

DEFAULT_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
DEFAULT_PROJECT = os.getenv("GOOGLE_CLOUD_PROJECT", "209161055461")
DEFAULT_LOCATION = os.getenv("GOOGLE_CLOUD_LOCATION", "global")
ENABLE_SEARCH_GROUNDING = os.getenv("ENABLE_SEARCH_GROUNDING", "true").lower() in {
    "1",
    "true",
    "yes",
}


def get_client() -> genai.Client:
    """Use Vertex AI via Cloud ADC by default; fall back to GEMINI_API_KEY if provided."""
    use_vertex = os.getenv("USE_VERTEX_AI", "true").lower() in {"1", "true", "yes"}
    api_key = os.getenv("GEMINI_API_KEY")

    if use_vertex or not api_key:
        return genai.Client(
            vertexai=True,
            project=os.getenv("GOOGLE_CLOUD_PROJECT", DEFAULT_PROJECT),
            location=os.getenv("GOOGLE_CLOUD_LOCATION", DEFAULT_LOCATION),
        )
    return genai.Client(api_key=api_key)


def _record_usage(resp: Any, totals: dict[str, int]) -> None:
    usage = getattr(resp, "usage_metadata", None)
    if usage:
        totals["prompt_tokens"] += getattr(usage, "prompt_token_count", 0) or 0
        totals["output_tokens"] += getattr(usage, "candidates_token_count", 0) or 0


async def _generate_with_retry(
    client: genai.Client,
    contents: Any,
    config: types.GenerateContentConfig | None = None,
    max_retries: int = 4,
) -> Any:
    """Retry transient 503/429/capacity errors with exponential backoff."""
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            return await client.aio.models.generate_content(
                model=DEFAULT_MODEL,
                contents=contents,
                config=config,
            )
        except Exception as exc:
            last_exc = exc
            msg = str(exc)
            is_transient = any(
                token in msg
                for token in ("503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED", "high demand")
            )
            if not is_transient or attempt == max_retries - 1:
                raise
            await asyncio.sleep(2 * (2**attempt))
    assert last_exc is not None
    raise last_exc


def _extract_sources(resp: Any) -> list[str]:
    sources: list[str] = []
    candidates = getattr(resp, "candidates", None) or []
    for cand in candidates:
        meta = getattr(cand, "grounding_metadata", None)
        chunks = getattr(meta, "grounding_chunks", None) or []
        for chunk in chunks:
            web = getattr(chunk, "web", None)
            uri = getattr(web, "uri", None) if web else None
            if uri and uri not in sources:
                sources.append(uri)
    return sources


async def _plan_research(client: genai.Client, topic: str, totals: dict[str, int]) -> ResearchPlan:
    resp = await _generate_with_retry(
        client,
        contents=f"Create a focused research plan for: {topic}",
        config=types.GenerateContentConfig(
            system_instruction=(
                "You are a research planner. Produce 2 to 4 crisp, distinct sub-questions "
                "that cover key facts, trade-offs, and recent developments."
            ),
            response_mime_type="application/json",
            response_schema=ResearchPlan,
            temperature=0.2,
        ),
    )
    _record_usage(resp, totals)
    if getattr(resp, "parsed", None):
        return resp.parsed
    data = json.loads(resp.text)
    return ResearchPlan(**data)


async def _research_subquestion(
    client: genai.Client, topic: str, sub_question: str, totals: dict[str, int]
) -> Finding:
    config = types.GenerateContentConfig(temperature=0.2)
    if ENABLE_SEARCH_GROUNDING:
        config.tools = [types.Tool(google_search=types.GoogleSearch())]

    try:
        resp = await _generate_with_retry(
            client,
            contents=(
                f"Main topic: {topic}\n"
                f"Sub-question: {sub_question}\n"
                "Provide a clear, concise summary of key facts and trade-offs."
            ),
            config=config,
        )
    except Exception as exc:
        if ENABLE_SEARCH_GROUNDING and ("grounding" in str(exc).lower() or "tool" in str(exc).lower()):
            resp = await _generate_with_retry(
                client,
                contents=(
                    f"Main topic: {topic}\n"
                    f"Sub-question: {sub_question}\n"
                    "Provide a clear, concise summary of key facts and trade-offs."
                ),
                config=types.GenerateContentConfig(temperature=0.2),
            )
        else:
            raise

    _record_usage(resp, totals)
    return Finding(
        sub_question=sub_question,
        summary=(resp.text or "").strip(),
        sources=_extract_sources(resp),
    )


async def _synthesize_brief(
    client: genai.Client, topic: str, findings: list[Finding], totals: dict[str, int]
) -> str:
    formatted_findings = "\n\n".join(
        f"Sub-question: {f.sub_question}\nSummary: {f.summary}\nSources: {', '.join(f.sources) or 'None'}"
        for f in findings
    )
    resp = await _generate_with_retry(
        client,
        contents=(
            f"Topic: {topic}\n\n"
            f"Research Findings:\n{formatted_findings}\n\n"
            "Write a structured executive brief with key takeaways, trade-offs, and risks. "
            "Only make claims supported by the findings above."
        ),
        config=types.GenerateContentConfig(temperature=0.2),
    )
    _record_usage(resp, totals)
    return (resp.text or "").strip()


async def _evaluate_grounding(
    client: genai.Client,
    topic: str,
    findings: list[Finding],
    brief: str,
    totals: dict[str, int],
) -> EvalScorecard:
    formatted_findings = "\n\n".join(
        f"Sub-question: {f.sub_question}\nSummary: {f.summary}" for f in findings
    )
    resp = await _generate_with_retry(
        client,
        contents=(
            f"Evaluate how well this Executive Brief is grounded in the Research Findings.\n\n"
            f"Topic: {topic}\n\n"
            f"Research Findings:\n{formatted_findings}\n\n"
            f"Executive Brief:\n{brief}"
        ),
        config=types.GenerateContentConfig(
            system_instruction=(
                "You are a strict grounding evaluator. Score groundedness_score and "
                "completeness_score between 0.0 and 1.0, set passed=True if both are >= 0.7, "
                "and briefly explain any unsupported claims or gaps."
            ),
            response_mime_type="application/json",
            response_schema=EvalScorecard,
            temperature=0.0,
        ),
    )
    _record_usage(resp, totals)
    if getattr(resp, "parsed", None):
        return resp.parsed
    data = json.loads(resp.text)
    return EvalScorecard(**data)


UI_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Self-Evaluating Research Assistant</title>
  <script src="https://cdn.jsdelivr.net/npm/marked/marked.min.js"></script>
  <script src="https://cdn.jsdelivr.net/npm/dompurify@3.1.7/dist/purify.min.js"></script>
  <style>
    :root {
      --bg: #070b14; --panel: #0e1526; --panel-2: #131d34;
      --text: #f1f5f9; --muted: #94a3b8; --accent: #60a5fa;
      --gold: #eab308; --emerald: #34d399; --border: rgba(148, 163, 184, 0.14);
    }
    * { box-sizing: border-box; }
    body {
      margin: 0; font-family: Inter, ui-sans-serif, system-ui, -apple-system, sans-serif;
      background: radial-gradient(ellipse 900px 500px at 85% -5%, rgba(96,165,250,0.16), transparent 60%),
                  radial-gradient(ellipse 700px 400px at 10% 0%, rgba(234,179,8,0.08), transparent 55%), var(--bg);
      color: var(--text); min-height: 100vh; padding: 36px 20px 80px;
    }
    .container { max-width: 980px; margin: 0 auto; }
    .header { display: flex; justify-content: space-between; align-items: center; gap: 16px; margin-bottom: 20px; flex-wrap: wrap; }
    .badge { font-size: 12px; padding: 6px 12px; border-radius: 999px; background: rgba(96,165,250,0.12); border: 1px solid rgba(96,165,250,0.3); color: #bfdbfe; }
    h1 { margin: 0 0 6px; font-size: 28px; letter-spacing: -0.025em; }
    .subtitle { margin: 0; color: var(--muted); font-size: 14px; }
    .card { background: linear-gradient(180deg, rgba(19,29,52,0.92), rgba(14,21,38,0.96)); border: 1px solid var(--border); border-radius: 18px; padding: 24px; margin-bottom: 20px; box-shadow: 0 20px 45px rgba(0,0,0,0.35); }
    .summary-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 12px; margin-top: 12px; }
    .summary-step { background: rgba(7,11,20,0.5); border: 1px solid var(--border); border-radius: 12px; padding: 12px; font-size: 13px; color: #cbd5e1; }
    .summary-step strong { color: #93c5fd; display: block; margin-bottom: 4px; }
    form { display: flex; gap: 12px; flex-wrap: wrap; }
    input[type="text"] { flex: 1; min-width: 240px; padding: 14px 16px; border-radius: 12px; border: 1px solid var(--border); background: rgba(7,11,20,0.7); color: var(--text); font-size: 15px; outline: none; }
    input[type="text"]:focus { border-color: var(--accent); }
    button { padding: 14px 22px; border-radius: 12px; border: 0; background: var(--accent); color: #070b14; font-weight: 700; font-size: 15px; cursor: pointer; }
    button.secondary { background: rgba(96,165,250,0.14); color: #bfdbfe; border: 1px solid rgba(96,165,250,0.3); padding: 8px 14px; font-size: 13px; }
    button:disabled { opacity: 0.6; cursor: not-allowed; }
    .status-bar { margin-top: 12px; font-size: 13px; color: var(--muted); min-height: 20px; }
    .metrics { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin-bottom: 18px; }
    .metric { background: var(--panel-2); border: 1px solid var(--border); border-radius: 12px; padding: 14px; }
    .metric-label { font-size: 12px; color: var(--muted); margin-bottom: 6px; }
    .metric-value { font-size: 20px; font-weight: 700; }
    .pass { color: var(--emerald); }
    .section-head { display: flex; justify-content: space-between; align-items: center; gap: 12px; margin-bottom: 12px; }
    .prose { color: #e2e8f0; font-size: 15px; line-height: 1.7; }
    .prose h2 { font-size: 19px; margin: 24px 0 10px; padding-bottom: 6px; border-bottom: 1px solid var(--border); color: #f8fafc; }
    .prose h3 { font-size: 16px; color: #f8fafc; margin: 20px 0 10px; padding: 8px 12px; background: rgba(96,165,250,0.08); border-left: 3px solid var(--gold); border-radius: 0 8px 8px 0; }
    .prose ul, .prose ol { padding-left: 22px; }
    .prose code { font-family: ui-monospace, monospace; font-size: 0.88em; background: rgba(15,23,42,0.9); border: 1px solid var(--border); padding: 2px 6px; border-radius: 6px; color: #fde68a; }
    .prose table { width: 100%; border-collapse: collapse; margin: 14px 0; font-size: 14px; }
    .prose th, .prose td { border: 1px solid var(--border); padding: 8px 10px; text-align: left; }
    .prose th { background: rgba(30,41,59,0.8); }
    .finding { background: rgba(7,11,20,0.55); border: 1px solid var(--border); border-radius: 14px; padding: 18px; margin-top: 14px; }
    .finding-q { font-weight: 600; font-size: 15.5px; margin-bottom: 10px; color: #93c5fd; }
    .sources-box { margin-top: 12px; padding-top: 10px; border-top: 1px solid var(--border); font-size: 13px; color: var(--muted); }
    .sources-box a { color: #93c5fd; text-decoration: none; word-break: break-all; }
    .sources-box a:hover { text-decoration: underline; }
    .eval-notes { background: rgba(52,211,153,0.08); border: 1px solid rgba(52,211,153,0.25); border-radius: 12px; padding: 14px; margin-bottom: 18px; font-size: 14px; color: #d1fae5; }
    details summary { cursor: pointer; font-weight: 600; color: #93c5fd; font-size: 15px; }
    pre { background: rgba(7,11,20,0.85); border: 1px solid var(--border); border-radius: 10px; padding: 14px; overflow-x: auto; font-size: 13px; color: #e2e8f0; }
    .hidden { display: none; }
  </style>
</head>
<body>
  <div class="container">
    <div class="header">
      <div>
        <h1>Self-Evaluating Research Assistant</h1>
        <p class="subtitle">Multi-agent planning, grounded research, executive synthesis &amp; automated quality scoring</p>
      </div>
      <div class="badge">Cloud Run &middot; Vertex AI ADC &middot; gemini-3.8-flash</div>
    </div>

    <div class="card">
      <div style="font-weight:600; margin-bottom:4px;">System Summary</div>
      <div class="subtitle">Instead of trusting a single LLM prompt, this microservice runs a 4-stage pipeline and scores its own groundedness before returning results.</div>
      <div class="summary-grid">
        <div class="summary-step"><strong>1. Plan</strong>Breaks the topic into 2&ndash;4 focused sub-questions using Pydantic schemas.</div>
        <div class="summary-step"><strong>2. Research</strong>Runs sub-questions in parallel with Google Search grounding enabled.</div>
        <div class="summary-step"><strong>3. Synthesize</strong>Drafts an executive brief strictly from the gathered findings.</div>
        <div class="summary-step"><strong>4. Evaluate</strong>Scores groundedness &amp; completeness and logs token/latency telemetry.</div>
      </div>
    </div>

    <div class="card">
      <form id="research-form">
        <input id="topic-input" type="text" minlength="3" maxlength="500"
               value="Compare DuckDB and SQLite for embedded analytics"
               placeholder="Enter a research topic..." required />
        <button id="submit-btn" type="submit">Run Research</button>
      </form>
      <div style="display:flex; gap:8px; flex-wrap:wrap; margin-top:12px;">
        <button type="button" class="secondary preset-btn" data-topic="Compare DuckDB and SQLite for embedded analytics">DuckDB vs SQLite</button>
        <button type="button" class="secondary preset-btn" data-topic="Compare Cloud Run and GKE for stateless AI microservices">Cloud Run vs GKE</button>
        <button type="button" class="secondary preset-btn" data-topic="Trade-offs of RAG vs long-context prompting in production">RAG vs Long-Context</button>
      </div>
      <div class="status-bar" id="status-bar">Ready.</div>
    </div>

    <div id="results" class="hidden">
      <div class="card">
        <div class="metrics">
          <div class="metric"><div class="metric-label">Groundedness</div><div class="metric-value pass" id="m-grounded">-</div></div>
          <div class="metric"><div class="metric-label">Completeness</div><div class="metric-value pass" id="m-complete">-</div></div>
          <div class="metric"><div class="metric-label">Total Time</div><div class="metric-value" id="m-time">-</div></div>
          <div class="metric"><div class="metric-label">Tokens (In / Out)</div><div class="metric-value" id="m-tokens">-</div></div>
        </div>
        <div class="eval-notes" id="eval-notes"></div>
        <div class="section-head">
          <h2 style="margin:0;">Executive Brief</h2>
          <div style="display:flex; gap:8px;"><button type="button" class="secondary" id="copy-btn">Copy Brief</button><button type="button" class="secondary" id="download-btn">Download .md</button></div>
        </div>
        <div class="prose" id="brief-box"></div>
      </div>

      <div class="card">
        <h2 style="margin-top:0;">Sources &amp; Grounding Resources</h2>
        <div id="all-sources-box" class="sources-box" style="margin-top:0; border-top:0; padding-top:0;"></div>
      </div>

      <div class="card">
        <h2 style="margin-top:0;">Sub-Question Findings</h2>
        <div id="findings-box"></div>
      </div>
    </div>
  </div>

  <script>
    (function () {
      const form = document.getElementById("research-form");
      const input = document.getElementById("topic-input");
      const btn = document.getElementById("submit-btn");
      const copyBtn = document.getElementById("copy-btn");
      const statusBar = document.getElementById("status-bar");
      const resultsEl = document.getElementById("results");
      let latestBriefMarkdown = "";
      let latestData = null;

      function renderMarkdown(md) {
        if (window.marked && window.DOMPurify) {
          return window.DOMPurify.sanitize(window.marked.parse(md || ""));
        }
        const div = document.createElement("div");
        div.textContent = md || "";
        return div.innerHTML.replace(/\n/g, "<br>");
      }

      
      document.getElementById("download-btn").addEventListener("click", function () {
        if (!latestData) return;
        const sc = latestData.eval_scorecard || {};
        const tel = latestData.telemetry || {};
        const sources = [];
        (latestData.findings || []).forEach(function (f) {
          (f.sources || []).forEach(function (u) {
            if (!sources.includes(u)) sources.push(u);
          });
        });

        const sourcesMd = sources.length
          ? sources.map(u => "- " + u).join("\n")
          : "- No external grounding URIs returned.";

        const md = [
          "# Research Brief: " + (latestData.topic || "Untitled"),
          "",
          "**Status:** " + (sc.passed ? "APPROVED" : "NEEDS HUMAN REVIEW") + "  ",
          "**Groundedness:** " + Number(sc.groundedness_score || 0).toFixed(2) +
            " | **Completeness:** " + Number(sc.completeness_score || 0).toFixed(2) + "  ",
          "**Evaluator Notes:** " + (sc.notes || "N/A"),
          "",
          "---",
          "",
          latestData.executive_brief || "",
          "",
          "---",
          "",
          "## Sources",
          sourcesMd,
          "",
          "## Telemetry",
          "- Model: `" + (tel.model || "") + "` (" + (tel.location || "") + ")",
          "- Total Latency: `" + ((tel.total_ms || 0) / 1000).toFixed(1) + "s`",
          "- Tokens: `" + (tel.prompt_tokens ?? 0) + "` in / `" + (tel.output_tokens ?? 0) + "` out"
        ].join("\n");

        const slug = (latestData.topic || "brief").toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "").slice(0, 50) || "brief";
        const blob = new Blob([md], { type: "text/markdown;charset=utf-8" });
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = slug + ".md";
        document.body.appendChild(a);
        a.click();
        a.remove();
        URL.revokeObjectURL(url);
      });

      copyBtn.addEventListener("click", async function () {
        if (!latestBriefMarkdown) return;
        try {
          await navigator.clipboard.writeText(latestBriefMarkdown);
          copyBtn.textContent = "Copied!";
          setTimeout(() => { copyBtn.textContent = "Copy Brief"; }, 1800);
        } catch (e) {
          copyBtn.textContent = "Copy failed";
        }
      });

      async function triggerResearch() {
        const topic = input.value.trim();
        if (topic.length < 3) return;
        btn.disabled = true;
        const started = Date.now();
        statusBar.textContent = "Running pipeline... (0.0s elapsed)";
        const timer = setInterval(() => {
          const secs = ((Date.now() - started) / 1000).toFixed(1);
          statusBar.textContent = "Running pipeline... (" + secs + "s elapsed)";
        }, 500);

        try {
          const res = await fetch("/research", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ topic: topic })
          });
          const data = await res.json();
          if (!res.ok) throw new Error(data.detail || ("HTTP " + res.status));

          const sc = data.eval_scorecard || {};
          const tel = data.telemetry || {};
          latestData = data;
          latestBriefMarkdown = data.executive_brief || "";

          document.getElementById("m-grounded").textContent = sc.groundedness_score !== undefined ? Number(sc.groundedness_score).toFixed(2) : "-";
          document.getElementById("m-complete").textContent = sc.completeness_score !== undefined ? Number(sc.completeness_score).toFixed(2) : "-";
          document.getElementById("m-time").textContent = tel.total_ms ? (tel.total_ms / 1000).toFixed(1) + "s" : "-";
          document.getElementById("m-tokens").textContent = (tel.prompt_tokens ?? 0) + " / " + (tel.output_tokens ?? 0);
          document.getElementById("eval-notes").textContent = "Evaluator Notes (Passed: " + (sc.passed ? "Yes" : "No") + "): " + (sc.notes || "No notes returned.");
          document.getElementById("brief-box").innerHTML = renderMarkdown(latestBriefMarkdown);

          const uniqueSources = [];
          const findingsBox = document.getElementById("findings-box");
          findingsBox.innerHTML = "";
          (data.findings || []).forEach(function (f, idx) {
            const div = document.createElement("div");
            div.className = "finding";

            const qDiv = document.createElement("div");
            qDiv.className = "finding-q";
            qDiv.textContent = (idx + 1) + ". " + (f.sub_question || "");

            const bodyDiv = document.createElement("div");
            bodyDiv.className = "prose";
            bodyDiv.innerHTML = renderMarkdown(f.summary || "");

            const srcDiv = document.createElement("div");
            srcDiv.className = "sources-box";
            const srcs = f.sources || [];
            if (srcs.length > 0) {
              srcDiv.innerHTML = "<strong>Sources:</strong> " + srcs.map(function (u) {
                if (!uniqueSources.includes(u)) uniqueSources.push(u);
                const safe = u.replace(/"/g, "&quot;");
                return '<a href="' + safe + '" target="_blank" rel="noopener noreferrer">' + safe + '</a>';
              }).join(" &middot; ");
            } else {
              srcDiv.textContent = "Sources: No external grounding URIs returned by Vertex AI for this sub-question.";
            }

            div.appendChild(qDiv);
            div.appendChild(bodyDiv);
            div.appendChild(srcDiv);
            findingsBox.appendChild(div);
          });

          const allSrcBox = document.getElementById("all-sources-box");
          if (uniqueSources.length > 0) {
            allSrcBox.innerHTML = "<ul style='margin:0; padding-left:18px;'>" + uniqueSources.map(function (u) {
              const safe = u.replace(/"/g, "&quot;");
              return '<li><a href="' + safe + '" target="_blank" rel="noopener noreferrer">' + safe + '</a></li>';
            }).join("") + "</ul>";
          } else {
            allSrcBox.textContent = "No external source URIs were returned by model grounding for this query. In production, swap GoogleSearch() in _research_subquestion with Vertex AI Search or internal RAG to enforce document citations.";
          }

          resultsEl.classList.remove("hidden");
          statusBar.textContent = "Completed in " + ((Date.now() - started) / 1000).toFixed(1) + "s (Passed: " + (sc.passed ? "Yes" : "No") + ").";
        } catch (err) {
          statusBar.textContent = "Error: " + err.message;
        } finally {
          clearInterval(timer);
          btn.disabled = false;
        }
      }

      
      document.querySelectorAll(".preset-btn").forEach(function (b) {
        b.addEventListener("click", function () {
          input.value = b.getAttribute("data-topic") || "";
          triggerResearch();
        });
      });

      form.addEventListener("submit", function (e) {
        if (e && typeof e.preventDefault === "function") e.preventDefault();
        triggerResearch();
        return false;
      });
    })();
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def home():
    return UI_HTML


@app.get("/health")
def health():
    return {
        "status": "ok",
        "backend": "vertex-ai-adc",
        "model": DEFAULT_MODEL,
        "project": os.getenv("GOOGLE_CLOUD_PROJECT", DEFAULT_PROJECT),
        "location": os.getenv("GOOGLE_CLOUD_LOCATION", DEFAULT_LOCATION),
    }


@app.post("/research", response_model=ResearchResponse)
async def run_research(req: ResearchRequest):
    start = time.perf_counter()
    client = get_client()
    totals = {"prompt_tokens": 0, "output_tokens": 0}

    try:
        plan_start = time.perf_counter()
        plan_obj = await _plan_research(client, req.topic, totals)
        plan_ms = round((time.perf_counter() - plan_start) * 1000, 1)

        sub_questions = plan_obj.sub_questions[:4] or [f"Key facts and trade-offs for {req.topic}"]

        research_start = time.perf_counter()
        findings = list(
            await asyncio.gather(
                *(_research_subquestion(client, req.topic, sq, totals) for sq in sub_questions)
            )
        )
        research_ms = round((time.perf_counter() - research_start) * 1000, 1)

        synth_start = time.perf_counter()
        brief = await _synthesize_brief(client, req.topic, findings, totals)
        synth_ms = round((time.perf_counter() - synth_start) * 1000, 1)

        eval_start = time.perf_counter()
        scorecard = await _evaluate_grounding(client, req.topic, findings, brief, totals)
        eval_ms = round((time.perf_counter() - eval_start) * 1000, 1)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Pipeline failed: {exc}") from exc

    total_ms = round((time.perf_counter() - start) * 1000, 1)
    return ResearchResponse(
        topic=req.topic,
        plan=sub_questions,
        findings=findings,
        executive_brief=brief,
        eval_scorecard=scorecard,
        telemetry={
            "backend": "vertex-ai-adc",
            "model": DEFAULT_MODEL,
            "location": os.getenv("GOOGLE_CLOUD_LOCATION", DEFAULT_LOCATION),
            "total_ms": total_ms,
            "stage_ms": {
                "plan": plan_ms,
                "research": research_ms,
                "synthesize": synth_ms,
                "eval_judge": eval_ms,
            },
            "prompt_tokens": totals["prompt_tokens"],
            "output_tokens": totals["output_tokens"],
        },
    )
