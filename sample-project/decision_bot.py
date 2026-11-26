"""
Sample Project: Automated Architecture & Vendor Decision Bot.
Demonstrates how a backend/CI workflow integrates the Cloud Run /research API
with timeouts, an automated grounding quality gate, and telemetry logging.
"""
import asyncio
import json
import os
import re
import sys
from pathlib import Path
import httpx

SERVICE_URL = os.getenv(
    "RESEARCH_API_URL",
    "https://research-agent-209161055461.europe-west1.run.app",
)
MIN_GROUNDEDNESS = float(os.getenv("MIN_GROUNDEDNESS", "0.70"))


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:50] or "brief"


async def generate_decision_brief(topic: str) -> Path:
    async with httpx.AsyncClient(timeout=120.0) as client:
        resp = await client.post(f"{SERVICE_URL.rstrip('/')}/research", json={"topic": topic})
        resp.raise_for_status()
        data = resp.json()

    sc = data["eval_scorecard"]
    tel = data["telemetry"]
    passed = bool(sc.get("passed")) and float(sc.get("groundedness_score", 0)) >= MIN_GROUNDEDNESS

    # Route output based on the automated quality gate
    out_dir = Path("approved_briefs" if passed else "needs_review")
    out_dir.mkdir(exist_ok=True)
    out_file = out_dir / f"{slugify(topic)}.md"

    # Collect unique grounding sources
    sources = []
    for f in data.get("findings", []):
        for s in f.get("sources", []):
            if s not in sources:
                sources.append(s)

    sources_md = "\n".join(f"- {u}" for u in sources) if sources else "- No external grounding URIs returned."

    md = (
        f"# Decision Brief: {data['topic']}\n\n"
        f"**Status:** {'APPROVED' if passed else 'NEEDS HUMAN REVIEW'}  \n"
        f"**Groundedness:** {sc.get('groundedness_score', 0):.2f} | "
        f"**Completeness:** {sc.get('completeness_score', 0):.2f}  \n"
        f"**Judge Notes:** {sc.get('notes', 'N/A')}\n\n"
        f"---\n\n"
        f"{data.get('executive_brief', '')}\n\n"
        f"---\n\n"
        f"## Sources\n{sources_md}\n\n"
        f"## Telemetry\n"
        f"- Model: `{tel.get('model')}` ({tel.get('location')})\n"
        f"- Total Latency: `{tel.get('total_ms', 0) / 1000:.1f}s`\n"
        f"- Tokens: `{tel.get('prompt_tokens', 0)}` in / `{tel.get('output_tokens', 0)}` out\n"
    )
    out_file.write_text(md, encoding="utf-8")

    # Structured log line for Cloud Logging / monitoring
    print(json.dumps({
        "event": "decision_brief_generated",
        "topic": topic,
        "status": "approved" if passed else "needs_review",
        "groundedness": sc.get("groundedness_score"),
        "total_ms": tel.get("total_ms"),
        "file": str(out_file),
    }))
    return out_file


if __name__ == "__main__":
    topic = " ".join(sys.argv[1:]) or "Compare PostgreSQL and MongoDB for event logging"
    asyncio.run(generate_decision_brief(topic))
