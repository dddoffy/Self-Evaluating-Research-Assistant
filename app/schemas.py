from typing import Any
from pydantic import BaseModel, Field


class ResearchRequest(BaseModel):
    topic: str = Field(..., min_length=3, max_length=500)


class ResearchPlan(BaseModel):
    sub_questions: list[str] = Field(default_factory=list)


class Finding(BaseModel):
    sub_question: str
    summary: str
    sources: list[str] = Field(default_factory=list)


class EvalScorecard(BaseModel):
    groundedness_score: float = Field(ge=0.0, le=1.0)
    completeness_score: float = Field(ge=0.0, le=1.0)
    passed: bool
    notes: str = ""


class ResearchResponse(BaseModel):
    topic: str
    plan: list[str]
    findings: list[Finding]
    executive_brief: str
    eval_scorecard: EvalScorecard
    telemetry: dict[str, Any]