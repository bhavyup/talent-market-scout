"""LLM access, with an honest offline fallback.

Gemini is the default provider when GOOGLE_API_KEY is set. When it is
not, get_llm returns None and every node uses its deterministic
offline path instead: rule based clarity, dictionary skill extraction,
template brief prose. The whole graph still runs end to end, and run
notes label the provider "offline" so nobody mistakes template prose
for model output. That is what guarantees the demo runs anywhere.
"""

import os
from typing import Any, Optional

from pydantic import BaseModel, Field


class ClarityVerdict(BaseModel):
    verdict: str = Field(description="clear or needs_clarification")
    questions: list[str] = Field(default_factory=list)


class TitleVariants(BaseModel):
    titles: list[str]


class PostingSkills(BaseModel):
    posting_id: str
    skills: list[str]


class BatchSkills(BaseModel):
    results: list[PostingSkills]


class BriefProse(BaseModel):
    summary: str
    recommendations: list[str]
    outlook_rationale: str


def llm_provider() -> str:
    return "gemini" if os.environ.get("GOOGLE_API_KEY") else "offline"


def get_llm() -> Optional[Any]:
    """Return a Gemini chat model, or None for the offline fallback."""
    if not os.environ.get("GOOGLE_API_KEY"):
        return None
    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(
        model=os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite"),
    )


def structured(llm: Any, schema: type[BaseModel], prompt: str) -> Optional[Any]:
    """One structured LLM call. Returns None on any failure.

    Callers fall back to their deterministic path and record the
    failure in state errors, so a flaky model never kills a run.
    """
    try:
        return llm.with_structured_output(schema).invoke(prompt)
    except Exception:
        return None
