"""Typed state for the Talent Market Scout graph.

One TypedDict flows through every node. Each node reads the fields it
needs and returns a partial update. Keeping the shape explicit is what
makes the graph explainable: you can point at any field and say which
node writes it and which nodes read it.
"""

from typing import Any, Optional, TypedDict

from pydantic import BaseModel, Field


class Posting(BaseModel):
    """One job posting, normalised to a single schema for every source.

    Adzuna, Remotive, and the fixture file all map into this shape in
    tools.py, so analysis code never cares where a posting came from.
    """

    id: str
    title: str
    company: str = "Unknown"
    location: str = ""
    salary_min: Optional[float] = None
    salary_max: Optional[float] = None
    salary_currency: Optional[str] = None
    salary_period: Optional[str] = None  # year, month, week, day, or hour
    salary_is_predicted: bool = False  # Adzuna estimate, not employer disclosed
    description: str = ""
    url: str = ""
    posted_date: Optional[str] = None  # ISO date, YYYY-MM-DD
    source: str = "unknown"  # adzuna, remotive, or fixture


class Clarity(BaseModel):
    """Verdict from assess_clarity, plus the pause history for run notes."""

    verdict: str = "clear"  # clear or needs_clarification
    questions: list[str] = Field(default_factory=list)
    answers: dict[str, str] = Field(default_factory=dict)
    rounds: int = 0  # clarify rounds used, hard cap is 1


class SearchPlan(BaseModel):
    """What plan_search decided to look for. Broaden rewrites this."""

    title_variants: list[str] = Field(default_factory=list)
    location: str = ""
    country: str = "in"
    max_days_old: int = 30
    target_count: int = 100
    broaden_level: int = 0


class ScoutState(TypedDict, total=False):
    # Raw request and the fields intake parses out of it.
    request_raw: str
    role: str
    location: str
    seniority: str
    work_mode: str
    currency: str

    # Run configuration from the CLI.
    source_preference: str  # auto, adzuna, remotive, or fixture
    country: str
    target_count: int

    # Human in the loop.
    clarity: dict[str, Any]

    # Search and fetch loop.
    search_plan: dict[str, Any]
    postings: list[dict[str, Any]]
    fetch_attempts: int
    broaden_count: int
    broadening_notes: list[str]
    source_used: str
    api_calls_used: int
    cache_hits: int

    # Analysis and output.
    stats: dict[str, Any]
    brief: dict[str, Any]
    llm_provider: str  # gemini or offline

    # Failures and judgement calls surface here, never vanish.
    assumptions: list[str]
    errors: list[str]
