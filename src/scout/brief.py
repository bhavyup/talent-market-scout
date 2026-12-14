"""Pydantic brief model plus JSON and Markdown rendering.

JSON and Markdown are rendered from the same model instance, so the
two outputs can never disagree with each other.
"""

from typing import Any, Optional

from pydantic import BaseModel, Field


class Insight(BaseModel):
    text: str
    confidence: str  # High, Medium, or Low, from analysis.confidence_for
    posting_count: int  # postings behind this insight, so the tag is checkable


class HiringOutlook(BaseModel):
    label: str  # Strong demand, Moderate demand, or Thin market
    rationale: str


class RunNotes(BaseModel):
    """Honesty section: where the data came from and what went wrong."""

    source: str  # adzuna, remotive, or fixture, never dressed up
    llm_provider: str  # gemini or offline
    api_calls_used: int = 0
    cache_hits: int = 0
    fetch_attempts: int = 0
    questions_asked: list[str] = Field(default_factory=list)
    answers_given: dict[str, str] = Field(default_factory=dict)
    broadening_notes: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


class TalentBrief(BaseModel):
    request: str
    role: str
    location: str
    seniority: str
    summary: str
    stats: dict[str, Any]
    insights: list[Insight]
    recommendations: list[str]
    hiring_outlook: HiringOutlook
    run_notes: RunNotes


def _money(value: Optional[float], currency: str) -> str:
    if value is None:
        return "not disclosed"
    return f"{currency} {value:,.0f}"


def render_markdown(brief: TalentBrief) -> str:
    """Render the brief as Markdown, from the same model as the JSON."""
    stats = brief.stats
    currency = stats.get("currency", "USD")
    lines = [
        f"# Talent Market Brief: {brief.role} in {brief.location}",
        "",
        f"Request: {brief.request}",
        f"Seniority: {brief.seniority or 'not specified'}",
        "",
        "## Summary",
        "",
        brief.summary,
        "",
        "## Market at a glance",
        "",
        f"- Postings analysed: {stats.get('total_postings', 0)} "
        f"in {stats.get('batches_processed', 1)} batch(es) of up to 50",
        f"- Distinct companies hiring: {stats.get('distinct_companies', 0)}",
        f"- Salary data available: {stats.get('salary_disclosed_count', 0)} of "
        f"{stats.get('total_postings', 0)} postings "
        f"({stats.get('salary_disclosure_pct', 0)}%)",
    ]
    if stats.get("salary_predicted_count"):
        lines.append(
            f"- Of those, {stats['salary_predicted_count']} salaries are "
            "Adzuna predictions, not employer disclosed figures"
        )
    if "salary_median_annual" in stats:
        lines += [
            f"- Median annual pay: {_money(stats['salary_median_annual'], currency)}",
            f"- Middle 50 percent: {_money(stats['salary_p25_annual'], currency)} "
            f"to {_money(stats['salary_p75_annual'], currency)}",
        ]
    else:
        lines.append("- Median annual pay: not enough disclosed salaries to compute")

    lines += ["", "## Top skills", ""]
    if stats.get("top_skills"):
        lines += ["| Skill | Postings | Share |", "| --- | --- | --- |"]
        for item in stats["top_skills"]:
            lines.append(f"| {item['skill']} | {item['count']} | {item['share_pct']}% |")
    else:
        lines.append("No skills extracted from this sample.")

    lines += ["", "## Insights", ""]
    for insight in brief.insights:
        lines.append(
            f"- [{insight.confidence} confidence, {insight.posting_count} postings] "
            f"{insight.text}"
        )

    lines += ["", "## Recommendations", ""]
    lines += [f"{i}. {rec}" for i, rec in enumerate(brief.recommendations, 1)]

    lines += [
        "",
        "## Hiring outlook",
        "",
        f"**{brief.hiring_outlook.label}.** {brief.hiring_outlook.rationale}",
        "",
        "## Run notes",
        "",
        f"- Data source: {brief.run_notes.source}",
        f"- LLM provider: {brief.run_notes.llm_provider}",
        f"- API calls used: {brief.run_notes.api_calls_used} "
        f"(cache hits: {brief.run_notes.cache_hits})",
        f"- Fetch attempts: {brief.run_notes.fetch_attempts}",
    ]
    if brief.run_notes.questions_asked:
        lines.append("- Clarifying questions asked:")
        for question in brief.run_notes.questions_asked:
            answer = brief.run_notes.answers_given.get(question, "")
            lines.append(f"  - Q: {question}")
            if answer:
                lines.append(f"    A: {answer}")
    for label, items in (
        ("Broadening", brief.run_notes.broadening_notes),
        ("Assumptions", brief.run_notes.assumptions),
        ("Errors", brief.run_notes.errors),
    ):
        for item in items:
            lines.append(f"- {label}: {item}")
    lines.append("")
    return "\n".join(lines)
