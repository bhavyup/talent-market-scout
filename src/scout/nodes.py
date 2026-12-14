"""One function per graph node. Graph wiring lives in graph.py.

Read this file top to bottom and you have read the agent: intake,
assess_clarity, clarify (the human in the loop pause), plan_search,
fetch_postings, broaden, analyse_batches, write_brief.
"""

import json
import re
from typing import Any

from langgraph.types import interrupt

from . import prompts
from .analysis import compute_stats, confidence_for, extract_skills_dictionary
from .brief import HiringOutlook, Insight, RunNotes, TalentBrief
from .llm import (
    BatchSkills,
    BriefProse,
    ClarityVerdict,
    TitleVariants,
    get_llm,
    llm_provider,
    structured,
)
from .state import Clarity, Posting, ScoutState, SearchPlan
from .tools import dedupe, fetch_jobs

KNOWN_ROLES = [
    "Machine Learning Engineer", "Full Stack Developer", "Backend Engineer",
    "Frontend Engineer", "Software Engineer", "Data Analyst", "Data Scientist",
    "DevOps Engineer", "Product Manager", "Business Analyst", "QA Engineer",
    "Android Developer", "iOS Developer", "Engineer", "Developer",
    "Analyst", "Designer", "Manager",
]
GENERIC_ROLES = {"engineer", "developer", "analyst", "designer", "manager", ""}
SENIORITY_WORDS = [
    ("junior", "junior"), ("entry level", "junior"), ("entry-level", "junior"),
    ("mid-level", "mid-level"), ("mid level", "mid-level"), ("mid", "mid-level"),
    ("senior", "senior"), ("staff", "staff"), ("principal", "principal"),
    ("lead", "lead"),
]
KNOWN_LOCATIONS = [
    "Bangalore", "Bengaluru", "Mumbai", "Pune", "Hyderabad", "Delhi",
    "Chennai", "Kolkata", "Austin", "Dallas", "Houston", "Texas",
    "Seattle", "Denver", "India", "Remote",
]
INDIA_LOCATIONS = {"bangalore", "bengaluru", "mumbai", "pune", "hyderabad",
                   "delhi", "chennai", "kolkata", "india"}
US_LOCATIONS = {"austin", "dallas", "houston", "texas", "seattle", "denver"}

ROLE_VARIANTS = {
    "data analyst": ["Data Analyst", "Senior Data Analyst", "Business Data Analyst"],
    "backend engineer": ["Backend Engineer", "Backend Software Engineer",
                         "Software Engineer, Backend", "Senior Backend Engineer"],
    "frontend engineer": ["Frontend Engineer", "React Developer",
                          "Senior Frontend Engineer"],
    "data scientist": ["Data Scientist", "Senior Data Scientist",
                       "Applied Data Scientist"],
    "devops engineer": ["DevOps Engineer", "Site Reliability Engineer",
                        "Platform Engineer"],
    "product manager": ["Product Manager", "Senior Product Manager"],
    "software engineer": ["Software Engineer", "Senior Software Engineer"],
}
BROADER_VARIANTS = {
    "data analyst": ["Analyst"],
    "backend engineer": ["Software Engineer"],
    "frontend engineer": ["Software Engineer", "Web Developer"],
    "data scientist": ["Data Analyst", "Machine Learning Engineer"],
}
LOCATION_EXPANSION = {
    "bangalore": "India", "bengaluru": "India", "mumbai": "India",
    "pune": "India", "hyderabad": "India", "delhi": "India",
    "austin": "Texas", "dallas": "Texas", "houston": "Texas",
    "texas": "", "india": "",
}


def _parse_request(text: str) -> dict[str, str]:
    """Deterministic intake parsing. Works with or without an LLM."""
    lowered = text.lower()
    role = ""
    for known in KNOWN_ROLES:
        if known.lower() in lowered:
            role = known
            break
    seniority = ""
    for word, label in SENIORITY_WORDS:
        if re.search(rf"\b{re.escape(word)}\b", lowered):
            seniority = label
            break
    work_mode = ""
    for mode in ("remote", "hybrid", "onsite", "on-site"):
        if mode in lowered:
            work_mode = "onsite" if mode == "on-site" else mode
            break
    location = ""
    match = re.search(r"\bin\s+([A-Za-z ]+?)(?:,|$)", text)
    if match:
        candidate = match.group(1).strip()
        # Guard against "Engineer in Texas" style captures grabbing
        # trailing seniority or work mode words.
        candidate = re.sub(
            r"\b(mid-level|senior|junior|hybrid|remote|onsite)\b", "", candidate,
            flags=re.IGNORECASE,
        ).strip(" ,")
        if candidate and candidate.lower() not in GENERIC_ROLES:
            location = candidate.title()
    if not location:
        for known in KNOWN_LOCATIONS:
            if known.lower() in lowered:
                location = known
                break
    if work_mode == "remote" and not location:
        location = "Remote"
    currency = ""
    if location.lower() in INDIA_LOCATIONS:
        currency = "INR"
    elif location.lower() in US_LOCATIONS:
        currency = "USD"
    return {"role": role, "location": location, "seniority": seniority,
            "work_mode": work_mode, "currency": currency}


def intake(state: ScoutState) -> dict[str, Any]:
    parsed = _parse_request(state["request_raw"])
    return {
        **parsed,
        "clarity": Clarity().model_dump(),
        "postings": [],
        "fetch_attempts": 0,
        "broaden_count": 0,
        "broadening_notes": [],
        "api_calls_used": 0,
        "cache_hits": 0,
        "assumptions": [],
        "errors": [],
        "llm_provider": llm_provider(),
    }


def _offline_clarity(state: ScoutState) -> tuple[str, list[str]]:
    """Rule based clarity: specific role, location, and seniority."""
    questions = []
    if state.get("role", "").lower() in GENERIC_ROLES:
        questions.append(
            "Which specific role should I scout, for example Backend "
            "Engineer, Data Analyst, or Frontend Engineer?"
        )
    if not state.get("location"):
        questions.append(
            "Which location should I search, a city, state, country, or remote?"
        )
    if not state.get("seniority"):
        questions.append("What seniority level, junior, mid-level, senior, or staff?")
    verdict = "needs_clarification" if questions else "clear"
    return verdict, questions[:3]


def assess_clarity(state: ScoutState) -> dict[str, Any]:
    clarity = Clarity(**state.get("clarity", {}))
    if clarity.rounds >= 1:
        # One clarify round is the cap. A vague answer must not loop
        # forever, so remaining ambiguity becomes a stated assumption.
        assumptions = list(state.get("assumptions", []))
        verdict, _ = _offline_clarity(state)
        if verdict != "clear":
            assumptions.append(
                "Clarified once and still ambiguous; proceeding with "
                f"role={state.get('role') or 'unspecified'}, "
                f"location={state.get('location') or 'anywhere'}, "
                f"seniority={state.get('seniority') or 'any level'}."
            )
        clarity.verdict = "clear"
        return {"clarity": clarity.model_dump(), "assumptions": assumptions}

    verdict, questions = _offline_clarity(state)
    llm = get_llm()
    if llm is not None:
        prompt = prompts.CLARITY_PROMPT.format(
            request=state["request_raw"], role=state.get("role", ""),
            location=state.get("location", ""), seniority=state.get("seniority", ""),
        )
        result = structured(llm, ClarityVerdict, prompt)
        if result is not None and result.verdict == "needs_clarification" and result.questions:
            # The LLM may ask sharper questions than the rules. It may
            # not wave a vague request through: the deterministic
            # guard above still decides whether we pause at all.
            questions = result.questions[:3]
            verdict = "needs_clarification"
    clarity.verdict = verdict
    clarity.questions = questions if verdict != "clear" else []
    return {"clarity": clarity.model_dump()}


def clarify(state: ScoutState) -> dict[str, Any]:
    """The human in the loop pause.

    interrupt() suspends the graph and hands the questions to the
    caller. The checkpointer saves state under this run's thread id,
    so Command(resume=answers) on the same thread continues exactly
    here, even in a later process invocation of the same session.
    """
    clarity = Clarity(**state.get("clarity", {}))
    answers = interrupt(
        {"questions": clarity.questions, "request": state["request_raw"]}
    )
    if isinstance(answers, str):
        answers = {clarity.questions[0]: answers} if clarity.questions else {}
    elif isinstance(answers, list):
        answers = dict(zip(clarity.questions, answers))
    answers = {str(k): str(v) for k, v in dict(answers).items()}
    clarity.answers = answers
    clarity.rounds += 1

    update: dict[str, Any] = {"clarity": clarity.model_dump()}
    vague = {"not sure", "unsure", "don't know", "dont know", "idk",
             "any", "anything", "whatever", "no idea", ""}
    for question, answer in answers.items():
        key = question.lower()
        parsed = _parse_request(answer)
        # A vague answer updates nothing. The rounds cap then turns
        # the remaining ambiguity into a stated assumption instead of
        # searching for a role literally called "Not Sure".
        if answer.strip().lower() in vague:
            continue
        if key in ("role", "location", "seniority"):
            update[key] = parsed[key] or answer.strip().title()
        elif "role" in key:
            update["role"] = parsed["role"] or answer.strip().title()
        elif "location" in key or "where" in key:
            update["location"] = parsed["location"] or answer.strip().title()
        elif "seniority" in key or "level" in key:
            update["seniority"] = parsed["seniority"] or answer.strip().lower()
        # Any field the answer happens to mention gets picked up too.
        for field in ("role", "location", "seniority", "work_mode", "currency"):
            generic_role = field == "role" and state.get("role", "").lower() in GENERIC_ROLES
            if parsed[field] and field not in update and (not state.get(field) or generic_role):
                update[field] = parsed[field]
    if update.get("location", "").lower() in INDIA_LOCATIONS:
        update["currency"] = "INR"
    elif update.get("location", "").lower() in US_LOCATIONS:
        update["currency"] = "USD"
    return update


def plan_search(state: ScoutState) -> dict[str, Any]:
    role = state.get("role") or "Software Engineer"
    variants = list(ROLE_VARIANTS.get(role.lower(), [role, f"Senior {role}"]))
    llm = get_llm()
    if llm is not None:
        result = structured(
            llm, TitleVariants, prompts.TITLE_VARIANTS_PROMPT.format(role=role)
        )
        if result is not None:
            for title in result.titles:
                if title not in variants:
                    variants.append(title)
    location = state.get("location", "")
    country = state.get("country") or (
        "us" if location.lower() in US_LOCATIONS else "in"
    )
    plan = SearchPlan(
        title_variants=variants[:6],
        location="" if location.lower() == "remote" else location,
        country=country,
        target_count=state.get("target_count", 100),
    )
    return {"search_plan": plan.model_dump()}


def fetch_postings(state: ScoutState) -> dict[str, Any]:
    plan = SearchPlan(**state["search_plan"])
    result = fetch_jobs.invoke(
        {
            "query": plan.title_variants[0] if plan.title_variants else state.get("role", ""),
            "title_variants": plan.title_variants,
            "location": plan.location,
            "country": plan.country,
            "target": plan.target_count,
            "source": state.get("source_preference", "auto"),
            "broaden_level": plan.broaden_level,
            "max_days_old": plan.max_days_old,
        }
    )
    existing = [Posting(**p) for p in state.get("postings", [])]
    fetched = [Posting(**p) for p in result.get("postings", [])]
    merged = dedupe(existing + fetched)
    errors = list(state.get("errors", []))
    if result.get("error"):
        errors.append(str(result["error"]))
    return {
        "postings": [p.model_dump() for p in merged],
        "fetch_attempts": state.get("fetch_attempts", 0) + 1,
        "source_used": result.get("source", "unknown"),
        "api_calls_used": state.get("api_calls_used", 0) + result.get("api_calls_used", 0),
        "cache_hits": state.get("cache_hits", 0) + result.get("cache_hits", 0),
        "errors": errors,
    }


def broaden(state: ScoutState) -> dict[str, Any]:
    """Widen the search. Conditional edge caps this at 2 retries."""
    plan = SearchPlan(**state["search_plan"])
    level = state.get("broaden_count", 0) + 1
    notes = list(state.get("broadening_notes", []))
    assumptions = list(state.get("assumptions", []))
    if level == 1:
        role = state.get("role", "").lower()
        for variant in BROADER_VARIANTS.get(role, []):
            if variant not in plan.title_variants:
                plan.title_variants.append(variant)
        notes.append(
            "Retry 1: dropped the seniority filter and added broader "
            f"title variants {plan.title_variants}."
        )
        if state.get("seniority"):
            assumptions.append(
                f"Seniority filter ({state['seniority']}) dropped while broadening."
            )
    else:
        expanded = LOCATION_EXPANSION.get(plan.location.lower(), "")
        notes.append(
            f"Retry 2: expanded location from '{plan.location or 'anywhere'}' "
            f"to '{expanded or 'anywhere'}'."
        )
        plan.location = expanded
        plan.max_days_old = 60
    plan.broaden_level = level
    return {
        "search_plan": plan.model_dump(),
        "broaden_count": level,
        "broadening_notes": notes,
        "assumptions": assumptions,
    }


def _extract_batch_skills(batch: list[Posting], llm: Any) -> dict[str, list[str]]:
    if llm is not None:
        listing = "\n\n".join(
            f"id: {p.id}\ntitle: {p.title}\ndescription: {p.description[:600]}"
            for p in batch
        )
        result = structured(
            llm, BatchSkills,
            prompts.SKILL_EXTRACTION_PROMPT.format(postings=listing),
        )
        if result is not None and result.results:
            by_id = {item.posting_id: item.skills for item in result.results}
            # Union with dictionary extraction: the model catches
            # skills outside the dictionary, the dictionary catches
            # obvious mentions the model skipped. Recall matters more
            # than either method alone, especially on short snippets.
            for posting in batch:
                dictionary = extract_skills_dictionary(
                    f"{posting.title} {posting.description}"
                )
                by_id[posting.id] = sorted(set(by_id.get(posting.id, [])) | set(dictionary))
            return by_id
    return {
        p.id: extract_skills_dictionary(f"{p.title} {p.description}") for p in batch
    }


def analyse_batches(state: ScoutState) -> dict[str, Any]:
    """Batch analysis: 50 postings at a time, so 200+ is routine."""
    postings = [Posting(**p) for p in state.get("postings", [])]
    llm = get_llm()
    skills_by_id: dict[str, list[str]] = {}
    batches = [postings[i:i + 50] for i in range(0, len(postings), 50)] or [[]]
    for batch in batches:
        if batch:
            skills_by_id.update(_extract_batch_skills(batch, llm))
    stats = compute_stats(postings, skills_by_id, batches_processed=len(batches))
    return {"stats": stats}


def _money(value: float, currency: str) -> str:
    return f"{currency} {value:,.0f}"


def _build_insights(state: ScoutState) -> list[Insight]:
    stats = state["stats"]
    total = stats["total_postings"]
    currency = stats["currency"]
    insights = [
        Insight(
            text=(
                f"{total} relevant postings across "
                f"{stats['distinct_companies']} companies in the sample."
            ),
            confidence=confidence_for(total),
            posting_count=total,
        )
    ]
    if "salary_median_annual" in stats:
        insights.append(
            Insight(
                text=(
                    f"Median annual pay is {_money(stats['salary_median_annual'], currency)}, "
                    f"with the middle 50 percent between "
                    f"{_money(stats['salary_p25_annual'], currency)} and "
                    f"{_money(stats['salary_p75_annual'], currency)}, based on "
                    f"{stats['salary_disclosed_count']} postings with salary data "
                    f"({stats['salary_disclosure_pct']}% of the sample)."
                ),
                confidence=confidence_for(stats["salary_disclosed_count"]),
                posting_count=stats["salary_disclosed_count"],
            )
        )
    else:
        insights.append(
            Insight(
                text="Too few postings disclose pay to quote a median honestly.",
                confidence=confidence_for(stats["salary_disclosed_count"]),
                posting_count=stats["salary_disclosed_count"],
            )
        )
    for item in stats["top_skills"][:3]:
        insights.append(
            Insight(
                text=(
                    f"{item['skill']} appears in {item['count']} of {total} "
                    f"postings ({item['share_pct']}%)."
                ),
                confidence=confidence_for(total),
                posting_count=total,
            )
        )
    if stats["top_companies"]:
        top = stats["top_companies"][0]
        insights.append(
            Insight(
                text=(
                    f"{top['company']} is the most active hirer in the sample "
                    f"with {top['count']} postings."
                ),
                confidence=confidence_for(total),
                posting_count=total,
            )
        )
    return insights


def _template_prose(state: ScoutState) -> tuple[str, list[str], str, str]:
    stats = state["stats"]
    total = stats["total_postings"]
    currency = stats["currency"]
    role = state.get("role") or "this role"
    location = state.get("location") or "the searched market"
    top_skill = stats["top_skills"][0]["skill"] if stats["top_skills"] else None
    summary = (
        f"The {role} market in {location} shows {total} relevant postings "
        f"from {stats['distinct_companies']} companies in this sample."
    )
    if "salary_median_annual" in stats:
        summary += (
            f" Median annual pay is {_money(stats['salary_median_annual'], currency)} "
            f"across the {stats['salary_disclosed_count']} postings that disclose pay."
        )
    if top_skill:
        item = stats["top_skills"][0]
        summary += (
            f" {top_skill} is the most requested skill, in {item['share_pct']}% "
            "of postings."
        )
    recommendations = []
    if top_skill:
        recommendations.append(
            f"Screen for {top_skill} first; it is the closest thing to a "
            "table-stakes skill in this sample."
        )
    if "salary_median_annual" in stats:
        recommendations.append(
            f"Budget around the median of {_money(stats['salary_median_annual'], currency)} "
            f"and expect negotiation up to {_money(stats['salary_p75_annual'], currency)} "
            "for strong candidates."
            + ("" if stats["salary_disclosed_count"] >= 20 else
               f" Treat this as directional only: just "
               f"{stats['salary_disclosed_count']} postings disclose pay.")
        )
    if stats["salary_disclosure_pct"] < 50:
        recommendations.append(
            "Most postings hide pay, so publishing a range is a cheap way "
            "to stand out to candidates comparing offers."
        )
    if total < 30:
        recommendations.append(
            "The sample is thin even after broadening. Treat figures as "
            "directional and widen location or seniority before committing."
        )
    recommendations.append(
        "Re-run this scout monthly; demand and skill mix move faster "
        "than annual salary surveys."
    )
    if total >= 50:
        label = "Strong demand"
        rationale = (
            f"{total} postings across {stats['distinct_companies']} companies "
            "means candidates have options; move fast and expect competition."
        )
    elif total >= 20:
        label = "Moderate demand"
        rationale = (
            f"{total} postings is a real but not crowded market; a focused "
            "search should surface candidates without a bidding war."
        )
    else:
        label = "Thin market"
        rationale = (
            f"Only {total} postings found, so supply looks scarce or the "
            "role title may differ from what employers use."
        )
    return summary, recommendations, label, rationale


def write_brief(state: ScoutState) -> dict[str, Any]:
    stats = state["stats"]
    summary, recommendations, label, rationale = _template_prose(state)
    llm = get_llm()
    if llm is not None:
        # The model writes prose from computed stats only. Insights and
        # every number stay deterministic even when Gemini is present.
        result = structured(
            llm, BriefProse,
            prompts.BRIEF_PROSE_PROMPT.format(
                request=state["request_raw"], stats=json.dumps(stats)
            ),
        )
        if result is not None:
            summary = result.summary
            recommendations = result.recommendations
            rationale = result.outlook_rationale
    clarity = Clarity(**state.get("clarity", {}))
    assumptions = list(state.get("assumptions", []))
    if stats.get("salary_converted_count"):
        assumptions.append(
            f"{stats['salary_converted_count']} salaries were converted into "
            f"{stats['currency']} with approximate static exchange rates."
        )
    if stats.get("salary_predicted_count"):
        assumptions.append(
            f"{stats['salary_predicted_count']} of the salaries are Adzuna "
            "predictions rather than employer disclosed figures, so treat "
            "the salary range as an estimate."
        )
    if state.get("source_used") == "adzuna":
        assumptions.append(
            "Adzuna returns short description snippets, so skill shares "
            "are lower bounds: a skill missing from a snippet may still "
            "be required in the full posting."
        )
    if state.get("source_used") == "fixture":
        assumptions.append(
            "Sample data source is the bundled synthetic fixture dataset, "
            "not live postings. Add Adzuna keys to .env to regenerate "
            "this brief from live data."
        )
    brief = TalentBrief(
        request=state["request_raw"],
        role=state.get("role") or "Unspecified role",
        location=state.get("location") or "Anywhere",
        seniority=state.get("seniority") or "",
        summary=summary,
        stats=stats,
        insights=_build_insights(state),
        recommendations=recommendations,
        hiring_outlook=HiringOutlook(label=label, rationale=rationale),
        run_notes=RunNotes(
            source=state.get("source_used", "unknown"),
            llm_provider=state.get("llm_provider", llm_provider()),
            api_calls_used=state.get("api_calls_used", 0),
            cache_hits=state.get("cache_hits", 0),
            fetch_attempts=state.get("fetch_attempts", 0),
            questions_asked=clarity.questions,
            answers_given=clarity.answers,
            broadening_notes=state.get("broadening_notes", []),
            assumptions=assumptions,
            errors=state.get("errors", []),
        ),
    )
    return {"brief": brief.model_dump()}
