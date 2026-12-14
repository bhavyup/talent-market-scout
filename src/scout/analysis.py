"""Deterministic analysis. The model never does arithmetic.

Every number in the brief is computed here, in plain Python, from the
fetched postings: demand count, salary median and middle 50 percent,
pay disclosure share, and skill counts merged across spelling variants.
That means every figure traces back to real postings, and the same
input always gives the same brief.
"""

import re
from collections import Counter
from typing import Any, Optional

from .state import Posting

# Canonical skill -> spelling variants seen in postings. Extraction maps
# every variant to the canonical name, so "React.js", "reactjs", and
# "React" count as one skill instead of three.
SKILL_VARIANTS: dict[str, list[str]] = {
    "SQL": ["sql", "mysql", "postgresql", "postgres", "t-sql", "pl/sql"],
    "Python": ["python"],
    "Excel": ["excel", "ms excel", "microsoft excel"],
    "Tableau": ["tableau"],
    "Power BI": ["power bi", "powerbi"],
    "Statistics": ["statistics", "statistical analysis", "a/b testing", "ab testing"],
    "Machine Learning": ["machine learning", "ml models", "scikit-learn", "sklearn"],
    "Java": ["java"],
    "Spring Boot": ["spring boot", "springboot"],
    "JavaScript": ["javascript", "js"],
    "TypeScript": ["typescript", "ts"],
    "React": ["react", "react.js", "reactjs"],
    "Node.js": ["node.js", "nodejs", "node"],
    "AWS": ["aws", "amazon web services"],
    "Azure": ["azure"],
    "GCP": ["gcp", "google cloud"],
    "Docker": ["docker"],
    "Kubernetes": ["kubernetes", "k8s"],
    "REST APIs": ["rest api", "rest apis", "restful"],
    "Microservices": ["microservices", "micro-services"],
    "Kafka": ["kafka"],
    "Spark": ["spark", "pyspark"],
    "Airflow": ["airflow"],
    "dbt": ["dbt"],
    "Snowflake": ["snowflake"],
    "BigQuery": ["bigquery"],
    "Git": ["git", "github"],
    "CI/CD": ["ci/cd", "cicd", "continuous integration"],
    "Go": ["golang"],
    "System Design": ["system design", "distributed systems"],
    "Pandas": ["pandas"],
    "Looker": ["looker"],
    "MongoDB": ["mongodb", "mongo"],
    "Redis": ["redis"],
    "Terraform": ["terraform"],
    "Linux": ["linux"],
    "ETL": ["etl", "elt"],
    "Databricks": ["databricks"],
    "Informatica": ["informatica"],
    "SAS": ["sas"],
    "Excel VBA": ["vba"],
}

# Rough static rates, units per 1 USD. Used only to bring mixed
# currencies into one before computing medians. Labelled as an
# approximation in the brief whenever a conversion happens.
UNITS_PER_USD = {"USD": 1.0, "INR": 83.0, "GBP": 0.79, "EUR": 0.92, "AUD": 1.52, "CAD": 1.36}

PERIOD_TO_ANNUAL = {"year": 1, "month": 12, "week": 52, "day": 260, "hour": 2080}


def canonical_skill(name: str) -> str:
    """Map a skill spelling to its canonical name, or title-case it."""
    lowered = name.strip().lower()
    for canonical, variants in SKILL_VARIANTS.items():
        if lowered == canonical.lower() or lowered in variants:
            return canonical
    return name.strip()


def extract_skills_dictionary(text: str) -> list[str]:
    """Offline skill extraction: dictionary match over title + description.

    This is the fallback when no LLM key is present. Word boundaries
    matter: without them "java" would match inside "javascript".
    """
    lowered = text.lower()
    found = []
    for canonical, variants in SKILL_VARIANTS.items():
        for variant in variants:
            pattern = r"(?<![a-z0-9])" + re.escape(variant) + r"(?![a-z0-9])"
            if re.search(pattern, lowered):
                found.append(canonical)
                break
    return found


def annual_salary(posting: Posting, target_currency: str) -> Optional[float]:
    """Normalise one posting salary to annual, in the target currency.

    Uses the midpoint of the disclosed range. Returns None when pay is
    undisclosed. Undisclosed pay is counted, never guessed.
    """
    if posting.salary_min is None and posting.salary_max is None:
        return None
    values = [v for v in (posting.salary_min, posting.salary_max) if v is not None]
    amount = sum(values) / len(values)
    amount *= PERIOD_TO_ANNUAL.get((posting.salary_period or "year").lower(), 1)
    currency = (posting.salary_currency or target_currency).upper()
    if currency != target_currency:
        if currency not in UNITS_PER_USD or target_currency not in UNITS_PER_USD:
            return None
        amount = amount / UNITS_PER_USD[currency] * UNITS_PER_USD[target_currency]
    return round(amount, 2)


def percentile(sorted_values: list[float], pct: float) -> float:
    """Linear interpolation percentile, the same method numpy uses."""
    if not sorted_values:
        raise ValueError("percentile of empty list")
    if len(sorted_values) == 1:
        return sorted_values[0]
    rank = (len(sorted_values) - 1) * pct / 100
    low = int(rank)
    high = min(low + 1, len(sorted_values) - 1)
    fraction = rank - low
    return sorted_values[low] * (1 - fraction) + sorted_values[high] * fraction


def confidence_for(posting_count: int) -> str:
    """Confidence tag thresholds, set before building and kept fixed.

    High: 50 or more postings behind the insight. Medium: 20 to 49.
    Low: under 20, directional only.
    """
    if posting_count >= 50:
        return "High"
    if posting_count >= 20:
        return "Medium"
    return "Low"


def dominant_currency(postings: list[Posting]) -> str:
    currencies = [
        p.salary_currency.upper()
        for p in postings
        if p.salary_currency and (p.salary_min is not None or p.salary_max is not None)
    ]
    if not currencies:
        return "USD"
    return Counter(currencies).most_common(1)[0][0]


def compute_stats(
    postings: list[Posting],
    skills_by_id: dict[str, list[str]],
    batches_processed: int = 1,
) -> dict[str, Any]:
    """All brief numbers, computed from the postings. No LLM involved."""
    total = len(postings)
    currency = dominant_currency(postings)
    salaries = sorted(
        value
        for value in (annual_salary(p, currency) for p in postings)
        if value is not None
    )
    disclosed = len(salaries)
    converted = sum(
        1
        for p in postings
        if p.salary_currency
        and p.salary_currency.upper() != currency
        and (p.salary_min is not None or p.salary_max is not None)
    )

    skill_counter: Counter[str] = Counter()
    for posting in postings:
        # One vote per posting per skill, so a posting that repeats
        # "SQL" five times still counts once.
        for skill in {canonical_skill(s) for s in skills_by_id.get(posting.id, [])}:
            skill_counter[skill] += 1
    top_skills = [
        {
            "skill": skill,
            "count": count,
            "share_pct": round(100 * count / total, 1) if total else 0.0,
        }
        for skill, count in skill_counter.most_common(12)
    ]

    companies = Counter(p.company for p in postings if p.company != "Unknown")
    locations = Counter(p.location for p in postings if p.location)

    stats: dict[str, Any] = {
        "total_postings": total,
        "batches_processed": batches_processed,
        "batch_size": 50,
        "currency": currency,
        "salary_disclosed_count": disclosed,
        "salary_predicted_count": sum(
            1 for p in postings if p.salary_is_predicted
            and (p.salary_min is not None or p.salary_max is not None)
        ),
        "salary_disclosure_pct": round(100 * disclosed / total, 1) if total else 0.0,
        "salary_converted_count": converted,
        "top_skills": top_skills,
        "distinct_companies": len(companies),
        "top_companies": [
            {"company": name, "count": count} for name, count in companies.most_common(8)
        ],
        "top_locations": [
            {"location": name, "count": count} for name, count in locations.most_common(8)
        ],
    }
    if salaries:
        stats["salary_median_annual"] = round(percentile(salaries, 50), 2)
        stats["salary_p25_annual"] = round(percentile(salaries, 25), 2)
        stats["salary_p75_annual"] = round(percentile(salaries, 75), 2)
        stats["salary_min_annual"] = salaries[0]
        stats["salary_max_annual"] = salaries[-1]
    return stats
