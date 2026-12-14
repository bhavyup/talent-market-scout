"""Generate the synthetic fixture dataset, deterministically.

Run: python scripts/generate_fixture.py

The fixture exists so tests and the offline demo run anywhere, with no
API keys. It is synthetic data with a fixed seed, labelled "fixture"
in every brief that uses it. It is never presented as live market
data. Real runs use Adzuna (keys in .env) or Remotive.

Shape: 280 unique postings across roles and locations, plus 12 exact
duplicates so dedupe has something real to remove. About 30 percent
of postings hide pay, because real boards do. Some salaries are
monthly or hourly, so normalisation has something to convert.
"""

import json
import random
from pathlib import Path

SEED = 42
OUTPUT = Path(__file__).resolve().parents[1] / "data" / "fixture_postings.json"

# role, count, locations, currency, annual salary range, skill pool,
# title variants employers use
SEGMENTS = [
    (
        "Data Analyst", 70, ["Bangalore, India", "Bengaluru, India"], "INR",
        (600_000, 2_400_000),
        ["SQL", "Python", "Excel", "Tableau", "Power BI", "Statistics", "Pandas", "dbt"],
        ["Data Analyst", "Senior Data Analyst", "Data Analyst", "Business Data Analyst"],
    ),
    (
        "Data Analyst", 30, ["Mumbai, India", "Pune, India", "Hyderabad, India", "Delhi, India"],
        "INR", (550_000, 2_000_000),
        ["SQL", "Excel", "Power BI", "Python", "Tableau", "Statistics"],
        ["Data Analyst", "Junior Data Analyst", "Data Analyst"],
    ),
    (
        "Backend Engineer", 55, ["Austin, Texas", "Dallas, Texas", "Houston, Texas"], "USD",
        (95_000, 190_000),
        ["Java", "Spring Boot", "Python", "AWS", "Docker", "Kubernetes", "REST APIs",
         "Microservices", "PostgreSQL", "Kafka", "System Design"],
        ["Backend Engineer", "Senior Backend Engineer", "Backend Software Engineer",
         "Software Engineer, Backend"],
    ),
    (
        "Backend Engineer", 25, ["Seattle, Washington", "Denver, Colorado", "Remote, US"],
        "USD", (100_000, 200_000),
        ["Go", "Python", "AWS", "Kubernetes", "REST APIs", "Redis", "Microservices"],
        ["Backend Engineer", "Senior Backend Engineer"],
    ),
    (
        "Frontend Engineer", 35, ["Bangalore, India", "Remote, India"], "INR",
        (700_000, 2_800_000),
        ["JavaScript", "TypeScript", "React", "Node.js", "Git", "CI/CD"],
        ["Frontend Engineer", "React Developer", "Senior Frontend Engineer"],
    ),
    (
        "Data Scientist", 30, ["Bangalore, India", "Hyderabad, India"], "INR",
        (1_200_000, 3_600_000),
        ["Python", "Machine Learning", "SQL", "Statistics", "Spark", "Pandas"],
        ["Data Scientist", "Senior Data Scientist", "Applied Data Scientist"],
    ),
    (
        "DevOps Engineer", 20, ["Pune, India", "Bangalore, India", "Remote, India"], "INR",
        (900_000, 3_000_000),
        ["AWS", "Docker", "Kubernetes", "Terraform", "Linux", "CI/CD", "Python"],
        ["DevOps Engineer", "Site Reliability Engineer", "Platform Engineer"],
    ),
    (
        "Product Manager", 15, ["Mumbai, India", "Bangalore, India"], "INR",
        (1_800_000, 4_500_000),
        ["SQL", "Excel", "Statistics", "Tableau"],
        ["Product Manager", "Senior Product Manager"],
    ),
]

COMPANY_PREFIXES = [
    "Northwind", "Acme", "Vertex", "Bluepeak", "Kite", "Orchard", "Nimbus",
    "Ferrostack", "Lumen", "Quantia", "Harbor", "Zephyr", "Copperline",
    "Atlas", "Fernway", "Solstice", "Mosaic", "Pinnacle", "Drift", "Ember",
    "Juniper", "Cobalt", "Marigold", "Tundra", "Velvet", "Onyx", "Saffron",
    "Beacon", "Cinder", "Alder",
]
COMPANY_SUFFIXES = ["Labs", "Analytics", "Systems", "Financial", "Health",
                    "Cloud", "Retail", "Logistics", "AI", "Mobility"]
# 300 possible companies, so title + company + location stays mostly
# unique and dedupe only removes the deliberate duplicates.
COMPANIES = [f"{p} {s}" for p in COMPANY_PREFIXES for s in COMPANY_SUFFIXES]

# Spelling variants written into descriptions, so skill merging across
# variants is exercised by real fixture text, not just unit tests.
VARIANT_SPELLINGS = {
    "React": ["React", "React.js", "reactjs"],
    "Node.js": ["Node.js", "nodejs"],
    "Kubernetes": ["Kubernetes", "k8s"],
    "SQL": ["SQL", "PostgreSQL", "postgres"],
    "JavaScript": ["JavaScript", "JS"],
    "Power BI": ["Power BI", "powerbi"],
    "Machine Learning": ["machine learning", "scikit-learn"],
    "REST APIs": ["REST APIs", "RESTful services"],
}


def describe(rng: random.Random, role: str, skills: list[str]) -> str:
    written = [rng.choice(VARIANT_SPELLINGS.get(s, [s])) for s in skills]
    return (
        f"We are hiring a {role} to join our team. "
        f"You will work with {', '.join(written[:-1])} and {written[-1]}. "
        f"Experience with {written[0]} is required. "
        "You will partner with product and engineering, own your work end to end, "
        "and communicate findings clearly to stakeholders."
    )


def salary_fields(rng: random.Random, currency: str, low: int, high: int) -> dict:
    if rng.random() < 0.30:
        return {"salary_min": None, "salary_max": None,
                "salary_currency": None, "salary_period": None}
    midpoint = rng.randint(low, high)
    spread = int(midpoint * rng.uniform(0.08, 0.20))
    salary_min, salary_max = midpoint - spread, midpoint + spread
    roll = rng.random()
    if roll < 0.10:
        return {"salary_min": round(salary_min / 12), "salary_max": round(salary_max / 12),
                "salary_currency": currency, "salary_period": "month"}
    if roll < 0.22 and currency == "USD":
        return {"salary_min": round(salary_min / 2080), "salary_max": round(salary_max / 2080),
                "salary_currency": currency, "salary_period": "hour"}
    return {"salary_min": salary_min, "salary_max": salary_max,
            "salary_currency": currency, "salary_period": "year"}


def main() -> None:
    rng = random.Random(SEED)
    postings = []
    counter = 0
    for role, count, locations, currency, (low, high), pool, titles in SEGMENTS:
        for _ in range(count):
            counter += 1
            # First two pool skills are the role's core skills and show
            # up in most postings, the way SQL does for data roles.
            skills = [s for s, p in zip(pool[:2], (0.92, 0.75))
                      if rng.random() < p]
            rest = [s for s in pool[2:] if s not in skills]
            skills += rng.sample(rest, k=min(len(rest), rng.randint(2, 4)))
            day = rng.randint(15, 30)
            postings.append({
                "id": f"fixture-{counter:04d}",
                "title": rng.choice(titles),
                "company": rng.choice(COMPANIES),
                "location": rng.choice(locations),
                **salary_fields(rng, currency, low, high),
                "description": describe(rng, role, skills),
                "url": f"https://example.com/jobs/fixture-{counter:04d}",
                "posted_date": f"2026-11-{day:02d}",
                "source": "fixture",
            })
    # Duplicates on purpose: same id and same title/company/location.
    postings.extend(dict(p) for p in rng.sample(postings, 12))
    rng.shuffle(postings)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(postings, indent=1), encoding="utf-8")
    print(f"Wrote {len(postings)} fixture postings to {OUTPUT}")


if __name__ == "__main__":
    main()
