from scout.analysis import (
    annual_salary,
    canonical_skill,
    compute_stats,
    confidence_for,
    extract_skills_dictionary,
    percentile,
)
from scout.state import Posting


def posting(**kwargs):
    defaults = dict(id="p1", title="Data Analyst", company="Acme",
                    location="Bangalore, India", description="SQL and Python")
    defaults.update(kwargs)
    return Posting(**defaults)


def test_percentile_median_and_quartiles():
    values = [10.0, 20.0, 30.0, 40.0, 50.0]
    assert percentile(values, 50) == 30.0
    assert percentile(values, 25) == 20.0
    assert percentile(values, 75) == 40.0


def test_salary_normalisation_periods():
    monthly = posting(salary_min=100_000, salary_max=100_000,
                      salary_currency="INR", salary_period="month")
    hourly = posting(salary_min=50, salary_max=50,
                     salary_currency="USD", salary_period="hour")
    assert annual_salary(monthly, "INR") == 1_200_000
    assert annual_salary(hourly, "USD") == 104_000


def test_salary_currency_conversion_and_undisclosed():
    usd = posting(salary_min=100_000, salary_max=100_000,
                  salary_currency="USD", salary_period="year")
    assert annual_salary(usd, "INR") == 8_300_000
    assert annual_salary(posting(), "INR") is None


def test_confidence_thresholds():
    assert confidence_for(50) == "High"
    assert confidence_for(49) == "Medium"
    assert confidence_for(20) == "Medium"
    assert confidence_for(19) == "Low"
    assert confidence_for(0) == "Low"


def test_skill_variants_merge():
    assert canonical_skill("React.js") == "React"
    assert canonical_skill("reactjs") == "React"
    assert canonical_skill("k8s") == "Kubernetes"
    assert canonical_skill("postgres") == "SQL"


def test_dictionary_extraction_word_boundaries():
    skills = extract_skills_dictionary("JavaScript and React.js, some postgres")
    assert "JavaScript" in skills
    assert "Java" not in skills  # must not match inside JavaScript
    assert "React" in skills
    assert "SQL" in skills


def test_compute_stats_numbers_trace_to_postings():
    postings = [
        posting(id=f"p{i}", salary_min=1_000_000 + i * 100_000,
                salary_max=1_000_000 + i * 100_000,
                salary_currency="INR", salary_period="year")
        for i in range(5)
    ] + [posting(id="hidden")]  # undisclosed pay, counted not guessed
    skills = {p.id: ["SQL", "postgres"] for p in postings}
    stats = compute_stats(postings, skills)
    assert stats["total_postings"] == 6
    assert stats["salary_disclosed_count"] == 5
    assert stats["salary_median_annual"] == 1_200_000
    sql = next(s for s in stats["top_skills"] if s["skill"] == "SQL")
    assert sql["count"] == 6  # variants merged, one vote per posting
