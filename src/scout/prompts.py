"""All LLM prompts in one place, so they are easy to review and tune.

The rule that shapes every prompt here: the model does language work
only. It judges clarity, suggests title variants, extracts skills, and
writes prose from statistics that plain Python already computed. It is
never asked to count, average, or invent a number.
"""

CLARITY_PROMPT = """You judge whether a hiring market research request is specific
enough to search job postings for.

A request is clear only when all three are known:
1. A specific role (for example "Data Analyst" or "Backend Engineer",
   not just "Engineer" or "Developer").
2. A location (city, state, country, or remote).
3. A seniority level (junior, mid-level, senior, staff, or similar).

Request: {request}
Parsed so far: role={role}, location={location}, seniority={seniority}

If anything is missing or vague, verdict is needs_clarification and you
ask 1 to 3 short, targeted questions, one per missing piece. If all
three are known, verdict is clear and questions is empty."""

TITLE_VARIANTS_PROMPT = """List up to 5 job title variants employers actually use
for this role, including the role itself. Titles only, no seniority
prefixes, no explanations.

Role: {role}"""

SKILL_EXTRACTION_PROMPT = """Extract the concrete skills, tools, and technologies
named in each job posting below. Return one entry per posting id.
Use short canonical names (SQL, Python, React, Kubernetes). Ignore soft
skills and generic words like communication or teamwork.

Postings:
{postings}"""

BRIEF_PROSE_PROMPT = """Write the prose for a talent market brief from the
computed statistics below. Every number you mention must come from the
statistics exactly as given. Do not invent, round differently, or add
figures that are not there. Format money with commas, for example
INR 1,700,000, never 1700000.0. If fewer than 20 postings disclose
pay, say the salary figures are directional only and do not recommend
benchmarking offers against them. If salary_predicted_count is
above zero, call those salaries Adzuna predictions, never employer
disclosed. Note salary_disclosed_count includes the predicted ones,
so phrase it as salary data available for that many postings, of
which salary_predicted_count are predictions.

Request: {request}
Statistics (computed in code from real postings): {stats}

Write a 3 to 4 sentence summary, 3 to 5 concrete recommendations for a
hiring team, and a one or two sentence hiring outlook rationale."""
