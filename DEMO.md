# Demo walkthrough script (2 to 3 minutes)

Goal: show the pause, the resume, the brief, and one number traced
back to the postings behind it. Everything runs from the repo root
with the venv active and keys in `.env`. If the network or keys fail
on the day, every command below also works with `--source fixture`
added, fully offline.

## Before you start (30 seconds, off camera or as intro)

```bash
source .venv/bin/activate
python -m pytest -q
```

Say: "18 tests, all offline. They cover the pause and resume, the
broaden cap, batching over 240 postings, and the stats maths."

## 1. The ambiguous request pauses (about 60 seconds)

```bash
python -m scout "Engineer in Texas"
```

Say while it runs: "Engineer in Texas is too vague to search. Watch
the graph: intake, assess_clarity, then it stops. That stop is
LangGraph's interrupt() in the clarify node, with state checkpointed
under this run's thread id."

It asks two questions. Answer:

- Which type of engineer: `Backend Engineer`
- Seniority: `mid-level`

Say: "My answers go back as Command(resume=answers) on the same
thread, merge into state, and the graph continues from the pause,
not from the start. One clarify round is the cap, so it can never
loop asking questions."

## 2. The brief (about 45 seconds)

Open the printed `brief.md` path. Point at, in order:

- Summary and market at a glance: postings, companies, salary data.
- Top skills table.
- Insights with confidence tags and posting counts.
- Hiring outlook.
- Run notes: source, LLM provider, API calls used, the questions
  asked and my answers, assumptions and errors.

Say: "JSON and Markdown render from the same Pydantic model, so they
cannot disagree. Run notes are the honesty section: where the data
came from, what it cost, what went wrong."

## 3. Trace one number (about 30 seconds)

Pick the salary median insight. Say: "This median is computed in
plain Python in analysis.py from the postings that carry salary data,
normalised to annual. The model never does arithmetic, it only writes
prose from statistics code already computed. The confidence tag comes
from fixed thresholds, 50 plus postings is High, 20 to 49 Medium,
under 20 Low, and the posting count is printed next to every insight
so you can check the tag. Where Adzuna predicted the salary instead
of the employer disclosing it, the brief flags that too."

## 4. The clear request and broadening (about 30 seconds)

```bash
python -m scout "Data Analyst in Bangalore, mid-level, hybrid"
```

Say: "A clear request skips the pause entirely. This one first came
back under 30 relevant postings, so the enough-postings-or-broaden
edge widened the titles and retried, capped at 2 retries. Adzuna
responses are cached on disk, so repeat runs cost zero of my 25 test
calls, and the call count is in the run notes."

## Closing line (10 seconds)

"Working core first: graph, pause, tool, deterministic analysis,
structured brief. Next would be a plan-approval pause, parallel
batches with the Send API, and cross-run memory."
