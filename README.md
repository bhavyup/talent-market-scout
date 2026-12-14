# Talent Market Scout

A LangGraph agent that scouts a talent market and writes a structured
hiring brief. Ask it about a role and a place, and it fetches live job
postings, analyses them in batches, and produces a brief in JSON and
Markdown with demand, pay, top skills, confidence tagged insights,
recommendations, and a hiring outlook.

Built for the Joveo AI Enablement Engineer Fellowship assessment.
AI tools were used, as the brief allows.

## The one design rule

The model never does arithmetic. Every number in the brief, demand
counts, salary median and middle 50 percent, pay disclosure share,
skill counts merged across spelling variants, is computed in plain
Python from the fetched postings, so every figure traces back to real
postings. The LLM does language work only: judging whether a request
is clear, suggesting title variants, extracting skills per batch, and
writing prose from statistics that code already computed.

## Architecture

```mermaid
flowchart TD
    START --> intake --> assess_clarity
    assess_clarity -->|clarify-or-skip: vague| clarify
    clarify -->|resume with answers| assess_clarity
    assess_clarity -->|clarify-or-skip: clear| plan_search
    plan_search --> fetch_postings
    fetch_postings -->|enough-postings-or-broaden: 30+| analyse_batches
    fetch_postings -->|enough-postings-or-broaden: thin| broaden
    broaden -->|max 2 retries| fetch_postings
    analyse_batches --> write_brief --> END
```

Nodes, in order:

1. `intake` parses the raw request into typed fields: role, location,
   seniority, work mode, currency.
2. `assess_clarity` judges whether the request is specific enough. A
   clear request needs a specific role, a location, and a seniority.
3. `clarify` is the human in the loop pause. It calls `interrupt()`
   with 1 to 3 targeted questions. State is checkpointed under the
   run's thread id, and `Command(resume=answers)` on the same thread
   continues exactly there. One clarify round is the hard cap, so a
   vague answer becomes a stated assumption instead of an endless loop.
4. `plan_search` builds title variants, location, country, and target
   count.
5. `fetch_postings` calls the jobs API through a LangChain `@tool`
   (`fetch_jobs` in `src/scout/tools.py`), dedupes by posting id and
   by title, company, and location, and records failures in state
   instead of crashing.
6. `broaden` widens the search when fewer than 30 relevant postings
   come back: first broader titles and no seniority filter, then a
   wider location. Hard cap of 2 retries, then the brief says the
   market is thin and shows its working.
7. `analyse_batches` processes postings in batches of 50, so 200 or
   more postings are routine. Skills are extracted per batch and
   merged, salaries are normalised to annual in one currency.
8. `write_brief` builds the Pydantic brief and renders JSON and
   Markdown from the same model, so the two can never disagree.

Exactly two conditional edges, the two named in the diagram. The
checkpointer is LangGraph's `MemorySaver`, one thread id per run.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env   # then fill in your keys
```

Keys in `.env` (never commit this file, it is gitignored):

- `ADZUNA_APP_ID` and `ADZUNA_APP_KEY` from developer.adzuna.com.
- `GOOGLE_API_KEY` for Gemini. `GEMINI_MODEL` overrides the model.

No keys at all still works. Without Adzuna keys the tool falls back
to the free Remotive API, then to a bundled synthetic fixture dataset.
Without a Gemini key, a deterministic offline fallback runs the whole
graph: rule based clarity, dictionary skill extraction, template brief
prose. The source and the LLM provider are always labelled in the
brief's run notes. Fixture data is never dressed up as live data.

## Run it

Clear request, goes straight to search:

```bash
python -m scout "Data Analyst in Bangalore, mid-level, hybrid" --out samples/clear
```

Ambiguous request, pauses and asks questions in the terminal:

```bash
python -m scout "Engineer in Texas" --out samples/ambiguous
```

Same run, non-interactive, answers supplied up front:

```bash
python -m scout "Engineer in Texas" \
  --answers '{"role": "Backend Engineer", "seniority": "mid-level"}' \
  --out samples/ambiguous
```

Offline demo, no keys, no network:

```bash
python -m scout "Data Analyst in Bangalore, mid-level, hybrid" --source fixture
```

Useful flags: `--source auto|adzuna|remotive|fixture`,
`--country in|us|gb`, `--target 200`, `--answers` as a JSON string or
a path to a JSON file. Output lands in the `--out` directory as
`brief.md`, `brief.json`, and `run-notes.json`.

## Sample runs in this repo

Both samples were generated with live Adzuna data and Gemini, then
regenerated from the disk cache, which is why their run notes show
0 API calls and several cache hits. The first live generation of each
sample used 2 Adzuna calls (100 postings at 50 per call).

- `samples/clear`: "Data Analyst in Bangalore, mid-level, hybrid".
  66 postings from 53 companies after one broaden retry. Median pay
  INR 1,700,000, tagged Low confidence because only 2 of 66 postings
  carry salary data. Top skills ETL and SQL. Strong demand outlook.
- `samples/ambiguous`: "Engineer in Texas" paused, asked which type
  of engineer and what seniority, resumed with Backend Engineer and
  mid-level. 37 postings from 23 companies, median pay USD 134,735,
  Medium confidence, with 27 of 37 salaries flagged as Adzuna
  predictions rather than employer disclosed figures.

## Design decisions worth asking about

- Deterministic stats outside the LLM, covered above. It is the main
  output quality decision.
- 30 posting threshold for broadening. Below 30, a median and skill
  shares swing too much with each new posting to quote confidently.
- Confidence tags are fixed thresholds: High at 50 or more postings
  behind an insight, Medium at 20 to 49, Low under 20. Every insight
  carries its posting count, so the tag is checkable.
- Adzuna call budget. The account used here is on a 25 test call
  plan, so every Adzuna response is cached on disk keyed by a hash of
  the query parameters, calls are counted in run notes, pages are
  planned before calling (50 postings per call), and a failed call is
  never blind-retried. A repeat run with the same query costs zero
  calls. Cache keys exclude credentials.
- Client side relevance filter. Adzuna keyword search matches
  descriptions, so a Data Analyst query can return Structural
  Engineer postings. Titles must contain a title variant or at least
  two role words, relaxing to one role word after broadening.
- Salary honesty. Undisclosed pay is counted, never guessed. Hourly
  and monthly pay is converted to annual. Mixed currencies are
  converted with approximate static rates and labelled. Adzuna
  predicted salaries are flagged as predictions.
- Failures are data. API errors, fallbacks, assumptions, broadening
  steps, and the clarify questions and answers all land in run notes
  instead of vanishing.

## Tests

```bash
python -m pytest -q
```

18 tests cover salary normalisation, percentiles, confidence
thresholds, skill variant merging, dedupe, provider fallback with
mocked HTTP, Adzuna caching and typed failures, clarify routing
(clear skips, ambiguous pauses and resumes on the same thread, one
round cap), the broaden cap at 2 retries, batch analysis over 240
postings, and JSON and Markdown consistency. Tests run offline and
never need keys.

The fixture dataset (`data/fixture_postings.json`, 292 postings with
deliberate duplicates and missing salaries) is generated by
`scripts/generate_fixture.py` with a fixed seed, so it is fully
reproducible: `python scripts/generate_fixture.py`.

## Limitations

- Adzuna returns short description snippets, so skill shares are
  lower bounds. A skill missing from a snippet may still be required
  in the full posting.
- Salary data is thin in some markets (2 of 66 in the Bangalore
  sample) and largely predicted in others (27 of 37 in Texas). The
  brief tags confidence accordingly, but no tagging fixes thin data.
- Skill extraction, LLM or dictionary, misses paraphrased skills and
  cannot tell a must-have from a nice-to-have.
- The clarify pause is one round by design. A second round would
  help truly vague requests, at the cost of a possible loop.
- Remotive is remote-only and global, so it is a fallback, not a
  location-accurate source.
- Exchange rates for mixed currencies are approximate and static.

## What is next

- A second human in the loop pause to approve the search plan before
  spending API calls.
- Parallel batch analysis with the LangGraph Send API.
- Cross-run memory with the LangGraph Store, so repeat scouts can
  show demand movement over time.
- Full description fetching for top postings to lift skill recall.
