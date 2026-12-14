# Talent Market Scout: one-page write-up

## What it does

You give it a hiring question in plain words, like "Data Analyst in
Bangalore, mid-level, hybrid" or just "Engineer in Texas". It fetches
live job postings, analyses them, and writes a talent market brief in
JSON and Markdown: demand, pay with a median and middle 50 percent,
top skills, confidence tagged insights, recommendations, and a hiring
outlook. If the question is too vague to search, it pauses and asks.

## Architecture

Eight LangGraph nodes: intake, assess_clarity, clarify, plan_search,
fetch_postings, broaden, analyse_batches, write_brief. Two conditional
edges carry the control flow. Clarify-or-skip routes vague requests to
the pause and clear ones straight to search. Enough-postings-or-broaden
sends thin results (under 30 relevant postings) back through a widening
step, capped at 2 retries, then analyses whatever exists and says so.
State is one typed schema, so every field has an obvious writer and
readers. The jobs API is a LangChain `@tool` with provider routing:
Adzuna when keys exist, else the free Remotive API, else a bundled
synthetic fixture. The source is always labelled in run notes.

The decision that carries output quality: the model never does
arithmetic. Demand, medians, disclosure share, and skill counts merged
across spelling variants are computed in plain Python from the
postings, in batches of 50 so 200 plus postings are routine. Gemini
judges clarity, suggests title variants, extracts skills per batch,
and writes prose from the computed statistics. Every number traces to
postings, and the same input gives the same numbers. Confidence tags
are fixed thresholds, High at 50 plus postings, Medium at 20 to 49,
Low under 20, and every insight carries its posting count.

## The pause

Clarify calls LangGraph's `interrupt()` with 1 to 3 targeted
questions. The MemorySaver checkpointer saves state under the run's
thread id, the CLI asks the questions, and `Command(resume=answers)`
on the same thread continues exactly where it stopped. Answers merge
into state and clarity is assessed once more. One round is the cap: a
vague answer becomes a stated assumption in run notes instead of an
endless question loop. In the ambiguous sample, "Engineer in Texas"
paused, asked which type of engineer and what seniority, and resumed
as Backend Engineer, mid-level, producing a 37 posting Texas brief.

## Robustness and honest failure modes

API failures and rate limits return typed failures into state, never
crash the run, and trigger labelled fallbacks. The Adzuna account here
allows 25 test calls, so responses are cached on disk by query hash,
pages are planned at 50 postings per call, calls are counted in run
notes, and nothing blind-retries. A repeat run costs zero calls.
Without any keys, a deterministic offline fallback still runs the
whole graph and labels itself offline.

Known weaknesses, stated in the briefs themselves: Adzuna description
snippets are short, so skill shares are lower bounds. Salary data can
be very thin (2 of 66 Bangalore postings) or mostly Adzuna predictions
(27 of 37 in Texas), so salary insights carry Low or Medium confidence
and predicted salaries are flagged. Keyword search returns off-target
titles, handled by a client side relevance filter. Skill extraction
misses paraphrases and cannot rank must-haves over nice-to-haves.

## What is next

A plan-approval pause before spending API calls, parallel batch
analysis via the Send API, cross-run memory with the LangGraph Store
to show demand movement over time, and full description fetching for
top postings to lift skill recall.
