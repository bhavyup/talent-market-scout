"""Command line entry point: python -m scout "Data Analyst in Bangalore"

Streams node updates so you can watch the graph move. When the graph
pauses at the clarify interrupt, the CLI asks the questions in the
terminal (or takes --answers for non-interactive runs) and resumes
the same thread with Command(resume=answers).
"""

import argparse
import json
import re
import sys
import uuid
from pathlib import Path

from dotenv import load_dotenv
from langgraph.types import Command

from .brief import TalentBrief, render_markdown
from .graph import build_graph

NODE_LABELS = {
    "intake": "Reading your request",
    "assess_clarity": "Checking the request is specific enough",
    "clarify": "Resumed with your answers merged into state",
    "plan_search": "Planning the search",
    "fetch_postings": "Fetching postings",
    "broaden": "Too few postings, broadening the search",
    "analyse_batches": "Analysing postings in batches of 50",
    "write_brief": "Writing the brief",
}


def _load_answers(raw: str | None) -> dict | None:
    """--answers accepts a JSON string or a path to a JSON file."""
    if not raw:
        return None
    path = Path(raw)
    text = path.read_text(encoding="utf-8") if path.exists() else raw
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("--answers must be a JSON object")
    return data


def _answers_for(questions: list[str], supplied: dict | None) -> dict:
    """Match supplied answers to questions, or prompt in the terminal."""
    answers = {}
    for question in questions:
        if supplied:
            if question in supplied:
                answers[question] = supplied[question]
                continue
            # Convenience keys: role, location, seniority.
            lowered = question.lower()
            synonyms = {"role": ("role", "type of", "specific"),
                        "location": ("location", "where"),
                        "seniority": ("seniority", "level")}
            for key, words in synonyms.items():
                if any(w in lowered for w in words) and key in supplied:
                    answers[question] = supplied[key]
                    break
            if question in answers:
                continue
        if not sys.stdin.isatty():
            raise SystemExit(
                "The scout paused to ask questions but there is no "
                "terminal to answer in. Re-run with --answers, for "
                'example --answers \'{"role": "Backend Engineer", '
                '"seniority": "mid-level"}\'.'
            )
        print(f"\n  ? {question}")
        answers[question] = input("  > ").strip()
    return answers


def run(request: str, source: str, country: str | None, target: int,
        supplied_answers: dict | None) -> dict:
    """Run one scout thread to completion, handling the pause."""
    graph = build_graph()
    config = {"configurable": {"thread_id": f"scout-{uuid.uuid4().hex[:8]}"}}
    state: dict = {
        "request_raw": request,
        "source_preference": source,
        "target_count": target,
    }
    if country:
        state["country"] = country
    payload: object = state
    final: dict = {}
    while True:
        interrupt_payload = None
        for update in graph.stream(payload, config=config, stream_mode="updates"):
            for node, delta in update.items():
                if node == "__interrupt__":
                    interrupt_payload = delta[0].value
                    continue
                print(f"  [{node}] {NODE_LABELS.get(node, node)}")
                if isinstance(delta, dict):
                    final.update(delta)
        if interrupt_payload is None:
            break
        questions = interrupt_payload.get("questions", [])
        print("\nThe scout needs a little more detail before searching:")
        answers = _answers_for(questions, supplied_answers)
        print("\nThanks, resuming the same run.\n")
        payload = Command(resume=answers)
    # The streamed deltas are partial; read the checkpointed final
    # state so nothing is missing.
    return graph.get_state(config).values


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(
        prog="scout",
        description="Scout a talent market and write a structured brief.",
    )
    parser.add_argument("request", help='e.g. "Data Analyst in Bangalore, mid-level, hybrid"')
    parser.add_argument("--source", choices=["auto", "adzuna", "remotive", "fixture"],
                        default="auto", help="jobs provider (default: auto)")
    parser.add_argument("--country", default=None,
                        help="Adzuna country code, e.g. in, us, gb")
    parser.add_argument("--out", default=None, help="output directory")
    parser.add_argument("--answers", default=None,
                        help="JSON string or file with answers for the clarify pause")
    parser.add_argument("--target", type=int, default=100,
                        help="target number of postings (default: 100)")
    args = parser.parse_args(argv)

    print(f"\nTalent Market Scout: {args.request}\n")
    final = run(args.request, args.source, args.country, args.target,
                _load_answers(args.answers))
    brief = TalentBrief(**final["brief"])

    slug = re.sub(r"[^a-z0-9]+", "-", args.request.lower()).strip("-")[:60]
    out_dir = Path(args.out) if args.out else Path("output") / slug
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "brief.json").write_text(
        json.dumps(brief.model_dump(), indent=2), encoding="utf-8"
    )
    (out_dir / "brief.md").write_text(render_markdown(brief), encoding="utf-8")
    (out_dir / "run-notes.json").write_text(
        json.dumps(brief.run_notes.model_dump(), indent=2), encoding="utf-8"
    )

    stats = brief.stats
    print(f"\nDone. {stats['total_postings']} postings analysed "
          f"(source: {brief.run_notes.source}, "
          f"LLM: {brief.run_notes.llm_provider}, "
          f"API calls: {brief.run_notes.api_calls_used}).")
    print(f"Hiring outlook: {brief.hiring_outlook.label}")
    print(f"Brief: {out_dir / 'brief.md'}")
    print(f"JSON:  {out_dir / 'brief.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
