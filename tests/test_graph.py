import json

import pytest
from langgraph.types import Command

from scout import nodes
from scout.brief import TalentBrief, render_markdown
from scout.graph import build_graph


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    # Tests never depend on a real LLM key being present.
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("ADZUNA_APP_ID", raising=False)
    monkeypatch.delenv("ADZUNA_APP_KEY", raising=False)


def run_graph(request, source="fixture", target=100):
    graph = build_graph()
    config = {"configurable": {"thread_id": "test-thread"}}
    result = graph.invoke(
        {"request_raw": request, "source_preference": source,
         "target_count": target},
        config=config,
    )
    return graph, config, result


def test_clear_request_skips_clarify():
    _, _, result = run_graph("Data Analyst in Bangalore, mid-level, hybrid")
    assert "__interrupt__" not in result
    brief = TalentBrief(**result["brief"])
    assert brief.stats["total_postings"] >= 30
    assert brief.run_notes.questions_asked == []
    assert brief.run_notes.source == "fixture"
    assert brief.run_notes.llm_provider == "offline"


def test_ambiguous_request_pauses_and_resumes_same_thread():
    graph, config, result = run_graph("Engineer in Texas")
    assert "__interrupt__" in result
    questions = result["__interrupt__"][0].value["questions"]
    assert 1 <= len(questions) <= 3
    answers = {
        "role": "Backend Engineer",
        "seniority": "mid-level",
        "location": "Texas",
    }
    # Map convenience answers onto the exact questions asked.
    mapped = {}
    for question in questions:
        for key, value in answers.items():
            if key in question.lower():
                mapped[question] = value
    resumed = graph.invoke(Command(resume=mapped), config=config)
    assert "__interrupt__" not in resumed
    brief = TalentBrief(**resumed["brief"])
    assert brief.role == "Backend Engineer"
    assert brief.run_notes.questions_asked == questions
    assert brief.stats["total_postings"] >= 30


def test_clarify_cap_one_round_even_with_vague_answers():
    graph, config, result = run_graph("Engineer")
    questions = result["__interrupt__"][0].value["questions"]
    vague = {q: "not sure" for q in questions}
    resumed = graph.invoke(Command(resume=vague), config=config)
    # No second pause: the cap turns ambiguity into a stated assumption.
    assert "__interrupt__" not in resumed
    brief = TalentBrief(**resumed["brief"])
    assert any("Clarified once" in a for a in brief.run_notes.assumptions)


def test_broaden_caps_at_two_retries(monkeypatch):
    # A market that stays thin no matter how wide we search: fetch,
    # broaden, broaden, then analyse what exists without looping.
    thin = [
        {"id": f"thin-{i}", "title": "Data Analyst", "company": f"Co {i}",
         "location": "Bangalore, India", "salary_min": None,
         "salary_max": None, "salary_currency": None, "salary_period": None,
         "description": "SQL", "url": "", "posted_date": "2026-11-20",
         "source": "fixture"}
        for i in range(5)
    ]

    class FakeTool:
        def invoke(self, args):
            return {"ok": True, "error": None, "postings": thin,
                    "api_calls_used": 0, "cache_hits": 0, "source": "fixture"}

    monkeypatch.setattr(nodes, "fetch_jobs", FakeTool())
    _, _, result = run_graph("Data Analyst in Bangalore, mid-level, hybrid")
    assert result["fetch_attempts"] == 3
    assert result["broaden_count"] == 2
    brief = TalentBrief(**result["brief"])
    assert brief.stats["total_postings"] == 5
    assert brief.hiring_outlook.label == "Thin market"
    assert len(brief.run_notes.broadening_notes) == 2


def test_batch_analysis_handles_200_plus_postings():
    postings = [
        {
            "id": f"bulk-{i}", "title": "Data Analyst", "company": f"Co {i % 20}",
            "location": "Bangalore, India",
            "salary_min": 1_000_000, "salary_max": 1_400_000,
            "salary_currency": "INR", "salary_period": "year",
            "description": "SQL, Python and Tableau", "url": "",
            "posted_date": "2026-11-20", "source": "fixture",
        }
        for i in range(240)
    ]
    update = nodes.analyse_batches({"postings": postings})
    stats = update["stats"]
    assert stats["total_postings"] == 240
    assert stats["batches_processed"] == 5  # ceil(240 / 50)
    assert stats["salary_median_annual"] == 1_200_000


def test_brief_json_and_markdown_agree():
    _, _, result = run_graph("Data Analyst in Bangalore, mid-level, hybrid")
    brief = TalentBrief(**result["brief"])
    as_json = json.loads(brief.model_dump_json())
    markdown = render_markdown(brief)
    assert as_json["stats"]["total_postings"] == brief.stats["total_postings"]
    assert str(brief.stats["total_postings"]) in markdown
    assert brief.summary in markdown
    for insight in brief.insights:
        assert insight.confidence in ("High", "Medium", "Low")
        assert insight.text in markdown
