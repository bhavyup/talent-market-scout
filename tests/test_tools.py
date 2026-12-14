import httpx
import pytest

from scout import tools
from scout.state import Posting
from scout.tools import dedupe, fetch_jobs


def posting(**kwargs):
    defaults = dict(id="p1", title="Data Analyst", company="Acme",
                    location="Bangalore, India")
    defaults.update(kwargs)
    return Posting(**defaults)


def test_dedupe_by_id_and_by_title_company_location():
    postings = [
        posting(id="a"),
        posting(id="a"),  # same id
        posting(id="b"),  # same title, company, location
        posting(id="c", company="Other"),
    ]
    assert [p.id for p in dedupe(postings)] == ["a", "c"]


def test_fixture_provider_labels_source():
    result = fetch_jobs.invoke({
        "query": "Data Analyst",
        "title_variants": ["Data Analyst"],
        "location": "Bangalore",
        "source": "fixture",
        "target": 100,
    })
    assert result["ok"] is True
    assert result["source"] == "fixture"
    assert len(result["postings"]) >= 30
    assert all(p["source"] == "fixture" for p in result["postings"])


def test_auto_falls_back_to_remotive_without_adzuna_keys(monkeypatch, tmp_path):
    monkeypatch.delenv("ADZUNA_APP_ID", raising=False)
    monkeypatch.delenv("ADZUNA_APP_KEY", raising=False)
    captured = {}

    def fake_get(url, params=None, timeout=None):
        captured["url"] = url
        request = httpx.Request("GET", url)
        return httpx.Response(200, request=request, json={"jobs": [{
            "id": 1, "title": "Data Analyst", "company_name": "Acme",
            "candidate_required_location": "Remote",
            "salary": "$80k - $120k", "description": "SQL",
            "url": "https://example.com/1",
            "publication_date": "2026-11-20T00:00:00",
        }]})

    monkeypatch.setattr(tools.httpx, "get", fake_get)
    monkeypatch.setattr(tools, "CACHE_DIR", tmp_path)
    result = fetch_jobs.invoke({
        "query": "Data Analyst", "title_variants": ["Data Analyst"],
        "source": "auto", "target": 10,
    })
    assert captured["url"].startswith("https://remotive.com/")
    assert result["source"] == "remotive"
    assert result["postings"][0]["salary_min"] == 80_000
    assert result["postings"][0]["salary_max"] == 120_000


def test_adzuna_error_is_typed_failure_not_crash(monkeypatch, tmp_path):
    monkeypatch.setenv("ADZUNA_APP_ID", "test-id")
    monkeypatch.setenv("ADZUNA_APP_KEY", "test-key")
    monkeypatch.setattr(tools, "CACHE_DIR", tmp_path)

    def fake_get(url, params=None, timeout=None):
        request = httpx.Request("GET", url)
        return httpx.Response(429, request=request, json={})

    monkeypatch.setattr(tools.httpx, "get", fake_get)
    result = fetch_jobs.invoke({
        "query": "Data Analyst", "title_variants": ["Data Analyst"],
        "location": "Bangalore", "country": "in", "source": "adzuna",
        "target": 50,
    })
    assert result["ok"] is False
    assert "Adzuna" in result["error"]
    assert result["postings"] == []


def test_adzuna_response_is_cached(monkeypatch, tmp_path):
    monkeypatch.setenv("ADZUNA_APP_ID", "test-id")
    monkeypatch.setenv("ADZUNA_APP_KEY", "test-key")
    monkeypatch.setattr(tools, "CACHE_DIR", tmp_path)
    calls = {"count": 0}

    def fake_get(url, params=None, timeout=None):
        calls["count"] += 1
        request = httpx.Request("GET", url)
        return httpx.Response(200, request=request, json={"results": [{
            "id": "123", "title": "Data Analyst",
            "company": {"display_name": "Acme"},
            "location": {"display_name": "Bangalore"},
            "salary_min": 900_000, "salary_max": 1_500_000,
            "description": "SQL and Python",
            "redirect_url": "https://example.com/123",
            "created": "2026-11-20T00:00:00Z",
        }]})

    monkeypatch.setattr(tools.httpx, "get", fake_get)
    args = {
        "query": "Data Analyst", "title_variants": ["Data Analyst"],
        "location": "Bangalore", "country": "in", "source": "adzuna",
        "target": 50,
    }
    first = fetch_jobs.invoke(args)
    second = fetch_jobs.invoke(args)
    assert calls["count"] == 1  # second run served from disk cache
    assert first["api_calls_used"] == 1
    assert second["api_calls_used"] == 0
    assert second["cache_hits"] == 1
    assert second["postings"][0]["salary_currency"] == "INR"
    # Keys never land in the cache directory.
    for path in tmp_path.rglob("*"):
        if path.is_file():
            assert "test-key" not in path.read_text(encoding="utf-8")
