"""Jobs API access as a LangChain tool, with provider routing.

Provider order in auto mode: Adzuna when keys are in .env, else the
free no-key Remotive API, else the bundled fixture dataset. The source
is always labelled in the result and in the brief run notes. Fixture or
Remotive data is never presented as Adzuna data.

Adzuna budget discipline: the account this was built against sits on
Pending Activation with 25 test calls, so every Adzuna response is
cached on disk keyed by a hash of the query parameters, calls are
counted and reported, and a failed call is never blind-retried. A
repeat run with the same query costs zero calls.
"""

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Optional

import httpx
from langchain_core.tools import tool

from .state import Posting

REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = Path(os.environ.get("SCOUT_CACHE_DIR", REPO_ROOT / ".cache"))
FIXTURE_PATH = Path(
    os.environ.get("SCOUT_FIXTURE_PATH", REPO_ROOT / "data" / "fixture_postings.json")
)

# Location aliases so "Bangalore" matches "Bengaluru" postings and
# "Texas" matches its big hiring cities in the fixture dataset.
LOCATION_ALIASES = {
    "bangalore": ["bangalore", "bengaluru"],
    "bengaluru": ["bangalore", "bengaluru"],
    "texas": ["texas", "austin", "dallas", "houston"],
    "india": ["india", "bangalore", "bengaluru", "mumbai", "delhi", "pune", "hyderabad"],
}


def _cache_path(provider: str, params: dict[str, Any]) -> Path:
    digest = hashlib.sha256(
        json.dumps(params, sort_keys=True).encode("utf-8")
    ).hexdigest()[:24]
    return CACHE_DIR / provider / f"{digest}.json"


def _cached_get(provider: str, url: str, params: dict[str, Any]) -> tuple[Any, bool]:
    """GET with disk cache. Returns (json, was_cache_hit).

    Cache keys exclude credentials, so keys never land on disk here.
    Raises httpx.HTTPError on failure; the caller turns that into a
    typed failure in state instead of crashing the run.
    """
    safe_params = {
        k: v for k, v in params.items() if k not in ("app_id", "app_key")
    }
    path = _cache_path(provider, {"url": url, **safe_params})
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8")), True
    response = httpx.get(url, params=params, timeout=20.0)
    response.raise_for_status()
    data = response.json()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    return data, False


def dedupe(postings: list[Posting]) -> list[Posting]:
    """Dedupe by posting id, then by title + company + location."""
    seen_ids: set[str] = set()
    seen_keys: set[tuple[str, str, str]] = set()
    unique = []
    for posting in postings:
        key = (
            posting.title.strip().lower(),
            posting.company.strip().lower(),
            posting.location.strip().lower(),
        )
        if posting.id in seen_ids or key in seen_keys:
            continue
        seen_ids.add(posting.id)
        seen_keys.add(key)
        unique.append(posting)
    return unique


def _normalise_adzuna(raw: dict[str, Any]) -> Posting:
    company = (raw.get("company") or {}).get("display_name", "Unknown")
    location = (raw.get("location") or {}).get("display_name", "")
    created = raw.get("created") or ""
    return Posting(
        id=f"adzuna-{raw.get('id')}",
        title=raw.get("title", "").strip(),
        company=company,
        location=location,
        salary_min=raw.get("salary_min"),
        salary_max=raw.get("salary_max"),
        salary_currency=None,  # filled by caller from country
        salary_period="year",
        salary_is_predicted=str(raw.get("salary_is_predicted", "0")) == "1",
        description=re.sub(r"<[^>]+>", " ", raw.get("description", "")),
        url=raw.get("redirect_url", ""),
        posted_date=created[:10] or None,
        source="adzuna",
    )


COUNTRY_CURRENCY = {"in": "INR", "us": "USD", "gb": "GBP", "au": "AUD", "ca": "CAD"}


TITLE_SYNONYMS = {"analyst": {"analyst", "analytics"},
                  "engineer": {"engineer", "engineering"},
                  "developer": {"developer", "development"}}


def _is_relevant(title: str, variants: list[str], broaden_level: int) -> bool:
    """Client side relevance filter for broad API search results.

    Adzuna keyword search matches descriptions too, so a Data Analyst
    query can return Structural Engineer postings. Keep a posting when
    its title contains a title variant, or at least two role words.
    After broadening, one role word (or a synonym) is enough.
    """
    title_lower = title.lower()
    if any(variant.lower() in title_lower for variant in variants):
        return True
    if not variants:
        return True
    role_words = set(re.findall(r"[a-z]+", variants[0].lower()))
    title_words = set(re.findall(r"[a-z]+", title_lower))
    overlap = role_words & title_words
    if len(overlap) >= min(2, len(role_words)):
        return True
    if broaden_level >= 1:
        expanded = set()
        for word in role_words:
            expanded |= TITLE_SYNONYMS.get(word, {word})
        return bool(expanded & title_words)
    return False


def _fetch_adzuna(
    query: str, variants: list[str], location: str, country: str,
    target: int, max_days_old: int, broaden_level: int,
) -> dict[str, Any]:
    app_id = os.environ.get("ADZUNA_APP_ID", "")
    app_key = os.environ.get("ADZUNA_APP_KEY", "")
    if not app_id or not app_key:
        return {"ok": False, "error": "Adzuna keys missing from .env", "postings": []}
    postings: list[Posting] = []
    calls = 0
    cache_hits = 0
    pages = max(1, min(4, (target + 49) // 50))
    for page in range(1, pages + 1):
        url = f"https://api.adzuna.com/v1/api/jobs/{country}/search/{page}"
        params = {
            "app_id": app_id,
            "app_key": app_key,
            "results_per_page": 50,
            "what": query,
            "where": location,
            "max_days_old": max_days_old,
            "sort_by": "date",
            "content-type": "application/json",
        }
        try:
            data, hit = _cached_get("adzuna", url, params)
        except (httpx.HTTPError, httpx.InvalidURL) as exc:
            # Typed failure, no blind retry: the 25 call budget matters
            # more than one page of results.
            return {
                "ok": bool(postings),
                "error": f"Adzuna request failed: {exc}",
                "postings": [p.model_dump() for p in dedupe(postings)],
                "api_calls_used": calls,
                "cache_hits": cache_hits,
                "source": "adzuna",
            }
        if hit:
            cache_hits += 1
        else:
            calls += 1
        for raw in data.get("results", []):
            if not _is_relevant(raw.get("title", ""), variants, broaden_level):
                continue
            posting = _normalise_adzuna(raw)
            if posting.salary_min is not None or posting.salary_max is not None:
                posting.salary_currency = COUNTRY_CURRENCY.get(country, "USD")
            postings.append(posting)
        if len(postings) >= target:
            break
    return {
        "ok": True,
        "error": None,
        "postings": [p.model_dump() for p in dedupe(postings)[:target]],
        "api_calls_used": calls,
        "cache_hits": cache_hits,
        "source": "adzuna",
    }


def _parse_remotive_salary(text: str) -> tuple[Optional[float], Optional[float]]:
    numbers = re.findall(r"[\d,]+(?:\.\d+)?\s*k?", (text or "").lower().replace("$", ""))
    values = []
    for number in numbers:
        number = number.strip()
        multiplier = 1000 if number.endswith("k") else 1
        try:
            values.append(float(number.rstrip("k").replace(",", "")) * multiplier)
        except ValueError:
            continue
    if not values:
        return None, None
    return min(values), max(values)


def _fetch_remotive(query: str, variants: list[str], target: int,
                    broaden_level: int) -> dict[str, Any]:
    url = "https://remotive.com/api/remote-jobs"
    try:
        data, hit = _cached_get("remotive", url, {"search": query})
    except (httpx.HTTPError, httpx.InvalidURL) as exc:
        return {
            "ok": False,
            "error": f"Remotive request failed: {exc}",
            "postings": [],
            "api_calls_used": 0,
            "cache_hits": 0,
            "source": "remotive",
        }
    postings = []
    for raw in data.get("jobs", []):
        if not _is_relevant(raw.get("title", ""), variants, broaden_level):
            continue
        if len(postings) >= target:
            break
        salary_min, salary_max = _parse_remotive_salary(raw.get("salary", ""))
        postings.append(
            Posting(
                id=f"remotive-{raw.get('id')}",
                title=raw.get("title", "").strip(),
                company=raw.get("company_name", "Unknown"),
                location=raw.get("candidate_required_location", "Remote"),
                salary_min=salary_min,
                salary_max=salary_max,
                salary_currency="USD" if salary_min is not None else None,
                salary_period="year" if salary_min is not None else None,
                description=re.sub(r"<[^>]+>", " ", raw.get("description", ""))[:2000],
                url=raw.get("url", ""),
                posted_date=(raw.get("publication_date") or "")[:10] or None,
                source="remotive",
            )
        )
    return {
        "ok": True,
        "error": None,
        "postings": [p.model_dump() for p in dedupe(postings)],
        "api_calls_used": 0 if hit else 1,
        "cache_hits": 1 if hit else 0,
        "source": "remotive",
    }


def _matches_location(posting_location: str, wanted: str) -> bool:
    if not wanted:
        return True
    wanted_lower = wanted.strip().lower()
    aliases = LOCATION_ALIASES.get(wanted_lower, [wanted_lower])
    location_lower = posting_location.lower()
    return any(alias in location_lower for alias in aliases)


def _matches_title(title: str, variants: list[str], broaden_level: int) -> bool:
    title_lower = title.lower()
    for variant in variants:
        if variant.lower() in title_lower:
            return True
    if broaden_level >= 1:
        # Widened search: any significant word from any variant counts,
        # so "Data Analyst" also catches "Analytics Associate" style
        # neighbours through shared words like "data".
        words = {
            word
            for variant in variants
            for word in re.findall(r"[a-z]+", variant.lower())
            if len(word) > 3
        }
        return any(word in title_lower for word in words)
    return False


def _fetch_fixture(
    variants: list[str], location: str, target: int, broaden_level: int
) -> dict[str, Any]:
    if not FIXTURE_PATH.exists():
        return {
            "ok": False,
            "error": f"Fixture file missing at {FIXTURE_PATH}",
            "postings": [],
            "api_calls_used": 0,
            "cache_hits": 0,
            "source": "fixture",
        }
    raw_postings = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    matched = []
    for raw in raw_postings:
        posting = Posting(**raw)
        if _matches_title(posting.title, variants, broaden_level) and _matches_location(
            posting.location, location
        ):
            matched.append(posting)
    return {
        "ok": True,
        "error": None,
        "postings": [p.model_dump() for p in dedupe(matched)[:target]],
        "api_calls_used": 0,
        "cache_hits": 0,
        "source": "fixture",
    }


@tool
def fetch_jobs(
    query: str,
    title_variants: list[str],
    location: str = "",
    country: str = "in",
    target: int = 100,
    source: str = "auto",
    broaden_level: int = 0,
    max_days_old: int = 30,
) -> dict[str, Any]:
    """Fetch job postings for a role and location.

    Routes to Adzuna when ADZUNA_APP_ID and ADZUNA_APP_KEY are set,
    else to the free Remotive API, else to the bundled fixture dataset.
    Pass source to force one provider. Always returns a dict with ok,
    postings, source, api_calls_used, and error. Failures are returned,
    never raised, so the graph can record them and keep going.
    """
    has_adzuna_keys = bool(os.environ.get("ADZUNA_APP_ID")) and bool(
        os.environ.get("ADZUNA_APP_KEY")
    )
    if source == "adzuna" or (source == "auto" and has_adzuna_keys):
        result = _fetch_adzuna(query, title_variants, location, country,
                               target, max_days_old, broaden_level)
        if result["ok"] or source == "adzuna":
            return result
        # Auto mode only: Adzuna failed, fall through to Remotive and
        # say so in the error field so run notes stay honest.
        fallback = _fetch_remotive(query, title_variants, target, broaden_level)
        fallback["error"] = (
            f"Adzuna failed ({result.get('error')}); fell back to Remotive"
        )
        return fallback
    if source == "remotive" or source == "auto":
        result = _fetch_remotive(query, title_variants, target, broaden_level)
        if result["ok"] and result["postings"]:
            return result
        if source == "remotive":
            return result
        fallback = _fetch_fixture(title_variants, location, target, broaden_level)
        reason = result.get("error") or "Remotive returned no postings"
        fallback["error"] = f"{reason}; fell back to fixture data"
        return fallback
    return _fetch_fixture(title_variants, location, target, broaden_level)
