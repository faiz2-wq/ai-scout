"""Public, no-auth job board API adapters (Arbeitnow & Remotive) filtered for AI/India/NCR."""

import logging
import re
import threading
import time

import httpx

from src.config import get_settings
from src.schemas.job import RawJobResult
from src.search.base import BaseJobSearchProvider, detect_india_location
from src.search.rate_limiter import RateLimiter

logger = logging.getLogger("job_agent.search.public_feeds")

AI_TITLE_FILTER = re.compile(
    r"\b(ai|llm|agentic|agent|genai|generative|langchain|langgraph|rag|ml|machine learning|nlp|python|automation|solutions engineer)\b",
    re.IGNORECASE,
)


_FEED_CACHE_LOCK = threading.Lock()
_FEED_CACHE_TTL_SECONDS = 600.0
_FEED_CACHE: dict[str, tuple[float, list[dict[str, object]]]] = {}


class PublicFeedsProvider(BaseJobSearchProvider):
    """Queries public JSON job APIs with no auth required (strictly real listings)."""

    name = "public_feeds"

    def __init__(self) -> None:
        settings = get_settings()
        self._enabled = settings.enable_public_feeds
        self._timeout = 3.0
        self._user_agent = settings.user_agent

    def is_available(self) -> bool:
        return self._enabled

    def _fetch_json(self, url: str) -> dict[str, object]:
        with httpx.Client(timeout=self._timeout, follow_redirects=True) as client:
            resp = client.get(url, headers={"User-Agent": self._user_agent})
            resp.raise_for_status()
            return resp.json()

    def _load_cached(self, key: str, url: str, list_field: str) -> list[dict[str, object]]:
        now = time.monotonic()
        with _FEED_CACHE_LOCK:
            cached = _FEED_CACHE.get(key)
            if cached and (now - cached[0]) < _FEED_CACHE_TTL_SECONDS:
                return cached[1]
        try:
            data = self._fetch_json(url)
            items = data.get(list_field, [])
            parsed = items if isinstance(items, list) else []
        except Exception as exc:  # noqa: BLE001
            logger.debug("Public feed %s fetch failed: %s", key, exc)
            parsed = []
        with _FEED_CACHE_LOCK:
            _FEED_CACHE[key] = (time.monotonic(), parsed)
        return parsed

    def _load_remotive(self) -> list[dict[str, object]]:
        return self._load_cached(
            "remotive", "https://remotive.com/api/remote-jobs?category=software-dev", "jobs"
        )

    def _load_arbeitnow(self) -> list[dict[str, object]]:
        return self._load_cached(
            "arbeitnow", "https://www.arbeitnow.com/api/job-board-api", "data"
        )

    def search(
        self,
        keyword: str,
        location: str,
        max_results: int = 8,
    ) -> list[RawJobResult]:
        kw_tokens = [t.lower() for t in keyword.split() if len(t) > 2]
        loc_lower = location.lower()
        results: list[RawJobResult] = []

        # Remotive: keep only India-eligible or Delhi NCR AI listings
        for item in self._load_remotive():
            title = str(item.get("title") or "")
            candidate_loc = str(item.get("candidate_required_location") or "")
            desc = str(item.get("description") or "")
            tags = [str(t) for t in (item.get("tags") or [])] if isinstance(item.get("tags"), list) else []
            url = str(item.get("url") or "").strip()
            if not url or not AI_TITLE_FILTER.search(title):
                continue

            combined_loc = candidate_loc.lower()
            is_india_ok = any(
                token in combined_loc
                for token in ("india", "worldwide", "anywhere", "apac", "asia", "delhi", "noida", "gurugram", "gurgaon")
            )
            if not is_india_ok:
                continue

            haystack = f"{title} {' '.join(tags)} {desc[:1200]}".lower()
            if kw_tokens and not any(tok in haystack for tok in kw_tokens if tok not in {"engineer", "developer"}):
                continue

            city_guess, is_india, _is_ncr = detect_india_location(f"{candidate_loc} {desc[:400]}")
            plain_desc = re.sub(r"<[^>]+>", " ", desc)
            plain_desc = re.sub(r"\s+", " ", plain_desc).strip()
            results.append(
                RawJobResult(
                    title=title,
                    url=url,
                    snippet=plain_desc[:450],
                    company=str(item.get("company_name") or "").strip() or None,
                    location=city_guess if is_india else (candidate_loc or "Remote (India)"),
                    salary=str(item.get("salary") or "").strip() or None,
                    posted_date=str(item.get("publication_date") or "")[:10] or None,
                    source="remotive_api",
                    keyword=keyword,
                    target_city=location,
                    raw_description=plain_desc[:5000],
                    skills_hint=tags[:10],
                )
            )
            if len(results) >= max_results:
                return results

        # Arbeitnow: keep only India or India-compatible remote AI listings
        for item in self._load_arbeitnow():
            title = str(item.get("title") or "")
            job_loc = str(item.get("location") or "")
            desc = str(item.get("description") or "")
            tags = [str(t) for t in (item.get("tags") or [])] if isinstance(item.get("tags"), list) else []
            url = str(item.get("url") or "").strip()
            remote = bool(item.get("remote"))
            if not url or not AI_TITLE_FILTER.search(title):
                continue

            city_guess, is_india, _is_ncr = detect_india_location(f"{job_loc} {desc[:400]}")
            if not is_india and loc_lower not in job_loc.lower() and not (remote and "india" in f"{job_loc} {desc}".lower()):
                continue

            plain_desc = re.sub(r"<[^>]+>", " ", desc)
            plain_desc = re.sub(r"\s+", " ", plain_desc).strip()
            results.append(
                RawJobResult(
                    title=title,
                    url=url,
                    snippet=plain_desc[:450],
                    company=str(item.get("company_name") or "").strip() or None,
                    location=city_guess or job_loc or ("Remote (India)" if remote else location),
                    posted_date=None,
                    source="arbeitnow_api",
                    keyword=keyword,
                    target_city=location,
                    raw_description=plain_desc[:5000],
                    skills_hint=tags[:10],
                )
            )
            if len(results) >= max_results:
                break

        return results
