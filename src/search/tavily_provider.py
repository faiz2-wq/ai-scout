"""Optional Tavily Search API provider (requires TAVILY_API_KEY)."""

import logging

import httpx

from src.config import get_settings
from src.schemas.job import RawJobResult
from src.search.base import (
    BaseJobSearchProvider,
    clean_job_title,
    detect_ncr_city,
    infer_company_from_title_or_url,
    is_excluded_url,
)
from src.search.rate_limiter import RateLimiter

logger = logging.getLogger("job_agent.search.tavily")


class TavilySearchProvider(BaseJobSearchProvider):
    """Searches web job postings using the official Tavily API."""

    name = "tavily"
    ENDPOINT = "https://api.tavily.com/search"

    def __init__(self) -> None:
        self._settings = get_settings()
        self._limiter = RateLimiter(self._settings.search_rate_limit_seconds)

    def is_available(self) -> bool:
        return self._settings.has_tavily

    def search(
        self,
        keyword: str,
        location: str,
        max_results: int = 8,
    ) -> list[RawJobResult]:
        if not self.is_available():
            return []

        self._limiter.wait()
        body = {
            "api_key": self._settings.tavily_api_key,
            "query": f'"{keyword}" job openings in {location} India apply careers',
            "search_depth": "basic",
            "max_results": min(10, max(1, max_results)),
            "exclude_domains": ["youtube.com", "medium.com", "reddit.com", "coursera.org", "udemy.com"],
        }
        try:
            with httpx.Client(timeout=self._settings.request_timeout_seconds) as client:
                resp = client.post(self.ENDPOINT, json=body)
                resp.raise_for_status()
                payload = resp.json()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Tavily request failed for %r (%s): %s", keyword, location, exc)
            raise

        results: list[RawJobResult] = []
        for item in payload.get("results", []):
            url = (item.get("url") or "").strip()
            title = (item.get("title") or "").strip()
            content = (item.get("content") or "").strip()
            if not url or not title or is_excluded_url(url):
                continue
            city_guess, _ = detect_ncr_city(f"{title} {content}")
            results.append(
                RawJobResult(
                    title=clean_job_title(title),
                    url=url,
                    snippet=content[:500],
                    company=infer_company_from_title_or_url(title, url),
                    location=city_guess or location,
                    source=self.name,
                    keyword=keyword,
                    target_city=location,
                    raw_description=content[:5000],
                )
            )
        return results
