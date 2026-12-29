"""Optional SerpAPI Google Jobs provider (requires SERPAPI_API_KEY)."""

import logging

import httpx

from src.config import get_settings
from src.schemas.job import RawJobResult
from src.search.base import BaseJobSearchProvider
from src.search.rate_limiter import RateLimiter

logger = logging.getLogger("job_agent.search.serpapi")


class SerpAPIJobsProvider(BaseJobSearchProvider):
    """Fetches structured Google Jobs listings via SerpAPI."""

    name = "serpapi"
    ENDPOINT = "https://serpapi.com/search.json"

    def __init__(self) -> None:
        self._settings = get_settings()
        self._limiter = RateLimiter(self._settings.search_rate_limit_seconds)

    def is_available(self) -> bool:
        return self._settings.has_serpapi

    def search(
        self,
        keyword: str,
        location: str,
        max_results: int = 8,
    ) -> list[RawJobResult]:
        if not self.is_available():
            return []

        self._limiter.wait()
        params = {
            "engine": "google_jobs",
            "q": f"{keyword} {location} India",
            "hl": "en",
            "gl": "in",
            "api_key": self._settings.serpapi_api_key,
        }
        try:
            with httpx.Client(timeout=self._settings.request_timeout_seconds) as client:
                resp = client.get(self.ENDPOINT, params=params)
                resp.raise_for_status()
                payload = resp.json()
        except Exception as exc:  # noqa: BLE001
            logger.warning("SerpAPI request failed for %r (%s): %s", keyword, location, exc)
            raise

        results: list[RawJobResult] = []
        for item in payload.get("jobs_results", [])[:max_results]:
            apply_options = item.get("apply_options") or []
            apply_url = ""
            if apply_options and isinstance(apply_options, list):
                apply_url = str(apply_options[0].get("link") or "").strip()
            if not apply_url:
                apply_url = str(item.get("share_link") or "").strip()
            if not apply_url:
                continue

            exts = item.get("detected_extensions") or {}
            description = str(item.get("description") or "").strip()
            results.append(
                RawJobResult(
                    title=str(item.get("title") or "").strip() or keyword,
                    url=apply_url,
                    snippet=description[:500],
                    company=str(item.get("company_name") or "").strip() or None,
                    location=str(item.get("location") or location).strip(),
                    salary=str(exts.get("salary") or "").strip() or None,
                    posted_date=str(exts.get("posted_at") or "").strip() or None,
                    source=self.name,
                    keyword=keyword,
                    target_city=location,
                    raw_description=description[:8000],
                )
            )
        return results
