"""Optional Google Custom Search JSON API provider (requires GOOGLE_API_KEY & GOOGLE_CSE_ID)."""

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

logger = logging.getLogger("job_agent.search.google_cse")


class GoogleCSEProvider(BaseJobSearchProvider):
    """Official Google Custom Search JSON API provider."""

    name = "google_cse"
    ENDPOINT = "https://www.googleapis.com/customsearch/v1"

    def __init__(self) -> None:
        self._settings = get_settings()
        self._limiter = RateLimiter(self._settings.search_rate_limit_seconds)

    def is_available(self) -> bool:
        return self._settings.has_google_cse

    def search(
        self,
        keyword: str,
        location: str,
        max_results: int = 8,
    ) -> list[RawJobResult]:
        if not self.is_available():
            return []

        self._limiter.wait()
        query = f'"{keyword}" job "{location}" India (apply OR careers OR jobs)'
        params = {
            "key": self._settings.google_api_key,
            "cx": self._settings.google_cse_id,
            "q": query,
            "num": min(10, max(1, max_results)),
            "gl": "in",
            "hl": "en",
        }
        try:
            with httpx.Client(timeout=self._settings.request_timeout_seconds) as client:
                resp = client.get(self.ENDPOINT, params=params)
                resp.raise_for_status()
                payload = resp.json()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Google CSE request failed for %r (%s): %s", keyword, location, exc)
            raise

        results: list[RawJobResult] = []
        for item in payload.get("items", []):
            url = (item.get("link") or "").strip()
            title = (item.get("title") or "").strip()
            snippet = (item.get("snippet") or "").strip()
            if not url or not title or is_excluded_url(url):
                continue
            city_guess, _ = detect_ncr_city(f"{title} {snippet}")
            results.append(
                RawJobResult(
                    title=clean_job_title(title),
                    url=url,
                    snippet=snippet,
                    company=infer_company_from_title_or_url(title, url),
                    location=city_guess or location,
                    source=self.name,
                    keyword=keyword,
                    target_city=location,
                    raw_description=snippet,
                )
            )
        return results
