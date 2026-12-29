"""Fast, concurrent DuckDuckGo/metasearch job provider."""

import logging
import re

from ddgs import DDGS

from src.config import get_settings
from src.schemas.job import RawJobResult
from src.search.base import (
    BaseJobSearchProvider,
    clean_job_title,
    detect_india_location,
    infer_company_from_title_or_url,
    is_excluded_url,
)
from src.search.rate_limiter import RateLimiter

logger = logging.getLogger("job_agent.search.ddg")

JOB_SIGNAL_PATTERN = re.compile(
    r"\b(job|jobs|hiring|career|careers|opening|openings|apply|vacancy|role|engineer|developer|architect|linkedin|naukri|indeed|wellfound|greenhouse|lever|ashby|instahyre|cutshort|foundit|hirist|glassdoor)\b",
    re.IGNORECASE,
)


class DuckDuckGoSearchProvider(BaseJobSearchProvider):
    """Searches public job boards and company career pages via DDGS with fast fail."""

    name = "duckduckgo"

    def __init__(self) -> None:
        settings = get_settings()
        self._enabled = settings.enable_free_search
        self._timeout = min(4, max(3, settings.request_timeout_seconds))
        self._limiter = RateLimiter(min(0.15, settings.search_rate_limit_seconds))

    def is_available(self) -> bool:
        return self._enabled

    def _run_ddgs(self, query: str, max_results: int) -> list[dict[str, str]]:
        self._limiter.wait()
        with DDGS(timeout=self._timeout) as ddgs:
            return list(
                ddgs.text(
                    query,
                    region="in-en",
                    safesearch="off",
                    max_results=max_results,
                )
            )

    def search(
        self,
        keyword: str,
        location: str,
        max_results: int = 8,
    ) -> list[RawJobResult]:
        loc_term = "India" if location.lower() in {"all india", "india"} else f"{location} India"
        query = f'{keyword} job {loc_term} (linkedin OR naukri OR wellfound OR greenhouse OR lever OR ashby OR remote OR hybrid)'

        results: list[RawJobResult] = []
        seen_urls: set[str] = set()

        try:
            raw_hits = self._run_ddgs(query, max_results=max_results + 2)
        except Exception as exc:  # noqa: BLE001
            logger.debug("DDGS query failed for %r (%s): %s", keyword, location, exc)
            return results

        for hit in raw_hits:
            url = (hit.get("href") or hit.get("url") or "").strip()
            title = (hit.get("title") or "").strip()
            snippet = (hit.get("body") or hit.get("snippet") or "").strip()
            if not url or not title or url in seen_urls or is_excluded_url(url):
                continue
            if not JOB_SIGNAL_PATTERN.search(f"{title} {url} {snippet}"):
                continue
            seen_urls.add(url)

            city_guess, _is_india, _is_ncr = detect_india_location(f"{title} {snippet} {url}")
            company = infer_company_from_title_or_url(title, url)
            results.append(
                RawJobResult(
                    title=clean_job_title(title),
                    url=url,
                    snippet=snippet,
                    company=company,
                    location=city_guess or location,
                    source=self.name,
                    keyword=keyword,
                    target_city=location,
                    raw_description=snippet,
                )
            )
            if len(results) >= max_results:
                return results

        return results
