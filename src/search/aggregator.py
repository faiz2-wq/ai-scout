"""Concurrent multi-provider search aggregator with error isolation and URL deduplication."""

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed

from src.db.repository import canonicalize_url
from src.schemas.job import RawJobResult
from src.search.base import BaseJobSearchProvider
from src.search.duckduckgo_provider import DuckDuckGoSearchProvider
from src.search.google_cse_provider import GoogleCSEProvider
from src.search.public_ats_provider import PublicFeedsProvider
from src.search.serpapi_provider import SerpAPIJobsProvider
from src.search.tavily_provider import TavilySearchProvider

logger = logging.getLogger("job_agent.search.aggregator")


class JobSearchAggregator:
    """Runs all configured job search providers concurrently and deduplicates discovered URLs."""

    def __init__(self, providers: list[BaseJobSearchProvider] | None = None) -> None:
        if providers is not None:
            self._providers = providers
        else:
            self._providers = [
                SerpAPIJobsProvider(),
                GoogleCSEProvider(),
                TavilySearchProvider(),
                DuckDuckGoSearchProvider(),
                PublicFeedsProvider(),
            ]

    @property
    def active_providers(self) -> list[BaseJobSearchProvider]:
        return [p for p in self._providers if p.is_available()]

    def _run_task(
        self,
        provider: BaseJobSearchProvider,
        keyword: str,
        city: str,
        max_results: int,
    ) -> tuple[str, str, str, list[RawJobResult], Exception | None]:
        try:
            hits = provider.search(keyword=keyword, location=city, max_results=max_results)
            return provider.name, keyword, city, hits, None
        except Exception as exc:  # noqa: BLE001
            return provider.name, keyword, city, [], exc

    def discover(
        self,
        keywords: list[str],
        locations: list[str],
        max_results_per_keyword: int = 6,
    ) -> dict[str, object]:
        """Execute searches concurrently across active providers and deduplicate results."""
        active = self.active_providers
        providers_used = [p.name for p in active]
        provider_errors: dict[str, str] = {}
        seen_urls: set[str] = set()
        results: list[RawJobResult] = []
        raw_total = 0

        if not active:
            return {
                "results": [],
                "providers_used": [],
                "provider_errors": {"aggregator": "No search providers enabled."},
                "raw_total": 0,
            }

        # Run public_feeds only once (not once per keyword) for instant cache reuse
        public_feeds_added = False
        tasks: list[tuple[BaseJobSearchProvider, str, str]] = []
        for kw_idx, keyword in enumerate(keywords):
            if not locations:
                target_cities = ["India"]
            elif len(locations) <= 2:
                target_cities = list(dict.fromkeys(locations))
            elif len(keywords) >= 4:
                # One broad "India" sweep per keyword for fast 15-20s turnaround
                target_cities = ["India"]
            else:
                target_cities = [locations[kw_idx % len(locations)]]

            for city in target_cities:
                for provider in active:
                    if provider.name == "public_feeds":
                        if public_feeds_added:
                            continue
                        public_feeds_added = True
                    tasks.append((provider, keyword, city))

        workers = min(8, max(1, len(tasks)))
        pool = ThreadPoolExecutor(max_workers=workers)
        try:
            futures = [
                pool.submit(self._run_task, provider, keyword, city, max_results_per_keyword)
                for provider, keyword, city in tasks
            ]
            for fut in as_completed(futures, timeout=12):
                pname, keyword, city, hits, exc = fut.result()
                if exc is not None:
                    provider_errors[pname] = str(exc)[:200]
                    logger.warning(
                        "Provider %s failed for keyword=%r city=%r: %s",
                        pname,
                        keyword,
                        city,
                        exc,
                    )
                    continue

                raw_total += len(hits)
                for hit in hits:
                    canon = canonicalize_url(hit.url)
                    if not canon or canon in seen_urls:
                        continue
                    seen_urls.add(canon)
                    results.append(hit)
        except TimeoutError:
            logger.info("Discovery hit 12s time budget; proceeding with %d unique hits collected.", len(results))
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

        logger.info(
            "Discovery completed: %d unique results from %d raw hits using %s (%d tasks)",
            len(results),
            raw_total,
            providers_used,
            len(tasks),
        )
        return {
            "results": results,
            "providers_used": providers_used,
            "provider_errors": provider_errors,
            "raw_total": raw_total,
        }
