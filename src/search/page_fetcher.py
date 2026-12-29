"""Polite concurrent public job-page fetcher with robots.txt check and JSON-LD extraction."""

import json
import logging
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

import httpx
from bs4 import BeautifulSoup

from src.config import get_settings
from src.schemas.job import RawJobResult
from src.search.rate_limiter import RateLimiter

logger = logging.getLogger("job_agent.search.fetcher")

# Domains that heavily gate automated fetching (skip HTML fetch and rely on search snippet/API)
SKIP_FETCH_DOMAINS = (
    "linkedin.com",
    "glassdoor.co.in",
    "glassdoor.com",
    "indeed.com",
    "indeed.co.in",
    "naukri.com",
)


class JobPageFetcher:
    """Safely fetches publicly accessible job pages respecting robots.txt and rate limits."""

    def __init__(self) -> None:
        self._settings = get_settings()
        self._timeout = min(5, max(2, self._settings.request_timeout_seconds))
        self._limiter = RateLimiter(self._settings.fetch_rate_limit_seconds)
        self._robots_lock = threading.Lock()
        self._robots_cache: dict[str, RobotFileParser | None] = {}

    def _is_allowed_by_robots(self, url: str) -> bool:
        parsed = urlparse(url)
        host = parsed.netloc.lower()
        if any(skip in host for skip in SKIP_FETCH_DOMAINS):
            return False

        origin = f"{parsed.scheme}://{parsed.netloc}"
        with self._robots_lock:
            if origin not in self._robots_cache:
                rp = RobotFileParser()
                robots_url = f"{origin}/robots.txt"
                try:
                    with httpx.Client(timeout=2.5, follow_redirects=True) as client:
                        resp = client.get(robots_url, headers={"User-Agent": self._settings.user_agent})
                    if resp.status_code == 200:
                        rp.parse(resp.text.splitlines())
                        self._robots_cache[origin] = rp
                    else:
                        self._robots_cache[origin] = None
                except Exception:  # noqa: BLE001
                    self._robots_cache[origin] = None
            parser = self._robots_cache[origin]

        if parser is None:
            return True
        try:
            return parser.can_fetch(self._settings.user_agent, url)
        except Exception:  # noqa: BLE001
            return True

    @staticmethod
    def _extract_json_ld_job(soup: BeautifulSoup) -> dict[str, object] | None:
        for script in soup.find_all("script", type="application/ld+json"):
            raw = script.string or ""
            if not raw.strip():
                continue
            try:
                data = json.loads(raw)
            except json.JSONDecodeError:
                continue
            candidates = data if isinstance(data, list) else [data]
            for item in candidates:
                if not isinstance(item, dict):
                    continue
                if item.get("@type") == "JobPosting":
                    return item
                graph = item.get("@graph")
                if isinstance(graph, list):
                    for node in graph:
                        if isinstance(node, dict) and node.get("@type") == "JobPosting":
                            return node
        return None

    def enrich_job(self, job: RawJobResult) -> RawJobResult:
        """Attempt to extract richer description, company, salary, and date from a public job page."""
        if len(job.raw_description or "") >= 1000:
            return job
        if not self._is_allowed_by_robots(job.url):
            return job

        self._limiter.wait()
        try:
            with httpx.Client(timeout=self._timeout, follow_redirects=True) as client:
                resp = client.get(
                    job.url,
                    headers={
                        "User-Agent": self._settings.user_agent,
                        "Accept": "text/html,application/xhtml+xml",
                    },
                )
            if resp.status_code != 200 or "text/html" not in resp.headers.get("content-type", ""):
                return job
        except Exception as exc:  # noqa: BLE001
            logger.debug("Skipping page fetch for %s: %s", job.url, exc)
            return job

        soup = BeautifulSoup(resp.text, "lxml")

        ld_job = self._extract_json_ld_job(soup)
        if ld_job:
            title = str(ld_job.get("title") or "").strip()
            org = ld_job.get("hiringOrganization")
            company = org.get("name") if isinstance(org, dict) else None
            loc = ld_job.get("jobLocation")
            loc_text = None
            if isinstance(loc, dict):
                addr = loc.get("address")
                if isinstance(addr, dict):
                    parts = [addr.get("addressLocality"), addr.get("addressRegion"), addr.get("addressCountry")]
                    loc_text = ", ".join(str(p) for p in parts if p)
            elif isinstance(loc, list) and loc and isinstance(loc[0], dict):
                addr = loc[0].get("address")
                if isinstance(addr, dict):
                    parts = [addr.get("addressLocality"), addr.get("addressRegion")]
                    loc_text = ", ".join(str(p) for p in parts if p)

            desc_html = str(ld_job.get("description") or "")
            desc_text = re.sub(r"<[^>]+>", " ", desc_html)
            desc_text = re.sub(r"\s+", " ", desc_text).strip()
            date_posted = str(ld_job.get("datePosted") or "")[:10] or None

            salary_str = None
            base_salary = ld_job.get("baseSalary")
            if isinstance(base_salary, dict):
                val = base_salary.get("value")
                curr = base_salary.get("currency") or ""
                if isinstance(val, dict):
                    lo = val.get("minValue")
                    hi = val.get("maxValue")
                    if lo and hi:
                        salary_str = f"{curr} {lo} - {hi}".strip()

            return job.model_copy(
                update={
                    "title": title or job.title,
                    "company": str(company).strip() if company else job.company,
                    "location": loc_text or job.location,
                    "posted_date": date_posted or job.posted_date,
                    "salary": salary_str or job.salary,
                    "raw_description": (desc_text or job.raw_description)[:8000],
                    "snippet": (desc_text[:500] or job.snippet),
                }
            )

        for tag in soup(["script", "style", "nav", "footer", "header", "noscript", "svg"]):
            tag.decompose()
        main = soup.find("main") or soup.find("article") or soup.body
        if main:
            text = re.sub(r"\s+", " ", main.get_text(" ", strip=True)).strip()
            if len(text) > len(job.raw_description or ""):
                return job.model_copy(update={"raw_description": text[:6000]})

        return job

    def enrich_jobs(self, jobs: list[RawJobResult], max_workers: int = 6) -> list[RawJobResult]:
        """Concurrently enrich a batch of discovered jobs while preserving order."""
        if not jobs:
            return []
        with ThreadPoolExecutor(max_workers=min(max_workers, len(jobs))) as pool:
            return list(pool.map(self.enrich_job, jobs))
