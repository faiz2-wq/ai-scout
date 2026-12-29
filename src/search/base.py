"""Shared base interface and helpers for all job search providers."""

import re
from abc import ABC, abstractmethod
from urllib.parse import urlparse

from src.constants import (
    DELHI_NCR_LOCATIONS,
    EXCLUDED_DOMAINS,
    INDIA_REGION_TERMS,
    LOCATION_ALIASES,
    NCR_REGION_TERMS,
)
from src.schemas.job import RawJobResult


def extract_domain(url: str) -> str:
    try:
        host = urlparse(url).netloc.lower()
        return host[4:] if host.startswith("www.") else host
    except Exception:  # noqa: BLE001
        return ""


def is_excluded_url(url: str) -> bool:
    if not url or not url.startswith(("http://", "https://")):
        return True
    domain = extract_domain(url)
    for bad in EXCLUDED_DOMAINS:
        if domain == bad or domain.endswith(f".{bad}"):
            return True
    lower_url = url.lower()
    if any(p in lower_url for p in ("/blog/", "/article/", "/news/", "/courses/", "/tutorial/")):
        return True
    # Filter pure SEO category/search-index hubs across job boards (prefer individual job postings)
    path_only = lower_url.split("?")[0].rstrip("/")
    if "/job-listings-" not in lower_url and "/jobs/view/" not in lower_url:
        if re.search(r"-jobs(?:-in-[a-z0-9-]+)?$", path_only):
            return True
    if re.search(r"/jobs/search\b|/jobs\?q=|foundit\.in/search/", lower_url):
        return True
    return False


def infer_company_from_title_or_url(title: str, url: str) -> str | None:
    """Best-effort extraction of company name from common job-board title/URL patterns."""
    # Common LinkedIn/Naukri/Indeed/Wellfound patterns (handles -, –, —, |, •)
    patterns = [
        r"\s+at\s+([A-Za-z0-9][A-Za-z0-9&.,' \-]{1,50}?)(?:\s*[-|–—•(]|\s+in\s+|$)",
        r"[-|–—]\s*([A-Z][A-Za-z0-9&.,' \-]{1,45}?)\s*[-|–—]\s*(?:LinkedIn|Naukri|Indeed|Glassdoor|Wellfound)",
        r"hiring\s+(.+?)\s+(?:in|at)\s+",
    ]
    for pat in patterns:
        match = re.search(pat, title)
        if match:
            candidate = match.group(1).strip(" -|–—•,")
            if 2 <= len(candidate) <= 60 and candidate.lower() not in {"india", "delhi", "noida", "gurugram", "gurgaon", "ghaziabad", "faridabad", "jobs", "remote"}:
                return candidate

    parsed = urlparse(url)
    host = extract_domain(url)
    parts = [p for p in parsed.path.split("/") if p]
    if "greenhouse.io" in host and parts:
        return parts[0].replace("-", " ").title()
    if "lever.co" in host and parts:
        return parts[0].replace("-", " ").title()
    if "ashbyhq.com" in host and parts:
        return parts[0].replace("-", " ").title()
    return None


def detect_work_mode(text: str) -> str:
    """Detect job work mode (Hybrid, Remote, Onsite, or Unknown) from free text."""
    lower = (text or "").lower()
    if re.search(r"\bhybrid\b", lower):
        return "Hybrid"
    if re.search(r"\b(remote|work from home|wfh|distributed|anywhere)\b", lower):
        return "Remote"
    if re.search(r"\b(onsite|on-site|in-office|in office|work from office|wfo|office-based)\b", lower):
        return "Onsite"
    return "Unknown"


def detect_india_location(text: str) -> tuple[str | None, bool, bool]:
    """Detect normalized Indian city/region from free-form text.

    Returns (city_or_region, is_india, is_delhi_ncr).
    """
    lower = (text or "").lower()
    ncr_set = set(DELHI_NCR_LOCATIONS)

    for city, aliases in LOCATION_ALIASES.items():
        for alias in aliases:
            if re.search(rf"\b{re.escape(alias)}\b", lower):
                return city, True, (city in ncr_set)

    for term in NCR_REGION_TERMS:
        if term in lower:
            return "Delhi NCR", True, True

    if "remote" in lower and any(t in lower for t in ("india", "anywhere", "worldwide", "global", "apac", "asia")):
        return "Remote (India)", True, False

    for term in INDIA_REGION_TERMS:
        if re.search(rf"\b{re.escape(term)}\b", lower):
            return "India", True, False

    if "remote" in lower:
        return "Remote (India)", False, False

    return None, False, False


def detect_ncr_city(text: str) -> tuple[str | None, bool]:
    """Backwards-compatible helper returning (city_or_region, is_delhi_ncr)."""
    city, _is_india, is_ncr = detect_india_location(text)
    return city, is_ncr


def clean_job_title(title: str) -> str:
    """Clean job board suffixes from search result titles."""
    cleaned = (title or "").strip()
    cleaned = re.sub(
        r"\s*[-|–]\s*(?:LinkedIn|Naukri\.com|Naukri|Indeed\.co\.in|Indeed|Glassdoor|Wellfound|Foundit|Instahyre|Cutshort|Hirist|Internshala).*$",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"\s*\|\s*Careers?.*$", "", cleaned, flags=re.IGNORECASE)
    return cleaned.strip(" -|–•") or title.strip()


class BaseJobSearchProvider(ABC):
    """Abstract base class for pluggable job discovery sources."""

    name: str = "base"

    @abstractmethod
    def is_available(self) -> bool:
        """Return True if this provider is configured and enabled."""

    @abstractmethod
    def search(
        self,
        keyword: str,
        location: str,
        max_results: int = 8,
    ) -> list[RawJobResult]:
        """Search for real public job openings matching keyword and location."""
