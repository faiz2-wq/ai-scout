"""Tests for search provider filtering, NCR city detection, and aggregator deduplication."""

from src.schemas.job import RawJobResult
from src.search.aggregator import JobSearchAggregator
from src.search.base import (
    BaseJobSearchProvider,
    detect_india_location,
    detect_ncr_city,
    detect_work_mode,
    infer_company_from_title_or_url,
    is_excluded_url,
)


class _StubProvider(BaseJobSearchProvider):
    name = "stub_ok"

    def is_available(self) -> bool:
        return True

    def search(self, keyword: str, location: str, max_results: int = 8) -> list[RawJobResult]:
        return [
            RawJobResult(
                title=f"{keyword} at DemoCo",
                url="https://jobs.lever.co/democo/123?utm_source=x",
                snippet="GenAI role",
                location=location,
                source=self.name,
                keyword=keyword,
                target_city=location,
            ),
            RawJobResult(
                title=f"{keyword} duplicate",
                url="https://jobs.lever.co/democo/123?ref=y",
                snippet="GenAI role",
                location=location,
                source=self.name,
                keyword=keyword,
                target_city=location,
            ),
        ]


class _FailingProvider(BaseJobSearchProvider):
    name = "stub_fail"

    def is_available(self) -> bool:
        return True

    def search(self, keyword: str, location: str, max_results: int = 8) -> list[RawJobResult]:
        raise RuntimeError("Upstream 429 rate limit")


def test_detect_ncr_cities():
    assert detect_ncr_city("Cyber City, Gurgaon") == ("Gurugram", True)
    assert detect_ncr_city("Sector 62, Noida") == ("Noida", True)
    assert detect_ncr_city("New Delhi, India") == ("Delhi", True)
    assert detect_ncr_city("Ghaziabad") == ("Ghaziabad", True)
    assert detect_ncr_city("Faridabad") == ("Faridabad", True)
    assert detect_ncr_city("Remote - India") == ("Remote (India)", False)
    assert detect_ncr_city("London, UK") == (None, False)


def test_detect_india_locations_and_work_modes():
    assert detect_india_location("Whitefield, Bangalore") == ("Bengaluru", True, False)
    assert detect_india_location("HITEC City, Hyderabad (Hybrid)") == ("Hyderabad", True, False)
    assert detect_india_location("Hinjewadi, Pune") == ("Pune", True, False)
    assert detect_india_location("Cyber City, Gurgaon") == ("Gurugram", True, True)
    assert detect_india_location("Remote - India") == ("Remote (India)", True, False)
    assert detect_india_location("Pan India") == ("India", True, False)
    assert detect_india_location("London, UK") == (None, False, False)

    assert detect_work_mode("Hybrid role in Bengaluru") == "Hybrid"
    assert detect_work_mode("100% Remote / Work from home") == "Remote"
    assert detect_work_mode("Full-time in-office role in Pune") == "Onsite"
    assert detect_work_mode("AI Engineer position") == "Unknown"


def test_is_excluded_url():
    assert is_excluded_url("https://medium.com/@foo/langgraph-guide") is True
    assert is_excluded_url("https://www.youtube.com/watch?v=123") is True
    assert is_excluded_url("https://www.naukri.com/rag-agentic-ai-jobs-in-noida") is True
    assert is_excluded_url("https://www.instahyre.com/langgraph-jobs-in-delhi-ncr/") is True
    assert is_excluded_url("https://www.foundit.in/search/langgraph-jobs-in-gurugram") is True
    assert is_excluded_url("https://www.naukri.com/job-listings-genai-engineer-noida-123") is False
    assert is_excluded_url("https://jobs.lever.co/company/abc") is False


def test_infer_company_from_job_board_titles():
    assert infer_company_from_title_or_url("DAAI - AI/ML Engineer at Infosys — Noida, Uttar Pradesh", "https://in.linkedin.com/jobs/view/1") == "Infosys"
    assert infer_company_from_title_or_url("Generative AI Engineer at autonent • Noida • Remote", "https://wellfound.com/jobs/2") == "autonent"


def test_aggregator_deduplicates_and_isolates_provider_errors():
    agg = JobSearchAggregator(providers=[_FailingProvider(), _StubProvider()])
    out = agg.discover(keywords=["LangGraph Developer"], locations=["Noida"], max_results_per_keyword=5)
    assert len(out["results"]) == 1
    assert out["raw_total"] == 2
    assert "stub_fail" in out["provider_errors"]
