"""LangGraph state schema for the Delhi NCR Job Research Agent."""

from typing import TypedDict

from src.schemas.job import JobAnalysis, JobOut, RawJobResult


class AgentState(TypedDict, total=False):
    # Input request
    user_query: str
    requested_keywords: list[str]
    requested_locations: list[str]
    requested_work_modes: list[str]
    max_results_per_keyword: int
    min_relevance_score: int
    fetch_full_pages: bool
    include_remote_india: bool
    trigger_type: str
    search_run_id: int

    # Intent parsing output
    parsed_intent: dict[str, object]
    effective_keywords: list[str]
    effective_locations: list[str]

    # Discovery output
    raw_jobs: list[RawJobResult]
    raw_total: int
    providers_used: list[str]
    provider_errors: dict[str, str]

    # Enriched & analyzed output
    enriched_jobs: list[RawJobResult]
    analyzed_pairs: list[tuple[RawJobResult, JobAnalysis]]
    filtered_pairs: list[tuple[RawJobResult, JobAnalysis]]

    # Persistence output
    new_jobs: list[JobOut]
    new_jobs_count: int
    updated_jobs_count: int
    duplicates_skipped: int
    summary: str
    error_message: str | None
