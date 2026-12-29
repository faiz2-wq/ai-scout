"""Modular LangGraph node functions for the Delhi NCR Job Research Agent."""

import logging

from src.agent.state import AgentState
from src.ai.gemini_analyzer import GeminiJobAnalyzer
from src.config import get_settings
from src.constants import DEFAULT_KEYWORDS, DEFAULT_SEARCH_LOCATIONS
from src.db.repository import (
    finalize_search_run,
    serialize_job,
    upsert_analyzed_jobs,
)
from src.db.session import get_session_factory
from src.schemas.job import JobAnalysis, RawJobResult
from src.search.aggregator import JobSearchAggregator
from src.search.page_fetcher import JobPageFetcher

logger = logging.getLogger("job_agent.nodes")


def parse_intent_node(state: AgentState) -> AgentState:
    """Understand user query and resolve canonical keywords & Delhi NCR target cities."""
    analyzer = GeminiJobAnalyzer()
    intent = analyzer.parse_search_intent(
        user_query=state.get("user_query"),
        explicit_keywords=state.get("requested_keywords") or [],
        explicit_locations=state.get("requested_locations") or [],
        include_remote_india=state.get("include_remote_india", True),
    )
    keywords = list(intent.get("keywords") or DEFAULT_KEYWORDS)
    locations = list(intent.get("locations") or DEFAULT_SEARCH_LOCATIONS)
    logger.info("Intent parsed: %d keywords, locations=%s", len(keywords), locations)
    return {
        "parsed_intent": intent,
        "effective_keywords": keywords,
        "effective_locations": locations,
        "include_remote_india": bool(intent.get("include_remote_india", True)),
    }


def discover_jobs_node(state: AgentState) -> AgentState:
    """Discover real job openings from configured search APIs and public feeds."""
    aggregator = JobSearchAggregator()
    keywords = state.get("effective_keywords") or list(DEFAULT_KEYWORDS)
    locations = state.get("effective_locations") or list(DEFAULT_SEARCH_LOCATIONS)
    max_per_kw = int(state.get("max_results_per_keyword") or get_settings().max_results_per_keyword)

    output = aggregator.discover(
        keywords=keywords,
        locations=locations,
        max_results_per_keyword=max_per_kw,
    )
    return {
        "raw_jobs": output["results"],  # type: ignore[typeddict-item]
        "raw_total": int(output["raw_total"]),
        "providers_used": list(output["providers_used"]),  # type: ignore[arg-type]
        "provider_errors": dict(output["provider_errors"]),  # type: ignore[arg-type]
    }


def fetch_details_node(state: AgentState) -> AgentState:
    """Concurrently enrich public job pages (respecting robots.txt & rate limits)."""
    raw_jobs: list[RawJobResult] = list(state.get("raw_jobs") or [])
    if not state.get("fetch_full_pages", True) or not raw_jobs:
        return {"enriched_jobs": raw_jobs}

    settings = get_settings()
    fetcher = JobPageFetcher()
    limit = min(settings.max_pages_to_fetch, len(raw_jobs))
    head_enriched = fetcher.enrich_jobs(raw_jobs[:limit], max_workers=6)
    enriched = head_enriched + raw_jobs[limit:]

    logger.info("Enriched up to %d of %d discovered job pages concurrently.", limit, len(raw_jobs))
    return {"enriched_jobs": enriched}


def analyze_jobs_node(state: AgentState) -> AgentState:
    """Evaluate discovered job descriptions rapidly using batched parallel Gemini calls."""
    enriched_jobs: list[RawJobResult] = list(state.get("enriched_jobs") or [])
    analyzer = GeminiJobAnalyzer()
    analyzed = analyzer.analyze_jobs_batch(enriched_jobs, batch_size=12, max_workers=3)

    mode = "Gemini (batched parallel)" if analyzer.gemini_enabled else "heuristic fallback"
    logger.info("Analyzed %d jobs using %s.", len(analyzed), mode)
    return {"analyzed_pairs": analyzed}


def filter_and_rank_node(state: AgentState) -> AgentState:
    """Filter listings across all of India, work modes (Onsite/Hybrid/Remote), and relevance score."""
    analyzed: list[tuple[RawJobResult, JobAnalysis]] = list(state.get("analyzed_pairs") or [])
    min_score = int(state.get("min_relevance_score", 35))
    include_remote = bool(state.get("include_remote_india", True))
    requested_modes = {
        m.strip().lower() for m in (state.get("requested_work_modes") or []) if m and m.strip()
    }

    filtered: list[tuple[RawJobResult, JobAnalysis]] = []
    for raw, analysis in analyzed:
        loc_text = f"{analysis.ncr_city or ''} {analysis.location or ''} {raw.location or ''}".lower()
        is_remote_role = (
            (analysis.work_mode or "").lower() == "remote"
            or "remote" in loc_text
        )
        loc_ok = (
            analysis.is_india
            or analysis.is_delhi_ncr
            or "india" in loc_text
            or (include_remote and is_remote_role)
        )
        # Keep listings targeted at India unless explicitly located in another country
        if not loc_ok and (raw.target_city or "").lower() == "india" and not analysis.ncr_city:
            loc_ok = True

        # Respect explicit work_modes selection (empty = Onsite, Hybrid, Remote & Unknown all allowed)
        mode_ok = True
        if requested_modes:
            actual_mode = (analysis.work_mode or "unknown").lower()
            if actual_mode == "unknown" and is_remote_role:
                actual_mode = "remote"
            mode_ok = actual_mode in requested_modes

        if analysis.relevance_score >= min_score and loc_ok and mode_ok:
            filtered.append((raw, analysis))

    filtered.sort(key=lambda pair: pair[1].relevance_score, reverse=True)
    logger.info(
        "Filtered %d relevant India jobs out of %d analyzed (min_score=%d, work_modes=%s).",
        len(filtered),
        len(analyzed),
        min_score,
        sorted(requested_modes) if requested_modes else "all",
    )
    return {"filtered_pairs": filtered}


def persist_jobs_node(state: AgentState) -> AgentState:
    """Deduplicate and persist filtered jobs into PostgreSQL (or dev SQLite fallback)."""
    filtered: list[tuple[RawJobResult, JobAnalysis]] = list(state.get("filtered_pairs") or [])
    run_id = state.get("search_run_id")

    SessionLocal = get_session_factory()
    with SessionLocal() as db:
        result = upsert_analyzed_jobs(db, filtered, search_run_id=run_id)
        new_jobs_serialized = [serialize_job(j) for j in result["new_jobs"]]  # type: ignore[union-attr]

    return {
        "new_jobs": new_jobs_serialized,
        "new_jobs_count": int(result["new_count"]),  # type: ignore[arg-type]
        "updated_jobs_count": int(result["updated_count"]),  # type: ignore[arg-type]
        "duplicates_skipped": int(result["duplicates_skipped"]),  # type: ignore[arg-type]
    }


def summarize_run_node(state: AgentState) -> AgentState:
    """Finalize the search run record with summary metrics."""
    raw_total = int(state.get("raw_total") or 0)
    unique_count = len(state.get("raw_jobs") or [])
    relevant_count = len(state.get("filtered_pairs") or [])
    new_count = int(state.get("new_jobs_count") or 0)
    updated_count = int(state.get("updated_jobs_count") or 0)
    dup_skipped = int(state.get("duplicates_skipped") or 0) + max(0, raw_total - unique_count)
    providers = list(state.get("providers_used") or [])
    provider_errors = state.get("provider_errors") or {}

    summary = (
        f"Discovered {unique_count} unique listings ({raw_total} raw hits) via {', '.join(providers) or 'none'}. "
        f"Matched {relevant_count} relevant jobs: {new_count} new, {updated_count} updated, {dup_skipped} duplicates skipped."
    )
    err_msg = (
        "; ".join(f"{k}: {v}" for k, v in provider_errors.items())
        if provider_errors
        else None
    )

    run_id = state.get("search_run_id")
    if run_id is not None:
        SessionLocal = get_session_factory()
        with SessionLocal() as db:
            finalize_search_run(
                db,
                run_id,
                status="completed_with_warnings" if err_msg else "completed",
                providers_used=providers,
                total_discovered=unique_count,
                total_relevant=relevant_count,
                new_jobs_count=new_count,
                updated_jobs_count=updated_count,
                duplicates_skipped=dup_skipped,
                summary=summary,
                error_message=err_msg,
            )

    logger.info("Search run summary: %s", summary)
    return {
        "summary": summary,
        "duplicates_skipped": dup_skipped,
        "error_message": err_msg,
    }
