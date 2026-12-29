"""Compiled LangGraph workflow orchestrating job research end to end."""

import logging

from langgraph.graph import END, START, StateGraph

from src.agent.nodes import (
    analyze_jobs_node,
    discover_jobs_node,
    fetch_details_node,
    filter_and_rank_node,
    parse_intent_node,
    persist_jobs_node,
    summarize_run_node,
)
from src.agent.state import AgentState
from src.db.repository import create_search_run, finalize_search_run
from src.db.session import get_session_factory, init_db
from src.schemas.job import SearchRequest, SearchRunOut, SearchRunResult

logger = logging.getLogger("job_agent.graph")


def build_job_research_graph():
    """Build and compile the LangGraph StateGraph workflow."""
    graph = StateGraph(AgentState)

    graph.add_node("parse_intent", parse_intent_node)
    graph.add_node("discover_jobs", discover_jobs_node)
    graph.add_node("fetch_details", fetch_details_node)
    graph.add_node("analyze_jobs", analyze_jobs_node)
    graph.add_node("filter_and_rank", filter_and_rank_node)
    graph.add_node("persist_jobs", persist_jobs_node)
    graph.add_node("summarize_run", summarize_run_node)

    graph.add_edge(START, "parse_intent")
    graph.add_edge("parse_intent", "discover_jobs")
    graph.add_edge("discover_jobs", "fetch_details")
    graph.add_edge("fetch_details", "analyze_jobs")
    graph.add_edge("analyze_jobs", "filter_and_rank")
    graph.add_edge("filter_and_rank", "persist_jobs")
    graph.add_edge("persist_jobs", "summarize_run")
    graph.add_edge("summarize_run", END)

    return graph.compile()


_COMPILED_GRAPH = None


def get_compiled_graph():
    global _COMPILED_GRAPH
    if _COMPILED_GRAPH is None:
        _COMPILED_GRAPH = build_job_research_graph()
    return _COMPILED_GRAPH


def run_job_research_agent(request: SearchRequest) -> SearchRunResult:
    """Create a SearchRun row, execute the LangGraph workflow, and return results."""
    init_db()
    SessionLocal = get_session_factory()

    with SessionLocal() as db:
        run_row = create_search_run(
            db,
            trigger_type=request.trigger_type,
            user_query=request.query,
            keywords=request.keywords,
            locations=request.locations,
        )
        run_id = run_row.id

    initial_state: AgentState = {
        "user_query": request.query or "",
        "requested_keywords": list(request.keywords or []),
        "requested_locations": list(request.locations or []),
        "requested_work_modes": list(request.work_modes or []),
        "max_results_per_keyword": request.max_results_per_keyword,
        "min_relevance_score": request.min_relevance_score,
        "fetch_full_pages": request.fetch_full_pages,
        "include_remote_india": request.include_remote_india,
        "trigger_type": request.trigger_type,
        "search_run_id": run_id,
    }

    try:
        final_state = get_compiled_graph().invoke(initial_state)
    except Exception as exc:
        logger.exception("LangGraph job research run %d failed: %s", run_id, exc)
        with SessionLocal() as db:
            failed_run = finalize_search_run(
                db,
                run_id,
                status="failed",
                providers_used=[],
                total_discovered=0,
                total_relevant=0,
                new_jobs_count=0,
                updated_jobs_count=0,
                duplicates_skipped=0,
                summary="Search workflow failed.",
                error_message=str(exc)[:1000],
            )
            return SearchRunResult(
                run=SearchRunOut.model_validate(failed_run),
                parsed_intent={},
                provider_errors={"agent": str(exc)},
                new_jobs=[],
            )

    with SessionLocal() as db:
        from src.db.models import SearchRun

        completed_row = db.get(SearchRun, run_id)
        if completed_row is None:
            raise RuntimeError(f"SearchRun {run_id} missing after workflow completion")
        run_out = SearchRunOut.model_validate(completed_row)

    return SearchRunResult(
        run=run_out,
        parsed_intent=dict(final_state.get("parsed_intent") or {}),
        provider_errors=dict(final_state.get("provider_errors") or {}),
        new_jobs=list(final_state.get("new_jobs") or []),
    )
