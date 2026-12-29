"""End-to-end LangGraph workflow test using an isolated SQLite database and stubbed discovery."""

from pathlib import Path

from src.agent import graph as graph_module
from src.agent import nodes as nodes_module
from src.config import get_settings
from src.db import session as session_module
from src.schemas.job import RawJobResult, SearchRequest


def test_langgraph_workflow_end_to_end(tmp_path: Path, monkeypatch):
    # Isolate DB to temp directory
    temp_db = tmp_path / "test_agent.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{temp_db.as_posix()}")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    get_settings.cache_clear()
    session_module.init_db(force_reinit=True)

    # Stub discovery so unit test is deterministic & offline
    def fake_discover(self, keywords, locations, max_results_per_keyword=6):
        return {
            "results": [
                RawJobResult(
                    title="Agentic AI Engineer - LangGraph",
                    url="https://boards.greenhouse.io/testco/jobs/999",
                    snippet="Location: Noida, India. Build LLM agents with LangGraph, Python, RAG, FastAPI.",
                    company="TestCo AI",
                    location="Noida",
                    source="stub",
                    keyword="Agentic AI Engineer",
                    target_city="Noida",
                ),
                RawJobResult(
                    title="Accountant",
                    url="https://boards.greenhouse.io/testco/jobs/1000",
                    snippet="Location: Delhi. Manage general ledger and GST filing.",
                    company="TestCo Finance",
                    location="Delhi",
                    source="stub",
                    keyword="Python AI Developer",
                    target_city="Delhi",
                ),
            ],
            "providers_used": ["stub"],
            "provider_errors": {},
            "raw_total": 2,
        }

    monkeypatch.setattr(nodes_module.JobSearchAggregator, "discover", fake_discover)
    # Reset compiled graph cache
    graph_module._COMPILED_GRAPH = None

    req = SearchRequest(
        query="LangGraph jobs in Noida",
        max_results_per_keyword=3,
        min_relevance_score=40,
        fetch_full_pages=False,
    )
    result = graph_module.run_job_research_agent(req)
    assert result.run.status == "completed"
    assert result.run.total_discovered == 2
    assert result.run.new_jobs_count == 1
    assert len(result.new_jobs) == 1
    assert result.new_jobs[0].ncr_city == "Noida"

    # Cleanup cache so other tests use default settings
    get_settings.cache_clear()
    session_module.init_db(force_reinit=True)
