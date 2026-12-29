"""Database tests: schema, URL canonicalization, deduplication, tracking, and bookmarks."""

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from src.db.models import Base
from src.db.repository import (
    canonicalize_url,
    create_search_run,
    get_dashboard_stats,
    list_jobs,
    save_job,
    unsave_job,
    upsert_analyzed_jobs,
)
from src.schemas.job import JobAnalysis, RawJobResult


def _make_session():
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    Base.metadata.create_all(engine)
    return sessionmaker(bind=engine)()


def test_canonicalize_url_strips_tracking():
    a = canonicalize_url("https://www.example.com/jobs/123/?utm_source=linkedin&ref=abc&id=9")
    b = canonicalize_url("https://example.com/jobs/123?id=9&trk=xyz")
    assert a == b == "https://example.com/jobs/123?id=9"


def test_dedup_and_new_vs_existing_tracking():
    db = _make_session()
    run = create_search_run(db, "manual", None, ["LangGraph Developer"], ["Noida"])

    raw1 = RawJobResult(
        title="LangGraph Developer",
        url="https://careers.example.in/jobs/langgraph-1?utm_source=test",
        snippet="Build multi-agent AI systems with LangGraph and Python in Noida.",
        company="Example AI",
        location="Noida",
        source="duckduckgo",
        keyword="LangGraph Developer",
        target_city="Noida",
    )
    analysis1 = JobAnalysis(
        is_relevant_agentic_ai=True,
        relevance_score=88,
        relevance_label="High",
        role_category="Agentic AI",
        clean_title="LangGraph Developer",
        company="Example AI",
        location="Noida",
        ncr_city="Noida",
        is_delhi_ncr=True,
        work_mode="Hybrid",
        skills=["Python", "LangGraph"],
        summary="Build multi-agent systems.",
        reasoning="Direct LangGraph match.",
        analysis_source="heuristic",
    )

    first = upsert_analyzed_jobs(db, [(raw1, analysis1)], search_run_id=run.id)
    assert first["new_count"] == 1
    assert first["updated_count"] == 0

    # Re-ingest same job with tracking param & slightly richer metadata
    raw1_dup = raw1.model_copy(
        update={
            "url": "https://careers.example.in/jobs/langgraph-1?ref=portal",
            "salary": "₹18-28 LPA",
            "keyword": "Agentic AI Engineer",
        }
    )
    second = upsert_analyzed_jobs(db, [(raw1_dup, analysis1)], search_run_id=run.id)
    assert second["new_count"] == 0
    assert second["updated_count"] == 1

    jobs, total = list_jobs(db)
    assert total == 1
    assert jobs[0].is_new is False
    assert jobs[0].seen_count == 2
    assert jobs[0].salary == "₹18-28 LPA"
    assert set(jobs[0].matched_keywords) == {"LangGraph Developer", "Agentic AI Engineer"}

    # Bookmark & unbookmark
    saved = save_job(db, jobs[0].id, note="Strong fit")
    assert saved is not None and saved.is_saved and saved.saved_note == "Strong fit"
    assert unsave_job(db, jobs[0].id) is True

    stats = get_dashboard_stats(
        db,
        database_backend="sqlite_test",
        gemini_enabled=False,
        configured_providers=["duckduckgo"],
    )
    assert stats["total_jobs"] == 1
    assert stats["high_relevance_jobs"] == 1
    assert stats["by_city"]["Noida"] == 1
