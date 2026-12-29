"""FastAPI REST backend for the Agentic AI Job Research Agent (Delhi NCR)."""

from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session

from src import __version__
from src.agent.graph import run_job_research_agent
from src.agent.scheduler import scheduler_manager
from src.ai.gemini_analyzer import GeminiJobAnalyzer
from src.config import get_settings
from src.constants import DEFAULT_KEYWORDS, DELHI_NCR_LOCATIONS, INDIA_LOCATIONS, WORK_MODES
from src.db.repository import (
    get_dashboard_stats,
    list_jobs,
    list_search_runs,
    save_job,
    unsave_job,
)
from src.db.session import get_database_info, get_db, init_db
from src.logging_config import setup_logging
from src.schemas.job import (
    DashboardStats,
    JobOut,
    SaveJobRequest,
    ScheduleConfigRequest,
    SearchRequest,
    SearchRunOut,
    SearchRunResult,
)

logger = setup_logging()


@asynccontextmanager
async def lifespan(app: FastAPI):
    backend, note = init_db()
    logger.info("API starting | db=%s | %s", backend, note)
    scheduler_manager.start_from_db()
    yield
    scheduler_manager.shutdown()
    logger.info("API shutdown complete.")


app = FastAPI(
    title="India Agentic AI Job Research API",
    version=__version__,
    description=(
        "Backend API powering the LangGraph + Google Gemini job research agent "
        "for Agentic AI and Generative AI openings across all of India (Onsite, Hybrid & Remote)."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root() -> dict[str, object]:
    """Friendly landing endpoint linking to docs and health status."""
    return {
        "service": "India Agentic AI Job Research API",
        "version": __version__,
        "docs": "/docs",
        "health": "/health",
        "jobs": "/api/jobs",
        "coverage": "All India (Onsite, Hybrid, Remote)",
    }


@app.get("/health")
def health_check() -> dict[str, object]:
    """Check API, database, Gemini configuration, and search providers."""
    settings = get_settings()
    db_info = get_database_info()
    return {
        "status": "ok" if db_info["healthy"] else "degraded",
        "version": __version__,
        "coverage": "All India (Onsite, Hybrid, Remote)",
        "database": db_info,
        "gemini_enabled": settings.has_gemini,
        "gemini_model": settings.gemini_model,
        "configured_providers": settings.configured_providers(),
        "default_keywords": DEFAULT_KEYWORDS,
        "india_locations": INDIA_LOCATIONS,
        "ncr_locations": DELHI_NCR_LOCATIONS,
        "work_modes": WORK_MODES,
    }


@app.get("/api/meta")
def get_metadata() -> dict[str, object]:
    """Return canonical keywords, locations, work modes, and active provider configuration."""
    settings = get_settings()
    return {
        "keywords": DEFAULT_KEYWORDS,
        "locations": INDIA_LOCATIONS,
        "ncr_locations": DELHI_NCR_LOCATIONS,
        "work_modes": WORK_MODES,
        "providers": settings.configured_providers(),
        "gemini_enabled": settings.has_gemini,
        "gemini_model": settings.gemini_model,
        "database": get_database_info(),
    }


@app.get("/api/gemini/test")
def test_gemini() -> dict[str, object]:
    """Verify Google Gemini API connectivity using the configured API key."""
    return GeminiJobAnalyzer().test_connection()


@app.get("/api/stats", response_model=DashboardStats)
def dashboard_stats(db: Session = Depends(get_db)) -> DashboardStats:
    settings = get_settings()
    db_info = get_database_info()
    data = get_dashboard_stats(
        db,
        database_backend=str(db_info["backend"]),
        gemini_enabled=settings.has_gemini,
        configured_providers=settings.configured_providers(),
    )
    return DashboardStats(**data)


@app.get("/api/jobs")
def get_jobs(
    q: str | None = Query(default=None, description="Search title, company, description"),
    city: str | None = Query(default=None, description="Indian city/region or All India"),
    work_mode: str | None = Query(default=None, description="Onsite, Hybrid, Remote, or All"),
    category: str | None = Query(default=None, description="Role category filter"),
    min_score: int = Query(default=0, ge=0, le=100),
    only_new: bool = Query(default=False),
    only_saved: bool = Query(default=False),
    only_relevant: bool = Query(default=False),
    sort_by: str = Query(default="relevance", pattern="^(relevance|newest|last_checked)$"),
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> dict[str, object]:
    items, total = list_jobs(
        db,
        q=q,
        city=city,
        work_mode=work_mode,
        category=category,
        min_score=min_score,
        only_new=only_new,
        only_saved=only_saved,
        only_relevant=only_relevant,
        sort_by=sort_by,
        limit=limit,
        offset=offset,
    )
    return {"total": total, "items": [item.model_dump(mode="json") for item in items]}


@app.post("/api/jobs/{job_id}/save", response_model=JobOut)
def bookmark_job(
    job_id: int,
    payload: SaveJobRequest,
    db: Session = Depends(get_db),
) -> JobOut:
    updated = save_job(db, job_id=job_id, note=payload.note)
    if updated is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found.")
    return updated


@app.delete("/api/jobs/{job_id}/save")
def remove_bookmark(job_id: int, db: Session = Depends(get_db)) -> dict[str, object]:
    removed = unsave_job(db, job_id=job_id)
    if not removed:
        raise HTTPException(status_code=404, detail=f"Saved bookmark for job {job_id} not found.")
    return {"saved": False, "job_id": job_id}


@app.post("/api/search/run", response_model=SearchRunResult)
def trigger_search(request: SearchRequest) -> SearchRunResult:
    """Run the LangGraph job research workflow synchronously and store verified openings."""
    return run_job_research_agent(request)


@app.get("/api/search/history", response_model=list[SearchRunOut])
def search_history(
    limit: int = Query(default=25, ge=1, le=100),
    db: Session = Depends(get_db),
) -> list[SearchRunOut]:
    return list_search_runs(db, limit=limit)


@app.get("/api/scheduler")
def get_scheduler_status() -> dict[str, object]:
    return scheduler_manager.status()


@app.put("/api/scheduler")
def update_scheduler(payload: ScheduleConfigRequest) -> dict[str, object]:
    return scheduler_manager.update(
        enabled=payload.enabled,
        hour=payload.hour,
        minute=payload.minute,
    )
