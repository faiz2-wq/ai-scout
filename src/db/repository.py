"""Repository layer handling deduplication, persistence, tracking, and analytics."""

import hashlib
import re
from collections import Counter
from datetime import datetime, timedelta, timezone
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from sqlalchemy import desc, func, or_, select
from sqlalchemy.orm import Session, joinedload

from src.db.models import JobListing, SavedJob, SchedulerState, SearchRun
from src.schemas.job import JobAnalysis, JobOut, RawJobResult, SearchRunOut

TRACKING_QUERY_PARAMS = {
    "utm_source",
    "utm_medium",
    "utm_campaign",
    "utm_term",
    "utm_content",
    "ref",
    "refid",
    "trackingid",
    "trk",
    "trkinfo",
    "fbclid",
    "gclid",
    "position",
    "pagenum",
    "currentjobid",
    "src",
    "sid",
    "xp",
}


def canonicalize_url(url: str) -> str:
    """Strip tracking parameters and normalize host/path for reliable deduplication."""
    raw = (url or "").strip()
    if not raw:
        return ""
    parsed = urlparse(raw)
    scheme = (parsed.scheme or "https").lower()
    netloc = parsed.netloc.lower()
    if netloc.startswith("www."):
        netloc = netloc[4:]
    path = re.sub(r"/{2,}", "/", parsed.path.rstrip("/"))
    query_items = [
        (k, v)
        for k, v in parse_qsl(parsed.query, keep_blank_values=False)
        if k.lower() not in TRACKING_QUERY_PARAMS
    ]
    query_items.sort()
    query = urlencode(query_items)
    return urlunparse((scheme, netloc, path, "", query, ""))


def _normalize_text(value: str | None) -> str:
    if not value:
        return ""
    return re.sub(r"[^a-z0-9]+", " ", value.lower()).strip()


def compute_fingerprint(title: str, company: str, ncr_city: str | None, canonical_url: str) -> str:
    """Create deterministic SHA-256 fingerprint for deduplication."""
    norm_company = _normalize_text(company)
    norm_title = _normalize_text(title)
    norm_city = _normalize_text(ncr_city)
    if norm_company and norm_company not in {"unknown", "not specified"} and norm_title:
        key = f"entity::{norm_company}::{norm_title}::{norm_city}"
    else:
        key = f"url::{canonical_url}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def _merge_unique_str_list(existing: list[str] | None, incoming: list[str] | None) -> list[str]:
    seen: dict[str, str] = {}
    for item in (existing or []) + (incoming or []):
        cleaned = (item or "").strip()
        if cleaned:
            seen.setdefault(cleaned.lower(), cleaned)
    return list(seen.values())


def serialize_job(job: JobListing) -> JobOut:
    """Convert ORM JobListing into JobOut Pydantic model."""
    saved = job.saved_entry
    return JobOut(
        id=job.id,
        fingerprint=job.fingerprint,
        title=job.title,
        company=job.company,
        location=job.location,
        ncr_city=job.ncr_city,
        work_mode=job.work_mode,
        salary=job.salary,
        experience=job.experience,
        skills=list(job.skills or []),
        posted_date=job.posted_date,
        apply_url=job.apply_url,
        source=job.source,
        matched_keywords=list(job.matched_keywords or []),
        description_snippet=job.description_snippet or "",
        ai_summary=job.ai_summary or "",
        relevance_score=job.relevance_score,
        relevance_label=job.relevance_label,
        relevance_reason=job.relevance_reason or "",
        role_category=job.role_category,
        is_relevant=job.is_relevant,
        is_delhi_ncr=job.is_delhi_ncr,
        analysis_source=job.analysis_source,
        is_new=job.is_new,
        is_saved=saved is not None,
        saved_note=saved.note if saved else None,
        first_seen_at=job.first_seen_at,
        last_checked_at=job.last_checked_at,
        seen_count=job.seen_count,
    )


def create_search_run(
    db: Session,
    trigger_type: str,
    user_query: str | None,
    keywords: list[str],
    locations: list[str],
) -> SearchRun:
    run = SearchRun(
        trigger_type=trigger_type,
        user_query=user_query,
        keywords=keywords,
        locations=locations,
        status="running",
    )
    db.add(run)
    db.commit()
    db.refresh(run)
    return run


def finalize_search_run(
    db: Session,
    run_id: int,
    *,
    status: str,
    providers_used: list[str],
    total_discovered: int,
    total_relevant: int,
    new_jobs_count: int,
    updated_jobs_count: int,
    duplicates_skipped: int,
    summary: str | None = None,
    error_message: str | None = None,
) -> SearchRun:
    run = db.get(SearchRun, run_id)
    if run is None:
        raise ValueError(f"SearchRun {run_id} not found")
    run.status = status
    run.providers_used = providers_used
    run.total_discovered = total_discovered
    run.total_relevant = total_relevant
    run.new_jobs_count = new_jobs_count
    run.updated_jobs_count = updated_jobs_count
    run.duplicates_skipped = duplicates_skipped
    run.summary = summary
    run.error_message = error_message
    run.completed_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(run)
    return run


def mark_previous_new_jobs_seen(db: Session, older_than_hours: int = 24) -> int:
    """Demote stale 'is_new' flags older than threshold so new openings stand out."""
    cutoff = datetime.now(timezone.utc) - timedelta(hours=older_than_hours)
    rows = db.scalars(
        select(JobListing).where(JobListing.is_new.is_(True), JobListing.first_seen_at < cutoff)
    ).all()
    for row in rows:
        row.is_new = False
    db.commit()
    return len(rows)


def upsert_analyzed_jobs(
    db: Session,
    items: list[tuple[RawJobResult, JobAnalysis]],
    search_run_id: int | None = None,
) -> dict[str, object]:
    """Insert new jobs and update existing ones while tracking duplicates."""
    now = datetime.now(timezone.utc)
    new_jobs: list[JobListing] = []
    updated_count = 0
    duplicates_in_batch = 0
    seen_batch_keys: set[str] = set()

    for raw, analysis in items:
        canon_url = canonicalize_url(raw.url)
        if not canon_url:
            duplicates_in_batch += 1
            continue

        title = (analysis.clean_title or raw.title or "Untitled Role").strip()[:300]
        company = (analysis.company or raw.company or "Unknown").strip()[:250]
        location = (analysis.location or raw.location or raw.target_city or "Delhi NCR").strip()[:250]
        ncr_city = (analysis.ncr_city or raw.target_city or None)
        if ncr_city:
            ncr_city = ncr_city[:64]

        fp = compute_fingerprint(title, company, ncr_city, canon_url)

        if fp in seen_batch_keys or canon_url in seen_batch_keys:
            duplicates_in_batch += 1
            continue
        seen_batch_keys.add(fp)
        seen_batch_keys.add(canon_url)

        existing = db.scalar(
            select(JobListing).where(
                or_(JobListing.fingerprint == fp, JobListing.canonical_url == canon_url)
            )
        )

        snippet = (raw.snippet or raw.raw_description[:500] or "").strip()[:1200]
        raw_desc = (raw.raw_description or raw.snippet or "").strip()[:12000]

        if existing:
            existing.last_checked_at = now
            existing.seen_count += 1
            existing.is_new = False
            existing.last_search_run_id = search_run_id
            existing.matched_keywords = _merge_unique_str_list(
                existing.matched_keywords, [raw.keyword]
            )
            existing.skills = _merge_unique_str_list(existing.skills, analysis.skills)
            if not existing.salary and (analysis.salary or raw.salary):
                existing.salary = (analysis.salary or raw.salary or "")[:180]
            if not existing.experience and (analysis.experience or raw.experience):
                existing.experience = (analysis.experience or raw.experience or "")[:120]
            if not existing.posted_date and (analysis.posted_date or raw.posted_date):
                existing.posted_date = (analysis.posted_date or raw.posted_date or "")[:120]
            if analysis.relevance_score > existing.relevance_score or (
                existing.analysis_source != "gemini" and analysis.analysis_source == "gemini"
            ):
                existing.relevance_score = analysis.relevance_score
                existing.relevance_label = analysis.relevance_label
                existing.relevance_reason = analysis.reasoning
                existing.ai_summary = analysis.summary
                existing.role_category = analysis.role_category
                existing.is_relevant = analysis.is_relevant_agentic_ai
                existing.analysis_source = analysis.analysis_source
            if len(raw_desc) > len(existing.raw_description or ""):
                existing.raw_description = raw_desc
            if len(snippet) > len(existing.description_snippet or ""):
                existing.description_snippet = snippet
            updated_count += 1
        else:
            job = JobListing(
                fingerprint=fp,
                canonical_url=canon_url[:1024],
                apply_url=raw.url.strip(),
                title=title,
                company=company,
                location=location,
                ncr_city=ncr_city,
                work_mode=(analysis.work_mode or None),
                salary=(analysis.salary or raw.salary or None),
                experience=(analysis.experience or raw.experience or None),
                skills=_merge_unique_str_list(raw.skills_hint, analysis.skills),
                posted_date=(analysis.posted_date or raw.posted_date or None),
                source=raw.source[:80],
                matched_keywords=[raw.keyword] if raw.keyword else [],
                description_snippet=snippet,
                raw_description=raw_desc,
                ai_summary=analysis.summary or snippet[:300],
                relevance_score=analysis.relevance_score,
                relevance_label=analysis.relevance_label,
                relevance_reason=analysis.reasoning,
                role_category=(analysis.role_category or "AI / GenAI Engineer")[:80],
                is_relevant=analysis.is_relevant_agentic_ai,
                is_delhi_ncr=analysis.is_delhi_ncr,
                analysis_source=analysis.analysis_source,
                is_new=True,
                seen_count=1,
                first_seen_at=now,
                last_checked_at=now,
                last_search_run_id=search_run_id,
            )
            db.add(job)
            db.flush()
            new_jobs.append(job)

    db.commit()
    for job in new_jobs:
        db.refresh(job)

    return {
        "new_jobs": new_jobs,
        "new_count": len(new_jobs),
        "updated_count": updated_count,
        "duplicates_skipped": duplicates_in_batch,
    }


def list_jobs(
    db: Session,
    *,
    q: str | None = None,
    city: str | None = None,
    work_mode: str | None = None,
    min_score: int = 0,
    only_new: bool = False,
    only_saved: bool = False,
    only_relevant: bool = False,
    category: str | None = None,
    sort_by: str = "relevance",
    limit: int = 100,
    offset: int = 0,
) -> tuple[list[JobOut], int]:
    """Query jobs with filtering, sorting, and pagination."""
    stmt = select(JobListing).options(joinedload(JobListing.saved_entry))

    if only_saved:
        stmt = stmt.join(SavedJob, SavedJob.job_id == JobListing.id)
    if only_new:
        stmt = stmt.where(JobListing.is_new.is_(True))
    if only_relevant:
        stmt = stmt.where(JobListing.is_relevant.is_(True))
    if min_score > 0:
        stmt = stmt.where(JobListing.relevance_score >= min_score)
    if city and city.lower() not in {"all", "all india"}:
        city_lower = f"%{city.lower()}%"
        stmt = stmt.where(
            or_(
                func.lower(JobListing.ncr_city).like(city_lower),
                func.lower(JobListing.location).like(city_lower),
            )
        )
    if work_mode and work_mode.lower() != "all":
        stmt = stmt.where(func.lower(JobListing.work_mode) == work_mode.lower())
    if category and category.lower() != "all":
        stmt = stmt.where(func.lower(JobListing.role_category) == category.lower())
    if q and q.strip():
        pattern = f"%{q.strip().lower()}%"
        stmt = stmt.where(
            or_(
                func.lower(JobListing.title).like(pattern),
                func.lower(JobListing.company).like(pattern),
                func.lower(JobListing.location).like(pattern),
                func.lower(JobListing.ai_summary).like(pattern),
                func.lower(JobListing.description_snippet).like(pattern),
                func.lower(JobListing.raw_description).like(pattern),
            )
        )

    count_stmt = select(func.count()).select_from(stmt.subquery())
    total = int(db.scalar(count_stmt) or 0)

    if sort_by == "newest":
        stmt = stmt.order_by(desc(JobListing.first_seen_at), desc(JobListing.relevance_score))
    elif sort_by == "last_checked":
        stmt = stmt.order_by(desc(JobListing.last_checked_at), desc(JobListing.relevance_score))
    else:
        stmt = stmt.order_by(desc(JobListing.relevance_score), desc(JobListing.first_seen_at))

    rows = db.scalars(stmt.offset(offset).limit(limit)).unique().all()
    return [serialize_job(row) for row in rows], total


def save_job(db: Session, job_id: int, note: str | None = None) -> JobOut | None:
    job = db.scalar(
        select(JobListing).options(joinedload(JobListing.saved_entry)).where(JobListing.id == job_id)
    )
    if not job:
        return None
    if job.saved_entry:
        job.saved_entry.note = note
    else:
        db.add(SavedJob(job_id=job.id, note=note))
    db.commit()
    db.expire_all()
    refreshed = db.scalar(
        select(JobListing).options(joinedload(JobListing.saved_entry)).where(JobListing.id == job_id)
    )
    return serialize_job(refreshed) if refreshed else None


def unsave_job(db: Session, job_id: int) -> bool:
    entry = db.scalar(select(SavedJob).where(SavedJob.job_id == job_id))
    if not entry:
        return False
    db.delete(entry)
    db.commit()
    return True


def list_search_runs(db: Session, limit: int = 25) -> list[SearchRunOut]:
    rows = db.scalars(select(SearchRun).order_by(desc(SearchRun.started_at)).limit(limit)).all()
    return [SearchRunOut.model_validate(row) for row in rows]


def get_dashboard_stats(
    db: Session,
    *,
    database_backend: str,
    gemini_enabled: bool,
    configured_providers: list[str],
) -> dict[str, object]:
    jobs = db.scalars(select(JobListing)).all()
    total_jobs = len(jobs)
    new_jobs = sum(1 for j in jobs if j.is_new)
    high_rel = sum(1 for j in jobs if j.relevance_score >= 70)
    ncr_jobs = sum(1 for j in jobs if j.is_delhi_ncr)
    saved_jobs = int(db.scalar(select(func.count(SavedJob.id))) or 0)
    total_runs = int(db.scalar(select(func.count(SearchRun.id))) or 0)
    last_run = db.scalar(select(SearchRun.completed_at).order_by(desc(SearchRun.started_at)).limit(1))

    by_city: Counter[str] = Counter()
    by_work_mode: Counter[str] = Counter()
    by_category: Counter[str] = Counter()
    by_source: Counter[str] = Counter()
    skill_counter: Counter[str] = Counter()

    for j in jobs:
        by_city[j.ncr_city or "India"] += 1
        by_work_mode[j.work_mode or "Unknown"] += 1
        by_category[j.role_category or "AI / GenAI Engineer"] += 1
        by_source[j.source or "unknown"] += 1
        for skill in (j.skills or []):
            if skill:
                skill_counter[skill] += 1

    top_skills = [
        {"skill": name, "count": count} for name, count in skill_counter.most_common(12)
    ]

    return {
        "total_jobs": total_jobs,
        "new_jobs": new_jobs,
        "high_relevance_jobs": high_rel,
        "saved_jobs": saved_jobs,
        "ncr_jobs": ncr_jobs,
        "total_search_runs": total_runs,
        "last_search_at": last_run,
        "by_city": dict(by_city.most_common()),
        "by_work_mode": dict(by_work_mode.most_common()),
        "by_category": dict(by_category.most_common()),
        "by_source": dict(by_source.most_common()),
        "top_skills": top_skills,
        "database_backend": database_backend,
        "gemini_enabled": gemini_enabled,
        "configured_providers": configured_providers,
    }


def get_or_create_scheduler_state(
    db: Session,
    default_enabled: bool = False,
    default_hour: int = 9,
    default_minute: int = 0,
    default_timezone: str = "Asia/Kolkata",
) -> SchedulerState:
    state = db.get(SchedulerState, 1)
    if state is None:
        state = SchedulerState(
            id=1,
            enabled=default_enabled,
            hour=default_hour,
            minute=default_minute,
            timezone=default_timezone,
        )
        db.add(state)
        db.commit()
        db.refresh(state)
    return state
