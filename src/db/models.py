"""SQLAlchemy ORM models compatible with PostgreSQL (primary) and SQLite (dev fallback)."""

from datetime import datetime, timezone

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    """Base declarative class for all ORM tables."""


class SearchRun(Base):
    """Tracks every manual or scheduled agent search execution."""

    __tablename__ = "search_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    trigger_type: Mapped[str] = mapped_column(String(24), default="manual", nullable=False)
    user_query: Mapped[str | None] = mapped_column(Text, nullable=True)
    keywords: Mapped[list[str]] = mapped_column(JSON, default=list, nullable=False)
    locations: Mapped[list[str]] = mapped_column(JSON, default=list, nullable=False)
    providers_used: Mapped[list[str]] = mapped_column(JSON, default=list, nullable=False)
    status: Mapped[str] = mapped_column(String(24), default="running", nullable=False)

    total_discovered: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    total_relevant: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    new_jobs_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    updated_jobs_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    duplicates_skipped: Mapped[int] = mapped_column(Integer, default=0, nullable=False)

    summary: Mapped[str | None] = mapped_column(Text, nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, nullable=False
    )
    completed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    discovered_jobs: Mapped[list["JobListing"]] = relationship(
        back_populates="search_run", foreign_keys="JobListing.last_search_run_id"
    )


class JobListing(Base):
    """Normalized, deduplicated job opening discovered by the agent."""

    __tablename__ = "job_listings"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    fingerprint: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    canonical_url: Mapped[str] = mapped_column(String(1024), unique=True, nullable=False)
    apply_url: Mapped[str] = mapped_column(Text, nullable=False)

    title: Mapped[str] = mapped_column(String(300), nullable=False)
    company: Mapped[str] = mapped_column(String(250), nullable=False, default="Unknown")
    location: Mapped[str] = mapped_column(String(250), nullable=False, default="Delhi NCR")
    ncr_city: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    work_mode: Mapped[str | None] = mapped_column(String(32), nullable=True)

    salary: Mapped[str | None] = mapped_column(String(180), nullable=True)
    experience: Mapped[str | None] = mapped_column(String(120), nullable=True)
    skills: Mapped[list[str]] = mapped_column(JSON, default=list, nullable=False)
    posted_date: Mapped[str | None] = mapped_column(String(120), nullable=True)

    source: Mapped[str] = mapped_column(String(80), nullable=False, index=True)
    matched_keywords: Mapped[list[str]] = mapped_column(JSON, default=list, nullable=False)
    description_snippet: Mapped[str] = mapped_column(Text, default="", nullable=False)
    raw_description: Mapped[str] = mapped_column(Text, default="", nullable=False)

    ai_summary: Mapped[str] = mapped_column(Text, default="", nullable=False)
    relevance_score: Mapped[int] = mapped_column(Integer, default=0, nullable=False, index=True)
    relevance_label: Mapped[str] = mapped_column(String(20), default="Low", nullable=False)
    relevance_reason: Mapped[str] = mapped_column(Text, default="", nullable=False)
    role_category: Mapped[str] = mapped_column(
        String(80), default="AI / GenAI Engineer", nullable=False
    )
    is_relevant: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False, index=True)
    is_delhi_ncr: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False, index=True)
    analysis_source: Mapped[str] = mapped_column(String(24), default="heuristic", nullable=False)

    is_new: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False, index=True)
    seen_count: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    first_seen_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, nullable=False, index=True
    )
    last_checked_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, nullable=False, index=True
    )

    last_search_run_id: Mapped[int | None] = mapped_column(
        ForeignKey("search_runs.id", ondelete="SET NULL"), nullable=True
    )

    search_run: Mapped[SearchRun | None] = relationship(
        back_populates="discovered_jobs", foreign_keys=[last_search_run_id]
    )
    saved_entry: Mapped["SavedJob | None"] = relationship(
        back_populates="job", uselist=False, cascade="all, delete-orphan"
    )

    __table_args__ = (
        Index("ix_job_company_title", "company", "title"),
        Index("ix_job_relevant_score", "is_relevant", "relevance_score"),
    )


class SavedJob(Base):
    """User-bookmarked jobs with optional personal notes."""

    __tablename__ = "saved_jobs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    job_id: Mapped[int] = mapped_column(
        ForeignKey("job_listings.id", ondelete="CASCADE"), nullable=False
    )
    note: Mapped[str | None] = mapped_column(Text, nullable=True)
    saved_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, nullable=False
    )

    job: Mapped[JobListing] = relationship(back_populates="saved_entry")

    __table_args__ = (UniqueConstraint("job_id", name="uq_saved_job_id"),)


class SchedulerState(Base):
    """Persists daily automated search configuration across restarts."""

    __tablename__ = "scheduler_state"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    enabled: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    hour: Mapped[int] = mapped_column(Integer, default=9, nullable=False)
    minute: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    timezone: Mapped[str] = mapped_column(String(64), default="Asia/Kolkata", nullable=False)
    last_triggered_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False
    )
