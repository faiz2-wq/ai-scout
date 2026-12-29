"""Typed Pydantic models shared across search, Gemini analysis, LangGraph, and FastAPI."""

from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, Field, HttpUrl


class RawJobResult(BaseModel):
    """Unprocessed job listing discovered from a search provider or public feed."""

    title: str
    url: str
    snippet: str = ""
    company: Optional[str] = None
    location: Optional[str] = None
    salary: Optional[str] = None
    experience: Optional[str] = None
    posted_date: Optional[str] = None
    source: str
    keyword: str
    target_city: Optional[str] = None
    raw_description: str = ""
    skills_hint: list[str] = Field(default_factory=list)


class JobAnalysis(BaseModel):
    """Structured analysis produced by Google Gemini (or transparent heuristic fallback)."""

    is_relevant_agentic_ai: bool = Field(
        description="True if role meaningfully involves Agentic AI, GenAI, LLMs, RAG, LangChain, LangGraph, or AI automation."
    )
    relevance_score: int = Field(
        ge=0,
        le=100,
        description="0-100 relevance score for Agentic AI / Generative AI engineering.",
    )
    relevance_label: Literal["High", "Medium", "Low"] = Field(
        description="Bucketed relevance level: High (>=70), Medium (45-69), Low (<45)."
    )
    role_category: str = Field(
        default="AI / GenAI Engineer",
        description="Primary category such as Agentic AI, Generative AI, LLM/RAG, AI Automation, AI Solutions, or Non-AI.",
    )
    clean_title: Optional[str] = None
    company: Optional[str] = None
    location: Optional[str] = None
    ncr_city: Optional[str] = Field(
        default=None,
        description="Normalized Indian city/region: e.g. Bengaluru, Hyderabad, Pune, Mumbai, Chennai, Delhi, Noida, Gurugram, Kolkata, Remote (India), India, or Other.",
    )
    is_india: bool = Field(
        default=True,
        description="True if location is anywhere in India (Onsite, Hybrid, or Remote India/worldwide eligible).",
    )
    is_delhi_ncr: bool = Field(
        default=False,
        description="True if location is specifically in Delhi NCR (Delhi, Noida, Gurugram, Ghaziabad, Faridabad).",
    )
    work_mode: Optional[str] = Field(
        default=None, description="Onsite, Hybrid, Remote, or Unknown."
    )
    salary: Optional[str] = None
    experience: Optional[str] = None
    skills: list[str] = Field(default_factory=list)
    posted_date: Optional[str] = None
    summary: str = Field(
        default="",
        description="Concise 1-2 sentence factual summary strictly grounded in the job text.",
    )
    reasoning: str = Field(
        default="",
        description="Short explanation of why this relevance score was assigned.",
    )
    analysis_source: Literal["gemini", "heuristic"] = "heuristic"


class SearchRequest(BaseModel):
    """Request payload for manual or agent-driven job searches."""

    query: Optional[str] = Field(
        default=None,
        description="Optional natural-language job search request (e.g. 'Find LangGraph jobs in Noida and Gurugram').",
    )
    keywords: list[str] = Field(
        default_factory=list,
        description="Specific search keywords. Empty uses the default 10 Agentic AI keywords.",
    )
    locations: list[str] = Field(
        default_factory=list,
        description="Target Indian cities/regions. Empty searches all of India.",
    )
    work_modes: list[str] = Field(
        default_factory=list,
        description="Allowed work modes: Onsite, Hybrid, Remote. Empty includes all work modes.",
    )
    max_results_per_keyword: int = Field(default=6, ge=1, le=20)
    min_relevance_score: int = Field(default=35, ge=0, le=100)
    fetch_full_pages: bool = Field(default=True)
    include_remote_india: bool = Field(default=True)
    trigger_type: Literal["manual", "scheduled"] = "manual"


class JobOut(BaseModel):
    """Serialized job listing returned by the API."""

    id: int
    fingerprint: str
    title: str
    company: str
    location: str
    ncr_city: Optional[str] = None
    work_mode: Optional[str] = None
    salary: Optional[str] = None
    experience: Optional[str] = None
    skills: list[str] = Field(default_factory=list)
    posted_date: Optional[str] = None
    apply_url: str
    source: str
    matched_keywords: list[str] = Field(default_factory=list)
    description_snippet: str = ""
    ai_summary: str = ""
    relevance_score: int = 0
    relevance_label: str = "Low"
    relevance_reason: str = ""
    role_category: str = "AI / GenAI Engineer"
    is_relevant: bool = False
    is_delhi_ncr: bool = False
    analysis_source: str = "heuristic"
    is_new: bool = True
    is_saved: bool = False
    saved_note: Optional[str] = None
    first_seen_at: datetime
    last_checked_at: datetime
    seen_count: int = 1

    model_config = {"from_attributes": True}


class SearchRunOut(BaseModel):
    """Serialized search execution history record."""

    id: int
    trigger_type: str
    user_query: Optional[str] = None
    keywords: list[str] = Field(default_factory=list)
    locations: list[str] = Field(default_factory=list)
    providers_used: list[str] = Field(default_factory=list)
    status: str
    total_discovered: int = 0
    total_relevant: int = 0
    new_jobs_count: int = 0
    updated_jobs_count: int = 0
    duplicates_skipped: int = 0
    summary: Optional[str] = None
    error_message: Optional[str] = None
    started_at: datetime
    completed_at: Optional[datetime] = None

    model_config = {"from_attributes": True}


class SaveJobRequest(BaseModel):
    """Payload to bookmark/save a job."""

    note: Optional[str] = Field(default=None, max_length=1000)


class ScheduleConfigRequest(BaseModel):
    """Update automated daily search schedule."""

    enabled: bool
    hour: int = Field(ge=0, le=23, default=9)
    minute: int = Field(ge=0, le=59, default=0)


class DashboardStats(BaseModel):
    """Aggregate KPI metrics for the dashboard."""

    total_jobs: int
    new_jobs: int
    high_relevance_jobs: int
    saved_jobs: int
    ncr_jobs: int
    total_search_runs: int
    last_search_at: Optional[datetime] = None
    by_city: dict[str, int] = Field(default_factory=dict)
    by_work_mode: dict[str, int] = Field(default_factory=dict)
    by_category: dict[str, int] = Field(default_factory=dict)
    by_source: dict[str, int] = Field(default_factory=dict)
    top_skills: list[dict[str, object]] = Field(default_factory=list)
    database_backend: str
    gemini_enabled: bool
    configured_providers: list[str] = Field(default_factory=list)


class SearchRunResult(BaseModel):
    """Immediate summary returned after a LangGraph search workflow runs."""

    run: SearchRunOut
    parsed_intent: dict[str, object] = Field(default_factory=dict)
    provider_errors: dict[str, str] = Field(default_factory=dict)
    new_jobs: list[JobOut] = Field(default_factory=list)
