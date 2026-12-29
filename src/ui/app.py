"""Modern, minimalist Streamlit dashboard for the All-India Agentic AI Job Research Agent."""

import html
import sys
from datetime import datetime
from pathlib import Path

import altair as alt
import httpx
import pandas as pd
import streamlit as st

# Ensure project root is importable when launched via `streamlit run src/ui/app.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agent.graph import run_job_research_agent
from src.agent.scheduler import scheduler_manager
from src.ai.gemini_analyzer import GeminiJobAnalyzer
from src.config import get_settings
from src.constants import DEFAULT_KEYWORDS, INDIA_LOCATIONS, WORK_MODES
from src.db.repository import (
    get_dashboard_stats,
    list_jobs,
    list_search_runs,
    save_job,
    unsave_job,
)
from src.db.session import get_database_info, get_session_factory, init_db
from src.schemas.job import SearchRequest

st.set_page_config(
    page_title="AI Scout · Agentic AI Job Research",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom minimalist editorial CSS
# ---------------------------------------------------------------------------
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap');

:root {
  --bg: #F7F7F5;
  --surface: #FFFFFF;
  --border: #E8E6E1;
  --border-strong: #D5D2CA;
  --ink: #14181F;
  --ink-muted: #5B6270;
  --ink-soft: #8B909A;
  --accent: #4338CA;
  --accent-soft: #EEF2FF;
  --green: #047857;
  --green-soft: #ECFDF5;
  --amber: #B45309;
  --amber-soft: #FFFBEB;
  --slate-soft: #F1F2F4;
}

html, body, [class*="css"] {
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
  color: var(--ink);
}

.stApp {
  background-color: var(--bg);
}

.block-container {
  padding-top: 2rem;
  padding-bottom: 3rem;
  max-width: 1220px;
}

/* Hide default footer and reduce header noise */
#MainMenu, footer { visibility: hidden; }
header[data-testid="stHeader"] {
  background: transparent;
}

section[data-testid="stSidebar"] {
  background-color: #FFFFFF;
  border-right: 1px solid var(--border);
}

/* Hero Banner */
.hero-wrap {
  display: flex;
  justify-content: space-between;
  align-items: flex-end;
  gap: 1.5rem;
  flex-wrap: wrap;
  margin-bottom: 1.5rem;
  padding-bottom: 1.25rem;
  border-bottom: 1px solid var(--border);
}

.hero-eyebrow {
  font-size: 0.72rem;
  font-weight: 700;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: var(--accent);
  margin-bottom: 0.35rem;
}

.hero-title {
  font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
  font-size: 2rem;
  font-weight: 800;
  letter-spacing: -0.03em;
  line-height: 1.15;
  margin: 0;
  color: var(--ink);
}

.hero-subtitle {
  margin-top: 0.4rem;
  color: var(--ink-muted);
  font-size: 0.94rem;
  max-width: 620px;
}

.status-row {
  display: flex;
  gap: 0.5rem;
  flex-wrap: wrap;
  align-items: center;
}

.status-pill {
  display: inline-flex;
  align-items: center;
  gap: 0.4rem;
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 999px;
  padding: 0.32rem 0.78rem;
  font-size: 0.76rem;
  font-weight: 600;
  color: var(--ink-muted);
}

.status-dot {
  width: 7px;
  height: 7px;
  border-radius: 999px;
  display: inline-block;
}
.dot-green { background: #10B981; }
.dot-amber { background: #F59E0B; }
.dot-indigo { background: #6366F1; }

/* KPI Grid */
.kpi-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 16px;
  padding: 1.15rem 1.25rem;
  transition: border-color 0.18s ease, transform 0.18s ease;
}
.kpi-card:hover {
  border-color: var(--border-strong);
  transform: translateY(-1px);
}
.kpi-label {
  font-size: 0.76rem;
  font-weight: 600;
  letter-spacing: 0.04em;
  text-transform: uppercase;
  color: var(--ink-soft);
  margin-bottom: 0.45rem;
}
.kpi-value {
  font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
  font-size: 1.95rem;
  font-weight: 800;
  letter-spacing: -0.03em;
  color: var(--ink);
  line-height: 1.1;
}
.kpi-foot {
  font-size: 0.78rem;
  color: var(--ink-muted);
  margin-top: 0.35rem;
}

/* Job Card */
.job-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 18px;
  padding: 1.3rem 1.45rem 1.15rem 1.45rem;
  margin-bottom: 0.9rem;
  transition: border-color 0.18s ease, box-shadow 0.18s ease;
}
.job-card:hover {
  border-color: #C7D2FE;
  box-shadow: 0 8px 24px rgba(20, 24, 31, 0.05);
}

.job-top {
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
  gap: 1rem;
  flex-wrap: wrap;
}

.job-company-line {
  display: flex;
  align-items: center;
  gap: 0.5rem;
  flex-wrap: wrap;
  margin-bottom: 0.25rem;
}

.job-company {
  font-size: 0.85rem;
  font-weight: 600;
  color: var(--accent);
}

.job-title {
  font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
  font-size: 1.15rem;
  font-weight: 700;
  letter-spacing: -0.02em;
  color: var(--ink);
  margin: 0;
  line-height: 1.3;
}

.badge {
  display: inline-flex;
  align-items: center;
  border-radius: 999px;
  padding: 0.22rem 0.65rem;
  font-size: 0.72rem;
  font-weight: 700;
  letter-spacing: 0.02em;
  white-space: nowrap;
}
.badge-high { background: var(--green-soft); color: var(--green); border: 1px solid #A7F3D0; }
.badge-med { background: var(--amber-soft); color: var(--amber); border: 1px solid #FDE68A; }
.badge-low { background: var(--slate-soft); color: var(--ink-muted); border: 1px solid var(--border); }
.badge-new { background: var(--accent-soft); color: var(--accent); border: 1px solid #C7D2FE; }
.badge-cat { background: #F5F5F2; color: var(--ink-muted); border: 1px solid var(--border); }

.job-meta {
  display: flex;
  flex-wrap: wrap;
  gap: 0.85rem 1.2rem;
  margin: 0.7rem 0 0.75rem 0;
  font-size: 0.83rem;
  color: var(--ink-muted);
}

.job-summary {
  font-size: 0.88rem;
  line-height: 1.55;
  color: #374151;
  margin-bottom: 0.85rem;
}

.skill-row {
  display: flex;
  flex-wrap: wrap;
  gap: 0.4rem;
  margin-bottom: 0.9rem;
}

.skill-chip {
  background: #F4F4F1;
  color: #2D333B;
  border: 1px solid #E5E3DC;
  border-radius: 8px;
  padding: 0.2rem 0.58rem;
  font-size: 0.74rem;
  font-weight: 500;
}

.job-footer {
  display: flex;
  justify-content: space-between;
  align-items: center;
  flex-wrap: wrap;
  gap: 0.6rem;
  padding-top: 0.75rem;
  border-top: 1px solid #F1EFEA;
  font-size: 0.76rem;
  color: var(--ink-soft);
}

.apply-btn {
  display: inline-flex;
  align-items: center;
  gap: 0.35rem;
  background: var(--ink);
  color: #FFFFFF !important;
  text-decoration: none !important;
  padding: 0.42rem 0.95rem;
  border-radius: 999px;
  font-size: 0.79rem;
  font-weight: 600;
  transition: background 0.16s ease;
}
.apply-btn:hover {
  background: var(--accent);
}

/* Empty State */
.empty-state {
  background: var(--surface);
  border: 1px dashed var(--border-strong);
  border-radius: 18px;
  padding: 3rem 2rem;
  text-align: center;
  margin: 1rem 0;
}
.empty-title {
  font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
  font-size: 1.2rem;
  font-weight: 700;
  margin-bottom: 0.4rem;
}
.empty-sub {
  color: var(--ink-muted);
  font-size: 0.9rem;
  max-width: 520px;
  margin: 0 auto;
}

/* Subtle note banner */
.info-strip {
  background: #FFFBEB;
  border: 1px solid #FDE68A;
  color: #92400E;
  border-radius: 12px;
  padding: 0.65rem 1rem;
  font-size: 0.82rem;
  margin-bottom: 1.1rem;
}

/* Clean Tabs */
button[data-baseweb="tab"] {
  font-size: 0.88rem !important;
  font-weight: 600 !important;
  padding: 0.65rem 0.9rem !important;
}

div.stButton > button[kind="primary"] {
  background-color: var(--accent);
  border-color: var(--accent);
  border-radius: 10px;
  font-weight: 600;
}
div.stButton > button[kind="secondary"] {
  border-radius: 10px;
  border-color: var(--border-strong);
}
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Backend client with seamless direct-local fallback
# ---------------------------------------------------------------------------
settings = get_settings()


@st.cache_resource
def _bootstrap_db() -> tuple[str, str]:
    return init_db()


_bootstrap_db()


@st.cache_data(ttl=15, show_spinner=False)
def _api_available() -> bool:
    try:
        resp = httpx.get(f"{settings.api_base_url.rstrip('/')}/health", timeout=0.6)
        return resp.status_code == 200
    except Exception:  # noqa: BLE001
        return False


def fetch_stats(use_api: bool) -> dict[str, object]:
    if use_api:
        try:
            r = httpx.get(f"{settings.api_base_url.rstrip('/')}/api/stats", timeout=5)
            r.raise_for_status()
            return r.json()
        except Exception:  # noqa: BLE001
            pass
    db_info = get_database_info()
    with get_session_factory()() as db:
        return get_dashboard_stats(
            db,
            database_backend=str(db_info["backend"]),
            gemini_enabled=settings.has_gemini,
            configured_providers=settings.configured_providers(),
        )


def fetch_jobs(use_api: bool, **filters) -> tuple[list[dict[str, object]], int]:
    if use_api:
        try:
            params = {k: v for k, v in filters.items() if v is not None and v != ""}
            r = httpx.get(f"{settings.api_base_url.rstrip('/')}/api/jobs", params=params, timeout=10)
            r.raise_for_status()
            data = r.json()
            return list(data.get("items") or []), int(data.get("total") or 0)
        except Exception:  # noqa: BLE001
            pass
    with get_session_factory()() as db:
        items, total = list_jobs(db, **filters)
        return [item.model_dump(mode="json") for item in items], total


def fetch_history(use_api: bool) -> list[dict[str, object]]:
    if use_api:
        try:
            r = httpx.get(f"{settings.api_base_url.rstrip('/')}/api/search/history", timeout=5)
            r.raise_for_status()
            return r.json()
        except Exception:  # noqa: BLE001
            pass
    with get_session_factory()() as db:
        runs = list_search_runs(db, limit=30)
        return [run.model_dump(mode="json") for run in runs]


def execute_search(use_api: bool, req: SearchRequest) -> dict[str, object]:
    if use_api:
        try:
            r = httpx.post(
                f"{settings.api_base_url.rstrip('/')}/api/search/run",
                json=req.model_dump(),
                timeout=300,
            )
            r.raise_for_status()
            return r.json()
        except Exception:  # noqa: BLE001
            pass
    result = run_job_research_agent(req)
    return result.model_dump(mode="json")


def toggle_bookmark(use_api: bool, job_id: int, currently_saved: bool, note: str | None = None) -> None:
    if use_api:
        try:
            base = f"{settings.api_base_url.rstrip('/')}/api/jobs/{job_id}/save"
            if currently_saved and note is None:
                httpx.delete(base, timeout=5)
            else:
                httpx.post(base, json={"note": note}, timeout=5)
            return
        except Exception:  # noqa: BLE001
            pass
    with get_session_factory()() as db:
        if currently_saved and note is None:
            unsave_job(db, job_id)
        else:
            save_job(db, job_id, note=note)


def get_scheduler(use_api: bool) -> dict[str, object]:
    if use_api:
        try:
            r = httpx.get(f"{settings.api_base_url.rstrip('/')}/api/scheduler", timeout=5)
            r.raise_for_status()
            return r.json()
        except Exception:  # noqa: BLE001
            pass
    return scheduler_manager.status()


def save_scheduler(use_api: bool, enabled: bool, hour: int, minute: int) -> dict[str, object]:
    if use_api:
        try:
            r = httpx.put(
                f"{settings.api_base_url.rstrip('/')}/api/scheduler",
                json={"enabled": enabled, "hour": hour, "minute": minute},
                timeout=5,
            )
            r.raise_for_status()
            return r.json()
        except Exception:  # noqa: BLE001
            pass
    return scheduler_manager.update(enabled=enabled, hour=hour, minute=minute)


def format_timestamp(value: object) -> str:
    if not value:
        return "—"
    try:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return dt.strftime("%d %b %Y, %H:%M")
    except Exception:  # noqa: BLE001
        return str(value)[:16]


def render_job_card(job: dict[str, object], *, use_api: bool, key_prefix: str = "feed") -> None:
    """Render a minimalist editorial job card with save toggle and direct apply link."""
    job_id = int(job["id"])
    title = html.escape(str(job.get("title") or "Untitled Role"))
    company = html.escape(str(job.get("company") or "Unknown"))
    location = html.escape(str(job.get("ncr_city") or job.get("location") or "Delhi NCR"))
    raw_loc = html.escape(str(job.get("location") or ""))
    loc_display = location if location.lower() in raw_loc.lower() else f"{location}"
    work_mode = html.escape(str(job.get("work_mode") or ""))
    salary = html.escape(str(job.get("salary") or "Salary not listed"))
    experience = html.escape(str(job.get("experience") or "Experience not listed"))
    posted = html.escape(str(job.get("posted_date") or "Date N/A"))
    source = html.escape(str(job.get("source") or "web"))
    summary = html.escape(str(job.get("ai_summary") or job.get("description_snippet") or ""))
    category = html.escape(str(job.get("role_category") or "AI Role"))
    score = int(job.get("relevance_score") or 0)
    label = str(job.get("relevance_label") or "Low")
    is_new = bool(job.get("is_new"))
    is_saved = bool(job.get("is_saved"))
    apply_url = html.escape(str(job.get("apply_url") or "#"), quote=True)
    last_checked = html.escape(format_timestamp(job.get("last_checked_at")))
    analysis_src = "Gemini" if job.get("analysis_source") == "gemini" else "Heuristic"
    skills = list(job.get("skills") or [])

    score_class = "badge-high" if label == "High" else ("badge-med" if label == "Medium" else "badge-low")
    new_html = '<span class="badge badge-new">NEW</span>' if is_new else ""
    mode_html = f'<span>• {work_mode}</span>' if work_mode and work_mode != "Unknown" else ""
    skills_html = "".join(
        f'<span class="skill-chip">{html.escape(str(s))}</span>' for s in skills[:9]
    )

    st.markdown(
        f"""
<div class="job-card">
  <div class="job-top">
    <div style="flex: 1; min-width: 240px;">
      <div class="job-company-line">
        <span class="job-company">{company}</span>
        <span class="badge badge-cat">{category}</span>
        {new_html}
      </div>
      <h3 class="job-title">{title}</h3>
    </div>
    <div style="display:flex; gap:0.4rem; align-items:center;">
      <span class="badge {score_class}">{score}% · {label} Match</span>
    </div>
  </div>

  <div class="job-meta">
    <span>📍 {loc_display} {mode_html}</span>
    <span>💼 {experience}</span>
    <span>₹ {salary}</span>
    <span>🗓 Posted: {posted}</span>
  </div>

  <div class="job-summary">{summary}</div>
  {f'<div class="skill-row">{skills_html}</div>' if skills_html else ''}

  <div class="job-footer">
    <span>Source: <strong>{source}</strong> &nbsp;·&nbsp; Scored by {analysis_src} &nbsp;·&nbsp; Last checked: {last_checked}</span>
    <a class="apply-btn" href="{apply_url}" target="_blank" rel="noopener noreferrer">Apply directly ↗</a>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )

    # Compact action bar beneath card
    c1, c2, c3 = st.columns([1.4, 3.6, 1.5])
    with c1:
        btn_label = "★ Saved" if is_saved else "☆ Save job"
        if st.button(btn_label, key=f"{key_prefix}_save_{job_id}", width="stretch"):
            toggle_bookmark(use_api, job_id, is_saved, note=None if is_saved else str(job.get("saved_note") or ""))
            st.rerun()
    with c2:
        reason = str(job.get("relevance_reason") or "").strip()
        if reason:
            with st.expander("Why matched", expanded=False):
                st.caption(reason)
                st.caption(f"Direct URL: {job.get('apply_url')}")
    with c3:
        if key_prefix == "saved":
            note_val = st.text_input(
                "Note",
                value=str(job.get("saved_note") or ""),
                key=f"{key_prefix}_note_{job_id}",
                label_visibility="collapsed",
                placeholder="Add personal note...",
            )
            if note_val != str(job.get("saved_note") or ""):
                if st.button("Save note", key=f"{key_prefix}_savenote_{job_id}"):
                    toggle_bookmark(use_api, job_id, True, note=note_val)
                    st.toast("Note updated")
                    st.rerun()


# ---------------------------------------------------------------------------
# Sidebar: Agent Runner, Daily Scheduler & Diagnostics
# ---------------------------------------------------------------------------
use_api = _api_available()
stats = fetch_stats(use_api)
db_backend = str(stats.get("database_backend") or "unknown")
gemini_on = bool(stats.get("gemini_enabled"))

with st.sidebar:
    st.markdown("### ◈ Agent Controls")
    st.caption("Run real-time research across **all of India** (Onsite, Hybrid & Remote) using LangGraph.")

    with st.form("run_search_form", border=False):
        user_query = st.text_area(
            "Natural-language request (optional)",
            placeholder="e.g. Find LangGraph or RAG roles anywhere in India (remote/hybrid/office)",
            height=78,
        )
        selected_keywords = st.multiselect(
            "Keywords",
            options=DEFAULT_KEYWORDS,
            default=DEFAULT_KEYWORDS[:5],
            help="Leave empty to search all 10 target keywords.",
        )
        selected_locations = st.multiselect(
            "Indian Cities / Regions",
            options=INDIA_LOCATIONS,
            default=[],
            help="Leave empty to search ALL of India (recommended).",
        )
        selected_work_modes = st.multiselect(
            "Work Modes",
            options=WORK_MODES,
            default=WORK_MODES,
            help="Includes Onsite (Office), Hybrid, and Remote. Leave empty or select all to include every mode.",
        )
        col_a, col_b = st.columns(2)
        with col_a:
            max_per_kw = st.number_input("Max / keyword", min_value=2, max_value=15, value=5)
        with col_b:
            min_score = st.number_input("Min score", min_value=0, max_value=90, value=30, step=5)
        fetch_pages = st.checkbox("Enrich public job pages", value=True)
        include_remote = st.checkbox("Include Remote (India)", value=True)
        submitted = st.form_submit_button("Run Job Research Agent", type="primary", width="stretch")

    if submitted:
        # If user selected all 3 modes (or none), pass empty list so "Unknown" mode jobs aren't dropped
        effective_modes = (
            []
            if not selected_work_modes or set(selected_work_modes) == set(WORK_MODES)
            else selected_work_modes
        )
        req = SearchRequest(
            query=user_query.strip() or None,
            keywords=selected_keywords,
            locations=selected_locations,
            work_modes=effective_modes,
            max_results_per_keyword=int(max_per_kw),
            min_relevance_score=int(min_score),
            fetch_full_pages=fetch_pages,
            include_remote_india=include_remote,
            trigger_type="manual",
        )
        with st.status("Running LangGraph agent workflow...", expanded=True) as status_box:
            st.write("Parsing intent, discovering real listings, enriching pages, and scoring relevance...")
            result = execute_search(use_api, req)
            run_info = result.get("run") or {}
            st.write(run_info.get("summary") or "Completed.")
            if result.get("provider_errors"):
                st.warning(f"Provider warnings: {result['provider_errors']}")
            status_box.update(
                label=f"Done — {run_info.get('new_jobs_count', 0)} new jobs added",
                state="complete",
                expanded=False,
            )
        st.rerun()

    st.divider()
    st.markdown("### ◷ Daily Automation")
    sched = get_scheduler(use_api)
    auto_enabled = st.toggle("Enable daily search", value=bool(sched.get("enabled")))
    tcol1, tcol2 = st.columns(2)
    with tcol1:
        sched_hour = st.number_input("Hour (IST)", min_value=0, max_value=23, value=int(sched.get("hour", 9)))
    with tcol2:
        sched_min = st.number_input("Minute", min_value=0, max_value=59, value=int(sched.get("minute", 0)))
    if st.button("Save schedule", width="stretch"):
        updated = save_scheduler(use_api, auto_enabled, int(sched_hour), int(sched_min))
        if updated.get("enabled"):
            st.success(f"Scheduled daily at {int(sched_hour):02d}:{int(sched_min):02d} IST.")
        else:
            st.info("Daily automation paused.")
    if sched.get("next_run_at"):
        st.caption(f"Next run: {format_timestamp(sched['next_run_at'])}")

    st.divider()
    st.markdown("### ⚙ Environment")
    st.caption(f"Mode: **{'FastAPI Backend' if use_api else 'Direct Local Engine'}**")
    st.caption(f"Database: **`{db_backend}`**")
    st.caption(f"Gemini AI: **{'Connected' if gemini_on else 'Not set (Heuristic)'}**")
    st.caption(f"Sources: {', '.join(stats.get('configured_providers') or []) or 'none'}")
    if st.button("Test Gemini connection", width="stretch"):
        check = GeminiJobAnalyzer().test_connection()
        if check["healthy"]:
            st.success(str(check["message"]))
        else:
            st.warning(str(check["message"]))


# ---------------------------------------------------------------------------
# Hero Header & Status Pills
# ---------------------------------------------------------------------------
db_dot = "dot-green" if db_backend == "postgresql" else "dot-amber"
db_label = "PostgreSQL" if db_backend == "postgresql" else "SQLite Dev Fallback"
gem_dot = "dot-green" if gemini_on else "dot-amber"
gem_label = f"Gemini · {settings.gemini_model}" if gemini_on else "Heuristic Scoring"

st.markdown(
    f"""
<div class="hero-wrap">
  <div>
    <div class="hero-eyebrow">All India · Onsite · Hybrid · Remote</div>
    <h1 class="hero-title">AI Scout</h1>
    <div class="hero-subtitle">
      Live discovery, deduplication, and relevance scoring for Agentic AI, LLM, LangGraph, and Generative AI roles across all of India — office, hybrid, and remote.
    </div>
  </div>
  <div class="status-row">
    <span class="status-pill"><span class="status-dot {db_dot}"></span>{db_label}</span>
    <span class="status-pill"><span class="status-dot {gem_dot}"></span>{gem_label}</span>
    <span class="status-pill"><span class="status-dot dot-indigo"></span>{"API Live" if use_api else "Local Mode"}</span>
  </div>
</div>
""",
    unsafe_allow_html=True,
)

if db_backend != "postgresql" or not gemini_on:
    notes = []
    if db_backend != "postgresql":
        notes.append(
            "PostgreSQL is not connected yet — running on local SQLite fallback. Set <code>DATABASE_URL</code> in <code>.env</code> to connect PostgreSQL."
        )
    if not gemini_on:
        notes.append(
            "<code>GEMINI_API_KEY</code> is not configured — using transparent heuristic scoring until you add your Gemini key."
        )
    st.markdown(f'<div class="info-strip">{" &nbsp;|&nbsp; ".join(notes)}</div>', unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Minimalist KPI Row
# ---------------------------------------------------------------------------
last_run_str = format_timestamp(stats.get("last_search_at"))
k1, k2, k3, k4 = st.columns(4)
kpis = [
    ("Total Openings", stats.get("total_jobs", 0), "All India (Office, Hybrid & Remote)"),
    ("New Listings", stats.get("new_jobs", 0), "Discovered since last check"),
    ("High Relevance", stats.get("high_relevance_jobs", 0), "Score ≥ 70 / 100"),
    ("Saved Roles", stats.get("saved_jobs", 0), f"Last scan: {last_run_str}"),
]
for col, (label, val, foot) in zip((k1, k2, k3, k4), kpis):
    with col:
        st.markdown(
            f"""
<div class="kpi-card">
  <div class="kpi-label">{label}</div>
  <div class="kpi-value">{val}</div>
  <div class="kpi-foot">{foot}</div>
</div>
""",
            unsafe_allow_html=True,
        )

st.markdown("<div style='height: 1.25rem'></div>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Main Tabs
# ---------------------------------------------------------------------------
tab_feed, tab_saved, tab_insights, tab_history = st.tabs(
    ["Job Feed", f"Saved ({stats.get('saved_jobs', 0)})", "Insights", f"Search History ({stats.get('total_search_runs', 0)})"]
)

with tab_feed:
    f1, f2, f3, f4, f5 = st.columns([2.2, 1.15, 0.95, 1.05, 1.05])
    with f1:
        search_q = st.text_input(
            "Search openings",
            placeholder="Search by title, company, skill (e.g. LangGraph, RAG, FastAPI)...",
            label_visibility="collapsed",
        )
    with f2:
        discovered_cities = sorted((stats.get("by_city") or {}).keys())
        city_options = ["All India", *dict.fromkeys([*INDIA_LOCATIONS, *discovered_cities])]
        city_filter = st.selectbox(
            "Location",
            options=city_options,
            label_visibility="collapsed",
        )
    with f3:
        work_mode_filter = st.selectbox(
            "Work Mode",
            options=["All Modes", *WORK_MODES],
            label_visibility="collapsed",
        )
    with f4:
        categories = ["All", *sorted((stats.get("by_category") or {}).keys())]
        cat_filter = st.selectbox("Category", options=categories, label_visibility="collapsed")
    with f5:
        sort_map = {
            "Highest Match": "relevance",
            "Newest Found": "newest",
            "Recently Checked": "last_checked",
        }
        sort_label = st.selectbox("Sort", options=list(sort_map.keys()), label_visibility="collapsed")

    t1, t2, t3 = st.columns([1, 1, 3])
    with t1:
        only_new = st.checkbox("Only new openings", value=False)
    with t2:
        min_match = st.slider("Min match score", 0, 90, 0, 5, label_visibility="collapsed")
    with t3:
        st.caption(f"Filtering minimum match score: **{min_match}%**")

    jobs, total_count = fetch_jobs(
        use_api,
        q=search_q or None,
        city=None if city_filter == "All India" else city_filter,
        work_mode=None if work_mode_filter == "All Modes" else work_mode_filter,
        category=None if cat_filter == "All" else cat_filter,
        min_score=min_match,
        only_new=only_new,
        sort_by=sort_map[sort_label],
        limit=100,
    )

    if not jobs:
        st.markdown(
            """
<div class="empty-state">
  <div class="empty-title">No verified openings match your filters yet</div>
  <div class="empty-sub">
    We never populate fake sample jobs. Use the <strong>Run Job Research Agent</strong> panel on the left to discover live Agentic AI and Generative AI openings across all of India (Onsite, Hybrid &amp; Remote).
  </div>
</div>
""",
            unsafe_allow_html=True,
        )
    else:
        st.caption(f"Showing **{len(jobs)}** of **{total_count}** verified openings")
        for job in jobs:
            render_job_card(job, use_api=use_api, key_prefix="feed")

with tab_saved:
    saved_jobs, saved_total = fetch_jobs(use_api, only_saved=True, sort_by="newest", limit=100)
    if not saved_jobs:
        st.markdown(
            """
<div class="empty-state">
  <div class="empty-title">Your shortlist is empty</div>
  <div class="empty-sub">Bookmark promising roles from the Job Feed to track them here with personal notes.</div>
</div>
""",
            unsafe_allow_html=True,
        )
    else:
        st.caption(f"**{saved_total}** saved role(s)")
        for job in saved_jobs:
            render_job_card(job, use_api=use_api, key_prefix="saved")

with tab_insights:
    by_city = dict(stats.get("by_city") or {})
    by_work_mode = dict(stats.get("by_work_mode") or {})
    top_skills = list(stats.get("top_skills") or [])
    by_source = dict(stats.get("by_source") or {})

    if not by_city and not top_skills:
        st.info("Run your first job search to populate live India AI market insights.")
    else:
        c_left, c_right = st.columns(2)
        with c_left:
            st.markdown("#### Openings by Location (All India)")
            if by_city:
                city_df = pd.DataFrame(
                    [{"City": k, "Jobs": v} for k, v in by_city.items()]
                )
                chart = (
                    alt.Chart(city_df)
                    .mark_bar(cornerRadiusEnd=6, color="#4338CA")
                    .encode(
                        x=alt.X("Jobs:Q", title="Openings"),
                        y=alt.Y("City:N", sort="-x", title=""),
                        tooltip=["City", "Jobs"],
                    )
                    .properties(height=280)
                )
                st.altair_chart(chart, width="stretch")
        with c_right:
            st.markdown("#### Most Requested Skills")
            if top_skills:
                sk_df = pd.DataFrame(top_skills)
                chart = (
                    alt.Chart(sk_df)
                    .mark_bar(cornerRadiusEnd=6, color="#047857")
                    .encode(
                        x=alt.X("count:Q", title="Mentions"),
                        y=alt.Y("skill:N", sort="-x", title=""),
                        tooltip=["skill", "count"],
                    )
                    .properties(height=280)
                )
                st.altair_chart(chart, width="stretch")

        m_left, m_right = st.columns(2)
        with m_left:
            if by_work_mode:
                st.markdown("#### Work Mode Breakdown")
                wm_df = pd.DataFrame(
                    [{"Work Mode": k, "Jobs": v} for k, v in by_work_mode.items()]
                )
                wm_chart = (
                    alt.Chart(wm_df)
                    .mark_bar(cornerRadiusEnd=6, color="#B45309")
                    .encode(
                        x=alt.X("Jobs:Q", title="Openings"),
                        y=alt.Y("Work Mode:N", sort="-x", title=""),
                        tooltip=["Work Mode", "Jobs"],
                    )
                    .properties(height=200)
                )
                st.altair_chart(wm_chart, width="stretch")
        with m_right:
            if by_source:
                st.markdown("#### Discovery Sources")
                src_df = pd.DataFrame([{"Source": k, "Openings": v} for k, v in by_source.items()])
                st.dataframe(src_df, width="stretch", hide_index=True)

with tab_history:
    runs = fetch_history(use_api)
    if not runs:
        st.info("No search runs recorded yet.")
    else:
        rows = []
        for r in runs:
            rows.append(
                {
                    "Run #": r.get("id"),
                    "Started": format_timestamp(r.get("started_at")),
                    "Trigger": r.get("trigger_type"),
                    "Status": r.get("status"),
                    "Discovered": r.get("total_discovered"),
                    "Relevant": r.get("total_relevant"),
                    "New": r.get("new_jobs_count"),
                    "Updated": r.get("updated_jobs_count"),
                    "Duplicates": r.get("duplicates_skipped"),
                    "Sources": ", ".join(r.get("providers_used") or []),
                    "Summary": r.get("summary") or "",
                }
            )
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
