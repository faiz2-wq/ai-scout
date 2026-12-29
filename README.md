# AI Scout — Agentic AI Job Research Agent (All India)

An AI-powered job research platform built with **LangGraph**, **Google Gemini**, **FastAPI**, **PostgreSQL (SQLAlchemy)**, and **Streamlit** to discover, analyze, deduplicate, and track real **Agentic AI and Generative AI** job openings across **Delhi, Noida, Gurugram, Ghaziabad, and Faridabad**.

> **Zero fake data policy:** This application never seeds mock listings. Every job stored in the database is fetched from live search providers or public job APIs at runtime.

---

## Target Keywords

- Agentic AI Engineer
- AI Agent Developer
- AI Automation Engineer
- Generative AI Engineer
- LLM Engineer
- LangChain Developer
- LangGraph Developer
- AI Solutions Engineer
- Python AI Developer
- RAG Developer

---

## Architecture

```
Streamlit UI (src/ui/app.py)
       │  (REST API, with seamless direct-local fallback)
       ▼
FastAPI Backend (src/api/main.py)  +  APScheduler Daily Automation (src/agent/scheduler.py)
       │
       ▼
LangGraph StateGraph (src/agent/graph.py)
   parse_intent → discover_jobs → fetch_details → analyze_jobs → filter_and_rank → persist_jobs → summarize_run
       │                   │                 │               │                  │
       ▼                   ▼                 ▼               ▼                  ▼
  Gemini / Parser   DDGS / Public APIs   robots.txt +   Google Gemini     PostgreSQL / SQLAlchemy
                    + optional SerpAPI,  JSON-LD fetch  (structured JSON  (URL + entity fingerprint
                    Google CSE, Tavily                  or heuristic)     deduplication & tracking)
```

---

## Project Structure

```
d:\job search agent\
├── .env.example              # Template environment config
├── .env                      # Local secrets (gitignored)
├── docker-compose.yml        # Optional local PostgreSQL 16 container
├── requirements.txt          # Python dependencies
├── run_api.ps1               # Start FastAPI backend
├── run_ui.ps1                # Start Streamlit dashboard
├── src\
│   ├── config.py             # Pydantic settings loader
│   ├── constants.py          # NCR cities, keywords, scoring taxonomy
│   ├── logging_config.py     # Console + rotating file logging
│   ├── db\
│   │   ├── models.py         # SQLAlchemy ORM tables
│   │   ├── session.py        # PostgreSQL primary + optional SQLite dev fallback
│   │   └── repository.py     # Deduplication, persistence, analytics, bookmarks
│   ├── schemas\job.py        # Pydantic models shared across modules
│   ├── search\               # DDGS, Public APIs, SerpAPI, Google CSE, Tavily, page fetcher
│   ├── ai\gemini_analyzer.py # Google Gemini structured analyzer + heuristic fallback
│   ├── agent\                # LangGraph state, nodes, compiled graph, APScheduler
│   ├── api\main.py           # FastAPI REST endpoints
│   └── ui\app.py             # Minimalist Streamlit dashboard
└── tests\                    # Unit & integration tests (pytest)
```

---

## Setup & Installation (Windows PowerShell)

### 1. Create and activate virtual environment

```powershell
cd "d:\job search agent"
# Using uv (already used in this workspace):
uv venv .venv --python 3.12
.\.venv\Scripts\Activate.ps1
```

*(Alternatively, with system Python: `python -m venv .venv` and `.\.venv\Scripts\Activate.ps1`.)*

### 2. Install dependencies

```powershell
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
# Or inside the activated venv:
pip install -r requirements.txt
```

### 3. Configure `.env`

Copy `.env.example` to `.env` (already created locally) and configure:

- **Google Gemini API key** (`GEMINI_API_KEY`): Get from [Google AI Studio](https://aistudio.google.com/app/apikey).
- **PostgreSQL URL** (`DATABASE_URL`):
  - **Neon / Supabase (Cloud PostgreSQL, recommended):**
    ```env
    DATABASE_URL=postgresql+psycopg://user:password@ep-xxx.region.aws.neon.tech/neondb?sslmode=require
    ```
  - **Local Docker PostgreSQL:**
    ```powershell
    docker compose up -d
    ```
    Then use `DATABASE_URL=postgresql+psycopg://postgres:postgres@localhost:5432/job_agent`.
  - If PostgreSQL is unreachable and `ALLOW_SQLITE_FALLBACK=true`, the app falls back to `data/jobs_dev.db` and displays an explicit banner in the API health response and UI.
- **Optional search API keys** (for higher coverage & structured Google Jobs data):
  - `SERPAPI_API_KEY` (Google Jobs engine)
  - `GOOGLE_API_KEY` + `GOOGLE_CSE_ID` (Google Custom Search JSON API)
  - `TAVILY_API_KEY` (Tavily Search API)

---

## Running the Application

### Option A: Backend API + Streamlit Frontend (Recommended)

Terminal 1 — FastAPI backend (`http://127.0.0.1:8000`, Swagger docs at `/docs`):
```powershell
.\run_api.ps1
```

Terminal 2 — Streamlit dashboard (`http://localhost:8501`):
```powershell
.\run_ui.ps1
```

### Option B: Streamlit standalone

The Streamlit UI automatically falls back to calling the local LangGraph + DB engine directly if the FastAPI backend is not running:
```powershell
.\run_ui.ps1
```

---

## API Endpoints

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Service, database backend, Gemini & provider status |
| `GET` | `/api/meta` | Default keywords, NCR cities, active providers |
| `GET` | `/api/gemini/test` | Verify Google Gemini API connectivity |
| `GET` | `/api/stats` | KPI counts, city/category/source breakdown, top skills |
| `GET` | `/api/jobs` | Filtered, sorted, paginated job listings |
| `POST` | `/api/jobs/{id}/save` | Bookmark a job with optional note |
| `DELETE` | `/api/jobs/{id}/save` | Remove bookmark |
| `POST` | `/api/search/run` | Trigger a LangGraph job research run |
| `GET` | `/api/search/history` | List past manual & scheduled search runs |
| `GET` | `/api/scheduler` | View automated daily schedule status |
| `PUT` | `/api/scheduler` | Enable/disable and configure daily IST cron time |

---

## Running Tests

```powershell
.\.venv\Scripts\pytest.exe -v
```

---

## Responsible Data Collection

- Uses free public search / APIs (`ddgs`, Remotive public API, Arbeitnow public API) and optional official APIs (SerpAPI, Google Custom Search, Tavily).
- Respects `robots.txt` and enforces configurable rate limits (`SEARCH_RATE_LIMIT_SECONDS`, `FETCH_RATE_LIMIT_SECONDS`).
- Skips HTML scraping on heavily gated job boards (LinkedIn, Glassdoor, Indeed, Naukri) and relies on search snippets or authorized APIs instead.
- Never stores API keys or credentials in source code.
