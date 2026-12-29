"""Google Gemini analyzer for job-search intent parsing and structured JD evaluation.

Uses the official `google-genai` SDK when `GEMINI_API_KEY` is configured.
Falls back cleanly to transparent deterministic keyword/location analysis when no
API key is set so offline development and tests remain honest and verifiable.
"""

import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor

from google import genai
from google.genai import types
from pydantic import BaseModel, Field
from tenacity import retry, stop_after_attempt, wait_exponential

from src.config import get_settings
from src.constants import (
    CORE_AGENTIC_TERMS,
    DEFAULT_KEYWORDS,
    DEFAULT_SEARCH_LOCATIONS,
    DELHI_NCR_LOCATIONS,
    INDIA_LOCATIONS,
    KNOWN_SKILLS,
)
from src.schemas.job import JobAnalysis, RawJobResult
from src.search.base import (
    detect_india_location,
    detect_work_mode,
    infer_company_from_title_or_url,
)

logger = logging.getLogger("job_agent.ai.gemini")

EXPERIENCE_PATTERN = re.compile(
    r"(\d+\s*(?:\+|to|-|–)\s*\d+\s*(?:years?|yrs?)|\d+\+?\s*(?:years?|yrs?)(?:\s+of\s+experience)?|fresher|entry[\s-]level)",
    re.IGNORECASE,
)
SALARY_PATTERN = re.compile(
    r"((?:₹|INR|Rs\.?)\s*\d[\d,\.]*\s*(?:LPA|lakh|lakhs|cr|crore|per annum|p\.a\.|/\s*year)?(?:\s*[-–to]+\s*(?:₹|INR|Rs\.?)?\s*\d[\d,\.]*\s*(?:LPA|lakh|lakhs|cr|crore)?)?|\$\s*\d[\d,]*(?:\s*[-–to]+\s*\$?\d[\d,]*)?(?:\s*/\s*(?:yr|year|hr|month))?)",
    re.IGNORECASE,
)


class ParsedIntent(BaseModel):
    """Structured interpretation of a user's natural-language search query."""

    keywords: list[str] = Field(default_factory=list)
    locations: list[str] = Field(default_factory=list)
    include_remote_india: bool = True
    summary: str = ""


class BatchJobAnalysisItem(BaseModel):
    """Single item in a batched Gemini job-analysis response."""

    index: int
    analysis: JobAnalysis


class BatchJobAnalysis(BaseModel):
    """Structured response covering multiple job listings in one Gemini call."""

    items: list[BatchJobAnalysisItem] = Field(default_factory=list)


class GeminiJobAnalyzer:
    """Analyzes job listings and user queries using Google Gemini with graceful fallback."""

    def __init__(self, api_key: str | None = None, model: str | None = None) -> None:
        settings = get_settings()
        self._api_key = api_key if api_key is not None else (settings.gemini_api_key or "")
        self._model = model or settings.gemini_model
        self._client: genai.Client | None = None
        if self._api_key.strip():
            self._client = genai.Client(api_key=self._api_key.strip())

    @property
    def gemini_enabled(self) -> bool:
        return self._client is not None

    def parse_search_intent(
        self,
        user_query: str | None,
        explicit_keywords: list[str] | None = None,
        explicit_locations: list[str] | None = None,
        include_remote_india: bool = True,
    ) -> dict[str, object]:
        """Convert free-text request + UI filters into canonical keywords & Delhi NCR cities."""
        kw_list = [k.strip() for k in (explicit_keywords or []) if k.strip()]
        loc_list = [l.strip() for l in (explicit_locations or []) if l.strip()]

        if user_query and user_query.strip() and self._client is not None:
            try:
                intent = self._parse_intent_with_gemini(user_query.strip())
                if not kw_list and intent.keywords:
                    kw_list = intent.keywords[:10]
                if not loc_list and intent.locations:
                    loc_list = [
                        city
                        for city in intent.locations
                        if city in INDIA_LOCATIONS or city == "India"
                    ]
                include_remote_india = include_remote_india and intent.include_remote_india
                summary = intent.summary or f"Parsed request: {user_query.strip()}"
                source = "gemini"
            except Exception as exc:  # noqa: BLE001
                logger.warning("Gemini intent parsing failed, falling back to heuristics: %s", exc)
                kw_list, loc_list, summary = self._parse_intent_heuristic(
                    user_query, kw_list, loc_list
                )
                source = "heuristic"
        else:
            kw_list, loc_list, summary = self._parse_intent_heuristic(
                user_query, kw_list, loc_list
            )
            source = "heuristic"

        if not kw_list:
            kw_list = list(DEFAULT_KEYWORDS)
        if not loc_list:
            loc_list = list(DEFAULT_SEARCH_LOCATIONS)

        return {
            "keywords": list(dict.fromkeys(kw_list)),
            "locations": list(dict.fromkeys(loc_list)),
            "include_remote_india": include_remote_india,
            "summary": summary,
            "parser_source": source,
        }

    @retry(stop=stop_after_attempt(2), wait=wait_exponential(multiplier=1.0, min=1.0, max=4.0), reraise=True)
    def _parse_intent_with_gemini(self, query: str) -> ParsedIntent:
        assert self._client is not None
        prompt = (
            "You are a job-search query planner for Agentic AI & Generative AI roles across ALL of India "
            "(covering Onsite/Office, Hybrid, and Remote work modes).\n"
            f"Major Indian hubs: {', '.join(INDIA_LOCATIONS)}.\n"
            f"Default keyword catalog: {', '.join(DEFAULT_KEYWORDS)}.\n\n"
            f"User request: {query}\n\n"
            "Extract the most relevant job title keywords (prefer entries from the default catalog or tight variations), "
            "the requested Indian cities (leave empty if searching all of India), "
            "whether remote India roles should be included, and a concise 1-sentence summary."
        )
        response = self._client.models.generate_content(
            model=self._model,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.1,
                response_mime_type="application/json",
                response_schema=ParsedIntent,
            ),
        )
        return ParsedIntent.model_validate_json(response.text)

    @staticmethod
    def _parse_intent_heuristic(
        user_query: str | None,
        kw_list: list[str],
        loc_list: list[str],
    ) -> tuple[list[str], list[str], str]:
        if not user_query or not user_query.strip():
            summary = "Using selected keywords and all-India locations (Onsite, Hybrid & Remote)."
            return kw_list, loc_list, summary

        lower = user_query.lower()
        if not kw_list:
            matched_kw = [kw for kw in DEFAULT_KEYWORDS if kw.lower() in lower]
            if not matched_kw:
                term_map = {
                    "langgraph": "LangGraph Developer",
                    "langchain": "LangChain Developer",
                    "rag": "RAG Developer",
                    "agent": "Agentic AI Engineer",
                    "genai": "Generative AI Engineer",
                    "generative": "Generative AI Engineer",
                    "llm": "LLM Engineer",
                    "automation": "AI Automation Engineer",
                    "solutions": "AI Solutions Engineer",
                    "python": "Python AI Developer",
                }
                for needle, mapped in term_map.items():
                    if needle in lower and mapped not in matched_kw:
                        matched_kw.append(mapped)
            kw_list = matched_kw or [user_query.strip()[:80]]

        if not loc_list:
            city_aliases = {
                "Bengaluru": ("bengaluru", "bangalore"),
                "Gurugram": ("gurugram", "gurgaon"),
                "Mumbai": ("mumbai", "navi mumbai", "thane"),
                "Kolkata": ("kolkata", "calcutta"),
                "Thiruvananthapuram": ("thiruvananthapuram", "trivandrum"),
            }
            for city in INDIA_LOCATIONS:
                if city == "Remote (India)":
                    continue
                aliases = city_aliases.get(city, (city.lower(),))
                if any(a in lower for a in aliases):
                    loc_list.append(city)
            if "remote" in lower and "Remote (India)" not in loc_list:
                loc_list.append("Remote (India)")

        return kw_list, loc_list, f"Interpreted query '{user_query.strip()}'."

    def analyze_job(self, job: RawJobResult) -> JobAnalysis:
        """Analyze a raw job listing using Gemini, or heuristic fallback if key unavailable."""
        if self._client is not None:
            try:
                return self._analyze_with_gemini(job)
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Gemini analysis failed for %r (%s); using heuristic fallback: %s",
                    job.title,
                    job.url,
                    exc,
                )
        return self._analyze_heuristic(job)

    def analyze_jobs_batch(
        self,
        jobs: list[RawJobResult],
        batch_size: int = 8,
        max_workers: int = 3,
    ) -> list[tuple[RawJobResult, JobAnalysis]]:
        """Analyze many jobs rapidly using batched concurrent Gemini API calls."""
        if not jobs:
            return []
        if self._client is None:
            return [(job, self._analyze_heuristic(job)) for job in jobs]

        chunks = [jobs[i : i + batch_size] for i in range(0, len(jobs), batch_size)]

        def _process_chunk(chunk: list[RawJobResult]) -> list[tuple[RawJobResult, JobAnalysis]]:
            try:
                analyses = self._analyze_batch_with_gemini(chunk)
                if len(analyses) == len(chunk):
                    return list(zip(chunk, analyses))
            except Exception as exc:  # noqa: BLE001
                logger.warning("Gemini batch call failed (%d jobs); falling back: %s", len(chunk), exc)
            # Safe fallback: parallel single-item analysis or heuristic
            return [(j, self._analyze_heuristic(j)) for j in chunk]

        results: list[tuple[RawJobResult, JobAnalysis]] = []
        with ThreadPoolExecutor(max_workers=min(max_workers, len(chunks))) as pool:
            for chunk_out in pool.map(_process_chunk, chunks):
                results.extend(chunk_out)
        return results

    def _analyze_batch_with_gemini(self, jobs: list[RawJobResult]) -> list[JobAnalysis]:
        assert self._client is not None
        entries = []
        for idx, job in enumerate(jobs):
            desc = (job.raw_description or job.snippet or "")[:1200]
            entries.append(
                f"[{idx}] Title: {job.title}\n"
                f"Company hint: {job.company or 'Unknown'} | Location hint: {job.location or job.target_city or 'India'}\n"
                f"Salary: {job.salary or 'Unknown'} | Experience: {job.experience or 'Unknown'} | Posted: {job.posted_date or 'Unknown'}\n"
                f"Keyword: {job.keyword} | URL: {job.url}\n"
                f"Text: {desc}"
            )
        joined = "\n\n---\n\n".join(entries)
        prompt = f"""Analyze ALL {len(jobs)} REAL job listings below for an Agentic AI / Generative AI job tracker covering ALL of India (Onsite/Office, Hybrid, and Remote).

Strict grounding rules:
- Return one entry per input index (0 through {len(jobs) - 1}) in the `items` list.
- Extract ONLY facts explicitly present in each listing. Do NOT invent salary, experience, posting dates, or companies (use null if unknown).
- Set `ncr_city` to the normalized Indian city/region (Bengaluru, Hyderabad, Pune, Mumbai, Chennai, Delhi, Noida, Gurugram, Ghaziabad, Faridabad, Kolkata, Ahmedabad, Kochi, Remote (India), India, or Other).
- Set `is_india=true` if in India or India-remote/worldwide-remote eligible.
- Set `is_delhi_ncr=true` ONLY if in Delhi, Noida, Gurugram/Gurgaon, Ghaziabad, Faridabad, or Delhi NCR.
- Set `work_mode` to Onsite, Hybrid, Remote, or Unknown.
- Score `relevance_score` (0-100) for Agentic AI, AI Agents, LangGraph, LangChain, CrewAI, AutoGen, RAG, LLMs, GenAI, AI Automation, or Python AI engineering.
- Label High (>=70), Medium (45-69), Low (<45).

Listings:
{joined}
"""
        response = self._client.models.generate_content(
            model=self._model,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.1,
                response_mime_type="application/json",
                response_schema=BatchJobAnalysis,
            ),
        )
        parsed = BatchJobAnalysis.model_validate_json(response.text)
        by_idx = {item.index: item.analysis for item in parsed.items}
        out: list[JobAnalysis] = []
        for idx, job in enumerate(jobs):
            a = by_idx.get(idx)
            if a is None:
                out.append(self._analyze_heuristic(job))
                continue
            label = "High" if a.relevance_score >= 70 else ("Medium" if a.relevance_score >= 45 else "Low")
            out.append(a.model_copy(update={"relevance_label": label, "analysis_source": "gemini"}))
        return out

    @retry(stop=stop_after_attempt(2), wait=wait_exponential(multiplier=1.0, min=1.0, max=5.0), reraise=True)
    def _analyze_with_gemini(self, job: RawJobResult) -> JobAnalysis:
        assert self._client is not None
        context = (job.raw_description or job.snippet or "")[:6000]
        prompt = f"""Analyze the following REAL job listing discovered online for an Agentic AI / Generative AI job tracker covering ALL of India (Onsite/Office, Hybrid, and Remote work modes).

Strict grounding rules:
- Extract ONLY facts explicitly present in the listing below. Do NOT invent salary, experience, posting dates, or companies. Use null if unknown.
- Set ncr_city to the normalized Indian city/region (e.g. Bengaluru, Hyderabad, Pune, Mumbai, Chennai, Delhi, Noida, Gurugram, Ghaziabad, Faridabad, Kolkata, Ahmedabad, Kochi, Remote (India), India, or Other).
- Mark is_india=true if the role is anywhere in India or India-remote/worldwide-remote eligible.
- Mark is_delhi_ncr=true ONLY if specifically in Delhi, New Delhi, Noida, Greater Noida, Gurugram/Gurgaon, Ghaziabad, Faridabad, or Delhi NCR.
- Set work_mode to one of: Onsite, Hybrid, Remote, or Unknown.
- Score relevance_score (0-100) specifically for Agentic AI, AI Agents, LangGraph, LangChain, CrewAI, AutoGen, RAG, LLMs, Generative AI, AI Automation, or Python AI engineering.
- Label High (>=70), Medium (45-69), Low (<45).

Listing metadata:
- Title: {job.title}
- Company hint: {job.company or "Unknown"}
- Location hint: {job.location or job.target_city or "Unknown"}
- Salary hint: {job.salary or "Unknown"}
- Experience hint: {job.experience or "Unknown"}
- Posted date hint: {job.posted_date or "Unknown"}
- URL: {job.url}
- Matched keyword: {job.keyword}
- Skills hint: {", ".join(job.skills_hint) if job.skills_hint else "None"}

Job description / snippet:
{context}
"""
        response = self._client.models.generate_content(
            model=self._model,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.1,
                response_mime_type="application/json",
                response_schema=JobAnalysis,
            ),
        )
        parsed = JobAnalysis.model_validate_json(response.text)
        # Ensure consistent bucket label and attribution
        label = "High" if parsed.relevance_score >= 70 else ("Medium" if parsed.relevance_score >= 45 else "Low")
        return parsed.model_copy(
            update={
                "relevance_label": label,
                "analysis_source": "gemini",
            }
        )

    @staticmethod
    def _analyze_heuristic(job: RawJobResult) -> JobAnalysis:
        """Transparent deterministic analysis used when GEMINI_API_KEY is not configured."""
        title_lower = (job.title or "").lower()
        body_text = f"{job.title}\n{job.snippet}\n{job.raw_description}"
        lower = body_text.lower()

        score = 0
        matched_terms: list[str] = []
        for term, weight in CORE_AGENTIC_TERMS.items():
            pattern = rf"\b{re.escape(term)}\b"
            if re.search(pattern, lower):
                bonus = 6 if term in title_lower else 0
                score += weight + bonus
                matched_terms.append(term)

        # Normalize score cleanly to 0..100
        score = min(100, score)
        label = "High" if score >= 70 else ("Medium" if score >= 45 else "Low")
        is_relevant = score >= 35

        # Role categorization
        if any(t in lower for t in ("langgraph", "agentic", "ai agent", "ai agents", "multi-agent", "crewai", "autogen")):
            category = "Agentic AI"
        elif any(t in lower for t in ("rag", "retrieval augmented", "llamaindex", "vector database")):
            category = "LLM / RAG"
        elif any(t in lower for t in ("ai automation", "workflow automation", "n8n")):
            category = "AI Automation"
        elif any(t in lower for t in ("generative ai", "genai", "gen ai", "llm")):
            category = "Generative AI"
        elif "ai solutions" in lower or "solutions engineer" in lower:
            category = "AI Solutions"
        elif "python" in lower and ("ai" in lower or "ml" in lower):
            category = "Python AI"
        else:
            category = "Software / Other"

        # Location normalization across all of India
        city_norm, is_india, is_ncr = detect_india_location(
            f"{job.location or ''} {job.title} {job.snippet}"
        )
        if not city_norm and job.target_city:
            target_norm, target_is_india, target_is_ncr = detect_india_location(job.target_city)
            if target_is_india and (
                job.target_city.lower() in lower or job.target_city.lower() == "india"
            ):
                city_norm, is_india, is_ncr = target_norm, target_is_india, target_is_ncr

        # Work mode (Onsite / Hybrid / Remote / Unknown)
        work_mode = detect_work_mode(f"{job.location or ''} {body_text}")

        # Skills extraction grounded strictly in text + hint tags
        skills: list[str] = []
        seen_skills: set[str] = set()
        for hint in job.skills_hint:
            clean = hint.strip()
            if clean and clean.lower() not in seen_skills:
                skills.append(clean)
                seen_skills.add(clean.lower())
        for skill in KNOWN_SKILLS:
            if skill.lower() in seen_skills:
                continue
            token = skill.lower().replace(" api", "")
            if re.search(rf"\b{re.escape(token)}\b", lower):
                skills.append(skill)
                seen_skills.add(skill.lower())

        exp_match = EXPERIENCE_PATTERN.search(body_text)
        experience = job.experience or (exp_match.group(1).strip() if exp_match else None)

        sal_match = SALARY_PATTERN.search(body_text)
        salary = job.salary or (sal_match.group(1).strip() if sal_match else None)

        company = job.company or infer_company_from_title_or_url(job.title, job.url) or "Not specified"

        summary_src = (job.snippet or job.raw_description or "").strip()
        summary = summary_src[:240] + ("..." if len(summary_src) > 240 else "")
        if not summary:
            summary = f"{category} opening matched on keyword '{job.keyword}'."

        top_matched = ", ".join(matched_terms[:6]) if matched_terms else "general keyword match"
        reasoning = (
            f"Heuristic score {score}/100 based on explicit terms: {top_matched}. "
            "(Add GEMINI_API_KEY in .env for deeper Gemini LLM analysis.)"
        )

        return JobAnalysis(
            is_relevant_agentic_ai=is_relevant,
            relevance_score=score,
            relevance_label=label,
            role_category=category,
            clean_title=job.title.strip(),
            company=company,
            location=job.location or city_norm or job.target_city or "India",
            ncr_city=city_norm or ("Remote (India)" if work_mode == "Remote" else ("India" if is_india else None)),
            is_india=is_india or (work_mode == "Remote"),
            is_delhi_ncr=is_ncr,
            work_mode=work_mode,
            salary=salary,
            experience=experience,
            skills=skills[:12],
            posted_date=job.posted_date,
            summary=summary,
            reasoning=reasoning,
            analysis_source="heuristic",
        )

    def test_connection(self) -> dict[str, object]:
        """Lightweight live connectivity check for Gemini API."""
        if not self._client:
            return {
                "configured": False,
                "healthy": False,
                "model": self._model,
                "message": "GEMINI_API_KEY is not configured in .env. Heuristic analyzer is active.",
            }
        try:
            resp = self._client.models.generate_content(
                model=self._model,
                contents="Reply with exact JSON: {\"status\": \"ok\"}",
                config=types.GenerateContentConfig(
                    temperature=0.0,
                    response_mime_type="application/json",
                ),
            )
            data = json.loads(resp.text)
            return {
                "configured": True,
                "healthy": data.get("status") == "ok",
                "model": self._model,
                "message": "Gemini API responded successfully.",
            }
        except Exception as exc:  # noqa: BLE001
            return {
                "configured": True,
                "healthy": False,
                "model": self._model,
                "message": f"Gemini API check failed: {exc}",
            }
