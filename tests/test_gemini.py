"""Tests for GeminiJobAnalyzer intent parsing, heuristic scoring, and connection check."""

from src.ai.gemini_analyzer import GeminiJobAnalyzer
from src.schemas.job import RawJobResult


def test_heuristic_intent_parsing():
    analyzer = GeminiJobAnalyzer(api_key="")
    intent = analyzer.parse_search_intent("Find LangGraph and RAG jobs in Bengaluru and remote")
    assert "LangGraph Developer" in intent["keywords"]
    assert "RAG Developer" in intent["keywords"]
    assert "Bengaluru" in intent["locations"]
    assert "Remote (India)" in intent["locations"]


def test_heuristic_analysis_scores_agentic_role_high():
    analyzer = GeminiJobAnalyzer(api_key="")
    raw = RawJobResult(
        title="Senior Agentic AI Engineer (LangGraph / RAG)",
        url="https://example.ai/careers/agentic-ai",
        snippet="Hiring in Gurugram (Hybrid). 3-5 years experience building multi-agent AI workflows using LangGraph, LangChain, RAG, FastAPI, and Gemini.",
        company="Acme AI Labs",
        location="Gurugram",
        source="duckduckgo",
        keyword="Agentic AI Engineer",
        target_city="Gurugram",
    )
    result = analyzer.analyze_job(raw)
    assert result.is_relevant_agentic_ai is True
    assert result.relevance_score >= 70
    assert result.relevance_label == "High"
    assert result.is_delhi_ncr is True
    assert result.ncr_city == "Gurugram"
    assert result.work_mode == "Hybrid"
    assert result.experience is not None
    assert "LangGraph" in result.skills
    assert result.analysis_source == "heuristic"


def test_gemini_connection_reports_unconfigured_cleanly():
    analyzer = GeminiJobAnalyzer(api_key="")
    status = analyzer.test_connection()
    assert status["configured"] is False
    assert status["healthy"] is False
