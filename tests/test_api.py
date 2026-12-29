"""FastAPI endpoint tests via TestClient."""

from fastapi.testclient import TestClient

from src.api.main import app


def test_api_core_endpoints():
    with TestClient(app) as client:
        r_root = client.get("/")
        assert r_root.status_code == 200
        assert r_root.json()["docs"] == "/docs"

        r_health = client.get("/health")
        assert r_health.status_code == 200
        body = r_health.json()
        assert body["status"] == "ok"
        assert "database" in body
        assert "configured_providers" in body
        assert "india_locations" in body
        assert set(body["work_modes"]) == {"Onsite", "Hybrid", "Remote"}

        r_meta = client.get("/api/meta")
        assert r_meta.status_code == 200
        assert len(r_meta.json()["keywords"]) == 10
        assert "Bengaluru" in r_meta.json()["locations"]
        assert "Remote (India)" in r_meta.json()["locations"]

        r_stats = client.get("/api/stats")
        assert r_stats.status_code == 200
        assert "total_jobs" in r_stats.json()
        assert "by_work_mode" in r_stats.json()

        r_jobs = client.get("/api/jobs", params={"work_mode": "Remote"})
        assert r_jobs.status_code == 200
        assert "items" in r_jobs.json()

        r_history = client.get("/api/search/history")
        assert r_history.status_code == 200
        assert isinstance(r_history.json(), list)

        r_sched = client.get("/api/scheduler")
        assert r_sched.status_code == 200
        assert "enabled" in r_sched.json()

        r_gem = client.get("/api/gemini/test")
        assert r_gem.status_code == 200
        assert "configured" in r_gem.json()
