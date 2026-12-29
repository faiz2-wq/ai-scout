"""APScheduler manager for automated daily job searches."""

import logging
from datetime import datetime, timezone

from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger

from src.agent.graph import run_job_research_agent
from src.config import get_settings
from src.db.repository import get_or_create_scheduler_state
from src.db.session import get_session_factory
from src.schemas.job import SearchRequest

logger = logging.getLogger("job_agent.scheduler")

JOB_ID = "daily_delhi_ncr_job_search"


class DailySearchScheduler:
    """Manages a single cron-triggered daily agent search job."""

    def __init__(self) -> None:
        settings = get_settings()
        self._timezone = settings.scheduler_timezone
        self._scheduler = BackgroundScheduler(timezone=self._timezone)
        self._started = False

    def _execute_scheduled_search(self) -> None:
        logger.info("Executing automated daily job search for Delhi NCR...")
        SessionLocal = get_session_factory()
        with SessionLocal() as db:
            state = get_or_create_scheduler_state(db)
            state.last_triggered_at = datetime.now(timezone.utc)
            db.commit()
        request = SearchRequest(
            trigger_type="scheduled",
            max_results_per_keyword=get_settings().max_results_per_keyword,
            min_relevance_score=35,
            fetch_full_pages=True,
            include_remote_india=True,
        )
        run_job_research_agent(request)

    def start_from_db(self) -> None:
        if not self._started:
            self._scheduler.start()
            self._started = True
        settings = get_settings()
        SessionLocal = get_session_factory()
        with SessionLocal() as db:
            state = get_or_create_scheduler_state(
                db,
                default_enabled=settings.auto_search_enabled,
                default_hour=settings.daily_search_hour,
                default_minute=settings.daily_search_minute,
                default_timezone=settings.scheduler_timezone,
            )
            self._apply_schedule(state.enabled, state.hour, state.minute, state.timezone)

    def _apply_schedule(self, enabled: bool, hour: int, minute: int, tz: str) -> None:
        existing = self._scheduler.get_job(JOB_ID)
        if existing:
            self._scheduler.remove_job(JOB_ID)
        if enabled:
            trigger = CronTrigger(hour=hour, minute=minute, timezone=tz)
            self._scheduler.add_job(
                self._execute_scheduled_search,
                trigger=trigger,
                id=JOB_ID,
                replace_existing=True,
                max_instances=1,
            )
            logger.info("Scheduled daily search at %02d:%02d (%s).", hour, minute, tz)
        else:
            logger.info("Automated daily search is disabled.")

    def update(self, enabled: bool, hour: int, minute: int) -> dict[str, object]:
        if not self._started:
            self._scheduler.start()
            self._started = True
        SessionLocal = get_session_factory()
        with SessionLocal() as db:
            state = get_or_create_scheduler_state(db)
            state.enabled = enabled
            state.hour = hour
            state.minute = minute
            state.timezone = self._timezone
            db.commit()
            db.refresh(state)
            self._apply_schedule(state.enabled, state.hour, state.minute, state.timezone)
        return self.status()

    def status(self) -> dict[str, object]:
        SessionLocal = get_session_factory()
        with SessionLocal() as db:
            state = get_or_create_scheduler_state(db)
        job = self._scheduler.get_job(JOB_ID) if self._started else None
        next_run = job.next_run_time.isoformat() if job and job.next_run_time else None
        return {
            "enabled": state.enabled,
            "hour": state.hour,
            "minute": state.minute,
            "timezone": state.timezone,
            "next_run_at": next_run,
            "last_triggered_at": (
                state.last_triggered_at.isoformat() if state.last_triggered_at else None
            ),
        }

    def shutdown(self) -> None:
        if self._started:
            self._scheduler.shutdown(wait=False)
            self._started = False


scheduler_manager = DailySearchScheduler()
