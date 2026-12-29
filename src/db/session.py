"""SQLAlchemy engine and session management with PostgreSQL primary and SQLite offline fallback."""

import logging
from collections.abc import Generator
from threading import Lock

from sqlalchemy import Engine, create_engine, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from src.config import get_settings
from src.db.models import Base

logger = logging.getLogger("job_agent.db")

_lock = Lock()
_engine: Engine | None = None
_SessionLocal: sessionmaker[Session] | None = None
_active_backend: str = "uninitialized"
_connection_note: str = ""


def _create_postgres_engine(url: str) -> Engine:
    # Normalize common postgres:// scheme from cloud hosts to psycopg v3
    normalized = url.strip()
    if normalized.startswith("postgres://"):
        normalized = "postgresql+psycopg://" + normalized[len("postgres://") :]
    elif normalized.startswith("postgresql://") and "+psycopg" not in normalized:
        normalized = "postgresql+psycopg://" + normalized[len("postgresql://") :]

    return create_engine(
        normalized,
        pool_pre_ping=True,
        pool_size=5,
        max_overflow=10,
        connect_args={"connect_timeout": 5},
    )


def _create_sqlite_engine() -> Engine:
    settings = get_settings()
    sqlite_path = settings.resolved_sqlite_path
    sqlite_path.parent.mkdir(parents=True, exist_ok=True)
    return create_engine(
        f"sqlite:///{sqlite_path.as_posix()}",
        connect_args={"check_same_thread": False},
    )


def init_db(force_reinit: bool = False) -> tuple[str, str]:
    """Initialize database connection and ensure all ORM tables exist.

    Returns (backend_name, status_note).
    """
    global _engine, _SessionLocal, _active_backend, _connection_note

    with _lock:
        if _engine is not None and not force_reinit:
            return _active_backend, _connection_note

        if _engine is not None:
            _engine.dispose()

        settings = get_settings()
        db_url = (settings.database_url or "").strip()

        if db_url.startswith("sqlite"):
            engine = _create_sqlite_engine() if ":///" not in db_url else create_engine(
                db_url, connect_args={"check_same_thread": False}
            )
            _engine = engine
            _active_backend = "sqlite"
            _connection_note = "Using explicitly configured SQLite database."
        else:
            try:
                pg_engine = _create_postgres_engine(db_url)
                with pg_engine.connect() as conn:
                    conn.execute(text("SELECT 1"))
                _engine = pg_engine
                _active_backend = "postgresql"
                _connection_note = "Connected to PostgreSQL."
                logger.info("Connected to PostgreSQL database.")
            except (SQLAlchemyError, OSError, ModuleNotFoundError) as exc:
                if not settings.allow_sqlite_fallback:
                    logger.error("PostgreSQL connection failed and fallback disabled: %s", exc)
                    raise
                logger.warning(
                    "PostgreSQL unreachable (%s). Falling back to local SQLite at %s for offline development.",
                    str(exc).splitlines()[0],
                    settings.resolved_sqlite_path,
                )
                _engine = _create_sqlite_engine()
                _active_backend = "sqlite_fallback"
                _connection_note = (
                    f"PostgreSQL unreachable; using local SQLite fallback ({settings.resolved_sqlite_path.name}). "
                    "Set DATABASE_URL in .env to connect PostgreSQL."
                )

        Base.metadata.create_all(bind=_engine)
        _SessionLocal = sessionmaker(bind=_engine, autocommit=False, autoflush=False, expire_on_commit=False)
        return _active_backend, _connection_note


def get_engine() -> Engine:
    if _engine is None:
        init_db()
    assert _engine is not None
    return _engine


def get_session_factory() -> sessionmaker[Session]:
    if _SessionLocal is None:
        init_db()
    assert _SessionLocal is not None
    return _SessionLocal


def get_database_info() -> dict[str, object]:
    backend, note = init_db()
    healthy = False
    try:
        with get_engine().connect() as conn:
            conn.execute(text("SELECT 1"))
        healthy = True
    except Exception as exc:  # noqa: BLE001
        note = f"Health check failed: {exc}"
    return {
        "backend": backend,
        "healthy": healthy,
        "note": note,
        "is_postgres": backend == "postgresql",
    }


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a scoped SQLAlchemy session."""
    session = get_session_factory()()
    try:
        yield session
    finally:
        session.close()
