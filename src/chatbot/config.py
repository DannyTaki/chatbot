from __future__ import annotations

from dataclasses import dataclass
import os

from dotenv import load_dotenv


load_dotenv()


def _require(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value


def _get_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    database_url: str
    anthropic_api_key: str
    voyage_api_key: str | None
    anthropic_model: str = "claude-sonnet-4-20250514"
    voyage_model: str = "voyage-3.5-lite"
    vector_dimension: int = 1024
    window_max_messages: int = 40
    window_max_gap_minutes: int = 20
    max_context_windows: int = 5
    session_memory_turns: int = 10
    debug_sql: bool = False


def get_settings() -> Settings:
    return Settings(
        database_url=_require("DATABASE_URL"),
        anthropic_api_key=_require("ANTHROPIC_API_KEY"),
        voyage_api_key=os.getenv("VOYAGE_API_KEY", "").strip() or None,
        anthropic_model=os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-20250514").strip(),
        voyage_model=os.getenv("VOYAGE_MODEL", "voyage-3.5-lite").strip(),
        vector_dimension=int(os.getenv("VECTOR_DIMENSION", "1024")),
        window_max_messages=int(os.getenv("WINDOW_MAX_MESSAGES", "40")),
        window_max_gap_minutes=int(os.getenv("WINDOW_MAX_GAP_MINUTES", "20")),
        max_context_windows=int(os.getenv("MAX_CONTEXT_WINDOWS", "5")),
        session_memory_turns=int(os.getenv("SESSION_MEMORY_TURNS", "10")),
        debug_sql=_get_bool("DEBUG_SQL", False),
    )
