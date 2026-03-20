from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict
import json
from typing import Any, Iterator

import psycopg2
from psycopg2.extras import Json, execute_batch

from .config import Settings
from .types import ConversationWindow, MessageRow
from .windowing import json_dumps


SCHEMA_SQL = """
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS conversation_windows (
    window_id BIGSERIAL PRIMARY KEY,
    channel_id BIGINT NOT NULL,
    start_ts TIMESTAMPTZ NOT NULL,
    end_ts TIMESTAMPTZ NOT NULL,
    message_count INT NOT NULL,
    authors JSONB NOT NULL,
    content_compact TEXT NOT NULL,
    style_features JSONB NOT NULL,
    search_tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', coalesce(content_compact, ''))) STORED,
    embedding vector(1024),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_conversation_windows_time ON conversation_windows (start_ts, end_ts);
CREATE INDEX IF NOT EXISTS idx_conversation_windows_search ON conversation_windows USING GIN (search_tsv);
CREATE INDEX IF NOT EXISTS idx_conversation_windows_embedding ON conversation_windows USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100);

CREATE TABLE IF NOT EXISTS style_profiles (
    profile_name TEXT PRIMARY KEY,
    profile_text TEXT NOT NULL,
    metadata JSONB NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS chat_sessions (
    session_id BIGSERIAL PRIMARY KEY,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    title TEXT
);

CREATE TABLE IF NOT EXISTS chat_session_messages (
    id BIGSERIAL PRIMARY KEY,
    session_id BIGINT NOT NULL REFERENCES chat_sessions(session_id) ON DELETE CASCADE,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_chat_session_messages_session ON chat_session_messages (session_id, created_at);
"""


def format_vector(values: list[float]) -> str:
    return "[" + ",".join(f"{value:.8f}" for value in values) + "]"


class Database:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    @contextmanager
    def connect(self) -> Iterator[Any]:
        conn = psycopg2.connect(self.settings.database_url)
        try:
            yield conn
        finally:
            conn.close()

    def init_db(self) -> None:
        with self.connect() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT extname FROM pg_extension WHERE extname = 'vector'")
                has_vector = cur.fetchone() is not None
                if not has_vector:
                    try:
                        cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
                    except Exception as exc:  # pragma: no cover - message propagation
                        conn.rollback()
                        raise RuntimeError(
                            "Failed to enable pgvector. Ensure the Neon project supports the "
                            "'vector' extension before running init-db."
                        ) from exc
                cur.execute(SCHEMA_SQL.replace("vector(1024)", f"vector({self.settings.vector_dimension})"))
            conn.commit()

    def fetch_source_messages(self) -> list[MessageRow]:
        with self.connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT id, channel_id, author_id, author_name, content, timestamp, attachments, embeds
                    FROM public.discord_messages
                    ORDER BY timestamp, id
                    """
                )
                rows = cur.fetchall()
        return [
            MessageRow(
                id=row[0],
                channel_id=row[1],
                author_id=row[2],
                author_name=row[3],
                content=row[4],
                timestamp=row[5],
                attachments=row[6],
                embeds=row[7],
            )
            for row in rows
        ]

    def replace_windows(self, windows: list[ConversationWindow]) -> int:
        with self.connect() as conn:
            with conn.cursor() as cur:
                cur.execute("TRUNCATE TABLE conversation_windows RESTART IDENTITY")
                execute_batch(
                    cur,
                    """
                    INSERT INTO conversation_windows (
                        channel_id, start_ts, end_ts, message_count, authors, content_compact, style_features
                    ) VALUES (%s, %s, %s, %s, %s, %s, %s)
                    """,
                    [
                        (
                            window.channel_id,
                            window.start_ts,
                            window.end_ts,
                            window.message_count,
                            Json(window.authors),
                            window.content_compact,
                            Json(window.style_features),
                        )
                        for window in windows
                    ],
                    page_size=500,
                )
                cur.execute("ANALYZE conversation_windows")
            conn.commit()
        return len(windows)

    def fetch_windows_without_embeddings(self, limit: int | None = None) -> list[tuple[int, str]]:
        sql = """
            SELECT window_id, content_compact
            FROM conversation_windows
            WHERE embedding IS NULL
            ORDER BY window_id
        """
        params: tuple[Any, ...] = ()
        if limit is not None:
            sql += " LIMIT %s"
            params = (limit,)
        with self.connect() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                return [(row[0], row[1]) for row in cur.fetchall()]

    def update_window_embeddings(self, rows: list[tuple[int, list[float]]]) -> None:
        with self.connect() as conn:
            with conn.cursor() as cur:
                execute_batch(
                    cur,
                    """
                    UPDATE conversation_windows
                    SET embedding = %s::vector
                    WHERE window_id = %s
                    """,
                    [(format_vector(vector), window_id) for window_id, vector in rows],
                    page_size=200,
                )
            conn.commit()

    def upsert_style_profile(self, profile_name: str, profile_text: str, metadata: dict[str, Any]) -> None:
        with self.connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO style_profiles (profile_name, profile_text, metadata, updated_at)
                    VALUES (%s, %s, %s, now())
                    ON CONFLICT (profile_name) DO UPDATE
                    SET profile_text = excluded.profile_text,
                        metadata = excluded.metadata,
                        updated_at = now()
                    """,
                    (profile_name, profile_text, Json(metadata)),
                )
            conn.commit()

    def fetch_style_profile(self, profile_name: str = "blended_group") -> str | None:
        with self.connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT profile_text FROM style_profiles WHERE profile_name = %s",
                    (profile_name,),
                )
                row = cur.fetchone()
                return row[0] if row else None

    def fetch_style_profile_inputs(self) -> dict[str, Any]:
        with self.connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT COUNT(*),
                           AVG(length(coalesce(content, '')))::float
                    FROM public.discord_messages
                    """
                )
                total_messages, avg_len = cur.fetchone()
                cur.execute(
                    """
                    SELECT author_name, COUNT(*) AS message_count
                    FROM public.discord_messages
                    GROUP BY author_name
                    ORDER BY message_count DESC
                    LIMIT 10
                    """
                )
                authors_blob = cur.fetchall()
                cur.execute(
                    """
                    SELECT content_compact
                    FROM conversation_windows
                    ORDER BY message_count DESC, end_ts DESC
                    LIMIT 5
                    """
                )
                sample_windows = [row[0] for row in cur.fetchall()]
                cur.execute(
                    """
                    SELECT style_features
                    FROM conversation_windows
                    ORDER BY window_id
                    LIMIT 500
                    """
                )
                top_terms: list[str] = []
                for (style_features,) in cur.fetchall():
                    top_terms.extend(style_features.get("top_terms", [])[:4])
        return {
            "total_messages": total_messages,
            "avg_length": avg_len or 0.0,
            "top_authors": [(row[0], row[1]) for row in (authors_blob or [])],
            "top_terms": top_terms,
            "sample_windows": sample_windows,
        }

    def semantic_search(self, query_embedding: list[float], limit: int = 12) -> list[dict[str, Any]]:
        with self.connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT window_id, start_ts, end_ts, authors, content_compact,
                           (embedding <=> %s::vector) AS distance
                    FROM conversation_windows
                    WHERE embedding IS NOT NULL
                    ORDER BY embedding <=> %s::vector
                    LIMIT %s
                    """,
                    (format_vector(query_embedding), format_vector(query_embedding), limit),
                )
                return [
                    {
                        "window_id": row[0],
                        "start_ts": row[1],
                        "end_ts": row[2],
                        "authors": row[3],
                        "content_compact": row[4],
                        "distance": float(row[5]),
                    }
                    for row in cur.fetchall()
                ]

    def lexical_search(self, query: str, limit: int = 12) -> list[dict[str, Any]]:
        with self.connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT window_id, start_ts, end_ts, authors, content_compact,
                           ts_rank_cd(search_tsv, websearch_to_tsquery('english', %s)) AS rank
                    FROM conversation_windows
                    WHERE search_tsv @@ websearch_to_tsquery('english', %s)
                    ORDER BY rank DESC, end_ts DESC
                    LIMIT %s
                    """,
                    (query, query, limit),
                )
                return [
                    {
                        "window_id": row[0],
                        "start_ts": row[1],
                        "end_ts": row[2],
                        "authors": row[3],
                        "content_compact": row[4],
                        "rank": float(row[5]),
                    }
                    for row in cur.fetchall()
                ]

    def create_session(self, title: str | None = None) -> int:
        with self.connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO chat_sessions (title)
                    VALUES (%s)
                    RETURNING session_id
                    """,
                    (title,),
                )
                session_id = cur.fetchone()[0]
            conn.commit()
        return session_id

    def append_session_message(self, session_id: int, role: str, content: str) -> None:
        with self.connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO chat_session_messages (session_id, role, content)
                    VALUES (%s, %s, %s)
                    """,
                    (session_id, role, content),
                )
                cur.execute(
                    "UPDATE chat_sessions SET updated_at = now() WHERE session_id = %s",
                    (session_id,),
                )
            conn.commit()

    def fetch_session_messages(self, session_id: int, limit: int) -> list[dict[str, str]]:
        with self.connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT role, content
                    FROM chat_session_messages
                    WHERE session_id = %s
                    ORDER BY created_at DESC, id DESC
                    LIMIT %s
                    """,
                    (session_id, limit),
                )
                rows = list(reversed(cur.fetchall()))
        return [{"role": row[0], "content": row[1]} for row in rows]
