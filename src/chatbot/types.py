from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any


@dataclass(frozen=True)
class MessageRow:
    id: int
    channel_id: int
    author_id: int
    author_name: str
    content: str | None
    timestamp: datetime
    attachments: Any
    embeds: Any


@dataclass(frozen=True)
class ConversationWindow:
    channel_id: int
    start_ts: datetime
    end_ts: datetime
    message_count: int
    authors: list[dict[str, Any]]
    content_compact: str
    style_features: dict[str, Any]


@dataclass(frozen=True)
class SearchResult:
    window_id: int
    start_ts: datetime
    end_ts: datetime
    authors: list[dict[str, Any]]
    content_compact: str
    semantic_rank: int | None
    lexical_rank: int | None
    fused_score: float

