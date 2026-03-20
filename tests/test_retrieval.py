from __future__ import annotations

from datetime import datetime, timezone

from chatbot.retrieval import reciprocal_rank_fusion


def test_rrf_merges_sources() -> None:
    now = datetime(2025, 1, 1, tzinfo=timezone.utc)
    semantic = [
        {"window_id": 1, "start_ts": now, "end_ts": now, "authors": [], "content_compact": "one"},
        {"window_id": 2, "start_ts": now, "end_ts": now, "authors": [], "content_compact": "two"},
    ]
    lexical = [
        {"window_id": 2, "start_ts": now, "end_ts": now, "authors": [], "content_compact": "two"},
        {"window_id": 3, "start_ts": now, "end_ts": now, "authors": [], "content_compact": "three"},
    ]
    results = reciprocal_rank_fusion(semantic, lexical, limit=3)
    assert [item.window_id for item in results] == [2, 1, 3]
