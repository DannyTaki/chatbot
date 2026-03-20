from __future__ import annotations

from collections import defaultdict

from .db import Database
from .embeddings import VoyageEmbedder
from .types import SearchResult


def reciprocal_rank_fusion(
    semantic: list[dict],
    lexical: list[dict],
    *,
    k: int = 50,
    limit: int = 8,
) -> list[SearchResult]:
    merged: dict[int, dict] = {}
    scores: defaultdict[int, float] = defaultdict(float)

    for index, item in enumerate(semantic, start=1):
        window_id = item["window_id"]
        merged.setdefault(window_id, item)
        scores[window_id] += 1.0 / (k + index)
        merged[window_id]["semantic_rank"] = index

    for index, item in enumerate(lexical, start=1):
        window_id = item["window_id"]
        merged.setdefault(window_id, item)
        scores[window_id] += 1.0 / (k + index)
        merged[window_id]["lexical_rank"] = index

    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)[:limit]
    results: list[SearchResult] = []
    for window_id, score in ranked:
        item = merged[window_id]
        results.append(
            SearchResult(
                window_id=window_id,
                start_ts=item["start_ts"],
                end_ts=item["end_ts"],
                authors=item["authors"],
                content_compact=item["content_compact"],
                semantic_rank=item.get("semantic_rank"),
                lexical_rank=item.get("lexical_rank"),
                fused_score=score,
            )
        )
    return results


class Retriever:
    def __init__(self, db: Database, embedder: VoyageEmbedder) -> None:
        self.db = db
        self.embedder = embedder

    def search(self, query: str, limit: int = 8) -> list[SearchResult]:
        semantic: list[dict] = []
        if self.embedder.enabled:
            query_embedding = self.embedder.embed_query(query)
            semantic = self.db.semantic_search(query_embedding, limit=12)
        lexical = self.db.lexical_search(query, limit=12)
        return reciprocal_rank_fusion(semantic, lexical, limit=limit)
