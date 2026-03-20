from __future__ import annotations

from typing import Iterable

import voyageai

from .config import Settings


class VoyageEmbedder:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        if not settings.voyage_api_key:
            self.client = None
        else:
            self.client = voyageai.Client(api_key=settings.voyage_api_key)

    @property
    def enabled(self) -> bool:
        return self.client is not None

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not self.client:
            raise RuntimeError("VOYAGE_API_KEY is required to build embeddings.")
        result = self.client.embed(
            texts,
            model=self.settings.voyage_model,
            input_type="document",
            output_dimension=self.settings.vector_dimension,
        )
        return [list(vector) for vector in result.embeddings]

    def embed_query(self, text: str) -> list[float]:
        if not self.client:
            raise RuntimeError("VOYAGE_API_KEY is required for semantic retrieval.")
        result = self.client.embed(
            [text],
            model=self.settings.voyage_model,
            input_type="query",
            output_dimension=self.settings.vector_dimension,
        )
        return list(result.embeddings[0])


def batched(items: list[tuple[int, str]], size: int) -> Iterable[list[tuple[int, str]]]:
    for index in range(0, len(items), size):
        yield items[index:index + size]
