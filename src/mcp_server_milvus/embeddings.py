from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

_QUERY_PREFIX = "search_query: "
_DOCUMENT_PREFIX = "search_document: "


class EmbeddingModel:
    """Lazy-loading wrapper around a sentence-transformers model.

    The underlying model is only downloaded and loaded into memory on the first
    call to :meth:`embed_query` or :meth:`embed_document`, keeping server
    startup fast.
    """

    def __init__(self, model_name: str = "nomic-ai/nomic-embed-text-v1.5") -> None:
        self._model_name = model_name
        self._model: "SentenceTransformer | None" = None

    def _load(self) -> "SentenceTransformer":
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(
                self._model_name,
                trust_remote_code=True,
            )
        return self._model

    def embed_query(self, text: str) -> list[float]:
        """Embed a search query using the required task prefix."""
        model = self._load()
        embedding = model.encode(
            _QUERY_PREFIX + text,
            convert_to_numpy=True,
        )
        return embedding.tolist()

    def embed_document(self, text: str) -> list[float]:
        """Embed a document for indexing using the required task prefix."""
        model = self._load()
        embedding = model.encode(
            _DOCUMENT_PREFIX + text,
            convert_to_numpy=True,
        )
        return embedding.tolist()
