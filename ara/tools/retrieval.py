from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np

from ara.tools.base import BaseTool, ToolResult

logger = logging.getLogger(__name__)


class VectorStore:
    def __init__(self, dim: int = 1536) -> None:
        self.dim = dim
        self.embeddings: list[np.ndarray] = []
        self.documents: list[dict[str, Any]] = []
        self._norms: list[float] = []

    def add(self, embedding: np.ndarray, document: dict[str, Any]) -> None:
        if embedding.shape != (self.dim,):
            raise ValueError(f"expected dim={self.dim}, got {embedding.shape}")
        norm = float(np.linalg.norm(embedding))
        self.embeddings.append(embedding)
        self.documents.append(document)
        self._norms.append(norm)

    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> list[dict[str, Any]]:
        if not self.embeddings:
            return []

        query_norm = np.linalg.norm(query_embedding)
        if query_norm == 0:
            return []

        scores = []
        for i, (emb, norm) in enumerate(zip(self.embeddings, self._norms)):
            if norm == 0:
                continue
            sim = float(np.dot(query_embedding, emb) / (query_norm * norm))
            scores.append((sim, i))

        scores.sort(reverse=True)
        results = []
        for sim, idx in scores[:top_k]:
            doc = dict(self.documents[idx])
            doc["similarity"] = round(sim, 4)
            results.append(doc)
        return results

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "dim": self.dim,
            "embeddings": [e.tolist() for e in self.embeddings],
            "documents": self.documents,
        }
        with open(path, "w") as f:
            json.dump(data, f)

    @classmethod
    def load(cls, path: str | Path) -> VectorStore:
        with open(path) as f:
            data = json.load(f)
        store = cls(dim=data["dim"])
        for emb, doc in zip(data["embeddings"], data["documents"]):
            store.add(np.array(emb), doc)
        return store

    @property
    def size(self) -> int:
        return len(self.documents)


class EmbeddingClient:
    def __init__(self, provider: str = "openai", model: str = "text-embedding-3-small") -> None:
        self.provider = provider
        self.model = model
        self._client: Any = None

    def embed(self, texts: list[str]) -> list[np.ndarray]:
        if self.provider == "openai":
            return self._embed_openai(texts)
        return self._embed_hash(texts)

    def _embed_openai(self, texts: list[str]) -> list[np.ndarray]:
        try:
            from openai import OpenAI
            if self._client is None:
                self._client = OpenAI()
            response = self._client.embeddings.create(input=texts, model=self.model)
            return [np.array(d.embedding) for d in response.data]
        except Exception:
            logger.warning("OpenAI embedding failed, falling back to hash-based")
            return self._embed_hash(texts)

    def _embed_hash(self, texts: list[str], dim: int = 1536) -> list[np.ndarray]:
        results = []
        for text in texts:
            h = hashlib.sha256(text.encode()).digest()
            rng = np.random.RandomState(list(h[:4]))
            vec = rng.randn(dim).astype(np.float32)
            vec /= np.linalg.norm(vec)
            results.append(vec)
        return results


class RetrievalTool(BaseTool):
    name = "retrieval"
    description = (
        "Search a knowledge base of research papers and prior findings. "
        "Returns the most relevant documents for a given query."
    )

    def __init__(
        self,
        store: VectorStore | None = None,
        embedding_client: EmbeddingClient | None = None,
    ) -> None:
        self.store = store or VectorStore()
        self.embedder = embedding_client or EmbeddingClient()

    def ingest(self, documents: list[dict[str, Any]], text_key: str = "content") -> int:
        texts = [doc[text_key] for doc in documents]
        embeddings = self.embedder.embed(texts)
        for emb, doc in zip(embeddings, documents):
            self.store.add(emb, doc)
        return len(documents)

    def execute(self, query: str, top_k: int = 5, **kwargs: Any) -> ToolResult:
        if self.store.size == 0:
            return ToolResult(success=True, data={"results": [], "message": "knowledge base is empty"})

        query_emb = self.embedder.embed([query])[0]
        results = self.store.search(query_emb, top_k=top_k)

        return ToolResult(
            success=True,
            data={"query": query, "results": results, "total_docs": self.store.size},
        )

    def parameters_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Search query for the knowledge base",
                },
                "top_k": {
                    "type": "integer",
                    "description": "Number of results to return",
                    "default": 5,
                },
            },
            "required": ["query"],
        }
