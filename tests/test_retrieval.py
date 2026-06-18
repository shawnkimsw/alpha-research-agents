import json
import tempfile
from pathlib import Path

import numpy as np
import pytest

from ara.tools.retrieval import EmbeddingClient, RetrievalTool, VectorStore


class TestVectorStore:
    def test_add_and_search(self):
        store = VectorStore(dim=4)
        v1 = np.array([1.0, 0.0, 0.0, 0.0])
        v2 = np.array([0.0, 1.0, 0.0, 0.0])
        v3 = np.array([0.9, 0.1, 0.0, 0.0])

        store.add(v1, {"id": "a", "content": "alpha"})
        store.add(v2, {"id": "b", "content": "beta"})
        store.add(v3, {"id": "c", "content": "close to alpha"})

        query = np.array([1.0, 0.0, 0.0, 0.0])
        results = store.search(query, top_k=2)

        assert len(results) == 2
        assert results[0]["id"] == "a"
        assert results[0]["similarity"] == pytest.approx(1.0, abs=1e-4)
        assert results[1]["id"] == "c"

    def test_empty_search(self):
        store = VectorStore(dim=4)
        query = np.array([1.0, 0.0, 0.0, 0.0])
        assert store.search(query) == []

    def test_zero_query(self):
        store = VectorStore(dim=4)
        store.add(np.array([1.0, 0.0, 0.0, 0.0]), {"id": "a"})
        query = np.zeros(4)
        assert store.search(query) == []

    def test_wrong_dim_raises(self):
        store = VectorStore(dim=4)
        with pytest.raises(ValueError, match="expected dim=4"):
            store.add(np.array([1.0, 0.0]), {"id": "a"})

    def test_save_and_load(self):
        store = VectorStore(dim=3)
        store.add(np.array([1.0, 0.0, 0.0]), {"id": "x", "content": "test"})
        store.add(np.array([0.0, 1.0, 0.0]), {"id": "y", "content": "test2"})

        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            path = f.name

        store.save(path)
        loaded = VectorStore.load(path)

        assert loaded.size == 2
        assert loaded.dim == 3
        query = np.array([1.0, 0.0, 0.0])
        results = loaded.search(query, top_k=1)
        assert results[0]["id"] == "x"
        Path(path).unlink()

    def test_size(self):
        store = VectorStore(dim=2)
        assert store.size == 0
        store.add(np.array([1.0, 0.0]), {"id": "a"})
        assert store.size == 1


class TestEmbeddingClient:
    def test_hash_fallback(self):
        client = EmbeddingClient(provider="hash")
        vecs = client.embed(["hello world", "test document"])
        assert len(vecs) == 2
        assert vecs[0].shape == (1536,)
        assert abs(np.linalg.norm(vecs[0]) - 1.0) < 1e-5

    def test_deterministic_hash(self):
        client = EmbeddingClient(provider="hash")
        v1 = client.embed(["same text"])[0]
        v2 = client.embed(["same text"])[0]
        np.testing.assert_array_equal(v1, v2)

    def test_different_texts_different_vectors(self):
        client = EmbeddingClient(provider="hash")
        v1 = client.embed(["text a"])[0]
        v2 = client.embed(["text b"])[0]
        assert not np.array_equal(v1, v2)


class TestRetrievalTool:
    def test_empty_store(self):
        tool = RetrievalTool()
        result = tool.execute(query="anything")
        assert result.success
        assert result.data["results"] == []

    def test_ingest_and_search(self):
        tool = RetrievalTool(embedding_client=EmbeddingClient(provider="hash"))
        docs = [
            {"content": "momentum factor returns", "title": "momentum"},
            {"content": "value investing strategy", "title": "value"},
            {"content": "volatility risk premium", "title": "volatility"},
        ]
        count = tool.ingest(docs)
        assert count == 3
        assert tool.store.size == 3

        result = tool.execute(query="momentum trading signals")
        assert result.success
        assert len(result.data["results"]) <= 5
        assert result.data["total_docs"] == 3

    def test_schema(self):
        tool = RetrievalTool()
        schema = tool.to_openai_schema()
        assert schema["function"]["name"] == "retrieval"
        assert "query" in schema["function"]["parameters"]["properties"]

    def test_parameters_schema(self):
        tool = RetrievalTool()
        schema = tool.parameters_schema()
        assert schema["type"] == "object"
        assert "query" in schema["required"]
