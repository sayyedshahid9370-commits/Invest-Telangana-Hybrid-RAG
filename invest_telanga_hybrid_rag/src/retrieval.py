"""Hybrid retrieval: semantic search + BM25 + Reciprocal Rank Fusion."""
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer


class HybridRetriever:
    def __init__(self, chunks, model_name="sentence-transformers/all-MiniLM-L6-v2"):
        if not chunks:
            raise ValueError("No chunks were provided. Check PDF ingestion.")
        self.chunks = chunks
        self.model = SentenceTransformer(model_name)
        self.texts = [item["text"] for item in chunks]
        self.embeddings = self.model.encode(
            self.texts, normalize_embeddings=True, show_progress_bar=False
        )
        tokenized = [self._tokenize(text) for text in self.texts]
        self.bm25 = BM25Okapi(tokenized)

    @staticmethod
    def _tokenize(text):
        return text.lower().replace("₹", " ").split()

    def retrieve(self, query, top_k=5, semantic_weight=0.5, keyword_weight=0.5, rrf_k=60):
        query_vector = self.model.encode([query], normalize_embeddings=True)[0]
        semantic_scores = np.dot(self.embeddings, query_vector)
        semantic_order = np.argsort(semantic_scores)[::-1]

        keyword_scores = self.bm25.get_scores(self._tokenize(query))
        keyword_order = np.argsort(keyword_scores)[::-1]

        # Reciprocal Rank Fusion combines rankings without comparing unlike score scales.
        fused = {}
        for rank, index in enumerate(semantic_order, start=1):
            fused[int(index)] = fused.get(int(index), 0.0) + semantic_weight / (rrf_k + rank)
        for rank, index in enumerate(keyword_order, start=1):
            fused[int(index)] = fused.get(int(index), 0.0) + keyword_weight / (rrf_k + rank)

        ranked = sorted(fused, key=fused.get, reverse=True)[:top_k]
        results = []
        for index in ranked:
            result = dict(self.chunks[index])
            result["hybrid_score"] = float(fused[index])
            result["semantic_score"] = float(semantic_scores[index])
            result["keyword_score"] = float(keyword_scores[index])
            results.append(result)
        return results
