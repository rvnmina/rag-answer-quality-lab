from __future__ import annotations
import math
from collections import Counter
import numpy as np
from .corpus import Chunk
from .text import content_tokens
def _top_k(chunks, scores: np.ndarray, k: int):
    idx = np.argsort(-scores, kind="stable")[:k]
    return [(chunks[i], float(scores[i])) for i in idx]
class BM25:
    name = "bm25"
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.tfs = [Counter(content_tokens(c.text)) for c in chunks]
        self.lens = np.array([sum(tf.values()) for tf in self.tfs], dtype=float)
        self.avgdl = float(self.lens.mean()) if len(chunks) else 1.0
        df = Counter(t for tf in self.tfs for t in tf)
        n = len(chunks)
        self.idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}
        tmp: dict[str, list[tuple[int, int]]] = {}
        for i, tf in enumerate(self.tfs):
            for t, f in tf.items():
                tmp.setdefault(t, []).append((i, f))
        self.postings: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for t, plist in tmp.items():
            ids, freqs = zip(*plist)
            self.postings[t] = (np.array(ids), np.array(freqs, dtype=float))
    def scores(self, query: str) -> np.ndarray:
        out = np.zeros(len(self.chunks))
        norm = self.k1 * (1 - self.b + self.b * self.lens / self.avgdl)
        for t in set(content_tokens(query)):
            if t not in self.postings:
                continue
            ids, tf = self.postings[t]
            out[ids] += self.idf[t] * tf * (self.k1 + 1) / (tf + norm[ids])
        return out
    def search(self, query: str, k: int = 5):
        return _top_k(self.chunks, self.scores(query), k)
class TfIdf:
    name = "tfidf"
    def __init__(self, chunks: list[Chunk]):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.chunks = chunks
        self.vec = TfidfVectorizer(tokenizer=content_tokens, lowercase=False, token_pattern=None, sublinear_tf=True, ngram_range=(1, 2))
        self.matrix = self.vec.fit_transform([c.text for c in chunks])
    def scores(self, query: str) -> np.ndarray:
        q = self.vec.transform([query])
        return (self.matrix @ q.T).toarray().ravel()
    def search(self, query: str, k: int = 5):
        return _top_k(self.chunks, self.scores(query), k)
class Dense:
    name = "dense"
    model_name = "BAAI/bge-small-en-v1.5"
    _cache: dict = {}
    def __init__(self, chunks: list[Chunk], model=None):
        self.chunks = chunks
        if model is None:
            try:
                from fastembed import TextEmbedding
            except ImportError as e:
                raise ImportError("Dense retrieval needs the optional package: pip install fastembed") from e
            model = TextEmbedding(self.model_name)
        self.model = model
        model_key = getattr(model, "model_name", repr(type(model)))
        key = (model_key, tuple(c.chunk_id for c in chunks), len(chunks))
        if key not in Dense._cache:
            vectors = np.array(list(model.embed([c.text for c in chunks])))
            Dense._cache[key] = self._normalise(vectors)
        self.matrix = Dense._cache[key]
    @staticmethod
    def _normalise(m: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(m, axis=-1, keepdims=True)
        return m / np.clip(norms, 1e-12, None)
    def scores(self, query: str) -> np.ndarray:
        embed = getattr(self.model, "query_embed", self.model.embed)
        q = self._normalise(np.array(list(embed([query])))[0])
        return self.matrix @ q
    def search(self, query: str, k: int = 5):
        return _top_k(self.chunks, self.scores(query), k)
def rrf(rankers, query: str, n: int, rrf_k: int = 60) -> np.ndarray:
    fused = np.zeros(n)
    for r in rankers:
        order = np.argsort(-r.scores(query), kind="stable")
        ranks = np.empty_like(order)
        ranks[order] = np.arange(len(order))
        fused += 1.0 / (rrf_k + ranks + 1)
    return fused
class Hybrid:
    name = "hybrid"
    def __init__(self, chunks: list[Chunk], rrf_k: int = 60):
        self.chunks = chunks
        self.rrf_k = rrf_k
        self.rankers = [BM25(chunks), TfIdf(chunks)]
    def search(self, query: str, k: int = 5):
        fused = rrf(self.rankers, query, len(self.chunks), self.rrf_k)
        return _top_k(self.chunks, fused, k)
class HybridDense(Hybrid):
    name = "hybrid_dense"
    def __init__(self, chunks: list[Chunk], rrf_k: int = 60, model=None):
        self.chunks = chunks
        self.rrf_k = rrf_k
        self.rankers = [BM25(chunks), Dense(chunks, model=model)]
RETRIEVERS = {"bm25": BM25, "tfidf": TfIdf, "hybrid": Hybrid, "dense": Dense, "hybrid_dense": HybridDense}