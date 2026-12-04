"""Dense Semantic Retriever supporting local GPU embeddings (BGE-large + FAISS)
and lightweight CPU TF-IDF/BM25 fallback for offline diagnostics.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from argos_ns.kg.engine import KnowledgeGraphEngine

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> List[str]:
    return _TOKEN_RE.findall(text.lower())


class SemanticRetriever:
    """Multi-query semantic retriever over KG movie rich-text representations.

    Backends:
      - 'bge' (GPU/Colab): sentence-transformers (default 'BAAI/bge-large-en-v1.5')
        with L2-normalized embeddings, exact cosine similarity via FAISS or NumPy,
        and persistent disk caching.
      - 'tfidf' (CPU zero-dep): pure-Python BM25+TF-IDF inverted index for fast
        local testing and baseline comparison.
    """

    def __init__(
        self,
        kg: KnowledgeGraphEngine,
        backend: str = "tfidf",
        model_name: str = "BAAI/bge-large-en-v1.5",
        cache_dir: Optional[Path | str] = None,
        device: Optional[str] = None,
        batch_size: int = 128,
        rrf_k: int = 60,
    ) -> None:
        self.kg = kg
        self.backend = backend
        self.model_name = model_name
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.device = device
        self.batch_size = batch_size
        self.rrf_k = rrf_k

        self.movie_ids: List[str] = list(kg.movies.keys())
        self._id_to_idx: Dict[str, int] = {mid: i for i, mid in enumerate(self.movie_ids)}

        # Dense state
        self._st_model = None
        self._embeddings: Optional[np.ndarray] = None
        self._faiss_index = None

        # Sparse BM25 state
        self._postings: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
        self._doc_lens: np.ndarray = np.zeros(len(self.movie_ids), dtype=np.float32)
        self._idf: Dict[str, float] = {}
        self._avgdl: float = 1.0

        if self.backend == "bge":
            self._init_dense_backend()
        else:
            self._init_bm25_backend()

    # ------------------------------------------------------------------
    # Dense Backend (BGE-large + FAISS / NumPy cosine)
    # ------------------------------------------------------------------

    def _cache_path(self) -> Optional[Path]:
        if not self.cache_dir:
            return None
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        tag = hashlib.md5(f"{self.kg.dataset_name}:{self.model_name}:{len(self.movie_ids)}".encode()).hexdigest()[:12]
        return self.cache_dir / f"emb_{self.kg.dataset_name}_{tag}.npy"

    def _init_dense_backend(self) -> None:
        from sentence_transformers import SentenceTransformer

        self._st_model = SentenceTransformer(self.model_name, device=self.device)
        cpath = self._cache_path()
        if cpath and cpath.exists():
            arr = np.load(cpath)
            if arr.shape[0] == len(self.movie_ids):
                self._embeddings = arr.astype(np.float32, copy=False)

        if self._embeddings is None:
            texts = [self.kg.movies[mid].rich_text for mid in self.movie_ids]
            emb = self._st_model.encode(
                texts,
                batch_size=self.batch_size,
                normalize_embeddings=True,
                show_progress_bar=True,
                convert_to_numpy=True,
            )
            self._embeddings = emb.astype(np.float32, copy=False)
            if cpath:
                np.save(cpath, self._embeddings)

        try:
            import faiss

            dim = self._embeddings.shape[1]
            index = faiss.IndexFlatIP(dim)
            index.add(self._embeddings)
            self._faiss_index = index
        except ImportError:
            self._faiss_index = None

    def _dense_single_query(self, query: str, top_k: int) -> List[Tuple[str, float]]:
        assert self._st_model is not None and self._embeddings is not None
        # BGE retrieval instruction prefix for asymmetric retrieval
        q_text = (
            f"Represent this sentence for searching relevant passages: {query}"
            if "bge-" in self.model_name.lower()
            else query
        )
        q_emb = self._st_model.encode(
            [q_text],
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        ).astype(np.float32)

        k = min(top_k, len(self.movie_ids))
        if self._faiss_index is not None:
            scores, idxs = self._faiss_index.search(q_emb, k)
            return [
                (self.movie_ids[int(idx)], float(sc))
                for idx, sc in zip(idxs[0], scores[0])
                if 0 <= int(idx) < len(self.movie_ids)
            ]

        sims = (self._embeddings @ q_emb[0]).astype(np.float32)
        if k < len(sims):
            part = np.argpartition(-sims, k)[:k]
            top_idx = part[np.argsort(-sims[part])]
        else:
            top_idx = np.argsort(-sims)
        return [(self.movie_ids[int(i)], float(sims[int(i)])) for i in top_idx]

    # ------------------------------------------------------------------
    # Sparse BM25 Backend (Pure Python + NumPy, zero external deps)
    # ------------------------------------------------------------------

    def _init_bm25_backend(self) -> None:
        n_docs = len(self.movie_ids)
        df: Dict[str, int] = defaultdict(int)
        for doc_idx, mid in enumerate(self.movie_ids):
            tokens = _tokenize(self.kg.movies[mid].rich_text)
            self._doc_lens[doc_idx] = len(tokens)
            tf = Counter(tokens)
            for tok, cnt in tf.items():
                self._postings[tok].append((doc_idx, cnt))
                df[tok] += 1
        self._avgdl = float(self._doc_lens.mean()) if n_docs > 0 else 1.0
        for tok, freq in df.items():
            self._idf[tok] = math.log((n_docs - freq + 0.5) / (freq + 0.5) + 1.0)

    def _bm25_single_query(self, query: str, top_k: int, k1: float = 1.5, b: float = 0.75) -> List[Tuple[str, float]]:
        tokens = _tokenize(query)
        if not tokens:
            return []
        scores: Dict[int, float] = defaultdict(float)
        avgdl = max(self._avgdl, 1.0)
        for tok in set(tokens):
            idf = self._idf.get(tok)
            if idf is None:
                continue
            for doc_idx, tf in self._postings[tok]:
                dl = float(self._doc_lens[doc_idx])
                denom = tf + k1 * (1.0 - b + b * dl / avgdl)
                scores[doc_idx] += idf * (tf * (k1 + 1.0)) / denom
        if not scores:
            return []
        ranked = sorted(scores.items(), key=lambda kv: -kv[1])[:top_k]
        return [(self.movie_ids[doc_idx], float(sc)) for doc_idx, sc in ranked]

    # ------------------------------------------------------------------
    # Public Multi-Query Retrieval Interface
    # ------------------------------------------------------------------

    def retrieve(
        self,
        queries: Sequence[str],
        top_k: int = 100,
    ) -> List[Tuple[str, float]]:
        """Retrieve candidates across one or more expanded semantic queries.

        Single query: returns direct similarity scores (preserving sharp score
        distribution for QPP NQC estimation).
        Multiple queries: fuses sub-query lists using within-stream RRF combined
        with max normalized similarity so items matching multiple facets rank highest.
        """
        clean_queries = [q.strip() for q in queries if q and q.strip()]
        if not clean_queries:
            return []

        if len(clean_queries) == 1:
            return (
                self._dense_single_query(clean_queries[0], top_k)
                if self.backend == "bge"
                else self._bm25_single_query(clean_queries[0], top_k)
            )

        per_q_lists: List[List[Tuple[str, float]]] = [
            self._dense_single_query(q, top_k) if self.backend == "bge" else self._bm25_single_query(q, top_k)
            for q in clean_queries
        ]

        # Primary-anchored multi-query fusion: anchor weight 1.0 on primary query q_0,
        # and total weight 0.6 split across secondary facet queries to prevent dilution.
        fused: Dict[str, float] = defaultdict(float)
        n_sec = max(len(per_q_lists) - 1, 1)
        for q_idx, q_res in enumerate(per_q_lists):
            if not q_res:
                continue
            q_weight = 1.0 if q_idx == 0 else (0.60 / n_sec)
            max_s = max(abs(q_res[0][1]), 1e-6)
            for rank, (mid, sc) in enumerate(q_res, start=1):
                fused[mid] += q_weight * ((1.0 / (self.rrf_k + rank)) + 0.01 * (sc / max_s))

        ranked = sorted(fused.items(), key=lambda kv: -kv[1])[:top_k]
        return [(mid, float(sc)) for mid, sc in ranked]
