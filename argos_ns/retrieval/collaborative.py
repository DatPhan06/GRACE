"""Leakage-Free Dual Collaborative Retriever:
  (1) 2-Hop IDF-Weighted KG Creator Expansion (Director/Actor/Writer)
  (2) Train-Split Dialogue Co-Occurrence Collaborative Filtering (PPMI + Cosine)

Strictly fits item-item co-occurrence ONLY on training dialogues (never dev/test).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from argos_ns.kg.engine import KnowledgeGraphEngine
from argos_ns.kg.schema import normalize_title

_MOVIE_MENTION_YEAR_RE = re.compile(r"([A-Z][A-Za-z0-9':&\- ]{1,60}\(\d{4}\))")
_TOK_RE = re.compile(r"[a-z0-9]+")
_DIALOG_STOPWORDS = frozenset(
    {
        "i", "a", "the", "to", "and", "of", "is", "it", "in", "you", "that", "have", "for",
        "like", "me", "my", "on", "do", "are", "was", "with", "what", "about", "movie",
        "movies", "watch", "seen", "one", "good", "any", "initiator", "respondent", "seeker",
        "recommender", "suggested", "hi", "hello", "thanks", "yes", "no", "really", "so",
        "just", "but", "not", "can", "would", "some", "love", "great", "too", "also", "they",
        "there", "this", "be", "or", "if", "at", "as", "we", "he", "she", "all", "out", "up",
    }
)


class CollaborativeRetriever:
    """Leakage-Free Multi-Granularity Collaborative Retriever fusing:
      (1) Conversation-Level Hybrid Dialogue-kNN CF (BM25 + Dense BGE Train-Dialog Retrieval)
      (2) Directed Context->Target Item Transition CF (P(target | seed))
      (3) 2-Hop IDF-Weighted KG Creator Expansion (Director/Actor/Writer)
      (4) Symmetric Dialogue Co-Occurrence CF (PPMI-Cosine)

    Strictly fits all collaborative signals ONLY on the training split (never dev/test).
    """

    def __init__(
        self,
        kg: KnowledgeGraphEngine,
        dialogue_knn_weight: float = 0.48,
        directed_weight: float = 0.27,
        kg_weight: float = 0.15,
        cf_weight: float = 0.10,
    ) -> None:
        self.kg = kg
        self.dialogue_knn_weight = dialogue_knn_weight
        self.directed_weight = directed_weight
        self.kg_weight = kg_weight
        self.cf_weight = cf_weight

        # Item-level train graphs
        self._dir_neighbors: Dict[str, List[Tuple[str, float]]] = {}
        self._cf_neighbors: Dict[str, List[Tuple[str, float]]] = {}
        self._train_item_freq: Counter[str] = Counter()
        self._num_train_dialogs: int = 0

        # Conversation-level BM25 + optional Dense BGE Dialogue-kNN index (train-only)
        self._dlg_postings: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
        self._dlg_tgts: List[List[str]] = []
        self._dlg_lens: List[int] = []
        self._dlg_idf: Dict[str, float] = {}
        self._dlg_avgdl: float = 1.0
        self._dense_model: Any = None
        self._dlg_faiss: Any = None
        self._dlg_emb: Optional[np.ndarray] = None

    @staticmethod
    def _tokenize_dialog(text: str) -> List[str]:
        return [w for w in _TOK_RE.findall(text.lower()) if len(w) >= 3 and w not in _DIALOG_STOPWORDS]

    def fit_from_train_dialogs(
        self,
        train_json_path: Path | str,
        top_neighbors_per_item: int = 120,
        exclude_tail_n: int = 0,
        dense_model: Any = None,
        cache_dir: Optional[Path | str] = None,
    ) -> Dict[str, int]:
        """Build zero-leakage dialogue-kNN, directed & symmetric CF indices strictly from train split.

        When `exclude_tail_n > 0`, leaves out the final `exclude_tail_n` training records
        so held-out dev calibration has 0% overlap with CF training dialogues.
        """
        path = Path(train_json_path)
        if not path.exists():
            return {"train_dialogs": 0, "indexed_items": 0}

        with open(path, encoding="utf-8") as f:
            records = json.load(f)
        if exclude_tail_n > 0 and len(records) > exclude_tail_n:
            records = records[:-exclude_tail_n]

        cooc: Dict[str, Counter[str]] = defaultdict(Counter)
        dir_cooc: Dict[str, Counter[str]] = defaultdict(Counter)
        ctx_freq: Counter[str] = Counter()
        item_freq: Counter[str] = Counter()
        total_pairs = 0
        self._num_train_dialogs = 0

        # Reset dialogue-kNN structures
        self._dlg_postings = defaultdict(list)
        self._dlg_tgts = []
        self._dlg_lens = []
        self._dlg_idf = {}
        self._dense_model = dense_model
        self._dlg_faiss = None
        self._dlg_emb = None
        dlg_texts_for_dense: List[str] = []
        dlg_df: Counter[str] = Counter()

        known_titles_set = set(self.kg.by_canonical_title.keys())

        for rec in records:
            dialog_turns = rec.get("dialog", [])
            raw_target = rec.get("target", "")
            targets = [raw_target] if isinstance(raw_target, str) else list(raw_target)

            target_ids: Set[str] = set()
            for t in targets:
                target_ids.update(self.kg.resolve_title(str(t))[:1])

            full_text = " ".join(dialog_turns)

            # Index for Dialogue-kNN CF (strictly train dialog -> train target)
            if target_ids:
                toks = self._tokenize_dialog(full_text)
                if toks:
                    d_idx = len(self._dlg_tgts)
                    self._dlg_tgts.append(sorted(target_ids))
                    self._dlg_lens.append(len(toks))
                    dlg_texts_for_dense.append(full_text[-512:])
                    for tok, cnt in Counter(toks).items():
                        self._dlg_postings[tok].append((d_idx, cnt))
                        dlg_df[tok] += 1

            context_ids: Set[str] = set()
            for match in _MOVIE_MENTION_YEAR_RE.findall(full_text):
                ids = self.kg.resolve_title(match)
                if ids:
                    context_ids.add(ids[0])

            for lm in rec.get("liked_movies", []):
                ids = self.kg.resolve_title(str(lm))
                if ids:
                    context_ids.add(ids[0])

            if not context_ids:
                for span in re.findall(r"[A-Z][A-Za-z0-9':\-]+(?:\s+[A-Z0-9][A-Za-z0-9':\-]+){0,4}", full_text):
                    nt = normalize_title(span)
                    if len(nt) >= 4 and nt in known_titles_set:
                        ids = self.kg.by_canonical_title[nt]
                        if ids:
                            context_ids.add(ids[0])

            # Record directed context -> target transitions (asymmetric recommendation signal)
            if context_ids and target_ids:
                for cid in context_ids:
                    ctx_freq[cid] += 1
                    for tid in target_ids:
                        if cid != tid:
                            dir_cooc[cid][tid] += 1

            mentioned_ids = context_ids | target_ids
            if len(mentioned_ids) < 2:
                continue

            self._num_train_dialogs += 1
            id_list = sorted(mentioned_ids)
            for mid in id_list:
                item_freq[mid] += 1
            for i in range(len(id_list)):
                a = id_list[i]
                for j in range(i + 1, len(id_list)):
                    b = id_list[j]
                    cooc[a][b] += 1
                    cooc[b][a] += 1
                    total_pairs += 1

        # Finalize BM25 Dialogue-kNN IDF
        n_dlg = len(self._dlg_tgts)
        self._dlg_avgdl = sum(self._dlg_lens) / max(n_dlg, 1)
        self._dlg_idf = {
            w: math.log((n_dlg - f + 0.5) / (f + 0.5) + 1.0) for w, f in dlg_df.items()
        }

        # Optional Dense BGE Dialogue-kNN FAISS Index (GPU fast, cached on disk!)
        if dense_model is not None and dlg_texts_for_dense:
            cpath = None
            if cache_dir is not None:
                cdir = Path(cache_dir)
                cdir.mkdir(parents=True, exist_ok=True)
                tag = hashlib.md5(
                    f"dlg:{self.kg.dataset_name}:{n_dlg}:{exclude_tail_n}".encode()
                ).hexdigest()[:12]
                cpath = cdir / f"dlg_emb_{self.kg.dataset_name}_{tag}.npy"
            if cpath and cpath.exists():
                arr = np.load(cpath)
                if arr.shape[0] == n_dlg:
                    self._dlg_emb = arr.astype(np.float32, copy=False)
            if self._dlg_emb is None:
                emb = dense_model.encode(
                    dlg_texts_for_dense,
                    batch_size=256,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                    convert_to_numpy=True,
                )
                self._dlg_emb = emb.astype(np.float32, copy=False)
                if cpath:
                    np.save(cpath, self._dlg_emb)
            try:
                import faiss

                idx = faiss.IndexFlatIP(self._dlg_emb.shape[1])
                idx.add(self._dlg_emb)
                self._dlg_faiss = idx
            except ImportError:
                self._dlg_faiss = None

        self._train_item_freq = item_freq
        denom_total = max(self._num_train_dialogs, 1)

        # 1. Directed transition neighbors: c(seed -> target) / sqrt(ctx_freq[seed])
        self._dir_neighbors.clear()
        for src, nbrs in dir_cooc.items():
            f_src = max(ctx_freq[src], 1)
            scored_d = [(dst, float(c_st / math.sqrt(f_src))) for dst, c_st in nbrs.items()]
            scored_d.sort(key=lambda kv: -kv[1])
            self._dir_neighbors[src] = scored_d[:top_neighbors_per_item]

        # 2. Symmetric cosine-normalized Positive PMI similarity
        self._cf_neighbors.clear()
        for src, nbrs in cooc.items():
            f_src = item_freq[src]
            scored: List[Tuple[str, float]] = []
            for dst, c_ab in nbrs.items():
                f_dst = item_freq[dst]
                cos_sim = c_ab / math.sqrt(f_src * f_dst)
                pmi = max(0.0, math.log((c_ab * denom_total) / max(f_src * f_dst, 1e-9)))
                score = cos_sim * (1.0 + 0.25 * pmi)
                scored.append((dst, float(score)))
            scored.sort(key=lambda kv: -kv[1])
            self._cf_neighbors[src] = scored[:top_neighbors_per_item]

        return {
            "train_dialogs": self._num_train_dialogs,
            "dialogue_knn_docs": n_dlg,
            "dialogue_knn_dense": int(self._dlg_emb is not None),
            "indexed_items": len(self._cf_neighbors),
            "directed_sources": len(self._dir_neighbors),
            "cooccurrence_pairs": total_pairs,
        }

    def _retrieve_dialogue_knn(
        self,
        dialog_text: str,
        exclude_ids: Set[str],
        k_neighbors: int = 120,
    ) -> Dict[str, float]:
        """Retrieve item votes from top-k most similar training conversations (BM25 + Dense)."""
        if not dialog_text or not self._dlg_tgts:
            return {}

        item_votes: Dict[str, float] = defaultdict(float)

        # 1. Lexical BM25 dialogue neighbors
        toks = self._tokenize_dialog(dialog_text)
        if toks:
            d_scores: Dict[int, float] = defaultdict(float)
            avgdl = max(self._dlg_avgdl, 1.0)
            for w in set(toks):
                wi = self._dlg_idf.get(w)
                if wi is None:
                    continue
                for di, tf in self._dlg_postings[w]:
                    dl = self._dlg_lens[di]
                    d_scores[di] += wi * (tf * 2.5) / (tf + 1.5 * (0.25 + 0.75 * dl / avgdl))
            top_bm25 = sorted(d_scores.items(), key=lambda kv: -kv[1])[:k_neighbors]
            if top_bm25:
                b_max = max(top_bm25[0][1], 1e-6)
                for rank, (di, sc) in enumerate(top_bm25, start=1):
                    w_doc = (sc / b_max) / (1.0 + 0.04 * rank)
                    for tid in self._dlg_tgts[di]:
                        if tid not in exclude_ids:
                            item_votes[tid] += 0.55 * w_doc

        # 2. Dense BGE dialogue neighbors (when GPU embedding model was provided)
        if self._dense_model is not None and self._dlg_emb is not None:
            q_emb = self._dense_model.encode(
                [dialog_text[-512:]],
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            ).astype(np.float32)
            k = min(k_neighbors, len(self._dlg_tgts))
            if self._dlg_faiss is not None:
                scores_arr, idxs_arr = self._dlg_faiss.search(q_emb, k)
                pairs = list(zip(idxs_arr[0], scores_arr[0]))
            else:
                sims = (self._dlg_emb @ q_emb[0]).astype(np.float32)
                part = np.argpartition(-sims, k - 1)[:k] if k < len(sims) else np.arange(len(sims))
                top_i = part[np.argsort(-sims[part])]
                pairs = [(int(i), float(sims[int(i)])) for i in top_i]
            for rank, (di, sc) in enumerate(pairs, start=1):
                if di < 0 or sc <= 0.0:
                    continue
                w_doc = float(sc) / (1.0 + 0.04 * rank)
                for tid in self._dlg_tgts[int(di)]:
                    if tid not in exclude_ids:
                        item_votes[tid] += 0.45 * w_doc

        return item_votes

    def retrieve(
        self,
        seed_movies: Sequence[str],
        top_k: int = 150,
        exclude_seeds: bool = True,
        dialog_text: str = "",
        exclude_ids: Sequence[str] = (),
        enable_dialogue_knn: bool = True,
    ) -> List[Tuple[str, float]]:
        """Retrieve collaborative candidates fusing Dialogue-kNN + directed CF + KG 2-hop + symmetric CF."""
        seed_ids: List[str] = []
        seen_seed: Set[str] = set()
        for item in seed_movies:
            if item in self.kg.movies:
                cand_ids = [item]
            else:
                cand_ids = self.kg.resolve_title(item)[:1]
            for cid in cand_ids:
                if cid not in seen_seed:
                    seen_seed.add(cid)
                    seed_ids.append(cid)

        excl: Set[str] = set(exclude_ids)
        if exclude_seeds:
            excl.update(seen_seed)

        # Stream 0: Conversation-Level Dialogue-kNN CF (fires even with 0 explicit seed movies!)
        knn_scores: Dict[str, float] = (
            self._retrieve_dialogue_knn(dialog_text, exclude_ids=excl)
            if (enable_dialogue_knn and dialog_text and self._dlg_tgts)
            else {}
        )
        knn_max = max(knn_scores.values(), default=1.0) or 1.0

        # Stream A: Directed Context->Target CF transitions
        dir_scores: Dict[str, float] = defaultdict(float)
        if seed_ids:
            for sid in seed_ids:
                for dst, sc in self._dir_neighbors.get(sid, ()):
                    if dst in excl:
                        continue
                    dir_scores[dst] += sc
        dir_max = max(dir_scores.values(), default=1.0) or 1.0

        # Stream B: 2-hop KG Creator Graph Expansion
        kg_list = (
            self.kg.expand_from_seed_movies(seed_ids, top_k=top_k, exclude_seeds=exclude_seeds)
            if seed_ids
            else []
        )
        if excl:
            kg_list = [(m, s) for m, s in kg_list if m not in excl]
        kg_max = max((sc for _, sc in kg_list), default=1.0) or 1.0

        # Stream C: Symmetric Dialogue Co-Occurrence CF
        cf_scores: Dict[str, float] = defaultdict(float)
        if seed_ids:
            for sid in seed_ids:
                for dst, sim in self._cf_neighbors.get(sid, ()):
                    if dst in excl:
                        continue
                    cf_scores[dst] += sim
        cf_max = max(cf_scores.values(), default=1.0) or 1.0

        w_knn = self.dialogue_knn_weight if knn_scores else 0.0
        w_dir = self.directed_weight if dir_scores else 0.0
        w_kg = self.kg_weight if kg_list else 0.0
        w_cf = self.cf_weight if cf_scores else 0.0
        w_tot = w_knn + w_dir + w_kg + w_cf
        if w_tot <= 1e-9:
            return []
        w_knn /= w_tot
        w_dir /= w_tot
        w_kg /= w_tot
        w_cf /= w_tot

        combined: Dict[str, float] = defaultdict(float)
        for mid, sc in knn_scores.items():
            combined[mid] += w_knn * (sc / knn_max)
        for mid, sc in dir_scores.items():
            combined[mid] += w_dir * (sc / dir_max)
        for mid, sc in kg_list:
            combined[mid] += w_kg * (sc / kg_max)
        for mid, sc in cf_scores.items():
            combined[mid] += w_cf * (sc / cf_max)

        ranked = sorted(
            combined.items(),
            key=lambda kv: (
                -kv[1],
                -(self.kg.movies[kv[0]].imdb_rating or 0.0),
                -self.kg.movies[kv[0]].imdb_votes,
            ),
        )
        return [(mid, float(sc)) for mid, sc in ranked[:top_k]]

    def train_popularity(self, movie_id: str) -> int:
        """Return mention frequency in training split (used for Tail-Recall@K stratification)."""
        return int(self._train_item_freq.get(movie_id, 0))
