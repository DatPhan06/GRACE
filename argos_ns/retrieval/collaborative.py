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
from argos_ns.retrieval.neural_cf import (
    ClosedFormItemCF,
    DualSpaceSBProjector,
    _extract_dialog_seed_indices,
)

_MOVIE_MENTION_YEAR_RE = re.compile(r"([A-Z][A-Za-z0-9':&\- ]{1,60}\(\d{4}\))")
_TOK_RE = re.compile(r"[a-z0-9]+")
_SUGGESTED_MASK_RE = re.compile(r"[\[@]suggested_movie\]?", re.IGNORECASE)
_STRATEGY_TAG_RE = re.compile(r"<[a-z_]+>\s*", re.IGNORECASE)


def strip_target_turn_causal(dialog_turns: Sequence[str]) -> List[str]:
    """Strict Causal History-Only CRS preprocessing:
    Drops the masked recommender target turn (@SUGGESTED_MOVIE / [SUGGESTED_MOVIE])
    and any subsequent turns, plus strips dataset-specific strategy tags (<...>).
    Guarantees zero future-turn / cloze leakage during both train CF fitting and test eval.
    """
    kept: List[str] = []
    for turn in dialog_turns:
        if _SUGGESTED_MASK_RE.search(turn):
            break
        cleaned = _STRATEGY_TAG_RE.sub("", turn).strip()
        if cleaned:
            kept.append(cleaned)
    return kept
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
        self._dlg_snippets: List[str] = []
        self._dlg_lens: List[int] = []
        self._dlg_idf: Dict[str, float] = {}
        self._dlg_avgdl: float = 1.0
        self._dense_model: Any = None
        self._dlg_faiss: Any = None
        self._dlg_emb: Optional[np.ndarray] = None
        self._last_emb: Optional[np.ndarray] = None

        # Closed-form EASE^R + Directed-Ridge & Dual-Space Semantic-Behavioral Projector (train-only)
        self._mids: List[str] = list(kg.movies.keys())
        self._mid2idx: Dict[str, int] = {m: i for i, m in enumerate(self._mids)}
        self._item_emb: Optional[np.ndarray] = None
        self._closed_cf: Optional[ClosedFormItemCF] = None
        self._sb_proj: Optional[DualSpaceSBProjector] = None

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
        item_embeddings: Optional[np.ndarray] = None,
        movie_ids: Optional[Sequence[str]] = None,
        precomputed_dlg_emb: Optional[np.ndarray] = None,
        precomputed_last_emb: Optional[np.ndarray] = None,
        fit_neural_cf: bool = True,
        seed: int = 42,
        causal: bool = True,
    ) -> Dict[str, Any]:
        """Build zero-leakage multi-granularity collaborative indices strictly from train split.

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

        if movie_ids is not None:
            self._mids = list(movie_ids)
            self._mid2idx = {m: i for i, m in enumerate(self._mids)}
        self._item_emb = item_embeddings

        cooc: Dict[str, Counter[str]] = defaultdict(Counter)
        dir_cooc: Dict[str, Counter[str]] = defaultdict(Counter)
        ctx_freq: Counter[str] = Counter()
        item_freq: Counter[str] = Counter()
        total_pairs = 0
        self._num_train_dialogs = 0

        # Reset dialogue-kNN & neural-CF structures
        self._dlg_postings = defaultdict(list)
        self._dlg_tgts = []
        self._dlg_snippets = []
        self._dlg_lens = []
        self._dlg_idf = {}
        self._dense_model = dense_model
        self._dlg_faiss = None
        self._dlg_emb = None
        self._last_emb = None
        self._closed_cf = None
        self._sb_proj = None
        dlg_texts_for_dense: List[str] = []
        last_texts_for_dense: List[str] = []
        sb_ctx_seed_lists: List[List[int]] = []
        sb_tgt_indices: List[int] = []
        dlg_df: Counter[str] = Counter()

        known_titles_set = set(self.kg.by_canonical_title.keys())

        for rec in records:
            raw_turns = rec.get("dialog", [])
            dialog_turns = strip_target_turn_causal(raw_turns) if causal else list(raw_turns)
            raw_target = rec.get("target", "")
            targets = [raw_target] if isinstance(raw_target, str) else list(raw_target)

            target_ids: Set[str] = set()
            for t in targets:
                target_ids.update(self.kg.resolve_title(str(t))[:1])

            full_text = " ".join(dialog_turns)
            seed_indices = _extract_dialog_seed_indices(
                self.kg,
                self._mid2idx,
                known_titles_set,
                full_text,
                () if causal else rec.get("liked_movies", ()),
            )

            # Index for Dialogue-kNN CF & Dual-Space SBProjector (strictly causal train dialog -> train target)
            if target_ids:
                primary_tid = sorted(target_ids)[0]
                toks = self._tokenize_dialog(full_text)
                if toks and primary_tid in self._mid2idx:
                    d_idx = len(self._dlg_tgts)
                    self._dlg_tgts.append(sorted(target_ids))
                    self._dlg_snippets.append(" | ".join(dialog_turns[-2:])[-220:])
                    self._dlg_lens.append(len(toks))
                    dlg_texts_for_dense.append(full_text[-512:])
                    last_texts_for_dense.append(" ".join(dialog_turns[-2:])[-384:])
                    sb_ctx_seed_lists.append(seed_indices)
                    sb_tgt_indices.append(self._mid2idx[primary_tid])
                    for tok, cnt in Counter(toks).items():
                        self._dlg_postings[tok].append((d_idx, cnt))
                        dlg_df[tok] += 1

            context_ids: Set[str] = {self._mids[si] for si in seed_indices}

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

        # Optional Dense BGE Dialogue-kNN FAISS Index (GPU fast, cached & reusable across dev_collab!)
        if precomputed_dlg_emb is not None and precomputed_dlg_emb.shape[0] >= n_dlg:
            self._dlg_emb = precomputed_dlg_emb[:n_dlg].astype(np.float32, copy=False)
        elif dense_model is not None and dlg_texts_for_dense:
            cpath = None
            if cache_dir is not None:
                cdir = Path(cache_dir)
                cdir.mkdir(parents=True, exist_ok=True)
                tag = hashlib.md5(
                    f"dlg:{self.kg.dataset_name}:{n_dlg}:{exclude_tail_n}:c{int(causal)}".encode()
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

        if precomputed_last_emb is not None and precomputed_last_emb.shape[0] >= n_dlg:
            self._last_emb = precomputed_last_emb[:n_dlg].astype(np.float32, copy=False)
        elif dense_model is not None and last_texts_for_dense:
            cpath_last = None
            if cache_dir is not None:
                cdir = Path(cache_dir)
                cdir.mkdir(parents=True, exist_ok=True)
                tag_l = hashlib.md5(
                    f"dlglast:{self.kg.dataset_name}:{n_dlg}:{exclude_tail_n}:c{int(causal)}".encode()
                ).hexdigest()[:12]
                cpath_last = cdir / f"dlg_last_emb_{self.kg.dataset_name}_{tag_l}.npy"
            if cpath_last and cpath_last.exists():
                arr = np.load(cpath_last)
                if arr.shape[0] == n_dlg:
                    self._last_emb = arr.astype(np.float32, copy=False)
            if self._last_emb is None:
                emb_l = dense_model.encode(
                    last_texts_for_dense,
                    batch_size=256,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                    convert_to_numpy=True,
                )
                self._last_emb = emb_l.astype(np.float32, copy=False)
                if cpath_last:
                    np.save(cpath_last, self._last_emb)

        if self._dlg_emb is not None:
            try:
                import faiss

                idx = faiss.IndexFlatIP(self._dlg_emb.shape[1])
                idx.add(self._dlg_emb)
                self._dlg_faiss = idx
            except ImportError:
                self._dlg_faiss = None

        # Fit Closed-Form EASE^R + Directed-Ridge & 3-Seed Multi-View SBProjector (strictly on train split!)
        cf_extra_stats: Dict[str, Any] = {}
        if fit_neural_cf and len(sb_tgt_indices) >= 20:
            ccf = ClosedFormItemCF()
            cf_extra_stats["closed_cf"] = ccf.fit(
                n_items=len(self._mids),
                ctx_rows=sb_ctx_seed_lists,
                tgt_indices=sb_tgt_indices,
                min_freq=2,
            )
            self._closed_cf = ccf

            if self._item_emb is not None and self._dlg_emb is not None and len(self._dlg_emb) == len(sb_tgt_indices):
                sb = DualSpaceSBProjector()
                cf_extra_stats["sb_proj"] = sb.fit(
                    kg=self.kg,
                    movie_ids=self._mids,
                    item_embeddings=self._item_emb,
                    dlg_embeddings=self._dlg_emb,
                    last_embeddings=self._last_emb,
                    ctx_seed_lists=sb_ctx_seed_lists,
                    dlg_texts=dlg_texts_for_dense,
                    tgt_indices=sb_tgt_indices,
                    cache_dir=cache_dir,
                    tag_extra=f"excl{exclude_tail_n}_c{int(causal)}",
                    seed=seed,
                )
                if sb.is_fitted:
                    self._sb_proj = sb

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
            **cf_extra_stats,
        }

    def _encode_query_views(self, dialog_text: str) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        if self._dense_model is None or not dialog_text:
            return None, None
        lines = [ln for ln in dialog_text.splitlines() if ln.strip()]
        full_s = " ".join(lines)[-512:] if lines else dialog_text[-512:]
        last_s = " ".join(lines[-2:])[-384:] if lines else dialog_text[-384:]
        embs = self._dense_model.encode(
            [full_s, last_s],
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        ).astype(np.float32)
        return embs[0:1], embs[1:2]

    def _retrieve_dialogue_knn(
        self,
        dialog_text: str,
        exclude_ids: Set[str],
        k_neighbors: int = 120,
        q_emb: Optional[np.ndarray] = None,
    ) -> Tuple[Dict[str, float], List[Tuple[str, str]]]:
        """Retrieve item votes and top-2 in-context train exemplars from similar train conversations."""
        if not dialog_text or not self._dlg_tgts:
            return {}, []

        item_votes: Dict[str, float] = defaultdict(float)
        exemplar_candidates: List[Tuple[float, int]] = []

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
                    if rank <= 5:
                        exemplar_candidates.append((w_doc, di))
                    for tid in self._dlg_tgts[di]:
                        if tid not in exclude_ids:
                            item_votes[tid] += 0.50 * w_doc

        # 2. Dense BGE dialogue neighbors (when GPU embedding model was provided)
        if q_emb is not None and self._dlg_emb is not None:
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
                if rank <= 5:
                    exemplar_candidates.append((1.2 * w_doc, int(di)))
                for tid in self._dlg_tgts[int(di)]:
                    if tid not in exclude_ids:
                        item_votes[tid] += 0.50 * w_doc

        # Deduplicate top-2 train dialogue exemplars (different recommended movies)
        exemplar_candidates.sort(key=lambda kv: -kv[0])
        exemplars: List[Tuple[str, str]] = []
        seen_t: Set[str] = set()
        for _, di in exemplar_candidates:
            tids = self._dlg_tgts[di]
            if not tids:
                continue
            tid = tids[0]
            if tid in seen_t or tid not in self.kg.movies:
                continue
            seen_t.add(tid)
            exemplars.append((self._dlg_snippets[di], self.kg.movies[tid].display_title))
            if len(exemplars) >= 2:
                break

        return item_votes, exemplars

    def retrieve_with_exemplars(
        self,
        seed_movies: Sequence[str],
        top_k: int = 150,
        exclude_seeds: bool = True,
        dialog_text: str = "",
        exclude_ids: Sequence[str] = (),
        enable_dialogue_knn: bool = True,
        enable_sb_projector: bool = True,
    ) -> Tuple[List[Tuple[str, float]], List[Tuple[str, str]]]:
        """Retrieve collaborative candidates + top-2 train dialogue exemplars (zero leakage)."""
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

        seed_orig = [self._mid2idx[s] for s in seed_ids if s in self._mid2idx]
        excl_orig = {self._mid2idx[e] for e in excl if e in self._mid2idx}

        # Encode query dialog views once (shared between Dense Dialogue-kNN and 3-Seed MV-SBNet!)
        need_q_emb = bool(dialog_text) and (
            (enable_dialogue_knn and self._dlg_emb is not None)
            or (enable_sb_projector and self._sb_proj is not None and self._sb_proj.is_fitted)
        )
        q_emb, q_last_emb = self._encode_query_views(dialog_text) if need_q_emb else (None, None)

        # Component 1: 3-Seed Multi-View Semantic-Behavioral Projector (MV-SBNet)
        sb_list: List[Tuple[str, float]] = []
        if enable_sb_projector and self._sb_proj is not None and self._sb_proj.is_fitted and q_emb is not None and self._item_emb is not None:
            raw_sb = self._sb_proj.score_query(
                kg=self.kg,
                item_embeddings=self._item_emb,
                dlg_emb=q_emb[0],
                last_emb=(q_last_emb[0] if q_last_emb is not None else None),
                dialog_text=dialog_text,
                seed_orig_indices=seed_orig,
                exclude_orig_indices=excl_orig,
                top_k=top_k,
            )
            sb_list = [(self._mids[i], sc) for i, sc in raw_sb]

        # Component 2: Conversation-Level Dialogue-kNN CF + Train Exemplars
        knn_scores: Dict[str, float] = {}
        exemplars: List[Tuple[str, str]] = []
        if enable_dialogue_knn and dialog_text and self._dlg_tgts:
            knn_scores, exemplars = self._retrieve_dialogue_knn(dialog_text, exclude_ids=excl, q_emb=q_emb)
        knn_list = sorted(knn_scores.items(), key=lambda kv: -kv[1])[:top_k]

        # Component 3: Closed-Form EASE^R + Directed-Ridge CF (when enabled) OR classic Directed+PPMI CF
        cf_list: List[Tuple[str, float]] = []
        if enable_sb_projector and self._closed_cf is not None and seed_orig:
            raw_ccf = self._closed_cf.score_seeds(seed_orig, excl_orig, top_k=top_k)
            cf_list = [(self._mids[i], sc) for i, sc in raw_ccf]
        elif seed_ids:
            dir_scores: Dict[str, float] = defaultdict(float)
            for sid in seed_ids:
                for dst, sc in self._dir_neighbors.get(sid, ()):
                    if dst not in excl:
                        dir_scores[dst] += sc
            sym_scores: Dict[str, float] = defaultdict(float)
            for sid in seed_ids:
                for dst, sim in self._cf_neighbors.get(sid, ()):
                    if dst not in excl:
                        sym_scores[dst] += sim
            d_max = max(dir_scores.values(), default=1.0) or 1.0
            s_max = max(sym_scores.values(), default=1.0) or 1.0
            merged_c: Dict[str, float] = defaultdict(float)
            for m, sc in dir_scores.items():
                merged_c[m] += 0.72 * (sc / d_max)
            for m, sc in sym_scores.items():
                merged_c[m] += 0.28 * (sc / s_max)
            cf_list = sorted(merged_c.items(), key=lambda kv: -kv[1])[:top_k]

        # Component 4: 2-Hop IDF-Weighted KG Creator Expansion
        kg_list = (
            self.kg.expand_from_seed_movies(seed_ids, top_k=top_k, exclude_seeds=exclude_seeds)
            if seed_ids
            else []
        )
        if excl:
            kg_list = [(m, s) for m, s in kg_list if m not in excl]

        # Fuse active components with sharp rank + normalized probability combination
        if sb_list:
            comp_weights = [
                (sb_list, 0.48),
                (knn_list, 0.22),
                (cf_list, 0.20),
                (kg_list, 0.10),
            ]
        else:
            comp_weights = [
                (knn_list, 0.46),
                (cf_list, 0.36),
                (kg_list, 0.18),
            ]

        active_comps = [(lst, w) for lst, w in comp_weights if lst]
        if not active_comps:
            return [], exemplars
        w_sum = sum(w for _, w in active_comps)

        combined: Dict[str, float] = defaultdict(float)
        for lst, w in active_comps:
            wn = w / w_sum
            s_max = max((sc for _, sc in lst), default=1.0) or 1.0
            for rank, (mid, sc) in enumerate(lst, start=1):
                combined[mid] += wn * (0.45 * (sc / s_max) + 0.55 * (10.0 / (10.0 + rank)))

        ranked = sorted(
            combined.items(),
            key=lambda kv: (
                -kv[1],
                -(self.kg.movies[kv[0]].imdb_rating or 0.0),
                -self.kg.movies[kv[0]].imdb_votes,
            ),
        )
        return [(mid, float(sc)) for mid, sc in ranked[:top_k]], exemplars

    def retrieve(
        self,
        seed_movies: Sequence[str],
        top_k: int = 150,
        exclude_seeds: bool = True,
        dialog_text: str = "",
        exclude_ids: Sequence[str] = (),
        enable_dialogue_knn: bool = True,
        enable_sb_projector: bool = True,
    ) -> List[Tuple[str, float]]:
        """Retrieve collaborative candidates fusing all enabled collaborative granularities."""
        ranked, _ = self.retrieve_with_exemplars(
            seed_movies=seed_movies,
            top_k=top_k,
            exclude_seeds=exclude_seeds,
            dialog_text=dialog_text,
            exclude_ids=exclude_ids,
            enable_dialogue_knn=enable_dialogue_knn,
            enable_sb_projector=enable_sb_projector,
        )
        return ranked

    def train_popularity(self, movie_id: str) -> int:
        """Return mention frequency in training split (used for Tail-Recall@K stratification)."""
        return int(self._train_item_freq.get(movie_id, 0))
