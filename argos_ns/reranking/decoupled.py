"""Bug-Free Two-Stage Decoupled Reranker:
  Stage 1: Local GPU Cross-Encoder (BAAI/bge-reranker-v2-m3) over up to 200 candidates,
           strictly preserving >= max(top_k, 50) candidates so Recall@50 is never truncated.
  Stage 2: Local Open-Weight LLM reasoning over the Top-20 shortlist with rank-preserving
           tail concatenation and optional reciprocal rank blending.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from argos_ns.kg.engine import KnowledgeGraphEngine


@dataclass
class RerankOutput:
    ranked_ids: List[str]
    stage1_ids: List[str]
    stage1_scores: Dict[str, float]
    stage1_latency_ms: float
    stage2_latency_ms: float


class DecoupledReranker:
    """Two-stage decoupled reranker supporting local GPU Cross-Encoder + Local LLM."""

    def __init__(
        self,
        kg: KnowledgeGraphEngine,
        cross_encoder_model: Optional[str] = "BAAI/bge-reranker-v2-m3",
        llm_backend: Optional[object] = None,
        stage1_cap: int = 120,
        stage2_window: int = 60,
        stage2_output_k: int = 30,
        batch_size: int = 256,
        device: Optional[str] = None,
        use_cross_encoder: bool = True,
        use_llm_stage2: bool = True,
        blend_retrieval_stage1: bool = True,
        blend_stage1_stage2: bool = True,
    ) -> None:
        self.kg = kg
        self.cross_encoder_model_name = cross_encoder_model
        self.llm_backend = llm_backend
        self.stage1_cap = stage1_cap
        self.stage2_window = stage2_window
        self.stage2_output_k = stage2_output_k
        self.batch_size = batch_size
        self.device = device
        self.use_cross_encoder = use_cross_encoder and bool(cross_encoder_model)
        self.use_llm_stage2 = use_llm_stage2 and (llm_backend is not None)
        self.blend_retrieval_stage1 = blend_retrieval_stage1
        self.blend_stage1_stage2 = blend_stage1_stage2

        self._cross_encoder = None
        if self.use_cross_encoder:
            self._init_cross_encoder()

    def _init_cross_encoder(self) -> None:
        import torch
        from sentence_transformers import CrossEncoder

        mk = {}
        if torch.cuda.is_available():
            mk["dtype"] = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        self._cross_encoder = CrossEncoder(
            self.cross_encoder_model_name,
            device=self.device,
            max_length=256,
            model_kwargs=mk,
        )

    def score_pairs(self, query: str, texts: List[str], apply_sigmoid: bool = False) -> List[float]:
        """Score (query, document) pairs; optionally sigmoid-calibrated for Stage 4b semantic checks."""
        if not texts:
            return []
        if self._cross_encoder is None:
            return [0.5] * len(texts)
        pairs = [(query, t) for t in texts]
        scores = self._cross_encoder.predict(
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=False,
        )
        if apply_sigmoid:
            return [1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, float(s))))) for s in scores]
        return [float(s) for s in scores]

    def score_pairs_prob(self, query: str, texts: List[str]) -> List[float]:
        """Sigmoid-calibrated [0, 1] semantic entailment probability for Stage 4b verifier."""
        return self.score_pairs(query, texts, apply_sigmoid=True)

    def _order_stage1_scores(
        self,
        valid_ids: List[str],
        raw_scores: Sequence[float],
        top_k: int,
    ) -> Tuple[List[str], Dict[str, float]]:
        scored = list(zip(valid_ids, [float(s) for s in raw_scores]))
        scored.sort(key=lambda kv: -kv[1])
        ce_ids = [mid for mid, _ in scored]
        stage1_scores = {mid: sc for mid, sc in scored}

        if self.blend_retrieval_stage1:
            ret_rank = {mid: r for r, mid in enumerate(valid_ids, start=1)}
            ce_rank = {mid: r for r, mid in enumerate(ce_ids, start=1)}
            stage1_ids = sorted(
                valid_ids,
                key=lambda mid: -(0.72 / (12.0 + ret_rank[mid]) + 0.28 / (12.0 + ce_rank[mid])),
            )
        else:
            stage1_ids = ce_ids
        keep_k = max(top_k, self.stage2_window)
        return stage1_ids[:keep_k], stage1_scores

    def rerank_stage1(
        self,
        query: str,
        candidate_ids: Sequence[str],
        top_k: int = 50,
        force_cross_encoder: Optional[bool] = None,
    ) -> Tuple[List[str], Dict[str, float], float]:
        """Stage 1 Cross-Encoder scoring, preserving >= max(top_k, stage2_window)."""
        valid_ids = [mid for mid in candidate_ids if mid in self.kg.movies]
        if not valid_ids:
            return [], {}, 0.0

        use_ce = self.use_cross_encoder if force_cross_encoder is None else force_cross_encoder
        keep_k = max(top_k, self.stage2_window)
        cap = max(self.stage1_cap, keep_k)
        capped_ids = valid_ids[:cap]

        t0 = time.perf_counter()
        if use_ce and self._cross_encoder is not None:
            texts = [self.kg.movies[mid].rich_text for mid in capped_ids]
            raw_scores = self.score_pairs(query, texts)
            stage1_kept, stage1_scores = self._order_stage1_scores(capped_ids, raw_scores, top_k=top_k)
        else:
            stage1_kept = capped_ids[:keep_k]
            stage1_scores = {mid: 1.0 / (idx + 1) for idx, mid in enumerate(stage1_kept)}
        stage1_ms = (time.perf_counter() - t0) * 1000.0
        return stage1_kept, stage1_scores, stage1_ms

    def rerank_stage1_batch(
        self,
        queries: Sequence[str],
        candidate_lists: Sequence[Sequence[str]],
        top_ks: Sequence[int],
        force_cross_encoder: Optional[bool] = None,
    ) -> Tuple[List[List[str]], List[Dict[str, float]], List[float]]:
        """Flat-batched Stage-1 Cross-Encoder scoring across an entire dialog batch in ONE GPU call."""
        n = len(queries)
        use_ce = self.use_cross_encoder if force_cross_encoder is None else force_cross_encoder
        capped_all: List[List[str]] = []
        for cands, tk in zip(candidate_lists, top_ks):
            valid = [mid for mid in cands if mid in self.kg.movies]
            cap = max(self.stage1_cap, max(tk, self.stage2_window))
            capped_all.append(valid[:cap])

        if not (use_ce and self._cross_encoder is not None):
            kept_all = [c[: max(tk, self.stage2_window)] for c, tk in zip(capped_all, top_ks)]
            scores_all = [{mid: 1.0 / (idx + 1) for idx, mid in enumerate(k)} for k in kept_all]
            return kept_all, scores_all, [0.0] * n

        t0 = time.perf_counter()
        flat_pairs: List[Tuple[str, str]] = []
        offsets: List[Tuple[int, int]] = []
        for q, vids in zip(queries, capped_all):
            start = len(flat_pairs)
            for mid in vids:
                flat_pairs.append((q, self.kg.movies[mid].rich_text))
            offsets.append((start, len(flat_pairs)))

        if flat_pairs:
            flat_scores = self._cross_encoder.predict(
                flat_pairs,
                batch_size=self.batch_size,
                show_progress_bar=False,
            )
        else:
            flat_scores = []

        total_ms = (time.perf_counter() - t0) * 1000.0
        per_ms = total_ms / max(n, 1)
        kept_all = []
        scores_all = []
        for vids, tk, (st, en) in zip(capped_all, top_ks, offsets):
            if not vids:
                kept_all.append([])
                scores_all.append({})
            else:
                k_ids, sc_map = self._order_stage1_scores(vids, flat_scores[st:en], top_k=tk)
                kept_all.append(k_ids)
                scores_all.append(sc_map)
        return kept_all, scores_all, [per_ms] * n

    def finalize_stage2(
        self,
        stage1_kept: Sequence[str],
        llm_order: Sequence[str],
        top_k: int = 50,
    ) -> List[str]:
        """Deduplicate LLM shortlist order, blend with Stage-1 ranks, and preserve full top_k tail."""
        shortlist_ids = list(stage1_kept[: self.stage2_window])
        tail_ids = list(stage1_kept[self.stage2_window :])
        seen = set()
        clean_llm: List[str] = []
        shortlist_set = set(shortlist_ids)
        for mid in llm_order:
            if mid in shortlist_set and mid not in seen:
                clean_llm.append(mid)
                seen.add(mid)
        for mid in shortlist_ids:
            if mid not in seen:
                clean_llm.append(mid)
                seen.add(mid)

        if self.blend_stage1_stage2:
            s1_rank = {mid: r for r, mid in enumerate(shortlist_ids, start=1)}
            s2_rank = {mid: r for r, mid in enumerate(clean_llm, start=1)}
            final_head = sorted(
                shortlist_ids,
                key=lambda mid: -(0.42 / (12.0 + s1_rank[mid]) + 0.58 / (10.0 + s2_rank[mid])),
            )
        else:
            final_head = clean_llm
        return (final_head + tail_ids)[:top_k]

    def rerank(
        self,
        query: str,
        candidate_ids: Sequence[str],
        conversation: str = "",
        top_k: int = 50,
        candidate_signals: Optional[Dict[str, str]] = None,
        exemplars: Sequence[Tuple[str, str]] = (),
    ) -> RerankOutput:
        """Two-stage reranking that strictly preserves full `top_k` depth (e.g., 50)."""
        stage1_kept, stage1_scores, stage1_ms = self.rerank_stage1(query, candidate_ids, top_k=top_k)
        if not stage1_kept:
            return RerankOutput([], [], {}, 0.0, 0.0)

        t1 = time.perf_counter()
        if not self.use_llm_stage2 or self.llm_backend is None or len(stage1_kept) <= 1:
            return RerankOutput(
                ranked_ids=stage1_kept[:top_k],
                stage1_ids=stage1_kept,
                stage1_scores=stage1_scores,
                stage1_latency_ms=stage1_ms,
                stage2_latency_ms=0.0,
            )

        shortlist_nodes = [self.kg.movies[mid] for mid in stage1_kept[: self.stage2_window]]
        req_k = min(len(shortlist_nodes), min(top_k, self.stage2_output_k))
        llm_order = self.llm_backend.rerank_shortlist(  # type: ignore[attr-defined]
            conversation=conversation,
            user_preferences=query,
            candidates=shortlist_nodes,
            top_k=req_k,
            candidate_signals=candidate_signals,
            exemplars=exemplars,
        )
        final_ids = self.finalize_stage2(stage1_kept, llm_order, top_k=top_k)
        stage2_ms = (time.perf_counter() - t1) * 1000.0

        return RerankOutput(
            ranked_ids=final_ids,
            stage1_ids=stage1_kept,
            stage1_scores=stage1_scores,
            stage1_latency_ms=stage1_ms,
            stage2_latency_ms=stage2_ms,
        )
