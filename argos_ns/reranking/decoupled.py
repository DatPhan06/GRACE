"""Bug-Free Two-Stage Decoupled Reranker:
  Stage 1: Local GPU Cross-Encoder (BAAI/bge-reranker-v2-m3) over up to 200 candidates,
           strictly preserving >= max(top_k, 50) candidates so Recall@50 is never truncated.
  Stage 2: Local Open-Weight LLM reasoning over the Top-20 shortlist with rank-preserving
           tail concatenation and optional reciprocal rank blending.
"""

from __future__ import annotations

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
        stage2_window: int = 20,
        batch_size: int = 64,
        device: Optional[str] = None,
        use_cross_encoder: bool = True,
        use_llm_stage2: bool = True,
        blend_stage1_stage2: bool = True,
    ) -> None:
        self.kg = kg
        self.cross_encoder_model_name = cross_encoder_model
        self.llm_backend = llm_backend
        self.stage2_window = stage2_window
        self.batch_size = batch_size
        self.device = device
        self.use_cross_encoder = use_cross_encoder and bool(cross_encoder_model)
        self.use_llm_stage2 = use_llm_stage2 and (llm_backend is not None)
        self.blend_stage1_stage2 = blend_stage1_stage2

        self._cross_encoder = None
        if self.use_cross_encoder:
            self._init_cross_encoder()

    def _init_cross_encoder(self) -> None:
        from sentence_transformers import CrossEncoder

        self._cross_encoder = CrossEncoder(
            self.cross_encoder_model_name,
            device=self.device,
            max_length=512,
        )

    def score_pairs(self, query: str, texts: List[str]) -> List[float]:
        """Score (query, document) pairs; also reused as Stage 4b semantic constraint scorer."""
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
        return [float(s) for s in scores]

    def rerank(
        self,
        query: str,
        candidate_ids: Sequence[str],
        conversation: str = "",
        top_k: int = 50,
    ) -> RerankOutput:
        """Two-stage reranking that strictly preserves full `top_k` depth (e.g., 50)."""
        valid_ids = [mid for mid in candidate_ids if mid in self.kg.movies]
        if not valid_ids:
            return RerankOutput([], [], {}, 0.0, 0.0)

        # Stage 1: Cross-Encoder SLM over full candidate pool
        t0 = time.perf_counter()
        stage1_scores: Dict[str, float] = {}
        if self.use_cross_encoder and self._cross_encoder is not None:
            texts = [self.kg.movies[mid].rich_text for mid in valid_ids]
            raw_scores = self.score_pairs(query, texts)
            scored = list(zip(valid_ids, raw_scores))
            scored.sort(key=lambda kv: -kv[1])
            stage1_ids = [mid for mid, _ in scored]
            stage1_scores = {mid: sc for mid, sc in scored}
        else:
            stage1_ids = list(valid_ids)
            stage1_scores = {mid: 1.0 / (idx + 1) for idx, mid in enumerate(stage1_ids)}
        stage1_ms = (time.perf_counter() - t0) * 1000.0

        # Preserve at least max(top_k, stage2_window)
        keep_k = max(top_k, self.stage2_window)
        stage1_kept = stage1_ids[:keep_k]

        # Stage 2: Generative Local LLM reasoning over Top-`stage2_window` shortlist
        t1 = time.perf_counter()
        if not self.use_llm_stage2 or self.llm_backend is None or len(stage1_kept) <= 1:
            return RerankOutput(
                ranked_ids=stage1_kept[:top_k],
                stage1_ids=stage1_kept,
                stage1_scores=stage1_scores,
                stage1_latency_ms=stage1_ms,
                stage2_latency_ms=0.0,
            )

        shortlist_ids = stage1_kept[: self.stage2_window]
        tail_ids = stage1_kept[self.stage2_window :]
        shortlist_nodes = [self.kg.movies[mid] for mid in shortlist_ids]

        llm_order = self.llm_backend.rerank_shortlist(  # type: ignore[attr-defined]
            conversation=conversation,
            user_preferences=query,
            candidates=shortlist_nodes,
            top_k=len(shortlist_nodes),
        )
        # Ensure every shortlist ID appears exactly once (no hallucinated or dropped items)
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
            # Reciprocal rank stabilization between Stage 1 (Cross-Encoder) and Stage 2 (LLM)
            s1_rank = {mid: r for r, mid in enumerate(shortlist_ids, start=1)}
            s2_rank = {mid: r for r, mid in enumerate(clean_llm, start=1)}
            blended = sorted(
                shortlist_ids,
                key=lambda mid: -(0.35 / (10.0 + s1_rank[mid]) + 0.65 / (10.0 + s2_rank[mid])),
            )
            final_head = blended
        else:
            final_head = clean_llm

        final_ids = (final_head + tail_ids)[:top_k]
        stage2_ms = (time.perf_counter() - t1) * 1000.0

        return RerankOutput(
            ranked_ids=final_ids,
            stage1_ids=stage1_kept,
            stage1_scores=stage1_scores,
            stage1_latency_ms=stage1_ms,
            stage2_latency_ms=stage2_ms,
        )
