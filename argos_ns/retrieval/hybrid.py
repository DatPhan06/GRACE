"""Unified Hybrid Retriever fusing Semantic, Structured-KG, and Collaborative streams
via QPP-Calibrated Dynamic WRRF without artificial top-20 candidate truncation.
"""

from __future__ import annotations

import math
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from argos_ns.constraints.models import ConstraintSet, PriorityTier, SymbolicConstraint, SymbolicOp
from argos_ns.constraints.verifier import evaluate_symbolic_constraint
from argos_ns.kg.engine import KnowledgeGraphEngine
from argos_ns.retrieval.collaborative import CollaborativeRetriever
from argos_ns.retrieval.qpp_router import (
    QPPRouter,
    STREAMS,
    StreamSignals,
    compute_stream_signals,
)
from argos_ns.retrieval.semantic import SemanticRetriever


@dataclass
class HybridRetrievalOutput:
    """Full traceable retrieval artifact including per-stream lists, QPP signals, and weights."""

    fused_ids: List[str]
    fused_scores: Dict[str, float]
    stream_lists: Dict[str, List[Tuple[str, float]]]
    signals: Dict[str, StreamSignals]
    weights: Dict[str, float]
    latency_ms: float = 0.0
    trace: List[str] = field(default_factory=list)
    exemplars: List[Tuple[str, str]] = field(default_factory=list)
    candidate_signals: Dict[str, str] = field(default_factory=dict)


class HybridRetriever:
    """Three-stream hybrid retriever with full pool preservation (default pool_size=200)."""

    def __init__(
        self,
        kg: KnowledgeGraphEngine,
        semantic: SemanticRetriever,
        collaborative: CollaborativeRetriever,
        router: Optional[QPPRouter] = None,
        rrf_k: int = 60,
        n_per_stream: int = 100,
        pool_size: int = 200,
    ) -> None:
        self.kg = kg
        self.semantic = semantic
        self.collaborative = collaborative
        self.router = router or QPPRouter(mode="qpp_zeroshot")
        self.rrf_k = rrf_k
        self.n_per_stream = n_per_stream
        self.pool_size = pool_size

    def _retrieve_structured_kg(
        self,
        symbolic_constraints: Sequence[SymbolicConstraint],
        top_k: int,
    ) -> Tuple[List[Tuple[str, float]], int]:
        """Structured KG stream: evaluates ALL active symbolic constraints (not only genres!)
        and scores candidates by weighted constraint satisfaction + quality prior.
        Returns (top_k_ranked, exact_conjunction_count) for KG selectivity QPP.
        """
        active = [c for c in symbolic_constraints if c.op != SymbolicOp.DROP]
        if not active:
            return [], 0

        per_c_sets = [(c, evaluate_symbolic_constraint(self.kg, c)) for c in active]
        # Candidate universe = union of positive constraints (or all_ids if only NOT_IN constraints)
        pos_sets = [s for c, s in per_c_sets if c.op != SymbolicOp.NOT_IN]
        exact_cnt = 0
        if pos_sets:
            exact = set(pos_sets[0])
            for s in pos_sets[1:]:
                exact.intersection_update(s)
            for c, s in per_c_sets:
                if c.op == SymbolicOp.NOT_IN:
                    exact.intersection_update(s)
            exact_cnt = len(exact)
            universe = exact if len(exact) >= top_k else set().union(*pos_sets)
        else:
            universe = set(self.kg.all_ids)

        # Apply NOT_IN exclusions strictly
        for c, s in per_c_sets:
            if c.op == SymbolicOp.NOT_IN:
                universe.intersection_update(s)
        if not pos_sets:
            exact_cnt = len(universe)

        if not universe:
            return [], 0

        tier_mult = {
            PriorityTier.CORE: 3.0,
            PriorityTier.SOFT: 1.5,
            PriorityTier.OPTIONAL: 0.75,
        }
        max_weight = sum(tier_mult[c.priority] for c, _ in per_c_sets)

        scored: List[Tuple[str, float]] = []
        for mid in universe:
            node = self.kg.movies[mid]
            sat_w = 0.0
            core_miss = False
            for c, s in per_c_sets:
                if mid in s:
                    sat_w += tier_mult[c.priority]
                elif c.priority == PriorityTier.CORE:
                    core_miss = True
            if core_miss:
                continue
            sat_ratio = sat_w / max(max_weight, 1e-6)
            # Tie-breaker among equally compliant KG items: IMDb quality + popularity + recency
            rating_norm = (node.imdb_rating or 6.0) / 10.0
            pop_norm = min(1.0, math.log1p(node.imdb_votes) / 14.0)
            y_span = max(self.kg.max_year - self.kg.min_year, 1)
            rec_norm = ((node.year - self.kg.min_year) / y_span) if node.year is not None else 0.5
            score = sat_ratio + 0.08 * rating_norm + 0.08 * pop_norm + 0.04 * rec_norm
            scored.append((mid, float(score)))

        scored.sort(key=lambda kv: -kv[1])
        return scored[:top_k], exact_cnt

    def _ground_parametric_candidates(
        self,
        parametric_candidates: Sequence[str],
        exclude_ids: set,
    ) -> List[Tuple[str, float]]:
        """Ground LLM parametric candidate titles strictly onto KG movie IDs (0.0% OOC)."""
        grounded: List[Tuple[str, float]] = []
        seen: set = set()
        for rank, raw_title in enumerate(parametric_candidates, start=1):
            mids = self.kg.resolve_title(str(raw_title))
            if not mids:
                continue
            mid = mids[0]
            if mid in seen or mid in exclude_ids:
                continue
            seen.add(mid)
            grounded.append((mid, float(1.0 / (10.0 + rank))))
        return grounded

    def retrieve(
        self,
        semantic_queries: Sequence[str],
        constraints: ConstraintSet,
        liked_movies: Sequence[str],
        llm_weights: Optional[Dict[str, float]] = None,
        exclude_ids: Optional[Sequence[str]] = None,
        seen_ids: Optional[Sequence[str]] = None,
        dialog_text: str = "",
        use_multi_query: bool = True,
        enable_semantic: bool = True,
        enable_collab: bool = True,
        enable_dialogue_knn: bool = True,
        enable_sb_projector: bool = True,
        parametric_candidates: Sequence[str] = (),
        enable_parametric: bool = True,
        pool_size: Optional[int] = None,
    ) -> HybridRetrievalOutput:
        t0 = time.perf_counter()
        n_stream = self.n_per_stream
        out_pool = pool_size if pool_size is not None else self.pool_size
        excl = set(exclude_ids or ())
        seen_set = set(seen_ids or ())

        # 1. Semantic stream (Multi-query + immediate last-turn anchor, or disabled for col_only)
        eff_queries: List[str] = []
        if enable_semantic:
            eff_queries = list(semantic_queries) if use_multi_query else list(semantic_queries[:1])
            if use_multi_query and dialog_text:
                lines = [ln.strip() for ln in dialog_text.splitlines() if ln.strip()]
                if lines:
                    last_focus = " ".join(lines[-2:])[-320:]
                    if last_focus and last_focus not in eff_queries:
                        eff_queries.append(last_focus)
            sem_list = self.semantic.retrieve(eff_queries, top_k=n_stream) if eff_queries else []
        else:
            sem_list = []

        # 2. Structured KG stream (evaluates all active symbolic constraints)
        active_sym = constraints.active_symbolic()
        con_list, con_exact_cnt = self._retrieve_structured_kg(active_sym, top_k=n_stream)

        # 3. Collaborative stream (3-Seed MV-SBNet + Dialogue-kNN + EASE^R/DirRidge + KG 2-hop)
        if enable_collab and (liked_movies or ((enable_dialogue_knn or enable_sb_projector) and dialog_text)):
            col_list, exemplars = self.collaborative.retrieve_with_exemplars(
                liked_movies,
                top_k=n_stream,
                exclude_seeds=False,
                dialog_text=dialog_text,
                exclude_ids=list(excl),
                enable_dialogue_knn=enable_dialogue_knn,
                enable_sb_projector=enable_sb_projector,
            )
        else:
            col_list, exemplars = [], []

        # 4. KG-Grounded Parametric World-Knowledge stream (zero extra LLM calls, 0% OOC)
        par_list = (
            self._ground_parametric_candidates(parametric_candidates, excl)
            if enable_parametric and parametric_candidates
            else []
        )

        # Filter explicitly excluded IDs (e.g., rejected/disliked movies)
        if excl:
            sem_list = [(m, s) for m, s in sem_list if m not in excl]
            con_list = [(m, s) for m, s in con_list if m not in excl]
            col_list = [(m, s) for m, s in col_list if m not in excl]

        stream_lists = {"sem": sem_list, "con": con_list, "col": col_list, "par": par_list}

        # Compute scale-invariant unsupervised QPP signals per stream
        catalog_sz = len(self.kg.movies)
        signals: Dict[str, StreamSignals] = {
            s: compute_stream_signals(
                s,
                stream_lists[s],
                target_k=50,
                catalog_size=catalog_sz,
                exact_match_count=(con_exact_cnt if s == "con" else None),
            )
            for s in STREAMS
        }

        weights = self.router.predict_weights(
            signals=signals,
            num_symbolic_constraints=len(active_sym),
            num_seed_movies=max(len(liked_movies), 1 if (enable_dialogue_knn and col_list) else 0),
            num_semantic_queries=len(eff_queries),
            num_parametric=len(par_list),
            llm_weights=llm_weights,
        )

        # Weighted Reciprocal Rank Fusion (WRRF)
        wrrf_scores: Dict[str, float] = defaultdict(float)
        for s in STREAMS:
            w = weights[s]
            if w <= 1e-9:
                continue
            rk = 25 if s in ("par", "col") else self.rrf_k
            for rank, (mid, _) in enumerate(stream_lists[s], start=1):
                wrrf_scores[mid] += w / (rk + rank)

        # Softly discount already-mentioned movies (0.45x) rather than hard-banning them:
        # promotes unseen movies to top ranks while preserving Recall@10/50 when the
        # dialogue genuinely follows up on a previously discussed title!
        for mid in list(wrrf_scores.keys()):
            if mid in seen_set:
                wrrf_scores[mid] *= 0.45

        ranked_ids = sorted(
            wrrf_scores.keys(),
            key=lambda mid: (
                -wrrf_scores[mid],
                -(self.kg.movies[mid].imdb_rating or 0.0),
                -self.kg.movies[mid].imdb_votes,
            ),
        )[:out_pool]

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        trace = [
            (
                f"HybridRetriever({self.router.mode}): "
                f"w=(sem={weights['sem']:.2f}, con={weights['con']:.2f}, col={weights['col']:.2f}, par={weights['par']:.2f}) | "
                f"counts=(sem={len(sem_list)}, con={len(con_list)}, col={len(col_list)}, par={len(par_list)}) -> "
                f"pool={len(ranked_ids)} ({elapsed_ms:.1f}ms)"
            )
        ]

        # Build compact per-candidate provenance tags for Signal-Aware Stage-2 Reranking
        stream_rank_maps = {
            s: {mid: r for r, (mid, _) in enumerate(stream_lists[s], start=1)}
            for s in STREAMS
        }
        cand_signals: Dict[str, str] = {}
        label_map = (("col", "CF"), ("par", "Par"), ("sem", "Sem"), ("con", "KG"))
        for mid in ranked_ids:
            tags = []
            for sk, lbl in label_map:
                rk_v = stream_rank_maps[sk].get(mid)
                if rk_v is not None and rk_v <= 40:
                    tags.append(f"{lbl}#{rk_v}")
            if tags:
                cand_signals[mid] = ",".join(tags)

        return HybridRetrievalOutput(
            fused_ids=ranked_ids,
            fused_scores={mid: float(wrrf_scores[mid]) for mid in ranked_ids},
            stream_lists=stream_lists,
            signals=signals,
            weights=weights,
            latency_ms=elapsed_ms,
            trace=trace,
            exemplars=exemplars,
            candidate_signals=cand_signals,
        )
