"""Unified Conversational Recommendation Pipeline supporting ARGOS-NS and all
controlled baselines/ablations under identical KG, retrieval, and logging protocols.

Also implements typed Multi-Turn Session State Management (accumulation, overwrite,
and exclusion reversal) for direct multi-turn comparison against MACS (2026).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from argos_ns.constraints.models import (
    ConstraintSet,
    PriorityTier,
    RelaxationResult,
    SymbolicConstraint,
    SymbolicField,
    SymbolicOp,
    VerificationReport,
)
from argos_ns.constraints.relaxation import (
    ExactKGRelaxationEngine,
    StaticSequentialRelaxationEngine,
)
from argos_ns.constraints.verifier import (
    NeuroSymbolicVerifier,
    PureLLMCriticBaseline,
    evaluate_constraint_conjunction,
)
from argos_ns.kg.engine import KnowledgeGraphEngine
from argos_ns.llm.backend import ProfileOutput
from argos_ns.reranking.decoupled import DecoupledReranker
from argos_ns.retrieval.hybrid import HybridRetrievalOutput, HybridRetriever
from argos_ns.retrieval.qpp_router import QPPRouter


@dataclass
class PipelineConfig:
    """Declarative ablation/baseline switchboard (every run logs this exact config)."""

    name: str = "argos_ns"
    router_mode: str = "qpp_zeroshot"       # fixed | llm | qpp_zeroshot | qpp_calibrated
    use_multi_query: bool = True
    enable_collab: bool = True
    verifier_mode: str = "neuro_symbolic"   # none | pure_llm | symbolic_only | neuro_symbolic
    relaxation_mode: str = "exact_bnb"      # none | pure_llm | static_macs | exact_bnb
    reranker_mode: str = "decoupled"        # none | stage1_only | llm_only | decoupled
    min_valid_tau: int = 3
    n_per_stream: int = 100
    pool_size: int = 200
    top_k: int = 50
    matched_compute_n: int = 1              # >1 enables Best-of-N self-consistency baseline

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "router_mode": self.router_mode,
            "use_multi_query": self.use_multi_query,
            "enable_collab": self.enable_collab,
            "verifier_mode": self.verifier_mode,
            "relaxation_mode": self.relaxation_mode,
            "reranker_mode": self.reranker_mode,
            "min_valid_tau": self.min_valid_tau,
            "n_per_stream": self.n_per_stream,
            "pool_size": self.pool_size,
            "top_k": self.top_k,
            "matched_compute_n": self.matched_compute_n,
        }


# Preset configurations for main comparison & ablation tables
PRESET_CONFIGS: Dict[str, PipelineConfig] = {
    "argos_ns": PipelineConfig(
        name="argos_ns",
        router_mode="qpp_zeroshot",
        use_multi_query=True,
        enable_collab=True,
        verifier_mode="neuro_symbolic",
        relaxation_mode="exact_bnb",
        reranker_mode="decoupled",
    ),
    "argos_ns_calibrated": PipelineConfig(
        name="argos_ns_calibrated",
        router_mode="qpp_calibrated",
        use_multi_query=True,
        enable_collab=True,
        verifier_mode="neuro_symbolic",
        relaxation_mode="exact_bnb",
        reranker_mode="decoupled",
    ),
    "grace_local": PipelineConfig(
        name="grace_local",
        router_mode="fixed",
        use_multi_query=False,
        enable_collab=True,
        verifier_mode="none",
        relaxation_mode="none",
        reranker_mode="llm_only",
    ),
    "grace_matched_compute": PipelineConfig(
        name="grace_matched_compute",
        router_mode="fixed",
        use_multi_query=False,
        enable_collab=True,
        verifier_mode="none",
        relaxation_mode="none",
        reranker_mode="llm_only",
        matched_compute_n=3,
    ),
    "argos_v1": PipelineConfig(
        name="argos_v1",
        router_mode="llm",
        use_multi_query=True,
        enable_collab=True,
        verifier_mode="pure_llm",
        relaxation_mode="pure_llm",
        reranker_mode="decoupled",
    ),
    "macs_style": PipelineConfig(
        name="macs_style",
        router_mode="fixed",
        use_multi_query=False,
        enable_collab=True,
        verifier_mode="symbolic_only",
        relaxation_mode="static_macs",
        reranker_mode="decoupled",
    ),
    # Leave-one-out Ablations
    "ablation_no_multiquery": PipelineConfig(
        name="ablation_no_multiquery",
        use_multi_query=False,
    ),
    "ablation_fixed_wrrf": PipelineConfig(
        name="ablation_fixed_wrrf",
        router_mode="fixed",
    ),
    "ablation_llm_weights": PipelineConfig(
        name="ablation_llm_weights",
        router_mode="llm",
    ),
    "ablation_no_collab": PipelineConfig(
        name="ablation_no_collab",
        enable_collab=False,
    ),
    "ablation_no_verifier": PipelineConfig(
        name="ablation_no_verifier",
        verifier_mode="none",
        relaxation_mode="none",
    ),
    "ablation_stage1_only": PipelineConfig(
        name="ablation_stage1_only",
        reranker_mode="stage1_only",
    ),
}


@dataclass
class SessionConstraintState:
    """Session-persistent typed constraint state for multi-turn CRS evaluation.

    Supports three fundamental slot operations (directly comparable to MACS 2026):
      1. Accumulation: new symbolic constraints persist across turns.
      2. Value Overwrite: updated scalar bounds (year, imdb_rating, runtime, mpaa)
         replace prior bounds on the same field.
      3. Exclusion Reversal: explicitly lifting a previous exclusion (or introducing
         a positive preference for a previously excluded value) removes the prior NOT_IN.
    """

    symbolic: List[SymbolicConstraint] = field(default_factory=list)
    semantic: List[Any] = field(default_factory=list)
    liked_movies: List[str] = field(default_factory=list)
    disliked_movies: List[str] = field(default_factory=list)

    def update(
        self,
        new_constraints: ConstraintSet,
        new_liked: Sequence[str] = (),
        new_disliked: Sequence[str] = (),
        lifted_exclusions: Sequence[Tuple[SymbolicField, str]] = (),
    ) -> ConstraintSet:
        # 1. Process explicit exclusion reversals first
        if lifted_exclusions:
            lift_set = {(f, str(v).lower()) for f, v in lifted_exclusions}
            updated_sym: List[SymbolicConstraint] = []
            for c in self.symbolic:
                if c.op == SymbolicOp.NOT_IN:
                    vals = c.value if isinstance(c.value, (list, tuple)) else (c.value,)
                    remaining = tuple(v for v in vals if (c.field, str(v).lower()) not in lift_set)
                    if remaining:
                        updated_sym.append(SymbolicConstraint(c.field, c.op, remaining, c.priority, c.description))
                else:
                    updated_sym.append(c)
            self.symbolic = updated_sym

        # 2. Apply new symbolic constraints (overwrite scalar bounds; reverse conflicting NOT_IN)
        scalar_fields = {SymbolicField.YEAR, SymbolicField.IMDB_RATING, SymbolicField.RUNTIME, SymbolicField.MPAA}
        for nc in new_constraints.symbolic:
            if nc.op == SymbolicOp.DROP:
                continue
            if nc.field in scalar_fields:
                # Overwrite existing scalar constraint on same field
                self.symbolic = [c for c in self.symbolic if c.field != nc.field]
                self.symbolic.append(nc)
            elif nc.op in (SymbolicOp.IN, SymbolicOp.ALL, SymbolicOp.EQ):
                # Positive statement reverses any prior exclusion on those exact values
                new_vals = {
                    str(v).lower()
                    for v in (nc.value if isinstance(nc.value, (list, tuple)) else (nc.value,))
                }
                cleaned: List[SymbolicConstraint] = []
                for c in self.symbolic:
                    if c.field == nc.field and c.op == SymbolicOp.NOT_IN:
                        old_vals = c.value if isinstance(c.value, (list, tuple)) else (c.value,)
                        rem = tuple(v for v in old_vals if str(v).lower() not in new_vals)
                        if rem:
                            cleaned.append(SymbolicConstraint(c.field, c.op, rem, c.priority, c.description))
                    elif c.normalized_tuple() != nc.normalized_tuple():
                        cleaned.append(c)
                cleaned.append(nc)
                self.symbolic = cleaned
            else:
                # NOT_IN / HOP2_COLLAB: append if not duplicate
                if all(c.normalized_tuple() != nc.normalized_tuple() for c in self.symbolic):
                    self.symbolic.append(nc)

        # 3. Accumulate semantic constraints & liked/disliked movies
        seen_sem = {(s.predicate.lower(), s.negated) for s in self.semantic}
        for sc in new_constraints.semantic:
            key = (sc.predicate.lower(), sc.negated)
            if key not in seen_sem:
                self.semantic.append(sc)
                seen_sem.add(key)

        for m in new_liked:
            if m not in self.liked_movies:
                self.liked_movies.append(m)
        for m in new_disliked:
            if m not in self.disliked_movies:
                self.disliked_movies.append(m)

        return ConstraintSet(symbolic=list(self.symbolic), semantic=list(self.semantic))


@dataclass
class PipelineRunResult:
    """Complete auditable trace of a single recommendation turn."""

    config_name: str
    ranked_ids: List[str]
    ranked_titles: List[str]
    candidate_pool_ids: List[str]
    profile: ProfileOutput
    retrieval_weights: Dict[str, float]
    stream_counts: Dict[str, int]
    verification: Optional[VerificationReport] = None
    relaxation: Optional[RelaxationResult] = None
    effective_constraints: Optional[ConstraintSet] = None
    relaxation_triggered: bool = False
    total_latency_ms: float = 0.0
    stage_latencies_ms: Dict[str, float] = field(default_factory=dict)
    llm_usage: Dict[str, Any] = field(default_factory=dict)
    trace: List[str] = field(default_factory=list)


class ARGOSNSPipeline:
    """Executable pipeline running ARGOS-NS or any controlled baseline/ablation."""

    def __init__(
        self,
        kg: KnowledgeGraphEngine,
        retriever: HybridRetriever,
        reranker: DecoupledReranker,
        llm_backend: Any,
        config: PipelineConfig,
    ) -> None:
        self.kg = kg
        self.retriever = retriever
        self.reranker = reranker
        self.llm = llm_backend
        self.config = config

        # Configure router mode dynamically without mutating calibrated weights
        self.retriever.router.mode = config.router_mode
        self.retriever.n_per_stream = config.n_per_stream
        self.retriever.pool_size = config.pool_size

        # Verifier selection
        sem_scorer = reranker.score_pairs if (config.verifier_mode == "neuro_symbolic" and reranker.use_cross_encoder) else None
        self.ns_verifier = NeuroSymbolicVerifier(
            kg=kg,
            min_valid_threshold=config.min_valid_tau,
            semantic_scorer=sem_scorer,
        )
        self.llm_critic = PureLLMCriticBaseline(
            kg=kg,
            llm_backend=llm_backend,
            min_valid_threshold=config.min_valid_tau,
        )

        # Relaxation solver selection
        self.exact_relaxer = ExactKGRelaxationEngine(kg=kg, min_candidates_tau=config.min_valid_tau)
        self.static_relaxer = StaticSequentialRelaxationEngine(kg=kg, min_candidates_tau=config.min_valid_tau)

    def run_turn(
        self,
        conversation: str,
        explicit_liked_movies: Optional[Sequence[str]] = None,
        explicit_constraints: Optional[ConstraintSet] = None,
        precomputed_profile: Optional[ProfileOutput] = None,
        exclude_ids: Optional[Sequence[str]] = None,
        top_k: Optional[int] = None,
    ) -> PipelineRunResult:
        """Execute a full recommendation turn and record exact per-stage timings & usage."""
        t_start = time.perf_counter()
        k_out = top_k if top_k is not None else self.config.top_k
        usage_before = (
            self.llm.usage.calls,
            self.llm.usage.prompt_tokens,
            self.llm.usage.completion_tokens,
            self.llm.usage.total_latency_ms,
        )
        stage_ms: Dict[str, float] = {}
        trace: List[str] = []

        # ------------------------------------------------------------------
        # Stage 1: Intent & Constraint Decomposition (Profiler)
        # ------------------------------------------------------------------
        t0 = time.perf_counter()
        if precomputed_profile is not None:
            profile = precomputed_profile
        else:
            profile = self.llm.profile_conversation(
                conversation=conversation,
                available_genres=sorted(self.kg.by_genre.keys()),
            )
        stage_ms["profiler"] = (time.perf_counter() - t0) * 1000.0

        # Merge explicit ground-truth/session constraints if supplied (for controlled CRS-HardConst eval)
        active_constraints = explicit_constraints if explicit_constraints is not None else profile.constraints
        liked_movies = list(profile.liked_movies)
        if explicit_liked_movies:
            for lm in explicit_liked_movies:
                if lm not in liked_movies:
                    liked_movies.append(lm)

        # Resolve disliked movies to exclusion IDs
        excl_ids: Set[str] = set(exclude_ids or ())
        for dm in profile.disliked_movies:
            excl_ids.update(self.kg.resolve_title(dm))

        # ------------------------------------------------------------------
        # Stage 2 & 3: Parallel Multi-Stream Hybrid Retrieval + Dynamic WRRF
        # ------------------------------------------------------------------
        ret_out: HybridRetrievalOutput = self.retriever.retrieve(
            semantic_queries=profile.semantic_queries or [profile.user_preferences],
            constraints=active_constraints,
            liked_movies=liked_movies,
            llm_weights=profile.llm_weights,
            exclude_ids=list(excl_ids),
            use_multi_query=self.config.use_multi_query,
            enable_collab=self.config.enable_collab,
            pool_size=self.config.pool_size,
        )
        stage_ms["retrieval"] = ret_out.latency_ms
        trace.extend(ret_out.trace)
        candidate_ids = list(ret_out.fused_ids)

        # ------------------------------------------------------------------
        # Stage 4: Constraint Verification (Neuro-Symbolic vs Pure-LLM vs None)
        # ------------------------------------------------------------------
        ver_report: Optional[VerificationReport] = None
        relax_result: Optional[RelaxationResult] = None
        effective_constraints = active_constraints
        relaxation_triggered = False

        t_ver = time.perf_counter()
        if self.config.verifier_mode in ("neuro_symbolic", "symbolic_only"):
            ver_c = (
                active_constraints
                if self.config.verifier_mode == "neuro_symbolic"
                else ConstraintSet(symbolic=list(active_constraints.symbolic))
            )
            ver_report = self.ns_verifier.verify(candidate_ids, ver_c)
            verified_ids = list(ver_report.approved_ids)

            # Important: if retrieval pool missed valid KG items that DO exist in the full KG,
            # pull exact KG matches BEFORE triggering relaxation (avoids false-positive relaxation!)
            if ver_report.requires_relaxation and active_constraints.active_symbolic():
                exact_kg_matches = evaluate_constraint_conjunction(self.kg, active_constraints.active_symbolic())
                exact_kg_matches = exact_kg_matches - excl_ids
                if len(exact_kg_matches) >= self.config.min_valid_tau:
                    # Augment verified pool with exact KG matches ranked by IMDb rating + votes
                    extras = sorted(
                        exact_kg_matches - set(verified_ids),
                        key=lambda mid: (
                            -(self.kg.movies[mid].imdb_rating or 0.0),
                            -self.kg.movies[mid].imdb_votes,
                        ),
                    )
                    verified_ids.extend(extras[: self.config.pool_size - len(verified_ids)])
                    ver_report.approved_ids = verified_ids
                    ver_report.symbolic_pass_count = len(verified_ids)
                    ver_report.requires_relaxation = len(verified_ids) < self.config.min_valid_tau
                    trace.append(f"SymbolicAugment: rescued {len(extras)} exact KG matches before relaxation.")

        elif self.config.verifier_mode == "pure_llm":
            ver_report = self.llm_critic.verify(
                candidate_ids=candidate_ids,
                constraints=active_constraints,
                user_preferences=profile.user_preferences,
            )
            verified_ids = list(ver_report.approved_ids)
        else:
            verified_ids = list(candidate_ids)

        stage_ms["verification"] = (time.perf_counter() - t_ver) * 1000.0

        # ------------------------------------------------------------------
        # Stage 5: Minimum-Cost KG Relaxation (only when genuinely over-constrained)
        # ------------------------------------------------------------------
        t_rel = time.perf_counter()
        if ver_report is not None and ver_report.requires_relaxation and self.config.relaxation_mode != "none":
            relaxation_triggered = True
            if self.config.relaxation_mode == "exact_bnb":
                relax_result = self.exact_relaxer.relax(
                    active_constraints.active_symbolic(),
                    tau=self.config.min_valid_tau,
                )
            elif self.config.relaxation_mode == "static_macs":
                relax_result = self.static_relaxer.relax(
                    active_constraints.active_symbolic(),
                    tau=self.config.min_valid_tau,
                )
            elif self.config.relaxation_mode == "pure_llm":
                t_lr = time.perf_counter()
                new_sym, new_q = self.llm.llm_relax_constraints(
                    constraints=active_constraints,
                    semantic_queries=profile.semantic_queries,
                    critic_reasoning="Fewer than 3 candidates satisfied all constraints.",
                )
                matched = evaluate_constraint_conjunction(self.kg, new_sym) - excl_ids
                # Check if LLM accidentally violated a CORE constraint!
                core_ok = True
                orig_cores = [c for c in active_constraints.symbolic if c.priority == PriorityTier.CORE]
                if orig_cores:
                    core_sat = evaluate_constraint_conjunction(self.kg, orig_cores)
                    core_ok = bool(matched.issubset(core_sat))
                relax_result = RelaxationResult(
                    status="relaxed_optimal" if len(matched) >= self.config.min_valid_tau else "budget_exhausted",
                    original_constraints=list(active_constraints.symbolic),
                    relaxed_constraints=new_sym,
                    matched_ids=matched,
                    total_cost=float("nan"),
                    latency_ms=(time.perf_counter() - t_lr) * 1000.0,
                    core_preserved=core_ok,
                )
                profile.semantic_queries = new_q

            if relax_result is not None:
                trace.append(f"Relaxation({self.config.relaxation_mode}): {relax_result.diff_summary()}")
                effective_constraints = ConstraintSet(
                    symbolic=list(relax_result.relaxed_constraints),
                    semantic=list(active_constraints.semantic),
                )
                if relax_result.status == "infeasible_core":
                    # Theorem 2: Return ONLY strictly core-valid items (even if < tau), NEVER violate core!
                    verified_ids = sorted(
                        relax_result.matched_ids - excl_ids,
                        key=lambda mid: (
                            -(self.kg.movies[mid].imdb_rating or 0.0),
                            -self.kg.movies[mid].imdb_votes,
                        ),
                    )[: self.config.pool_size]
                else:
                    # Fast post-relaxation ranking: intersect relaxed feasible KG set with
                    # already-computed semantic/collab scores (zero redundant semantic re-scan!)
                    allowed = relax_result.matched_ids - excl_ids
                    sem_ranks = {mid: r for r, (mid, _) in enumerate(ret_out.stream_lists.get("sem", ()), start=1)}
                    col_ranks = {mid: r for r, (mid, _) in enumerate(ret_out.stream_lists.get("col", ()), start=1)}
                    rrf_k = self.retriever.rrf_k
                    w_sem = ret_out.weights.get("sem", 0.4)
                    w_col = ret_out.weights.get("col", 0.3)

                    def _relaxed_rank_key(mid: str) -> Tuple[float, float, int]:
                        node = self.kg.movies[mid]
                        s_rrf = (w_sem / (rrf_k + sem_ranks[mid])) if mid in sem_ranks else 0.0
                        c_rrf = (w_col / (rrf_k + col_ranks[mid])) if mid in col_ranks else 0.0
                        return (s_rrf + c_rrf, node.imdb_rating or 0.0, node.imdb_votes)

                    verified_ids = sorted(allowed, key=_relaxed_rank_key, reverse=True)[: self.config.pool_size]

        stage_ms["relaxation"] = (time.perf_counter() - t_rel) * 1000.0

        # Graceful fallback ONLY when verifier_mode is not enforcing provable core infeasibility
        if not verified_ids and (relax_result is None or relax_result.status != "infeasible_core"):
            verified_ids = list(candidate_ids)

        # ------------------------------------------------------------------
        # Stage 6: Two-Stage Decoupled Reranking (preserving full top_k depth!)
        # ------------------------------------------------------------------
        t_rr = time.perf_counter()
        if self.config.reranker_mode == "none" or not verified_ids:
            final_ids = verified_ids[:k_out]
        elif self.config.reranker_mode == "stage1_only":
            prev_s2 = self.reranker.use_llm_stage2
            self.reranker.use_llm_stage2 = False
            rr_out = self.reranker.rerank(profile.user_preferences, verified_ids, conversation, top_k=k_out)
            self.reranker.use_llm_stage2 = prev_s2
            final_ids = rr_out.ranked_ids
        elif self.config.reranker_mode == "llm_only":
            prev_ce = self.reranker.use_cross_encoder
            prev_s2 = self.reranker.use_llm_stage2
            self.reranker.use_cross_encoder = False
            self.reranker.use_llm_stage2 = True
            if self.config.matched_compute_n > 1:
                # Matched-Compute Best-of-N / Self-Consistency rank aggregation
                vote_scores: Dict[str, float] = {}
                for run_i in range(self.config.matched_compute_n):
                    # Perturb seed/temperature slightly across samples
                    orig_temp = getattr(self.llm, "temperature", 0.0)
                    orig_seed = getattr(self.llm, "seed", 42)
                    if hasattr(self.llm, "temperature"):
                        self.llm.temperature = 0.0 if run_i == 0 else 0.3
                        self.llm.seed = orig_seed + run_i
                    rr_i = self.reranker.rerank(profile.user_preferences, verified_ids, conversation, top_k=k_out)
                    if hasattr(self.llm, "temperature"):
                        self.llm.temperature = orig_temp
                        self.llm.seed = orig_seed
                    for r_pos, mid in enumerate(rr_i.ranked_ids, start=1):
                        vote_scores[mid] = vote_scores.get(mid, 0.0) + 1.0 / (10.0 + r_pos)
                final_ids = sorted(vote_scores.keys(), key=lambda m: -vote_scores[m])[:k_out]
            else:
                rr_out = self.reranker.rerank(profile.user_preferences, verified_ids, conversation, top_k=k_out)
                final_ids = rr_out.ranked_ids
            self.reranker.use_cross_encoder = prev_ce
            self.reranker.use_llm_stage2 = prev_s2
        else:
            rr_out = self.reranker.rerank(profile.user_preferences, verified_ids, conversation, top_k=k_out)
            final_ids = rr_out.ranked_ids
        stage_ms["reranking"] = (time.perf_counter() - t_rr) * 1000.0

        total_ms = (time.perf_counter() - t_start) * 1000.0
        usage_delta = {
            "llm_calls": self.llm.usage.calls - usage_before[0],
            "prompt_tokens": self.llm.usage.prompt_tokens - usage_before[1],
            "completion_tokens": self.llm.usage.completion_tokens - usage_before[2],
            "total_tokens": (self.llm.usage.prompt_tokens - usage_before[1])
            + (self.llm.usage.completion_tokens - usage_before[2]),
            "llm_latency_ms": round(self.llm.usage.total_latency_ms - usage_before[3], 2),
        }

        return PipelineRunResult(
            config_name=self.config.name,
            ranked_ids=final_ids,
            ranked_titles=[self.kg.movies[mid].display_title for mid in final_ids if mid in self.kg.movies],
            candidate_pool_ids=candidate_ids,
            profile=profile,
            retrieval_weights=ret_out.weights,
            stream_counts={k: len(v) for k, v in ret_out.stream_lists.items()},
            verification=ver_report,
            relaxation=relax_result,
            effective_constraints=effective_constraints,
            relaxation_triggered=relaxation_triggered,
            total_latency_ms=total_ms,
            stage_latencies_ms=stage_ms,
            llm_usage=usage_delta,
            trace=trace,
        )
