"""Unified Conversational Recommendation Pipeline supporting ARGOS-NS and all
controlled baselines/ablations under identical KG, retrieval, and logging protocols.

Also implements typed Multi-Turn Session State Management (accumulation, overwrite,
and exclusion reversal) for direct multi-turn comparison against MACS (2026).
"""

from __future__ import annotations

import re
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
    FastDiagLatticeRelaxationEngine,
    GreedyLatticeRelaxationEngine,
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
    router_mode: str = "qpp_zeroshot"       # fixed | llm | static_4stream | static_4stream_nomask | llm_4stream | qpp_zeroshot | qpp_calibrated
    use_multi_query: bool = True
    enable_semantic: bool = True            # False for pure collaborative baseline (col_only)
    skip_llm_profiler: bool = False         # True for zero-LLM-call collaborative baseline (col_only)
    enable_collab: bool = True
    enable_dialogue_knn: bool = True        # Conversation-level train-only Dialogue-kNN CF
    enable_sb_projector: bool = True        # Dual-space Semantic-Behavioral Projector + Closed-Form EASE^R
    enable_parametric: bool = True          # KG-grounded parametric world-knowledge stream
    enable_signal_rerank: bool = True       # Provenance evidence badges + in-context train exemplars
    verifier_mode: str = "neuro_symbolic"   # none | pure_llm | symbolic_only | neuro_symbolic
    tier_gated_verifier: bool = True        # True: hard-verify binding constraints, soft-preserve casual single hints
    relaxation_mode: str = "exact_bnb"      # none | pure_llm | static_macs | greedy_lattice | fastdiag_lattice | exact_bnb
    reranker_mode: str = "generative_refine"  # none | stage1_only | llm_only | decoupled | generative_refine
    min_valid_tau: int = 3
    alpha_opt: float = 0.35
    n_per_stream: int = 150
    pool_size: int = 300
    top_k: int = 50
    matched_compute_n: int = 1              # >1 enables Best-of-N self-consistency baseline

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "router_mode": self.router_mode,
            "use_multi_query": self.use_multi_query,
            "enable_semantic": self.enable_semantic,
            "skip_llm_profiler": self.skip_llm_profiler,
            "enable_collab": self.enable_collab,
            "enable_dialogue_knn": self.enable_dialogue_knn,
            "enable_sb_projector": self.enable_sb_projector,
            "enable_parametric": self.enable_parametric,
            "enable_signal_rerank": self.enable_signal_rerank,
            "verifier_mode": self.verifier_mode,
            "tier_gated_verifier": self.tier_gated_verifier,
            "relaxation_mode": self.relaxation_mode,
            "reranker_mode": self.reranker_mode,
            "min_valid_tau": self.min_valid_tau,
            "alpha_opt": self.alpha_opt,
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
        enable_dialogue_knn=True,
        enable_sb_projector=True,
        enable_parametric=True,
        enable_signal_rerank=True,
        verifier_mode="neuro_symbolic",
        tier_gated_verifier=True,
        relaxation_mode="exact_bnb",
        reranker_mode="generative_refine",
    ),
    "argos_ns_calibrated": PipelineConfig(
        name="argos_ns_calibrated",
        router_mode="qpp_calibrated",
        use_multi_query=True,
        enable_collab=True,
        enable_dialogue_knn=True,
        enable_sb_projector=True,
        enable_parametric=True,
        enable_signal_rerank=True,
        verifier_mode="neuro_symbolic",
        tier_gated_verifier=True,
        relaxation_mode="exact_bnb",
        reranker_mode="generative_refine",
    ),
    "grace_local": PipelineConfig(
        name="grace_local",
        router_mode="fixed",
        use_multi_query=False,
        enable_collab=True,
        enable_dialogue_knn=False,
        enable_sb_projector=False,
        enable_parametric=False,
        enable_signal_rerank=False,
        verifier_mode="none",
        tier_gated_verifier=False,
        relaxation_mode="none",
        reranker_mode="llm_only",
    ),
    "grace_matched_compute": PipelineConfig(
        name="grace_matched_compute",
        router_mode="fixed",
        use_multi_query=False,
        enable_collab=True,
        enable_dialogue_knn=False,
        enable_sb_projector=False,
        enable_parametric=False,
        enable_signal_rerank=False,
        verifier_mode="none",
        tier_gated_verifier=False,
        relaxation_mode="none",
        reranker_mode="llm_only",
        matched_compute_n=3,
    ),
    "argos_v1": PipelineConfig(
        name="argos_v1",
        router_mode="llm",
        use_multi_query=True,
        enable_collab=True,
        enable_dialogue_knn=False,
        enable_sb_projector=False,
        enable_parametric=False,
        enable_signal_rerank=False,
        verifier_mode="pure_llm",
        tier_gated_verifier=False,
        relaxation_mode="pure_llm",
        reranker_mode="decoupled",
    ),
    "macs_style": PipelineConfig(
        name="macs_style",
        router_mode="fixed",
        use_multi_query=False,
        enable_collab=True,
        enable_dialogue_knn=False,
        enable_sb_projector=False,
        enable_parametric=False,
        enable_signal_rerank=False,
        verifier_mode="symbolic_only",
        tier_gated_verifier=False,
        relaxation_mode="static_macs",
        reranker_mode="decoupled",
    ),
    # Leave-one-out Ablations (each modifies exactly ONE component vs argos_ns)
    "ablation_listwise_rerank": PipelineConfig(
        name="ablation_listwise_rerank",
        reranker_mode="decoupled",
    ),
    "ablation_hard_all_verifier": PipelineConfig(
        name="ablation_hard_all_verifier",
        tier_gated_verifier=False,
    ),
    "ablation_no_sb_projector": PipelineConfig(
        name="ablation_no_sb_projector",
        enable_sb_projector=False,
    ),
    "ablation_no_signal_rerank": PipelineConfig(
        name="ablation_no_signal_rerank",
        enable_signal_rerank=False,
    ),
    "ablation_no_dialogue_knn": PipelineConfig(
        name="ablation_no_dialogue_knn",
        enable_dialogue_knn=False,
    ),
    "ablation_no_parametric": PipelineConfig(
        name="ablation_no_parametric",
        enable_parametric=False,
    ),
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
    # ------------------------------------------------------------------
    # Unconfounded Retriever-Matched Baselines & Clean 4-Stream Ablations
    # ------------------------------------------------------------------
    "col_only": PipelineConfig(
        name="col_only",
        router_mode="static_4stream",
        use_multi_query=False,
        enable_semantic=False,
        skip_llm_profiler=True,
        enable_collab=True,
        enable_dialogue_knn=True,
        enable_sb_projector=True,
        enable_parametric=False,
        enable_signal_rerank=False,
        verifier_mode="none",
        tier_gated_verifier=False,
        relaxation_mode="none",
        reranker_mode="none",
    ),
    "static_hybrid_cf": PipelineConfig(
        name="static_hybrid_cf",
        router_mode="static_4stream",
        use_multi_query=True,
        enable_collab=True,
        enable_dialogue_knn=True,
        enable_sb_projector=True,
        enable_parametric=True,
        enable_signal_rerank=False,
        verifier_mode="none",
        tier_gated_verifier=False,
        relaxation_mode="none",
        reranker_mode="llm_only",
    ),
    "best_of_3_cf": PipelineConfig(
        name="best_of_3_cf",
        router_mode="static_4stream",
        use_multi_query=True,
        enable_collab=True,
        enable_dialogue_knn=True,
        enable_sb_projector=True,
        enable_parametric=True,
        enable_signal_rerank=False,
        verifier_mode="none",
        tier_gated_verifier=False,
        relaxation_mode="none",
        reranker_mode="llm_only",
        matched_compute_n=3,
    ),
    "argos_v1_cf": PipelineConfig(
        name="argos_v1_cf",
        router_mode="llm_4stream",
        use_multi_query=True,
        enable_collab=True,
        enable_dialogue_knn=True,
        enable_sb_projector=True,
        enable_parametric=True,
        enable_signal_rerank=False,
        verifier_mode="pure_llm",
        tier_gated_verifier=False,
        relaxation_mode="pure_llm",
        reranker_mode="decoupled",
    ),
    "macs_style_cf": PipelineConfig(
        name="macs_style_cf",
        router_mode="static_4stream",
        use_multi_query=True,
        enable_collab=True,
        enable_dialogue_knn=True,
        enable_sb_projector=True,
        enable_parametric=True,
        enable_signal_rerank=False,
        verifier_mode="symbolic_only",
        tier_gated_verifier=False,
        relaxation_mode="static_macs",
        reranker_mode="decoupled",
    ),
    "ablation_static_4stream": PipelineConfig(
        name="ablation_static_4stream",
        router_mode="static_4stream",
    ),
    "ablation_static_4stream_nomask": PipelineConfig(
        name="ablation_static_4stream_nomask",
        router_mode="static_4stream_nomask",
    ),
    "ablation_llm_weights_4stream": PipelineConfig(
        name="ablation_llm_weights_4stream",
        router_mode="llm_4stream",
    ),
    # Same-Lattice Relaxation Solver Baselines (exact same lattice L(c_j) as argos_ns)
    "greedy_lattice": PipelineConfig(
        name="greedy_lattice",
        relaxation_mode="greedy_lattice",
    ),
    "fastdiag_lattice": PipelineConfig(
        name="fastdiag_lattice",
        relaxation_mode="fastdiag_lattice",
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
        sem_scorer = reranker.score_pairs_prob if (config.verifier_mode == "neuro_symbolic" and reranker.use_cross_encoder) else None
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
        self.exact_relaxer = ExactKGRelaxationEngine(
            kg=kg, min_candidates_tau=config.min_valid_tau, alpha_opt=config.alpha_opt
        )
        self.greedy_relaxer = GreedyLatticeRelaxationEngine(
            kg=kg, min_candidates_tau=config.min_valid_tau, alpha_opt=config.alpha_opt
        )
        self.fastdiag_relaxer = FastDiagLatticeRelaxationEngine(
            kg=kg, min_candidates_tau=config.min_valid_tau, alpha_opt=config.alpha_opt
        )
        self.static_relaxer = StaticSequentialRelaxationEngine(
            kg=kg, min_candidates_tau=config.min_valid_tau, alpha_opt=config.alpha_opt
        )

    def _compute_allowed_hard_set(
        self,
        ver_report: Optional[VerificationReport],
        relax_result: Optional[RelaxationResult],
        active_constraints: ConstraintSet,
        excl_ids: Set[str],
    ) -> Optional[Set[str]]:
        """Exact feasible KG set M_G(C*) \\ E_excl enforced across Stage-6 refinement (Theorem 2).
        Applies strictly to deterministic symbolic/neuro-symbolic verification & lattice relaxation modes.
        """
        if self.config.verifier_mode not in ("neuro_symbolic", "symbolic_only"):
            return None
        if relax_result is not None and self.config.relaxation_mode in (
            "exact_bnb",
            "greedy_lattice",
            "fastdiag_lattice",
            "static_macs",
        ):
            return set(relax_result.matched_ids) - excl_ids
        if ver_report is not None and ver_report.hard_enforced and active_constraints.active_symbolic():
            return set(evaluate_constraint_conjunction(self.kg, active_constraints.active_symbolic())) - excl_ids
        return None

    def _is_hard_guarded(
        self,
        ver_report: Optional[VerificationReport],
        relax_result: Optional[RelaxationResult],
    ) -> bool:
        return self.config.verifier_mode in ("neuro_symbolic", "symbolic_only") and (
            (ver_report is not None and ver_report.hard_enforced)
            or (
                relax_result is not None
                and self.config.relaxation_mode
                in ("exact_bnb", "greedy_lattice", "fastdiag_lattice", "static_macs")
            )
        )

    def _fuse_generative_refine(
        self,
        verified_ids: Sequence[str],
        raw_par_plus_titles: Sequence[str],
        excl_ids: Set[str],
        seen_ids: Set[str],
        allowed_hard_set: Optional[Set[str]],
        k_out: int,
    ) -> List[str]:
        """Ground Stage-6 Par+ titles strictly onto KG (0% OOC), enforce hard-constraint
        feasibility M_G(C*) \\ E_excl (Theorem 2), and fuse with Stage-1 verified pool via sharp RRF.
        """
        safe_verified = [
            mid
            for mid in verified_ids
            if mid not in excl_ids and (allowed_hard_set is None or mid in allowed_hard_set)
        ]

        par_plus_ids: List[str] = []
        seen_p: Set[str] = set()
        for raw_t in raw_par_plus_titles:
            mids = self.kg.resolve_title(str(raw_t))
            if not mids:
                continue
            mid = mids[0]
            if mid in seen_p or mid in excl_ids:
                continue
            if allowed_hard_set is not None and mid not in allowed_hard_set:
                continue
            seen_p.add(mid)
            par_plus_ids.append(mid)

        if not par_plus_ids:
            return safe_verified[:k_out]

        scores: Dict[str, float] = {}
        for r, mid in enumerate(safe_verified[: max(k_out * 3, 150)], start=1):
            scores[mid] = scores.get(mid, 0.0) + 0.62 / (12.0 + r)
        for r, mid in enumerate(par_plus_ids, start=1):
            scores[mid] = scores.get(mid, 0.0) + 0.38 / (10.0 + r)

        for mid in list(scores.keys()):
            if mid in seen_ids:
                scores[mid] *= 0.45

        ranked = sorted(
            scores.keys(),
            key=lambda mid: (
                -scores[mid],
                -(self.kg.movies[mid].imdb_rating or 0.0),
                -self.kg.movies[mid].imdb_votes,
            ),
        )
        return ranked[:k_out]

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
        if self.config.skip_llm_profiler:
            profile = ProfileOutput(user_preferences=conversation[-300:], semantic_queries=[])
        elif precomputed_profile is not None:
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

        # Resolve explicit exclusions (never hard-ban casually parsed disliked titles; soft-demote them)
        excl_ids: Set[str] = set(exclude_ids or ())
        disliked_ids: Set[str] = set()
        for dm in profile.disliked_movies:
            disliked_ids.update(self.kg.resolve_title(dm)[:1])

        # Enrich collaborative seeds with inline mentioned (YYYY) movies not in disliked set
        inline_year_movies = [m.strip() for m in re.findall(r"([A-Z][A-Za-z0-9':&\- ]{1,55}\(\d{4}\))", conversation)]
        for cleaned in inline_year_movies:
            if cleaned not in liked_movies:
                mids = self.kg.resolve_title(cleaned)
                if mids and mids[0] not in excl_ids and mids[0] not in disliked_ids:
                    liked_movies.append(cleaned)

        # Softly discount already-mentioned movies in causal dialogue history
        seen_ids: Set[str] = set(disliked_ids)
        if explicit_constraints is None:
            watched_refs = list(explicit_liked_movies or ()) + inline_year_movies
            for lm in watched_refs:
                seen_ids.update(self.kg.resolve_title(lm)[:1])

        # ------------------------------------------------------------------
        # Stage 2 & 3: Parallel Multi-Stream Hybrid Retrieval + Dynamic WRRF
        # ------------------------------------------------------------------
        ret_out: HybridRetrievalOutput = self.retriever.retrieve(
            semantic_queries=profile.semantic_queries or ([profile.user_preferences] if self.config.enable_semantic else []),
            constraints=active_constraints,
            liked_movies=liked_movies,
            llm_weights=profile.llm_weights,
            exclude_ids=list(excl_ids),
            seen_ids=list(seen_ids),
            dialog_text=conversation,
            use_multi_query=self.config.use_multi_query,
            enable_semantic=self.config.enable_semantic,
            enable_collab=self.config.enable_collab,
            enable_dialogue_knn=self.config.enable_dialogue_knn,
            enable_sb_projector=self.config.enable_sb_projector,
            parametric_candidates=profile.parametric_candidates,
            enable_parametric=self.config.enable_parametric,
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
            ver_report = self.ns_verifier.verify(
                candidate_ids,
                ver_c,
                tier_gated=self.config.tier_gated_verifier,
                force_hard=(explicit_constraints is not None),
            )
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
                    exclude_ids=excl_ids,
                )
            elif self.config.relaxation_mode == "greedy_lattice":
                relax_result = self.greedy_relaxer.relax(
                    active_constraints.active_symbolic(),
                    tau=self.config.min_valid_tau,
                    exclude_ids=excl_ids,
                )
            elif self.config.relaxation_mode == "fastdiag_lattice":
                relax_result = self.fastdiag_relaxer.relax(
                    active_constraints.active_symbolic(),
                    tau=self.config.min_valid_tau,
                    exclude_ids=excl_ids,
                )
            elif self.config.relaxation_mode == "static_macs":
                relax_result = self.static_relaxer.relax(
                    active_constraints.active_symbolic(),
                    tau=self.config.min_valid_tau,
                    exclude_ids=excl_ids,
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
                trace.append(f"PureLLMRelax queries={new_q[:2]}")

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
                    par_ranks = {mid: r for r, (mid, _) in enumerate(ret_out.stream_lists.get("par", ()), start=1)}
                    rrf_k = self.retriever.rrf_k
                    w_sem = ret_out.weights.get("sem", 0.25)
                    w_col = ret_out.weights.get("col", 0.25)
                    w_par = ret_out.weights.get("par", 0.35)

                    def _relaxed_rank_key(mid: str) -> Tuple[float, float, int]:
                        node = self.kg.movies[mid]
                        s_rrf = (w_sem / (rrf_k + sem_ranks[mid])) if mid in sem_ranks else 0.0
                        c_rrf = (w_col / (rrf_k + col_ranks[mid])) if mid in col_ranks else 0.0
                        p_rrf = (w_par / (20 + par_ranks[mid])) if mid in par_ranks else 0.0
                        return (s_rrf + c_rrf + p_rrf, node.imdb_rating or 0.0, node.imdb_votes)

                    verified_ids = sorted(allowed, key=_relaxed_rank_key, reverse=True)[: self.config.pool_size]

        stage_ms["relaxation"] = (time.perf_counter() - t_rel) * 1000.0

        # Graceful fallback ONLY when verifier/relaxer is NOT enforcing deterministic hard constraints (Theorem 2)
        if not verified_ids and not self._is_hard_guarded(ver_report, relax_result):
            verified_ids = list(candidate_ids)

        # ------------------------------------------------------------------
        # Stage 6: Constraint-Grounded Generative Refinement (Par+) or Reranking
        # ------------------------------------------------------------------
        t_rr = time.perf_counter()
        allowed_hard = self._compute_allowed_hard_set(ver_report, relax_result, active_constraints, excl_ids)
        if self.config.reranker_mode == "none" or not verified_ids:
            final_ids = verified_ids[:k_out]
        elif self.config.reranker_mode == "generative_refine":
            # Stage 6a: Fast BF16 Cross-Encoder semantic-contextual scoring (strictly preserves full depth)
            s1_kept, _, _ = self.reranker.rerank_stage1(profile.user_preferences, verified_ids, top_k=max(k_out, 120))
            if not s1_kept:
                s1_kept = list(verified_ids)
            is_infeas = relax_result is not None and relax_result.status == "infeasible_core"
            if is_infeas or not self.reranker.use_llm_stage2 or len(s1_kept) <= 1:
                final_ids = s1_kept[:k_out]
            else:
                hint_titles = (
                    [self.kg.movies[m].display_title for m in s1_kept[:15] if m in self.kg.movies]
                    if self.config.enable_signal_rerank
                    else []
                )
                exem = ret_out.exemplars if self.config.enable_signal_rerank else ()
                cons_strs = (
                    [c.to_human_str() for c in effective_constraints.active_symbolic()]
                    if (allowed_hard is not None and effective_constraints is not None)
                    else []
                )
                par_plus_titles = self.llm.generative_refine(
                    conversation=conversation,
                    cf_hint_titles=hint_titles,
                    exemplars=exem,
                    active_constraints=cons_strs,
                    gen_k=(50 if k_out > 15 else 15),
                )
                final_ids = self._fuse_generative_refine(
                    verified_ids=s1_kept,
                    raw_par_plus_titles=par_plus_titles,
                    excl_ids=excl_ids,
                    seen_ids=seen_ids,
                    allowed_hard_set=allowed_hard,
                    k_out=k_out,
                )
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
            rr_out = self.reranker.rerank(
                profile.user_preferences,
                verified_ids,
                conversation,
                top_k=k_out,
                candidate_signals=(ret_out.candidate_signals if self.config.enable_signal_rerank else None),
                exemplars=(ret_out.exemplars if self.config.enable_signal_rerank else ()),
            )
            final_ids = rr_out.ranked_ids
        if allowed_hard is not None:
            final_ids = [mid for mid in final_ids if mid in allowed_hard][:k_out]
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

    def run_batch(self, items: Sequence[Dict[str, Any]]) -> List[PipelineRunResult]:
        """Batched equivalent of `run_turn` using continuous batching in vLLM (10-20x GPU speedup).

        Preserves identical prompts, retrieval, verification, exact B&B relaxation, and blending logic.
        """
        if not items:
            return []
        n = len(items)
        avail_genres = sorted(self.kg.by_genre.keys())

        def _empty_usage() -> Dict[str, Any]:
            return {"llm_calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "llm_latency_ms": 0.0}

        def _acc_usage(dst: Dict[str, Any], src: Dict[str, Any]) -> None:
            dst["llm_calls"] += int(src.get("llm_calls", 0))
            dst["prompt_tokens"] += int(src.get("prompt_tokens", 0))
            dst["completion_tokens"] += int(src.get("completion_tokens", 0))
            dst["total_tokens"] += int(src.get("total_tokens", 0))
            dst["llm_latency_ms"] = round(dst["llm_latency_ms"] + float(src.get("llm_latency_ms", 0.0)), 2)

        per_usage = [_empty_usage() for _ in range(n)]
        stage_ms_list: List[Dict[str, float]] = [{} for _ in range(n)]
        traces: List[List[str]] = [[] for _ in range(n)]

        # ------------------------------------------------------------------
        # Stage 1: Batched Profiler
        # ------------------------------------------------------------------
        if self.config.skip_llm_profiler:
            profiles: List[Optional[ProfileOutput]] = [
                ProfileOutput(user_preferences=str(it["conversation"])[-300:], semantic_queries=[])
                for it in items
            ]
        else:
            profiles = [it.get("precomputed_profile") for it in items]
            missing_idx = [i for i, p in enumerate(profiles) if p is None]
            if missing_idx:
                t0 = time.perf_counter()
                convs = [str(items[i]["conversation"]) for i in missing_idx]
                batched_profs, batched_u = self.llm.profile_conversation_batch(convs, avail_genres)
                per_ms = (time.perf_counter() - t0) * 1000.0 / len(missing_idx)
                for idx, prof, u in zip(missing_idx, batched_profs, batched_u):
                    profiles[idx] = prof
                    stage_ms_list[idx]["profiler"] = per_ms
                    _acc_usage(per_usage[idx], u)
        for i in range(n):
            stage_ms_list[i].setdefault("profiler", 0.0)

        # ------------------------------------------------------------------
        # Stages 2 & 3: Parallel Multi-Stream Retrieval + Dynamic WRRF
        # ------------------------------------------------------------------
        active_cs_list: List[ConstraintSet] = []
        explicit_flags: List[bool] = []
        excl_ids_list: List[Set[str]] = []
        seen_ids_list: List[Set[str]] = []
        ret_outs: List[HybridRetrievalOutput] = []
        cand_ids_list: List[List[str]] = []

        for i, it in enumerate(items):
            prof = profiles[i]
            assert prof is not None
            explicit_cs = it.get("explicit_constraints")
            explicit_flags.append(explicit_cs is not None)
            active_cs = explicit_cs if explicit_cs is not None else prof.constraints
            active_cs_list.append(active_cs)

            liked_movies = list(prof.liked_movies)
            for lm in it.get("explicit_liked_movies") or ():
                if lm not in liked_movies:
                    liked_movies.append(lm)

            excl_ids: Set[str] = set(it.get("exclude_ids") or ())
            disliked_ids: Set[str] = set()
            for dm in prof.disliked_movies:
                disliked_ids.update(self.kg.resolve_title(dm)[:1])
            excl_ids_list.append(excl_ids)

            conv_str = str(it["conversation"])
            inline_year_movies = [m.strip() for m in re.findall(r"([A-Z][A-Za-z0-9':&\- ]{1,55}\(\d{4}\))", conv_str)]
            for cleaned in inline_year_movies:
                if cleaned not in liked_movies:
                    mids = self.kg.resolve_title(cleaned)
                    if mids and mids[0] not in excl_ids and mids[0] not in disliked_ids:
                        liked_movies.append(cleaned)

            seen_ids: Set[str] = set(disliked_ids)
            if explicit_cs is None:
                watched_refs = list(it.get("explicit_liked_movies") or ()) + inline_year_movies
                for lm in watched_refs:
                    seen_ids.update(self.kg.resolve_title(lm)[:1])
            seen_ids_list.append(seen_ids)

            ret_out = self.retriever.retrieve(
                semantic_queries=prof.semantic_queries or ([prof.user_preferences] if self.config.enable_semantic else []),
                constraints=active_cs,
                liked_movies=liked_movies,
                llm_weights=prof.llm_weights,
                exclude_ids=list(excl_ids),
                seen_ids=list(seen_ids),
                dialog_text=conv_str,
                use_multi_query=self.config.use_multi_query,
                enable_semantic=self.config.enable_semantic,
                enable_collab=self.config.enable_collab,
                enable_dialogue_knn=self.config.enable_dialogue_knn,
                enable_sb_projector=self.config.enable_sb_projector,
                parametric_candidates=prof.parametric_candidates,
                enable_parametric=self.config.enable_parametric,
                pool_size=self.config.pool_size,
            )
            ret_outs.append(ret_out)
            stage_ms_list[i]["retrieval"] = ret_out.latency_ms
            traces[i].extend(ret_out.trace)
            cand_ids_list.append(list(ret_out.fused_ids))

        # ------------------------------------------------------------------
        # Stage 4: Verification (Neuro-Symbolic vs Batched Pure-LLM vs None)
        # ------------------------------------------------------------------
        ver_reports: List[Optional[VerificationReport]] = [None] * n
        verified_ids_list: List[List[str]] = [list(c) for c in cand_ids_list]

        if self.config.verifier_mode in ("neuro_symbolic", "symbolic_only"):
            for i in range(n):
                t_ver = time.perf_counter()
                active_cs = active_cs_list[i]
                ver_c = (
                    active_cs
                    if self.config.verifier_mode == "neuro_symbolic"
                    else ConstraintSet(symbolic=list(active_cs.symbolic))
                )
                vr = self.ns_verifier.verify(
                    cand_ids_list[i],
                    ver_c,
                    tier_gated=self.config.tier_gated_verifier,
                    force_hard=explicit_flags[i],
                )
                v_ids = list(vr.approved_ids)
                if vr.requires_relaxation and active_cs.active_symbolic():
                    exact_kg = evaluate_constraint_conjunction(self.kg, active_cs.active_symbolic()) - excl_ids_list[i]
                    if len(exact_kg) >= self.config.min_valid_tau:
                        extras = sorted(
                            exact_kg - set(v_ids),
                            key=lambda mid: (-(self.kg.movies[mid].imdb_rating or 0.0), -self.kg.movies[mid].imdb_votes),
                        )
                        v_ids.extend(extras[: self.config.pool_size - len(v_ids)])
                        vr.approved_ids = v_ids
                        vr.symbolic_pass_count = len(v_ids)
                        vr.requires_relaxation = len(v_ids) < self.config.min_valid_tau
                        traces[i].append(f"SymbolicAugment: rescued {len(extras)} exact KG matches before relaxation.")
                ver_reports[i] = vr
                verified_ids_list[i] = v_ids
                stage_ms_list[i]["verification"] = (time.perf_counter() - t_ver) * 1000.0

        elif self.config.verifier_mode == "pure_llm":
            critic_idx: List[int] = []
            critic_payloads: List[Tuple[str, Sequence[str], Sequence[Any]]] = []
            for i in range(n):
                cands = cand_ids_list[i]
                acs = active_cs_list[i]
                prof = profiles[i]
                assert prof is not None
                if not cands or acs.is_empty:
                    ver_reports[i] = VerificationReport(
                        approved_ids=list(cands),
                        symbolic_pass_count=len(cands),
                        semantic_pass_count=len(cands),
                        requires_relaxation=False,
                    )
                    verified_ids_list[i] = list(cands)
                    stage_ms_list[i]["verification"] = 0.0
                else:
                    cand_objs = [self.kg.movies[mid] for mid in cands if mid in self.kg.movies][:50]
                    c_strs = [c.to_human_str() for c in acs.active_symbolic()] + [
                        f"{'Must NOT have: ' if s.negated else ''}{s.predicate}" for s in acs.semantic
                    ]
                    critic_idx.append(i)
                    critic_payloads.append((prof.user_preferences, c_strs, cand_objs))

            if critic_payloads:
                t_c = time.perf_counter()
                approved_sets, c_usages = self.llm.critic_filter_batch(critic_payloads)
                per_c_ms = (time.perf_counter() - t_c) * 1000.0 / len(critic_payloads)
                for idx, app_set, u in zip(critic_idx, approved_sets, c_usages):
                    cands = cand_ids_list[idx]
                    approved = [mid for mid in cands if mid in app_set]
                    rejected = {mid: ["llm_critic_rejected"] for mid in cands if mid not in app_set}
                    ver_reports[idx] = VerificationReport(
                        approved_ids=approved,
                        rejected_semantic=rejected,
                        symbolic_pass_count=len(approved),
                        semantic_pass_count=len(approved),
                        requires_relaxation=(len(approved) < self.config.min_valid_tau),
                        semantic_latency_ms=per_c_ms,
                    )
                    verified_ids_list[idx] = approved
                    stage_ms_list[idx]["verification"] = per_c_ms
                    _acc_usage(per_usage[idx], u)
        else:
            for i in range(n):
                stage_ms_list[i]["verification"] = 0.0

        # ------------------------------------------------------------------
        # Stage 5: Minimum-Cost KG Relaxation (Exact B&B / Static / Batched Pure-LLM)
        # ------------------------------------------------------------------
        relax_results: List[Optional[RelaxationResult]] = [None] * n
        effective_cs_list: List[ConstraintSet] = list(active_cs_list)
        relax_triggered: List[bool] = [False] * n

        if self.config.relaxation_mode == "pure_llm":
            rel_idx: List[int] = []
            rel_payloads: List[Tuple[ConstraintSet, Sequence[str], str]] = []
            for i in range(n):
                vr = ver_reports[i]
                if vr is not None and vr.requires_relaxation:
                    relax_triggered[i] = True
                    prof = profiles[i]
                    assert prof is not None
                    rel_idx.append(i)
                    rel_payloads.append((active_cs_list[i], prof.semantic_queries, "Fewer than 3 candidates satisfied all constraints."))
                else:
                    stage_ms_list[i]["relaxation"] = 0.0
            if rel_payloads:
                t_lr = time.perf_counter()
                rel_outs, rel_usages = self.llm.llm_relax_constraints_batch(rel_payloads)
                per_r_ms = (time.perf_counter() - t_lr) * 1000.0 / len(rel_payloads)
                for idx, (new_sym, new_q), u in zip(rel_idx, rel_outs, rel_usages):
                    acs = active_cs_list[idx]
                    matched = evaluate_constraint_conjunction(self.kg, new_sym) - excl_ids_list[idx]
                    core_ok = True
                    orig_cores = [c for c in acs.symbolic if c.priority == PriorityTier.CORE]
                    if orig_cores:
                        core_sat = evaluate_constraint_conjunction(self.kg, orig_cores)
                        core_ok = bool(matched.issubset(core_sat))
                    relax_results[idx] = RelaxationResult(
                        status="relaxed_optimal" if len(matched) >= self.config.min_valid_tau else "budget_exhausted",
                        original_constraints=list(acs.symbolic),
                        relaxed_constraints=new_sym,
                        matched_ids=matched,
                        total_cost=float("nan"),
                        latency_ms=per_r_ms,
                        core_preserved=core_ok,
                    )
                    traces[idx].append(f"PureLLMRelax queries={new_q[:2]}")
                    stage_ms_list[idx]["relaxation"] = per_r_ms
                    _acc_usage(per_usage[idx], u)
        else:
            for i in range(n):
                t_rel = time.perf_counter()
                vr = ver_reports[i]
                if vr is not None and vr.requires_relaxation and self.config.relaxation_mode != "none":
                    relax_triggered[i] = True
                    if self.config.relaxation_mode == "exact_bnb":
                        relax_results[i] = self.exact_relaxer.relax(
                            active_cs_list[i].active_symbolic(),
                            tau=self.config.min_valid_tau,
                            exclude_ids=excl_ids_list[i],
                        )
                    elif self.config.relaxation_mode == "greedy_lattice":
                        relax_results[i] = self.greedy_relaxer.relax(
                            active_cs_list[i].active_symbolic(),
                            tau=self.config.min_valid_tau,
                            exclude_ids=excl_ids_list[i],
                        )
                    elif self.config.relaxation_mode == "fastdiag_lattice":
                        relax_results[i] = self.fastdiag_relaxer.relax(
                            active_cs_list[i].active_symbolic(),
                            tau=self.config.min_valid_tau,
                            exclude_ids=excl_ids_list[i],
                        )
                    elif self.config.relaxation_mode == "static_macs":
                        relax_results[i] = self.static_relaxer.relax(
                            active_cs_list[i].active_symbolic(),
                            tau=self.config.min_valid_tau,
                            exclude_ids=excl_ids_list[i],
                        )
                stage_ms_list[i]["relaxation"] = (time.perf_counter() - t_rel) * 1000.0

        # Apply post-relaxation candidate set ranking identically to run_turn
        for i in range(n):
            rr = relax_results[i]
            if rr is not None:
                traces[i].append(f"Relaxation({self.config.relaxation_mode}): {rr.diff_summary()}")
                effective_cs_list[i] = ConstraintSet(
                    symbolic=list(rr.relaxed_constraints),
                    semantic=list(active_cs_list[i].semantic),
                )
                if rr.status == "infeasible_core":
                    verified_ids_list[i] = sorted(
                        rr.matched_ids - excl_ids_list[i],
                        key=lambda mid: (-(self.kg.movies[mid].imdb_rating or 0.0), -self.kg.movies[mid].imdb_votes),
                    )[: self.config.pool_size]
                else:
                    allowed = rr.matched_ids - excl_ids_list[i]
                    ret_out = ret_outs[i]
                    sem_ranks = {mid: r for r, (mid, _) in enumerate(ret_out.stream_lists.get("sem", ()), start=1)}
                    col_ranks = {mid: r for r, (mid, _) in enumerate(ret_out.stream_lists.get("col", ()), start=1)}
                    par_ranks = {mid: r for r, (mid, _) in enumerate(ret_out.stream_lists.get("par", ()), start=1)}
                    rrf_k = self.retriever.rrf_k
                    w_sem = ret_out.weights.get("sem", 0.25)
                    w_col = ret_out.weights.get("col", 0.25)
                    w_par = ret_out.weights.get("par", 0.35)

                    def _rk(mid: str) -> Tuple[float, float, int]:
                        node = self.kg.movies[mid]
                        s_rrf = (w_sem / (rrf_k + sem_ranks[mid])) if mid in sem_ranks else 0.0
                        c_rrf = (w_col / (rrf_k + col_ranks[mid])) if mid in col_ranks else 0.0
                        p_rrf = (w_par / (20 + par_ranks[mid])) if mid in par_ranks else 0.0
                        return (s_rrf + c_rrf + p_rrf, node.imdb_rating or 0.0, node.imdb_votes)

                    verified_ids_list[i] = sorted(allowed, key=_rk, reverse=True)[: self.config.pool_size]

            if not verified_ids_list[i] and not self._is_hard_guarded(ver_reports[i], rr):
                verified_ids_list[i] = list(cand_ids_list[i])

        # ------------------------------------------------------------------
        # Stage 6: Batched Generative Refinement (Par+) or Two-Stage Reranking
        # ------------------------------------------------------------------
        k_outs = [int(it.get("top_k") or self.config.top_k) for it in items]
        stage1_kept_list: List[List[str]] = [[] for _ in range(n)]
        final_ids_list: List[List[str]] = [[] for _ in range(n)]
        s1_ms_list: List[float] = [0.0] * n
        s2_ms_list: List[float] = [0.0] * n

        s2_idx: List[int] = []
        s2_payloads: List[Tuple[Any, ...]] = []

        if self.config.reranker_mode == "none":
            for i in range(n):
                final_ids_list[i] = verified_ids_list[i][: k_outs[i]]
        elif self.config.reranker_mode == "generative_refine":
            # Stage 6a: Flat-batched BF16 Cross-Encoder scoring across batch in ONE GPU call
            s1_queries = [profiles[i].user_preferences for i in range(n)]  # type: ignore[union-attr]
            s1_ks = [max(k_outs[i], 120) for i in range(n)]
            stage1_kept_list, _, s1_ms_list = self.reranker.rerank_stage1_batch(
                queries=s1_queries,
                candidate_lists=verified_ids_list,
                top_ks=s1_ks,
            )
            allowed_hard_list = [
                self._compute_allowed_hard_set(ver_reports[i], relax_results[i], active_cs_list[i], excl_ids_list[i])
                for i in range(n)
            ]
            gr_idx: List[int] = []
            gr_payloads: List[Tuple[Any, ...]] = []
            for i in range(n):
                s1_ids = stage1_kept_list[i] or verified_ids_list[i]
                stage1_kept_list[i] = s1_ids
                rr_i = relax_results[i]
                is_infeas = rr_i is not None and rr_i.status == "infeasible_core"
                if is_infeas or not self.reranker.use_llm_stage2 or len(s1_ids) <= 1:
                    final_ids_list[i] = s1_ids[: k_outs[i]]
                else:
                    hint_titles = (
                        [self.kg.movies[m].display_title for m in s1_ids[:15] if m in self.kg.movies]
                        if self.config.enable_signal_rerank
                        else []
                    )
                    exem = ret_outs[i].exemplars if self.config.enable_signal_rerank else ()
                    cons_strs = (
                        [c.to_human_str() for c in effective_cs_list[i].active_symbolic()]
                        if allowed_hard_list[i] is not None
                        else []
                    )
                    gr_idx.append(i)
                    gr_payloads.append((str(items[i]["conversation"]), hint_titles, exem, cons_strs, 50 if k_outs[i] > 15 else 15))
            if gr_payloads:
                t_gr = time.perf_counter()
                titles_batch, gr_usages = self.llm.generative_refine_batch(gr_payloads)
                per_gr_ms = (time.perf_counter() - t_gr) * 1000.0 / len(gr_idx)
                for idx, raw_titles, u in zip(gr_idx, titles_batch, gr_usages):
                    _acc_usage(per_usage[idx], u)
                    final_ids_list[idx] = self._fuse_generative_refine(
                        verified_ids=stage1_kept_list[idx],
                        raw_par_plus_titles=raw_titles,
                        excl_ids=excl_ids_list[idx],
                        seen_ids=seen_ids_list[idx],
                        allowed_hard_set=allowed_hard_list[idx],
                        k_out=k_outs[idx],
                    )
                    s2_ms_list[idx] = per_gr_ms
        else:
            force_ce = False if self.config.reranker_mode == "llm_only" else None
            s1_queries = [profiles[i].user_preferences for i in range(n)]  # type: ignore[union-attr]
            stage1_kept_list, _, s1_ms_list = self.reranker.rerank_stage1_batch(
                queries=s1_queries,
                candidate_lists=verified_ids_list,
                top_ks=k_outs,
                force_cross_encoder=force_ce,
            )
            for i in range(n):
                kept = stage1_kept_list[i]
                k_out = k_outs[i]
                prof = profiles[i]
                assert prof is not None
                if self.config.reranker_mode == "stage1_only" or not kept:
                    final_ids_list[i] = kept[:k_out]
                    continue
                want_s2 = (self.config.reranker_mode == "llm_only") or self.reranker.use_llm_stage2
                if not want_s2 or self.reranker.llm_backend is None or len(kept) <= 1:
                    final_ids_list[i] = kept[:k_out]
                else:
                    shortlist_nodes = [self.kg.movies[mid] for mid in kept[: self.reranker.stage2_window]]
                    req_k = min(len(shortlist_nodes), min(k_out, self.reranker.stage2_output_k))
                    c_sig = ret_outs[i].candidate_signals if self.config.enable_signal_rerank else None
                    exem = ret_outs[i].exemplars if self.config.enable_signal_rerank else ()
                    s2_idx.append(i)
                    s2_payloads.append((str(items[i]["conversation"]), prof.user_preferences, shortlist_nodes, req_k, c_sig, exem))

        if s2_payloads:
            if self.config.reranker_mode == "llm_only" and self.config.matched_compute_n > 1:
                orig_seed = getattr(self.llm, "seed", 42)
                vote_maps: List[Dict[str, float]] = [{} for _ in s2_idx]
                t_s2 = time.perf_counter()
                for run_i in range(self.config.matched_compute_n):
                    temp_i = 0.0 if run_i == 0 else 0.3
                    seed_i = orig_seed + run_i
                    orders, s2_usages = self.llm.rerank_shortlist_batch(s2_payloads, temperature=temp_i, seed=seed_i)
                    for pos, (idx, order, u) in enumerate(zip(s2_idx, orders, s2_usages)):
                        _acc_usage(per_usage[idx], u)
                        ranked_i = self.reranker.finalize_stage2(stage1_kept_list[idx], order, top_k=k_outs[idx])
                        for r_pos, mid in enumerate(ranked_i, start=1):
                            vote_maps[pos][mid] = vote_maps[pos].get(mid, 0.0) + 1.0 / (10.0 + r_pos)
                per_s2_ms = (time.perf_counter() - t_s2) * 1000.0 / len(s2_idx)
                for pos, idx in enumerate(s2_idx):
                    final_ids_list[idx] = sorted(vote_maps[pos].keys(), key=lambda m: -vote_maps[pos][m])[: k_outs[idx]]
                    s2_ms_list[idx] = per_s2_ms
            else:
                t_s2 = time.perf_counter()
                orders, s2_usages = self.llm.rerank_shortlist_batch(s2_payloads)
                per_s2_ms = (time.perf_counter() - t_s2) * 1000.0 / len(s2_idx)
                for idx, order, u in zip(s2_idx, orders, s2_usages):
                    _acc_usage(per_usage[idx], u)
                    final_ids_list[idx] = self.reranker.finalize_stage2(stage1_kept_list[idx], order, top_k=k_outs[idx])
                    s2_ms_list[idx] = per_s2_ms

        results: List[PipelineRunResult] = []
        allowed_hard_final = [
            self._compute_allowed_hard_set(ver_reports[i], relax_results[i], active_cs_list[i], excl_ids_list[i])
            for i in range(n)
        ]
        for i in range(n):
            stage_ms_list[i]["reranking"] = s1_ms_list[i] + s2_ms_list[i]
            total_ms = sum(stage_ms_list[i].values())
            prof = profiles[i]
            assert prof is not None
            f_ids = final_ids_list[i]
            if allowed_hard_final[i] is not None:
                f_ids = [mid for mid in f_ids if mid in allowed_hard_final[i]][: k_outs[i]]
            results.append(
                PipelineRunResult(
                    config_name=self.config.name,
                    ranked_ids=f_ids,
                    ranked_titles=[self.kg.movies[mid].display_title for mid in f_ids if mid in self.kg.movies],
                    candidate_pool_ids=cand_ids_list[i],
                    profile=prof,
                    retrieval_weights=ret_outs[i].weights,
                    stream_counts={k: len(v) for k, v in ret_outs[i].stream_lists.items()},
                    verification=ver_reports[i],
                    relaxation=relax_results[i],
                    effective_constraints=effective_cs_list[i],
                    relaxation_triggered=relax_triggered[i],
                    total_latency_ms=total_ms,
                    stage_latencies_ms=stage_ms_list[i],
                    llm_usage=per_usage[i],
                    trace=traces[i],
                )
            )
        return results
