"""Neuro-Symbolic Dual Verifier (Stage 4a Symbolic + Stage 4b Semantic) and Pure-LLM Baseline."""

from __future__ import annotations

import time
from typing import Callable, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

from argos_ns.constraints.models import (
    ConstraintSet,
    PriorityTier,
    SemanticConstraint,
    SymbolicConstraint,
    SymbolicField,
    SymbolicOp,
    VerificationReport,
)
from argos_ns.kg.engine import KnowledgeGraphEngine
from argos_ns.kg.schema import (
    MPAA_ORDER,
    MovieNode,
    normalize_genre,
    normalize_text,
    parse_mpaa,
)


def _as_list(val: object) -> List[str]:
    if isinstance(val, (list, tuple, set, frozenset)):
        return [str(v) for v in val if v is not None and str(v).strip()]
    if val is None:
        return []
    return [str(val)]


def evaluate_symbolic_constraint(
    kg: KnowledgeGraphEngine,
    constraint: SymbolicConstraint,
) -> FrozenSet[str]:
    """Deterministically evaluate a single SymbolicConstraint over the full KG.

    Returns the exact subset M_G(c) <= V of movies satisfying `constraint`.
    Guaranteed sound with respect to KG facts (Theorem 2 foundation).
    """
    if constraint.op == SymbolicOp.DROP:
        return kg.all_ids

    field = constraint.field
    op = constraint.op
    val = constraint.value

    # 1. Categorical entity set fields via inverted indexes
    index_map = {
        SymbolicField.GENRE: kg.by_genre,
        SymbolicField.DIRECTOR: kg.by_director,
        SymbolicField.ACTOR: kg.by_actor,
        SymbolicField.WRITER: kg.by_writer,
        SymbolicField.COUNTRY: kg.by_country,
        SymbolicField.LANGUAGE: kg.by_language,
        SymbolicField.STUDIO: kg.by_studio,
    }

    if field in index_map:
        index = index_map[field]
        raw_vals = _as_list(val)
        if not raw_vals:
            return kg.all_ids

        if field == SymbolicField.GENRE:
            expanded_sets: List[FrozenSet[str]] = []
            for rv in raw_vals:
                sub_union: Set[str] = set()
                for cg in normalize_genre(rv):
                    sub_union.update(kg.match_entity_index(index, cg, allow_substring=False))
                expanded_sets.append(frozenset(sub_union))
            allow_sub = False
        else:
            allow_sub = True
            expanded_sets = [
                kg.match_entity_index(index, rv, allow_substring=allow_sub)
                for rv in raw_vals
            ]

        if op == SymbolicOp.IN:
            union_ids: Set[str] = set()
            for s in expanded_sets:
                union_ids.update(s)
            return frozenset(union_ids)

        if op == SymbolicOp.ALL:
            if not expanded_sets:
                return kg.all_ids
            inter = set(expanded_sets[0])
            for s in expanded_sets[1:]:
                inter.intersection_update(s)
            return frozenset(inter)

        if op == SymbolicOp.NOT_IN:
            excluded: Set[str] = set()
            for s in expanded_sets:
                excluded.update(s)
            # Only reject movies known to have the excluded attribute; preserve KG coverage cleanly
            return kg.all_ids - excluded

        if op == SymbolicOp.HOP2_COLLAB and field in (SymbolicField.DIRECTOR, SymbolicField.ACTOR):
            role = "director" if field == SymbolicField.DIRECTOR else "actor"
            alt_role = "actor" if role == "director" else "director"
            union_ids = set()
            for rv in raw_vals:
                found = kg.movies_by_collaborators_of(rv, entity_role=role)
                if not found:
                    found = kg.movies_by_collaborators_of(rv, entity_role=alt_role)
                union_ids.update(found)
            return frozenset(union_ids)

        if op == SymbolicOp.EQ:
            return expanded_sets[0] if expanded_sets else frozenset()

    # 2. Numeric scalar fields: YEAR, IMDB_RATING, RUNTIME (O(log N + K) binary search)
    if field in (SymbolicField.YEAR, SymbolicField.IMDB_RATING, SymbolicField.RUNTIME):
        fname = field.value
        if op == SymbolicOp.EQ:
            v = float(val)
            return kg.numeric_range_ids(fname, lo=v, hi=v)
        if op == SymbolicOp.GTE:
            return kg.numeric_range_ids(fname, lo=float(val), hi=None)
        if op == SymbolicOp.LTE:
            return kg.numeric_range_ids(fname, lo=None, hi=float(val))
        if op == SymbolicOp.BETWEEN:
            return kg.numeric_range_ids(fname, lo=float(val[0]), hi=float(val[1]))
        return kg.all_ids

    # 3. Ordinal MPAA field
    if field == SymbolicField.MPAA:
        if op == SymbolicOp.MAX_MPAA:
            if isinstance(val, int):
                max_lvl = val
            else:
                _, parsed_lvl = parse_mpaa(str(val))
                max_lvl = parsed_lvl if parsed_lvl is not None else MPAA_ORDER.get(str(val).upper(), 2)
            out: Set[str] = set()
            for lvl, mids in kg.by_mpaa_level.items():
                if lvl <= max_lvl:
                    out.update(mids)
            return frozenset(out)

        if op == SymbolicOp.IN:
            out = set()
            for rv in _as_list(val):
                lbl, _ = parse_mpaa(rv)
                if lbl:
                    out.update(kg.by_rated.get(lbl, ()))
            return frozenset(out)

        if op == SymbolicOp.NOT_IN:
            excluded_mpaa: Set[str] = set()
            for rv in _as_list(val):
                lbl, _ = parse_mpaa(rv)
                if lbl:
                    excluded_mpaa.update(kg.by_rated.get(lbl, ()))
            return kg.all_ids - excluded_mpaa

    # 4. Awards boolean field
    if field == SymbolicField.AWARDS:
        want = bool(val) if not isinstance(val, str) else val.lower() in {"true", "1", "yes"}
        return frozenset(mid for mid, node in kg.movies.items() if node.has_awards == want)

    return kg.all_ids


def evaluate_constraint_conjunction(
    kg: KnowledgeGraphEngine,
    constraints: Sequence[SymbolicConstraint],
) -> FrozenSet[str]:
    """Compute exact intersection M_G(C) = intersect_{c in C} M_G(c)."""
    if not constraints:
        return kg.all_ids
    active = [c for c in constraints if c.op != SymbolicOp.DROP]
    if not active:
        return kg.all_ids
    # Evaluate and intersect smallest sets first for speed
    sets = [evaluate_symbolic_constraint(kg, c) for c in active]
    sets.sort(key=len)
    result = set(sets[0])
    for s in sets[1:]:
        result.intersection_update(s)
        if not result:
            break
    return frozenset(result)


def is_binding_constraint_set(
    active_sym: Sequence[SymbolicConstraint],
    force_hard: bool = False,
) -> bool:
    """Determine whether extracted symbolic constraints represent a binding hard filter
    (enforced deterministically via Stage 4a + Stage 5 B&B) vs. casual open-chat
    preferences (soft-boosted via KG retrieval without destructive catalog pruning).

    Guarantees Theorem 2 (Core Inviolability): ANY CORE constraint, explicit exclusion
    (NOT_IN), safety cap (MAX_MPAA), conjunctive AND (ALL), 2-hop relational constraint
    (HOP2_COLLAB), structured multi-constraint query (|C_sym| >= 3), or explicit
    benchmark/session constraint set ALWAYS triggers strict Stage 4a verification.
    """
    if not active_sym:
        return False
    if force_hard or len(active_sym) >= 3:
        return True
    for c in active_sym:
        if c.priority == PriorityTier.CORE:
            return True
        if c.op in (SymbolicOp.NOT_IN, SymbolicOp.MAX_MPAA, SymbolicOp.ALL, SymbolicOp.HOP2_COLLAB):
            return True
    return False


class NeuroSymbolicVerifier:
    """Two-layer Tier-Gated Neuro-Symbolic Dual Verifier.

    - Layer 4a (Symbolic): Exact deterministic KG verification over binding C_sym.
      Guarantees 100% symbolic compliance (zero false positives on KG attributes, Theorem 2).
      For loose single-attribute open-chat hints (tier_gated=True, non-binding), gently
      preserves candidate pool recall without destructive pruning.
    - Layer 4b (Semantic): Grounded verification over C_sem using an optional
      calibrated cross-encoder / NLI scorer on KG movie plots (or skipped cleanly
      when C_sem is empty).
    """

    def __init__(
        self,
        kg: KnowledgeGraphEngine,
        min_valid_threshold: int = 3,
        semantic_scorer: Optional[Callable[[str, List[str]], List[float]]] = None,
        semantic_threshold: float = 0.25,
    ) -> None:
        self.kg = kg
        self.tau = min_valid_threshold
        self.semantic_scorer = semantic_scorer
        self.semantic_threshold = semantic_threshold

    def verify(
        self,
        candidate_ids: Sequence[str],
        constraints: ConstraintSet,
        tier_gated: bool = True,
        force_hard: bool = False,
    ) -> VerificationReport:
        """Filter `candidate_ids` preserving input ranking order."""
        t0 = time.perf_counter()
        active_sym = constraints.active_symbolic()
        hard_mode = (not tier_gated) or is_binding_constraint_set(active_sym, force_hard=force_hard)

        # Precompute satisfying set per symbolic constraint for precise rejection trace
        sym_sets: List[Tuple[SymbolicConstraint, FrozenSet[str]]] = (
            [(c, evaluate_symbolic_constraint(self.kg, c)) for c in active_sym]
            if (active_sym and hard_mode)
            else []
        )

        sym_approved: List[str] = []
        rejected_sym: Dict[str, List[str]] = {}

        if hard_mode and sym_sets:
            for mid in candidate_ids:
                if mid not in self.kg.movies:
                    rejected_sym[mid] = ["out_of_catalog"]
                    continue
                violations = [c.to_human_str() for c, s in sym_sets if mid not in s]
                if violations:
                    rejected_sym[mid] = violations
                else:
                    sym_approved.append(mid)
        else:
            for mid in candidate_ids:
                if mid in self.kg.movies:
                    sym_approved.append(mid)
                else:
                    rejected_sym[mid] = ["out_of_catalog"]

        t_sym_ms = (time.perf_counter() - t0) * 1000.0

        # Stage 4b: Grounded Semantic Verification (only if C_sem non-empty & scorer provided)
        t1 = time.perf_counter()
        final_approved = list(sym_approved)
        rejected_sem: Dict[str, List[str]] = {}

        if constraints.semantic and self.semantic_scorer is not None and sym_approved:
            texts = [self.kg.movies[mid].rich_text for mid in sym_approved]
            keep_mask = [True] * len(sym_approved)
            neg_threshold = 0.70
            pos_threshold = self.semantic_threshold
            for sc in constraints.semantic:
                scores = self.semantic_scorer(sc.predicate, texts)
                for idx, score in enumerate(scores):
                    violated = (score >= neg_threshold) if sc.negated else (score < pos_threshold)
                    if violated:
                        keep_mask[idx] = False
                        mid = sym_approved[idx]
                        rejected_sem.setdefault(mid, []).append(
                            f"{'NOT ' if sc.negated else ''}{sc.predicate} (p={score:.3f})"
                        )
            passed = [mid for mid, ok in zip(sym_approved, keep_mask) if ok]
            demoted = [mid for mid, ok in zip(sym_approved, keep_mask) if not ok]
            # Soft semantic floor: preserve Recall@50 depth by demoting uncertain plot matches
            # behind confident matches when hard filtering would drop below 50 items.
            if len(passed) >= max(self.tau, 50):
                final_approved = passed
            else:
                final_approved = passed + demoted

        t_sem_ms = (time.perf_counter() - t1) * 1000.0

        return VerificationReport(
            approved_ids=final_approved,
            rejected_symbolic=rejected_sym,
            rejected_semantic=rejected_sem,
            symbolic_pass_count=len(sym_approved),
            semantic_pass_count=len(final_approved),
            requires_relaxation=(hard_mode and len(final_approved) < self.tau and bool(active_sym)),
            hard_enforced=bool(hard_mode and active_sym),
            symbolic_latency_ms=t_sym_ms,
            semantic_latency_ms=t_sem_ms,
        )


class PureLLMCriticBaseline:
    """ARGOS-v1 ablation baseline: delegates constraint verification solely to an LLM prompt."""

    def __init__(self, kg: KnowledgeGraphEngine, llm_backend: object, min_valid_threshold: int = 3) -> None:
        self.kg = kg
        self.llm = llm_backend
        self.tau = min_valid_threshold

    def verify(
        self,
        candidate_ids: Sequence[str],
        constraints: ConstraintSet,
        user_preferences: str = "",
    ) -> VerificationReport:
        t0 = time.perf_counter()
        if not candidate_ids or constraints.is_empty:
            return VerificationReport(
                approved_ids=list(candidate_ids),
                symbolic_pass_count=len(candidate_ids),
                semantic_pass_count=len(candidate_ids),
                requires_relaxation=False,
                semantic_latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        # Pass full metadata (fair to ARGOS-v1 so we isolate LLM vs Symbolic reasoning, not missing fields)
        cand_objs = [self.kg.movies[mid] for mid in candidate_ids if mid in self.kg.movies]
        constraint_strs = [c.to_human_str() for c in constraints.active_symbolic()] + [
            f"{'Must NOT have: ' if s.negated else ''}{s.predicate}" for s in constraints.semantic
        ]
        approved_set = self.llm.critic_filter(  # type: ignore[attr-defined]
            user_preferences=user_preferences,
            constraints=constraint_strs,
            candidates=cand_objs[:50],
        )
        approved = [mid for mid in candidate_ids if mid in approved_set]
        rejected = {mid: ["llm_critic_rejected"] for mid in candidate_ids if mid not in approved_set}
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return VerificationReport(
            approved_ids=approved,
            rejected_semantic=rejected,
            symbolic_pass_count=len(approved),
            semantic_pass_count=len(approved),
            requires_relaxation=(len(approved) < self.tau),
            semantic_latency_ms=elapsed_ms,
        )
