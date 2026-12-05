"""Exact Minimum-Cost KG-Cardinality Relaxation (Best-First Uniform-Cost Lattice Search)
plus Same-Lattice Baselines (Greedy-Lattice, FastDiag-Lattice) and Static Sequential Dropping (MACS-style).

Theoretical Guarantees (proven in paper Section 3):
  - Theorem 1 (Optimality & Completeness): Because each finite lattice L(c_j) has
    monotonically non-decreasing unit costs delta(c_j, c_j^(l)) >= 0 and non-negative
    priority weights alpha_j >= 0, Best-First Uniform-Cost Search pops states in
    non-decreasing order of total cost J(C') = sum_j alpha_j * delta(c_j, c'_j).
    Thus the FIRST popped state satisfying |M_G(C') \\ E_excl| >= tau is guaranteed
    globally minimum-cost.
  - Theorem 2 (Core-Inviolability): Every CORE constraint has alpha_j = +inf and a
    singleton lattice {c_j^(0)}. If |M_G(C_core) \\ E_excl| < tau, the algorithm
    immediately certifies core infeasibility without ever relaxing any core constraint.
"""

from __future__ import annotations

import heapq
import time
from dataclasses import dataclass
from typing import Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

from argos_ns.constraints.models import (
    PRIORITY_WEIGHTS,
    PriorityTier,
    RelaxationResult,
    RelaxationStep,
    SymbolicConstraint,
    SymbolicField,
    SymbolicOp,
)
from argos_ns.constraints.verifier import evaluate_symbolic_constraint
from argos_ns.kg.engine import KnowledgeGraphEngine
from argos_ns.kg.schema import CANONICAL_MPAA_BY_LEVEL, MPAA_ORDER, parse_mpaa


@dataclass(frozen=True)
class LatticeOption:
    """Single element c_j^(l) in the finite relaxation lattice L(c_j)."""

    level: int
    constraint: SymbolicConstraint
    unit_cost: float        # delta(c_j, c_j^(l)) in [0.0, 1.0], monotone non-decreasing in level
    weighted_cost: float    # alpha_j * unit_cost
    rationale: str


def build_relaxation_lattice(
    kg: KnowledgeGraphEngine,
    constraint: SymbolicConstraint,
    priority_weights: Optional[Dict[PriorityTier, float]] = None,
) -> List[LatticeOption]:
    """Construct the finite, monotonic relaxation lattice L(c_j) for a constraint.

    Invariant enforced:
      1. Level 0 is always the original constraint with unit_cost = 0.0.
      2. If constraint.priority == CORE, |L(c_j)| == 1 (inviolable, Theorem 2).
      3. Unit costs are strictly non-decreasing and satisfying sets are nested
         (monotonicity: M_G(c^(l)) subseteq M_G(c^(l+1))).
    """
    base = LatticeOption(
        level=0,
        constraint=constraint,
        unit_cost=0.0,
        weighted_cost=0.0,
        rationale="unchanged",
    )

    if constraint.priority == PriorityTier.CORE or constraint.op == SymbolicOp.DROP:
        return [base]

    w_map = priority_weights if priority_weights is not None else PRIORITY_WEIGHTS
    alpha = w_map[constraint.priority]
    options: List[LatticeOption] = [base]
    field = constraint.field
    op = constraint.op
    val = constraint.value

    def _add(relaxed_c: SymbolicConstraint, unit_cost: float, rationale: str) -> None:
        # Enforce non-decreasing unit cost invariant
        prev_cost = options[-1].unit_cost
        u = max(prev_cost, min(1.0, float(unit_cost)))
        options.append(
            LatticeOption(
                level=len(options),
                constraint=relaxed_c,
                unit_cost=u,
                weighted_cost=alpha * u,
                rationale=rationale,
            )
        )

    # 1. Numeric YEAR widening
    if field == SymbolicField.YEAR:
        for delta in (3, 7, 15, 30):
            u = min(0.90, delta / 40.0)
            if op == SymbolicOp.EQ:
                y = int(val)
                _add(
                    SymbolicConstraint(field, SymbolicOp.BETWEEN, (y - delta, y + delta), constraint.priority),
                    u,
                    f"year widened from {y} to [{y - delta}, {y + delta}]",
                )
            elif op == SymbolicOp.BETWEEN:
                lo, hi = int(val[0]), int(val[1])
                _add(
                    SymbolicConstraint(field, SymbolicOp.BETWEEN, (lo - delta, hi + delta), constraint.priority),
                    u,
                    f"year widened to [{lo - delta}, {hi + delta}]",
                )
            elif op == SymbolicOp.GTE:
                lo = int(val)
                _add(
                    SymbolicConstraint(field, SymbolicOp.GTE, lo - delta, constraint.priority),
                    u,
                    f"min year lowered to >= {lo - delta}",
                )
            elif op == SymbolicOp.LTE:
                hi = int(val)
                _add(
                    SymbolicConstraint(field, SymbolicOp.LTE, hi + delta, constraint.priority),
                    u,
                    f"max year raised to <= {hi + delta}",
                )

    # 2. Numeric IMDB_RATING widening
    elif field == SymbolicField.IMDB_RATING:
        for delta in (0.3, 0.7, 1.2, 2.0):
            u = min(0.90, delta / 3.0)
            if op == SymbolicOp.GTE:
                lo = round(max(0.0, float(val) - delta), 2)
                _add(
                    SymbolicConstraint(field, SymbolicOp.GTE, lo, constraint.priority),
                    u,
                    f"min IMDb lowered to >= {lo:.1f}",
                )
            elif op == SymbolicOp.BETWEEN:
                lo = round(max(0.0, float(val[0]) - delta), 2)
                hi = round(min(10.0, float(val[1]) + delta), 2)
                _add(
                    SymbolicConstraint(field, SymbolicOp.BETWEEN, (lo, hi), constraint.priority),
                    u,
                    f"IMDb range widened to [{lo:.1f}, {hi:.1f}]",
                )

    # 3. Numeric RUNTIME widening
    elif field == SymbolicField.RUNTIME:
        for delta in (15, 30, 60):
            u = min(0.90, delta / 90.0)
            if op == SymbolicOp.LTE:
                hi = int(val) + delta
                _add(
                    SymbolicConstraint(field, SymbolicOp.LTE, hi, constraint.priority),
                    u,
                    f"max runtime raised to <= {hi} min",
                )
            elif op == SymbolicOp.GTE:
                lo = max(0, int(val) - delta)
                _add(
                    SymbolicConstraint(field, SymbolicOp.GTE, lo, constraint.priority),
                    u,
                    f"min runtime lowered to >= {lo} min",
                )
            elif op == SymbolicOp.BETWEEN:
                lo, hi = max(0, int(val[0]) - delta), int(val[1]) + delta
                _add(
                    SymbolicConstraint(field, SymbolicOp.BETWEEN, (lo, hi), constraint.priority),
                    u,
                    f"runtime widened to [{lo}, {hi}] min",
                )

    # 4. Conjunctive/Entity DIRECTOR or ACTOR relaxation (AND -> OR -> 2-hop collab)
    elif field in (SymbolicField.DIRECTOR, SymbolicField.ACTOR):
        entities = tuple(val) if isinstance(val, (list, tuple)) else (str(val),)
        if op == SymbolicOp.ALL and len(entities) >= 2:
            _add(
                SymbolicConstraint(field, SymbolicOp.IN, entities, constraint.priority),
                0.30,
                f"conjunction AND relaxed to OR over {list(entities)}",
            )
            _add(
                SymbolicConstraint(field, SymbolicOp.HOP2_COLLAB, entities, constraint.priority),
                0.65,
                f"expanded to 2-hop KG collaborators of {list(entities)}",
            )
        elif op in (SymbolicOp.IN, SymbolicOp.EQ) and entities:
            _add(
                SymbolicConstraint(field, SymbolicOp.HOP2_COLLAB, entities, constraint.priority),
                0.55,
                f"expanded to 2-hop KG collaborators of {list(entities)}",
            )

    # 5. GENRE relaxation via data-driven KG Jaccard similarity (only if non-CORE)
    elif field == SymbolicField.GENRE:
        genres = tuple(val) if isinstance(val, (list, tuple)) else (str(val),)
        if op == SymbolicOp.ALL and len(genres) >= 2:
            _add(
                SymbolicConstraint(field, SymbolicOp.IN, genres, constraint.priority),
                0.25,
                f"genre AND relaxed to OR over {list(genres)}",
            )
        if op in (SymbolicOp.IN, SymbolicOp.ALL) and genres:
            # Find closest KG co-occurring genres
            neighbor_scores: Dict[str, float] = {}
            for g in genres:
                for nb, sim in kg.nearest_genres(g, top_k=3):
                    if nb not in genres:
                        neighbor_scores[nb] = max(neighbor_scores.get(nb, 0.0), sim)
            sorted_nb = sorted(neighbor_scores.items(), key=lambda x: (-x[1], x[0]))
            if sorted_nb:
                top1_nb, top1_sim = sorted_nb[0]
                ext1 = tuple(list(genres) + [top1_nb])
                cost1 = 0.40 + 0.25 * (1.0 - top1_sim)
                _add(
                    SymbolicConstraint(field, SymbolicOp.IN, ext1, constraint.priority),
                    cost1,
                    f"genre widened with KG-nearest '{top1_nb}' (Jaccard={top1_sim:.2f})",
                )
            if len(sorted_nb) >= 2:
                ext_all = tuple(list(genres) + [nb for nb, _ in sorted_nb[:3]])
                mean_sim = sum(sim for _, sim in sorted_nb[:3]) / len(sorted_nb[:3])
                cost2 = 0.60 + 0.25 * (1.0 - mean_sim)
                _add(
                    SymbolicConstraint(field, SymbolicOp.IN, ext_all, constraint.priority),
                    cost2,
                    f"genre widened to {list(ext_all)}",
                )

    # 6. MPAA relaxation (only if non-CORE!)
    elif field == SymbolicField.MPAA and op == SymbolicOp.MAX_MPAA:
        if isinstance(val, int):
            lvl = val
        else:
            _, parsed_lvl = parse_mpaa(str(val))
            lvl = parsed_lvl if parsed_lvl is not None else MPAA_ORDER.get(str(val).upper(), 2)
        if lvl < 4:
            next_lvl = lvl + 1
            lbl = CANONICAL_MPAA_BY_LEVEL[next_lvl]
            _add(
                SymbolicConstraint(field, SymbolicOp.MAX_MPAA, lbl, constraint.priority),
                0.55,
                f"MPAA ceiling relaxed to <= {lbl}",
            )

    # Final lattice element for all non-CORE constraints: DROP (tautology, unit_cost = 1.0)
    _add(
        SymbolicConstraint(field, SymbolicOp.DROP, None, constraint.priority),
        1.0,
        f"dropped {constraint.priority.value} constraint '{constraint.to_human_str()}'",
    )

    return options


def _make_priority_weights(alpha_opt: Optional[float]) -> Dict[PriorityTier, float]:
    if alpha_opt is None:
        return dict(PRIORITY_WEIGHTS)
    w = dict(PRIORITY_WEIGHTS)
    w[PriorityTier.OPTIONAL] = float(alpha_opt)
    return w


class ExactKGRelaxationEngine:
    """Exact Best-First Uniform-Cost Lattice Search (UCS) for Cardinality-Constrained
    Minimum-Cost KG Relaxation.

    Guarantees Theorem 1 (global optimality & completeness) and Theorem 2 (core-inviolability,
    including under arbitrary explicit exclusions E_excl) with zero LLM calls and
    sub-millisecond KG COUNT oracle evaluations.
    """

    def __init__(
        self,
        kg: KnowledgeGraphEngine,
        min_candidates_tau: int = 3,
        max_states_expanded: int = 5000,
        alpha_opt: Optional[float] = None,
    ) -> None:
        self.kg = kg
        self.tau = min_candidates_tau
        self.max_states_expanded = max_states_expanded
        self.priority_weights = _make_priority_weights(alpha_opt)

    def relax(
        self,
        constraints: Sequence[SymbolicConstraint],
        tau: Optional[int] = None,
        exclude_ids: Optional[Set[str]] = None,
    ) -> RelaxationResult:
        t0 = time.perf_counter()
        target_tau = self.tau if tau is None else tau
        orig = list(constraints)
        excl = frozenset(exclude_ids) if exclude_ids else frozenset()
        universe = self.kg.all_ids - excl if excl else self.kg.all_ids

        if not orig:
            return RelaxationResult(
                status="already_satisfied",
                original_constraints=orig,
                relaxed_constraints=orig,
                matched_ids=universe,
                total_cost=0.0,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        # Build finite relaxation lattices and precompute exact KG satisfying sets S_{j, l} \ E_excl
        lattices: List[List[LatticeOption]] = [
            build_relaxation_lattice(self.kg, c, priority_weights=self.priority_weights) for c in orig
        ]
        sat_sets: List[List[FrozenSet[str]]] = [
            [
                (evaluate_symbolic_constraint(self.kg, opt.constraint) - excl)
                if excl
                else evaluate_symbolic_constraint(self.kg, opt.constraint)
                for opt in lat
            ]
            for lat in lattices
        ]
        oracle_calls = sum(len(lat) for lat in lattices)

        # Step 1: Verify CORE feasibility upfront (Theorem 2 & Monotonicity Upper-Bound Pruning)
        core_indices = [j for j, c in enumerate(orig) if c.priority == PriorityTier.CORE]
        core_set: Set[str] = set(universe)
        for j in core_indices:
            core_set.intersection_update(sat_sets[j][0])

        if len(core_set) < target_tau:
            return RelaxationResult(
                status="infeasible_core",
                original_constraints=orig,
                relaxed_constraints=orig,
                matched_ids=frozenset(core_set),
                total_cost=float("inf"),
                oracle_calls=oracle_calls,
                states_expanded=0,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                core_preserved=True,
            )

        # Helper to compute exact intersection for a lattice state vector
        def _eval_state(levels: Tuple[int, ...]) -> FrozenSet[str]:
            nonlocal oracle_calls
            oracle_calls += 1
            chosen = [sat_sets[j][levels[j]] for j in range(len(orig))]
            chosen.sort(key=len)
            inter = set(chosen[0])
            for s in chosen[1:]:
                inter.intersection_update(s)
                if len(inter) < target_tau:
                    return frozenset(inter)
            return frozenset(inter)

        # Check level-0 state first (zero relaxation)
        start_state = tuple(0 for _ in orig)
        start_matches = _eval_state(start_state)
        if len(start_matches) >= target_tau:
            return RelaxationResult(
                status="already_satisfied",
                original_constraints=orig,
                relaxed_constraints=orig,
                matched_ids=start_matches,
                total_cost=0.0,
                oracle_calls=oracle_calls,
                states_expanded=1,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                core_preserved=True,
            )

        # Step 2: Best-First Uniform-Cost Search (min-heap ordered by exact total cost J(C'))
        relaxable_indices = [j for j in range(len(orig)) if len(lattices[j]) > 1]

        heap: List[Tuple[float, int, Tuple[int, ...]]] = [(0.0, 0, start_state)]
        visited: Set[Tuple[int, ...]] = {start_state}
        expanded = 0

        while heap and expanded < self.max_states_expanded:
            cost, num_edits, state = heapq.heappop(heap)
            expanded += 1

            if state != start_state:
                matches = _eval_state(state)
                if len(matches) >= target_tau:
                    relaxed_list = [lattices[j][state[j]].constraint for j in range(len(orig))]
                    steps = [
                        RelaxationStep(
                            index=j,
                            original=orig[j],
                            relaxed=lattices[j][state[j]].constraint,
                            level=state[j],
                            unit_cost=lattices[j][state[j]].unit_cost,
                            weighted_cost=lattices[j][state[j]].weighted_cost,
                            rationale=lattices[j][state[j]].rationale,
                        )
                        for j in range(len(orig))
                        if state[j] > 0
                    ]
                    return RelaxationResult(
                        status="relaxed_optimal",
                        original_constraints=orig,
                        relaxed_constraints=relaxed_list,
                        matched_ids=matches,
                        total_cost=cost,
                        steps=steps,
                        oracle_calls=oracle_calls,
                        states_expanded=expanded,
                        latency_ms=(time.perf_counter() - t0) * 1000.0,
                        core_preserved=True,
                    )

            # Expand single-step successors along each relaxable coordinate
            for j in relaxable_indices:
                nxt_lvl = state[j] + 1
                if nxt_lvl >= len(lattices[j]):
                    continue
                nxt_state = state[:j] + (nxt_lvl,) + state[j + 1 :]
                if nxt_state in visited:
                    continue
                visited.add(nxt_state)
                nxt_cost = sum(lattices[idx][nxt_state[idx]].weighted_cost for idx in relaxable_indices)
                nxt_edits = sum(1 for lvl in nxt_state if lvl > 0)
                heapq.heappush(heap, (round(nxt_cost, 9), nxt_edits, nxt_state))

        # Should not happen when |core_set| >= target_tau unless max_states_expanded hit
        return RelaxationResult(
            status="budget_exhausted",
            original_constraints=orig,
            relaxed_constraints=[
                orig[j] if orig[j].priority == PriorityTier.CORE else lattices[j][-1].constraint
                for j in range(len(orig))
            ],
            matched_ids=frozenset(core_set),
            total_cost=sum(lattices[j][-1].weighted_cost for j in relaxable_indices),
            oracle_calls=oracle_calls,
            states_expanded=expanded,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            core_preserved=True,
        )


class GreedyLatticeRelaxationEngine:
    """Same-lattice Greedy heuristic baseline: operates on the EXACT same finite
    relaxation lattices L(c_j) as ExactKGRelaxationEngine, but advances greedily
    without backtracking (maximizing marginal cardinality gain per incremental cost).
    Isolates exact global optimality from lattice design.
    """

    def __init__(
        self,
        kg: KnowledgeGraphEngine,
        min_candidates_tau: int = 3,
        alpha_opt: Optional[float] = None,
    ) -> None:
        self.kg = kg
        self.tau = min_candidates_tau
        self.priority_weights = _make_priority_weights(alpha_opt)

    def relax(
        self,
        constraints: Sequence[SymbolicConstraint],
        tau: Optional[int] = None,
        exclude_ids: Optional[Set[str]] = None,
    ) -> RelaxationResult:
        t0 = time.perf_counter()
        target_tau = self.tau if tau is None else tau
        orig = list(constraints)
        excl = frozenset(exclude_ids) if exclude_ids else frozenset()
        universe = self.kg.all_ids - excl if excl else self.kg.all_ids

        if not orig:
            return RelaxationResult(
                status="already_satisfied",
                original_constraints=orig,
                relaxed_constraints=orig,
                matched_ids=universe,
                total_cost=0.0,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        lattices = [build_relaxation_lattice(self.kg, c, priority_weights=self.priority_weights) for c in orig]
        sat_sets = [
            [
                (evaluate_symbolic_constraint(self.kg, opt.constraint) - excl)
                if excl
                else evaluate_symbolic_constraint(self.kg, opt.constraint)
                for opt in lat
            ]
            for lat in lattices
        ]
        oracle_calls = sum(len(lat) for lat in lattices)

        core_set: Set[str] = set(universe)
        for j, c in enumerate(orig):
            if c.priority == PriorityTier.CORE:
                core_set.intersection_update(sat_sets[j][0])
        if len(core_set) < target_tau:
            return RelaxationResult(
                status="infeasible_core",
                original_constraints=orig,
                relaxed_constraints=orig,
                matched_ids=frozenset(core_set),
                total_cost=float("inf"),
                oracle_calls=oracle_calls,
                states_expanded=0,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                core_preserved=True,
            )

        def _eval(lvls: List[int]) -> FrozenSet[str]:
            nonlocal oracle_calls
            oracle_calls += 1
            chosen = [sat_sets[j][lvls[j]] for j in range(len(orig))]
            chosen.sort(key=len)
            inter = set(chosen[0])
            for s in chosen[1:]:
                inter.intersection_update(s)
                if not inter:
                    return frozenset()
            return frozenset(inter)

        state = [0] * len(orig)
        cur_matches = _eval(state)
        expanded = 1
        if len(cur_matches) >= target_tau:
            return RelaxationResult(
                status="already_satisfied",
                original_constraints=orig,
                relaxed_constraints=orig,
                matched_ids=cur_matches,
                total_cost=0.0,
                oracle_calls=oracle_calls,
                states_expanded=expanded,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                core_preserved=True,
            )

        relaxable = [j for j in range(len(orig)) if len(lattices[j]) > 1]
        while len(cur_matches) < target_tau:
            best_j = -1
            best_key = (-1.0, 0.0, 0)
            best_matches: FrozenSet[str] = cur_matches
            cur_cnt = len(cur_matches)
            for j in relaxable:
                if state[j] + 1 >= len(lattices[j]):
                    continue
                cand = list(state)
                cand[j] += 1
                m_cand = _eval(cand)
                gain = max(len(m_cand) - cur_cnt, 0)
                delta_cost = max(
                    lattices[j][cand[j]].weighted_cost - lattices[j][state[j]].weighted_cost,
                    1e-6,
                )
                # Prefer highest marginal gain per unit cost; tie-break by cheaper step
                key = ((gain + 1e-3) / delta_cost, -delta_cost, -j)
                if key > best_key:
                    best_key = key
                    best_j = j
                    best_matches = m_cand
            if best_j < 0:
                break
            state[best_j] += 1
            cur_matches = best_matches
            expanded += 1

        total_cost = sum(lattices[j][state[j]].weighted_cost for j in relaxable)
        relaxed_list = [lattices[j][state[j]].constraint for j in range(len(orig))]
        steps = [
            RelaxationStep(
                index=j,
                original=orig[j],
                relaxed=lattices[j][state[j]].constraint,
                level=state[j],
                unit_cost=lattices[j][state[j]].unit_cost,
                weighted_cost=lattices[j][state[j]].weighted_cost,
                rationale=lattices[j][state[j]].rationale,
            )
            for j in range(len(orig))
            if state[j] > 0
        ]
        return RelaxationResult(
            status="relaxed_optimal" if len(cur_matches) >= target_tau else "budget_exhausted",
            original_constraints=orig,
            relaxed_constraints=relaxed_list,
            matched_ids=cur_matches,
            total_cost=total_cost,
            steps=steps,
            oracle_calls=oracle_calls,
            states_expanded=expanded,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            core_preserved=True,
        )


class FastDiagLatticeRelaxationEngine:
    """Same-lattice Lexicographic Priority-Ordered Minimal Diagnosis baseline (FastDiag-style):
    operates on the EXACT same relaxation lattices L(c_j), stepping constraints in
    lexicographic priority order (OPTIONAL before SOFT, ordered by field salience)
    followed by a backward minimal-diagnosis tightening pass.
    """

    FIELD_DROP_ORDER: Dict[SymbolicField, int] = {
        SymbolicField.STUDIO: 0,
        SymbolicField.AWARDS: 1,
        SymbolicField.LANGUAGE: 2,
        SymbolicField.COUNTRY: 3,
        SymbolicField.RUNTIME: 4,
        SymbolicField.IMDB_RATING: 5,
        SymbolicField.YEAR: 6,
        SymbolicField.WRITER: 7,
        SymbolicField.ACTOR: 8,
        SymbolicField.DIRECTOR: 9,
        SymbolicField.MPAA: 10,
        SymbolicField.GENRE: 11,
    }

    def __init__(
        self,
        kg: KnowledgeGraphEngine,
        min_candidates_tau: int = 3,
        alpha_opt: Optional[float] = None,
    ) -> None:
        self.kg = kg
        self.tau = min_candidates_tau
        self.priority_weights = _make_priority_weights(alpha_opt)

    def relax(
        self,
        constraints: Sequence[SymbolicConstraint],
        tau: Optional[int] = None,
        exclude_ids: Optional[Set[str]] = None,
    ) -> RelaxationResult:
        t0 = time.perf_counter()
        target_tau = self.tau if tau is None else tau
        orig = list(constraints)
        excl = frozenset(exclude_ids) if exclude_ids else frozenset()
        universe = self.kg.all_ids - excl if excl else self.kg.all_ids

        if not orig:
            return RelaxationResult(
                status="already_satisfied",
                original_constraints=orig,
                relaxed_constraints=orig,
                matched_ids=universe,
                total_cost=0.0,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        lattices = [build_relaxation_lattice(self.kg, c, priority_weights=self.priority_weights) for c in orig]
        sat_sets = [
            [
                (evaluate_symbolic_constraint(self.kg, opt.constraint) - excl)
                if excl
                else evaluate_symbolic_constraint(self.kg, opt.constraint)
                for opt in lat
            ]
            for lat in lattices
        ]
        oracle_calls = sum(len(lat) for lat in lattices)

        core_set: Set[str] = set(universe)
        for j, c in enumerate(orig):
            if c.priority == PriorityTier.CORE:
                core_set.intersection_update(sat_sets[j][0])
        if len(core_set) < target_tau:
            return RelaxationResult(
                status="infeasible_core",
                original_constraints=orig,
                relaxed_constraints=orig,
                matched_ids=frozenset(core_set),
                total_cost=float("inf"),
                oracle_calls=oracle_calls,
                states_expanded=0,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                core_preserved=True,
            )

        def _eval(lvls: List[int]) -> FrozenSet[str]:
            nonlocal oracle_calls
            oracle_calls += 1
            chosen = [sat_sets[j][lvls[j]] for j in range(len(orig))]
            chosen.sort(key=len)
            inter = set(chosen[0])
            for s in chosen[1:]:
                inter.intersection_update(s)
                if len(inter) < target_tau:
                    return frozenset(inter)
            return frozenset(inter)

        state = [0] * len(orig)
        cur_matches = _eval(state)
        expanded = 1
        if len(cur_matches) >= target_tau:
            return RelaxationResult(
                status="already_satisfied",
                original_constraints=orig,
                relaxed_constraints=orig,
                matched_ids=cur_matches,
                total_cost=0.0,
                oracle_calls=oracle_calls,
                states_expanded=expanded,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                core_preserved=True,
            )

        order = sorted(
            [j for j in range(len(orig)) if len(lattices[j]) > 1],
            key=lambda j: (
                0 if orig[j].priority == PriorityTier.OPTIONAL else 1,
                self.FIELD_DROP_ORDER.get(orig[j].field, 99),
            ),
        )
        # Forward lexicographic lattice relaxation
        for j in order:
            while state[j] + 1 < len(lattices[j]) and len(cur_matches) < target_tau:
                state[j] += 1
                cur_matches = _eval(state)
                expanded += 1
            if len(cur_matches) >= target_tau:
                break

        # Backward minimal-diagnosis tightening (remove redundant relaxations in reverse priority order)
        if len(cur_matches) >= target_tau:
            for j in order:
                while state[j] > 0:
                    state[j] -= 1
                    test_m = _eval(state)
                    expanded += 1
                    if len(test_m) >= target_tau:
                        cur_matches = test_m
                    else:
                        state[j] += 1
                        break

        total_cost = sum(lattices[j][state[j]].weighted_cost for j in order)
        relaxed_list = [lattices[j][state[j]].constraint for j in range(len(orig))]
        steps = [
            RelaxationStep(
                index=j,
                original=orig[j],
                relaxed=lattices[j][state[j]].constraint,
                level=state[j],
                unit_cost=lattices[j][state[j]].unit_cost,
                weighted_cost=lattices[j][state[j]].weighted_cost,
                rationale=lattices[j][state[j]].rationale,
            )
            for j in range(len(orig))
            if state[j] > 0
        ]
        return RelaxationResult(
            status="relaxed_optimal" if len(cur_matches) >= target_tau else "budget_exhausted",
            original_constraints=orig,
            relaxed_constraints=relaxed_list,
            matched_ids=cur_matches,
            total_cost=total_cost,
            steps=steps,
            oracle_calls=oracle_calls,
            states_expanded=expanded,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            core_preserved=True,
        )


class StaticSequentialRelaxationEngine:
    """MACS-style baseline: drops non-core constraints one by one in a fixed static priority order.

    Used as a direct experimental baseline to demonstrate why Exact Minimum-Cost
    KG-Cardinality Relaxation achieves lower relaxation cost and higher intent fidelity.
    """

    FIELD_DROP_ORDER: Dict[SymbolicField, int] = {
        SymbolicField.STUDIO: 0,
        SymbolicField.AWARDS: 1,
        SymbolicField.LANGUAGE: 2,
        SymbolicField.COUNTRY: 3,
        SymbolicField.RUNTIME: 4,
        SymbolicField.IMDB_RATING: 5,
        SymbolicField.YEAR: 6,
        SymbolicField.WRITER: 7,
        SymbolicField.ACTOR: 8,
        SymbolicField.DIRECTOR: 9,
        SymbolicField.MPAA: 10,
        SymbolicField.GENRE: 11,
    }

    def __init__(
        self,
        kg: KnowledgeGraphEngine,
        min_candidates_tau: int = 3,
        alpha_opt: Optional[float] = None,
    ) -> None:
        self.kg = kg
        self.tau = min_candidates_tau
        self.priority_weights = _make_priority_weights(alpha_opt)

    def relax(
        self,
        constraints: Sequence[SymbolicConstraint],
        tau: Optional[int] = None,
        exclude_ids: Optional[Set[str]] = None,
    ) -> RelaxationResult:
        t0 = time.perf_counter()
        target_tau = self.tau if tau is None else tau
        orig = list(constraints)
        excl = frozenset(exclude_ids) if exclude_ids else frozenset()
        universe = self.kg.all_ids - excl if excl else self.kg.all_ids

        if not orig:
            return RelaxationResult(
                status="already_satisfied",
                original_constraints=orig,
                relaxed_constraints=orig,
                matched_ids=universe,
                total_cost=0.0,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        sat_base = [
            (evaluate_symbolic_constraint(self.kg, c) - excl) if excl else evaluate_symbolic_constraint(self.kg, c)
            for c in orig
        ]
        oracle_calls = len(orig)

        def _intersect_active(active_flags: List[bool]) -> FrozenSet[str]:
            nonlocal oracle_calls
            oracle_calls += 1
            sets = [sat_base[j] for j, on in enumerate(active_flags) if on]
            if not sets:
                return universe
            sets.sort(key=len)
            inter = set(sets[0])
            for s in sets[1:]:
                inter.intersection_update(s)
            return frozenset(inter)

        active = [True] * len(orig)
        matches = _intersect_active(active)
        if len(matches) >= target_tau:
            return RelaxationResult(
                status="already_satisfied",
                original_constraints=orig,
                relaxed_constraints=orig,
                matched_ids=matches,
                total_cost=0.0,
                oracle_calls=oracle_calls,
                states_expanded=1,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        # Static drop schedule: OPTIONAL first, then SOFT, ordered by FIELD_DROP_ORDER
        drop_order = sorted(
            [j for j, c in enumerate(orig) if c.priority != PriorityTier.CORE],
            key=lambda j: (
                0 if orig[j].priority == PriorityTier.OPTIONAL else 1,
                self.FIELD_DROP_ORDER.get(orig[j].field, 99),
            ),
        )

        steps: List[RelaxationStep] = []
        total_cost = 0.0
        for idx in drop_order:
            active[idx] = False
            alpha = self.priority_weights[orig[idx].priority]
            dropped = SymbolicConstraint(orig[idx].field, SymbolicOp.DROP, None, orig[idx].priority)
            total_cost += alpha * 1.0
            steps.append(
                RelaxationStep(
                    index=idx,
                    original=orig[idx],
                    relaxed=dropped,
                    level=1,
                    unit_cost=1.0,
                    weighted_cost=alpha * 1.0,
                    rationale=f"statically dropped {orig[idx].to_human_str()}",
                )
            )
            matches = _intersect_active(active)
            if len(matches) >= target_tau:
                relaxed_list = [
                    orig[j] if active[j] else SymbolicConstraint(orig[j].field, SymbolicOp.DROP, None, orig[j].priority)
                    for j in range(len(orig))
                ]
                return RelaxationResult(
                    status="relaxed_optimal",
                    original_constraints=orig,
                    relaxed_constraints=relaxed_list,
                    matched_ids=matches,
                    total_cost=total_cost,
                    steps=steps,
                    oracle_calls=oracle_calls,
                    states_expanded=len(steps) + 1,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    core_preserved=True,
                )

        return RelaxationResult(
            status="infeasible_core",
            original_constraints=orig,
            relaxed_constraints=orig,
            matched_ids=matches,
            total_cost=float("inf"),
            steps=steps,
            oracle_calls=oracle_calls,
            states_expanded=len(steps) + 1,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            core_preserved=True,
        )
