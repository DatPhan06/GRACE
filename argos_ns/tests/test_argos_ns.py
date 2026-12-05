"""Comprehensive unit & theorem-verification test suite for ARGOS-NS."""

from __future__ import annotations

import itertools
from pathlib import Path
from typing import List

try:
    import pytest
except ImportError:
    class _DummyPytest:
        @staticmethod
        def fixture(*args, **kwargs):
            def _dec(fn):
                return fn
            return _dec
    pytest = _DummyPytest()  # type: ignore[assignment]

from argos_ns.benchmark.build_hard_const import (
    build_crs_hardconst_benchmark,
    build_crs_hardconst_natural,
)
from argos_ns.constraints.models import (
    ConstraintSet,
    PriorityTier,
    SymbolicConstraint,
    SymbolicField,
    SymbolicOp,
)
from argos_ns.constraints.relaxation import (
    ExactKGRelaxationEngine,
    FastDiagLatticeRelaxationEngine,
    GreedyLatticeRelaxationEngine,
    StaticSequentialRelaxationEngine,
    build_relaxation_lattice,
)
from argos_ns.constraints.verifier import (
    NeuroSymbolicVerifier,
    evaluate_constraint_conjunction,
    evaluate_symbolic_constraint,
)
from argos_ns.eval.metrics import compute_external_gold_relaxation_cost, evaluate_hardconst_record
from argos_ns.eval.stats import holm_bonferroni_adjust
from argos_ns.kg.engine import KnowledgeGraphEngine
from argos_ns.llm.backend import RuleBasedFallbackBackend
from argos_ns.pipeline import ARGOSNSPipeline, PRESET_CONFIGS, SessionConstraintState
from argos_ns.reranking.decoupled import DecoupledReranker
from argos_ns.retrieval.collaborative import CollaborativeRetriever, strip_target_turn_causal
from argos_ns.retrieval.hybrid import HybridRetriever
from argos_ns.retrieval.neural_cf import DualSpaceSBProjector
from argos_ns.retrieval.qpp_router import QPPRouter, compute_stream_signals
from argos_ns.retrieval.semantic import SemanticRetriever

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def inspired_kg() -> KnowledgeGraphEngine:
    return KnowledgeGraphEngine.from_inspired(REPO_ROOT, enrich_long_plot=False)


@pytest.fixture(scope="module")
def redial_kg() -> KnowledgeGraphEngine:
    return KnowledgeGraphEngine.from_redial(REPO_ROOT)


def test_kg_loading_and_title_rescue(redial_kg: KnowledgeGraphEngine, inspired_kg: KnowledgeGraphEngine) -> None:
    # ReDial should rescue missing titles from raw CSV so total movies >= 6,300
    assert len(redial_kg.movies) >= 6300
    # INSPIRED has 16,684 rich movies
    assert len(inspired_kg.movies) >= 16000
    # Article-stripped title lookup: "Matrix" -> "The Matrix"
    assert len(inspired_kg.resolve_title("Matrix (1999)")) > 0 or len(inspired_kg.resolve_title("The Matrix")) > 0
    # KG-derived Jaccard genre similarity should be symmetric & in [0, 1]
    assert 0.0 <= inspired_kg.genre_similarity["horror"]["thriller"] <= 1.0
    assert abs(
        inspired_kg.genre_similarity["horror"]["thriller"]
        - inspired_kg.genre_similarity["thriller"]["horror"]
    ) < 1e-12


def test_theorem1_exact_global_optimality_vs_bruteforce(inspired_kg: KnowledgeGraphEngine) -> None:
    """Theorem 1 Verification: ExactKGRelaxationEngine MUST match brute-force global
    minimum cost over the full Cartesian product of finite lattices on 100% of test cases.
    """
    tau = 3
    relaxer = ExactKGRelaxationEngine(inspired_kg, min_candidates_tau=tau)
    queries, _ = build_crs_hardconst_benchmark(
        inspired_kg,
        seed=123,
        tau=tau,
        target_counts={
            "C1_conjunctive": 5,
            "C2_exclusion": 5,
            "C3_multihop": 5,
            "C4_overconstrained_soft": 25,
            "C5_entity_conflict": 15,
            "C6_core_infeasible": 5,
        },
        num_multiturn=8,
    )

    checked = 0
    for q in queries:
        if q.category not in ("C4_overconstrained_soft", "C5_entity_conflict"):
            continue
        cs = q.to_constraint_set().symbolic
        res = relaxer.relax(cs, tau=tau)
        assert res.status == "relaxed_optimal"
        assert len(res.matched_ids) >= tau
        assert res.core_preserved is True

        # Exhaustive brute-force minimum cost over full Cartesian product
        lattices = [build_relaxation_lattice(inspired_kg, c) for c in cs]
        sat_sets = [[evaluate_symbolic_constraint(inspired_kg, opt.constraint) for opt in lat] for lat in lattices]
        best_bf_cost = float("inf")
        for combo in itertools.product(*[range(len(lat)) for lat in lattices]):
            cost = sum(lattices[j][combo[j]].weighted_cost for j in range(len(cs)))
            if cost >= best_bf_cost - 1e-12:
                continue
            inter = set(sat_sets[0][combo[0]])
            for j in range(1, len(cs)):
                inter.intersection_update(sat_sets[j][combo[j]])
                if len(inter) < tau:
                    break
            if len(inter) >= tau and cost < best_bf_cost:
                best_bf_cost = cost

        assert abs(res.total_cost - best_bf_cost) < 1e-9, (
            f"Optimality violation on {q.query_id}: solver={res.total_cost} vs brute_force={best_bf_cost}"
        )
        checked += 1

    assert checked >= 30


def test_theorem2_provable_core_inviolability(inspired_kg: KnowledgeGraphEngine) -> None:
    """Theorem 2 Verification: CORE constraints must NEVER be violated, even under infeasible queries."""
    relaxer = ExactKGRelaxationEngine(inspired_kg, min_candidates_tau=3)
    # Contradictory core query: G-rated AND both Horror & Western
    cs = [
        SymbolicConstraint(SymbolicField.GENRE, SymbolicOp.ALL, ("horror", "western"), PriorityTier.CORE),
        SymbolicConstraint(SymbolicField.MPAA, SymbolicOp.MAX_MPAA, "G", PriorityTier.CORE),
        SymbolicConstraint(SymbolicField.YEAR, SymbolicOp.GTE, 2010, PriorityTier.SOFT),
    ]
    res = relaxer.relax(cs, tau=3)
    assert res.status == "infeasible_core"
    assert res.core_preserved is True
    assert len(res.matched_ids) < 3
    # Every returned movie (if any) MUST strictly satisfy ALL core constraints
    core_sat = evaluate_constraint_conjunction(inspired_kg, [c for c in cs if c.priority == PriorityTier.CORE])
    assert res.matched_ids.issubset(core_sat)


def test_exact_bnb_dominates_static_macs_relaxation(inspired_kg: KnowledgeGraphEngine) -> None:
    """Exact minimum-cost B&B relaxation must have <= cost than static MACS dropping on every query
    and strictly lower average cost overall.
    """
    tau = 3
    exact = ExactKGRelaxationEngine(inspired_kg, min_candidates_tau=tau)
    static = StaticSequentialRelaxationEngine(inspired_kg, min_candidates_tau=tau)

    queries, _ = build_crs_hardconst_benchmark(
        inspired_kg,
        seed=77,
        tau=tau,
        target_counts={
            "C1_conjunctive": 2,
            "C2_exclusion": 2,
            "C3_multihop": 2,
            "C4_overconstrained_soft": 30,
            "C5_entity_conflict": 20,
            "C6_core_infeasible": 2,
        },
        num_multiturn=4,
    )
    exact_costs: List[float] = []
    static_costs: List[float] = []
    for q in queries:
        if q.category not in ("C4_overconstrained_soft", "C5_entity_conflict"):
            continue
        cs = q.to_constraint_set().symbolic
        r_ex = exact.relax(cs, tau=tau)
        r_st = static.relax(cs, tau=tau)
        assert r_ex.total_cost <= r_st.total_cost + 1e-9
        exact_costs.append(r_ex.total_cost)
        static_costs.append(r_st.total_cost)

    assert sum(exact_costs) / len(exact_costs) < sum(static_costs) / len(static_costs)


def test_bugfix_recall50_and_full_metadata_verifier(inspired_kg: KnowledgeGraphEngine) -> None:
    """Verify legacy bugs are completely resolved:
    1) Recall@50 returns full 50 ranked movies (not truncated at 20).
    2) Symbolic verifier checks director, MPAA, year, IMDb, and genre exclusions accurately.
    """
    sem = SemanticRetriever(inspired_kg, backend="tfidf")
    collab = CollaborativeRetriever(inspired_kg)
    ret = HybridRetriever(inspired_kg, sem, collab, QPPRouter("qpp_zeroshot"), n_per_stream=100, pool_size=200)
    rr = DecoupledReranker(inspired_kg, cross_encoder_model=None, use_cross_encoder=False, use_llm_stage2=False)
    llm = RuleBasedFallbackBackend(inspired_kg)

    pipe = ARGOSNSPipeline(inspired_kg, ret, rr, llm, PRESET_CONFIGS["argos_ns"])
    out = pipe.run_turn("USER: I love action and sci-fi movies after 2000", top_k=50)
    assert len(out.ranked_ids) == 50

    # Verify strict MPAA <= PG & NOT_IN horror enforcement
    ver = NeuroSymbolicVerifier(inspired_kg, min_valid_threshold=3)
    cs = ConstraintSet(
        symbolic=[
            SymbolicConstraint(SymbolicField.MPAA, SymbolicOp.MAX_MPAA, "PG", PriorityTier.CORE),
            SymbolicConstraint(SymbolicField.GENRE, SymbolicOp.NOT_IN, ("horror",), PriorityTier.CORE),
        ]
    )
    rep = ver.verify(out.candidate_pool_ids, cs)
    for mid in rep.approved_ids:
        node = inspired_kg.movies[mid]
        assert node.mpaa_level is not None and node.mpaa_level <= 1
        assert "horror" not in node.genres


def test_multiturn_session_state_operations() -> None:
    """Verify MACS-parity multi-turn state operations: accumulation, overwrite, exclusion reversal."""
    st = SessionConstraintState()
    # Turn 1: Action, after 2015, NO romance
    st.update(
        ConstraintSet(
            symbolic=[
                SymbolicConstraint(SymbolicField.GENRE, SymbolicOp.IN, ("action",), PriorityTier.CORE),
                SymbolicConstraint(SymbolicField.YEAR, SymbolicOp.GTE, 2015, PriorityTier.SOFT),
                SymbolicConstraint(SymbolicField.GENRE, SymbolicOp.NOT_IN, ("romance",), PriorityTier.CORE),
            ]
        )
    )
    assert len(st.symbolic) == 3

    # Turn 2: Overwrite year >= 2000 & accumulate rating >= 7.5
    st.update(
        ConstraintSet(
            symbolic=[
                SymbolicConstraint(SymbolicField.YEAR, SymbolicOp.GTE, 2000, PriorityTier.SOFT),
                SymbolicConstraint(SymbolicField.IMDB_RATING, SymbolicOp.GTE, 7.5, PriorityTier.SOFT),
            ]
        )
    )
    years = [c for c in st.symbolic if c.field == SymbolicField.YEAR]
    assert len(years) == 1 and years[0].value == 2000

    # Turn 3: Exclusion reversal ("actually romance is fine!")
    cur = st.update(
        ConstraintSet(
            symbolic=[
                SymbolicConstraint(SymbolicField.GENRE, SymbolicOp.IN, ("romance",), PriorityTier.CORE),
            ]
        ),
        lifted_exclusions=[(SymbolicField.GENRE, "romance")],
    )
    not_ins = [c for c in cur.symbolic if c.op == SymbolicOp.NOT_IN]
    assert len(not_ins) == 0


def test_qpp_router_prevents_empty_stream_dilution() -> None:
    """Proposition 3 check: empty stream MUST receive exact 0.0 weight in QPP modes."""
    router = QPPRouter(mode="qpp_zeroshot")
    signals = {
        "sem": compute_stream_signals("sem", [("1", 0.9), ("2", 0.7), ("3", 0.5)]),
        "con": compute_stream_signals("con", []),  # empty stream!
        "col": compute_stream_signals("col", [("1", 5.0), ("4", 1.2), ("5", 0.8)]),
    }
    w = router.predict_weights(signals, num_symbolic_constraints=0, num_seed_movies=2, num_semantic_queries=2)
    assert w["con"] == 0.0
    assert abs(w["sem"] + w["con"] + w["col"] - 1.0) < 1e-9
    assert w["sem"] > 0.0 and w["col"] > 0.0


def test_run_batch_matches_run_turn(inspired_kg: KnowledgeGraphEngine) -> None:
    """Verify batched pipeline execution produces identical ranked outputs to serial run_turn."""
    sem = SemanticRetriever(inspired_kg, backend="tfidf")
    col = CollaborativeRetriever(inspired_kg)
    router = QPPRouter(mode="qpp_zeroshot")
    retriever = HybridRetriever(inspired_kg, sem, col, router)
    llm = RuleBasedFallbackBackend(inspired_kg)
    reranker = DecoupledReranker(inspired_kg, cross_encoder_model=None, llm_backend=llm, use_cross_encoder=False, use_llm_stage2=False)

    test_inputs = [
        {"conversation": "I want a great sci-fi movie after 2010, no horror please.", "top_k": 50},
        {"conversation": "Looking for a comedy movie rated above 7.5 for kids.", "top_k": 50},
        {"conversation": "I loved Inception (2010) and Interstellar (2014), suggest something similar.", "top_k": 50},
    ]

    for cfg_name in ("argos_ns", "grace_local", "argos_v1", "macs_style"):
        pipe = ARGOSNSPipeline(inspired_kg, retriever, reranker, llm, PRESET_CONFIGS[cfg_name])
        serial = [pipe.run_turn(conversation=x["conversation"], top_k=x["top_k"]) for x in test_inputs]
        batched = pipe.run_batch(test_inputs)
        assert len(batched) == len(serial)
        for s_res, b_res in zip(serial, batched):
            assert b_res.ranked_ids == s_res.ranked_ids, f"Mismatch in {cfg_name}!"
            assert b_res.relaxation_triggered == s_res.relaxation_triggered


def test_tier_gated_verifier_preserves_core_and_soft_recall(inspired_kg: KnowledgeGraphEngine) -> None:
    """Verify Tier-Gated Neuro-Symbolic Verification:
    1) Single casual OPTIONAL genre preference preserves full pool recall (hard_enforced=False).
    2) Explicit CORE / NOT_IN / multi-constraint queries ALWAYS trigger strict hard verification (Theorem 2).
    """
    ver = NeuroSymbolicVerifier(inspired_kg, min_valid_threshold=3)
    sample_pool = list(inspired_kg.movies.keys())[:200]

    # Case 1: Single casual optional genre mention in open chat -> preserve recall
    casual_cs = ConstraintSet(
        symbolic=[SymbolicConstraint(SymbolicField.GENRE, SymbolicOp.IN, ("horror",), PriorityTier.OPTIONAL)]
    )
    rep_casual = ver.verify(sample_pool, casual_cs, tier_gated=True, force_hard=False)
    assert rep_casual.hard_enforced is False
    assert len(rep_casual.approved_ids) == len(sample_pool)

    # Same constraint with tier_gated=False (ablation) MUST hard filter
    rep_hard_ablation = ver.verify(sample_pool, casual_cs, tier_gated=False, force_hard=False)
    assert rep_hard_ablation.hard_enforced is True
    assert all("horror" in inspired_kg.movies[m].genres for m in rep_hard_ablation.approved_ids)

    # Case 2: Explicit NOT_IN or CORE or multi-constraint MUST ALWAYS hard-enforce even with tier_gated=True
    excl_cs = ConstraintSet(
        symbolic=[SymbolicConstraint(SymbolicField.GENRE, SymbolicOp.NOT_IN, ("horror",), PriorityTier.SOFT)]
    )
    rep_excl = ver.verify(sample_pool, excl_cs, tier_gated=True, force_hard=False)
    assert rep_excl.hard_enforced is True
    assert all("horror" not in inspired_kg.movies[m].genres for m in rep_excl.approved_ids)

    multi_cs = ConstraintSet(
        symbolic=[
            SymbolicConstraint(SymbolicField.GENRE, SymbolicOp.IN, ("action",), PriorityTier.SOFT),
            SymbolicConstraint(SymbolicField.YEAR, SymbolicOp.GTE, 2005, PriorityTier.SOFT),
            SymbolicConstraint(SymbolicField.IMDB_RATING, SymbolicOp.GTE, 7.0, PriorityTier.SOFT),
        ]
    )
    rep_multi = ver.verify(sample_pool, multi_cs, tier_gated=True, force_hard=False)
    assert rep_multi.hard_enforced is True
    for m in rep_multi.approved_ids:
        node = inspired_kg.movies[m]
        assert "action" in node.genres and (node.year is not None and node.year >= 2005) and (node.imdb_rating is not None and node.imdb_rating >= 7.0)

    # Case 3: 2-hop collaborator role fallback (director passed in actor field resolves cleanly)
    top_dir = next(d for d, s in inspired_kg.by_director.items() if len(s) >= 5 and d not in inspired_kg.by_actor)
    c_hop_mis = SymbolicConstraint(SymbolicField.ACTOR, SymbolicOp.HOP2_COLLAB, (top_dir,), PriorityTier.CORE)
    c_hop_ok = SymbolicConstraint(SymbolicField.DIRECTOR, SymbolicOp.HOP2_COLLAB, (top_dir,), PriorityTier.CORE)
    assert evaluate_symbolic_constraint(inspired_kg, c_hop_mis) == evaluate_symbolic_constraint(inspired_kg, c_hop_ok)
    assert len(evaluate_symbolic_constraint(inspired_kg, c_hop_ok)) > 0


def test_generative_refine_strictly_respects_theorem2_hard_set(inspired_kg: KnowledgeGraphEngine) -> None:
    """Verify Stage-6 Generative Refinement (Par+) NEVER introduces out-of-catalog items or
    movies violating the verified hard-constraint feasible set M_G(C*) (Theorem 2).
    """
    sem = SemanticRetriever(inspired_kg, backend="tfidf")
    col = CollaborativeRetriever(inspired_kg)
    ret = HybridRetriever(inspired_kg, sem, col, QPPRouter("qpp_zeroshot"))
    llm = RuleBasedFallbackBackend(inspired_kg)
    rr = DecoupledReranker(inspired_kg, cross_encoder_model=None, llm_backend=llm, use_cross_encoder=False, use_llm_stage2=True)
    pipe = ARGOSNSPipeline(inspired_kg, ret, rr, llm, PRESET_CONFIGS["argos_ns"])

    # Hard constraint: NO horror, MPAA <= PG
    cs = [
        SymbolicConstraint(SymbolicField.GENRE, SymbolicOp.NOT_IN, ("horror",), PriorityTier.CORE),
        SymbolicConstraint(SymbolicField.MPAA, SymbolicOp.MAX_MPAA, "PG", PriorityTier.CORE),
    ]
    allowed = set(evaluate_constraint_conjunction(inspired_kg, cs))
    valid_sample = sorted(allowed)[:30]
    # Pick a guaranteed horror R-rated movie to inject as a rogue Par+ suggestion
    rogue_titles = ["Nonexistent Hallucinated Movie (2099)"]
    for mid, node in inspired_kg.movies.items():
        if "horror" in node.genres and mid not in allowed:
            rogue_titles.append(node.display_title)
            break
    # Also include 2 valid movies from allowed
    rogue_titles.extend(inspired_kg.movies[m].display_title for m in valid_sample[:2])

    fused = pipe._fuse_generative_refine(
        verified_ids=valid_sample,
        raw_par_plus_titles=rogue_titles,
        excl_ids=set(),
        seen_ids=set(),
        allowed_hard_set=allowed,
        k_out=20,
    )
    assert len(fused) == 20
    assert all(mid in allowed for mid in fused)
    assert all(mid in inspired_kg.movies for mid in fused)


def test_theorem2_exclude_ids_scott_cooper_counterexample_fixed(inspired_kg: KnowledgeGraphEngine) -> None:
    """P0-2 Regression Test: When exclude_ids exhausts ALL films of a CORE director
    (e.g., Scott Cooper), BOTH the exact solver AND every pipeline mode (run_turn & run_batch,
    generative_refine, stage1_only, decoupled, none) MUST return ZERO core-violating or
    excluded items!
    """
    sc_films = sorted(inspired_kg.by_director.get("scott cooper", ()))
    assert len(sc_films) >= 3, "Expected Scott Cooper films in INSPIRED KG"

    cs = ConstraintSet(
        symbolic=[
            SymbolicConstraint(SymbolicField.DIRECTOR, SymbolicOp.IN, ("scott cooper",), PriorityTier.CORE),
            SymbolicConstraint(SymbolicField.YEAR, SymbolicOp.GTE, 2025, PriorityTier.SOFT),
        ]
    )

    # 1. Solver itself must certify infeasible_core under exclude_ids
    exact = ExactKGRelaxationEngine(inspired_kg, min_candidates_tau=3)
    res_rel = exact.relax(cs.symbolic, tau=3, exclude_ids=set(sc_films))
    assert res_rel.status == "infeasible_core"
    assert len(res_rel.matched_ids) == 0
    assert res_rel.core_preserved is True

    # 2. Full pipeline (both run_turn and run_batch) across reranker modes must return 0 violating items!
    sem = SemanticRetriever(inspired_kg, backend="tfidf")
    col = CollaborativeRetriever(inspired_kg)
    ret = HybridRetriever(inspired_kg, sem, col, QPPRouter("qpp_zeroshot"))
    llm = RuleBasedFallbackBackend(inspired_kg)
    rr = DecoupledReranker(inspired_kg, cross_encoder_model=None, llm_backend=llm, use_cross_encoder=False, use_llm_stage2=False)

    for cfg_name in ("argos_ns", "ablation_stage1_only", "ablation_listwise_rerank", "greedy_lattice", "fastdiag_lattice", "macs_style"):
        pipe = ARGOSNSPipeline(inspired_kg, ret, rr, llm, PRESET_CONFIGS[cfg_name])
        out_turn = pipe.run_turn(
            conversation="USER: Strictly a Scott Cooper movie after 2025.",
            explicit_constraints=cs,
            exclude_ids=sc_films,
            top_k=5,
        )
        assert out_turn.ranked_ids == [], f"Theorem 2 breach in run_turn ({cfg_name}): {out_turn.ranked_ids}"

        out_batch = pipe.run_batch(
            [
                {
                    "conversation": "USER: Strictly a Scott Cooper movie after 2025.",
                    "explicit_constraints": cs,
                    "exclude_ids": sc_films,
                    "top_k": 5,
                }
            ]
        )[0]
        assert out_batch.ranked_ids == [], f"Theorem 2 breach in run_batch ({cfg_name}): {out_batch.ranked_ids}"


def test_definition1_exhaustive_hop2_monotonicity(
    redial_kg: KnowledgeGraphEngine, inspired_kg: KnowledgeGraphEngine
) -> None:
    """P0-2 Regression Test: Definition 1(3) set-inclusion monotonicity M_G(c^(l)) <= M_G(c^(l+1))
    MUST hold for 100.0% of ALL directors and actors across BOTH ReDial and INSPIRED KGs!
    """
    for kg in (redial_kg, inspired_kg):
        for d, d_films in kg.by_director.items():
            hop2 = kg.movies_by_collaborators_of(d, entity_role="director")
            assert d_films.issubset(hop2), f"Director monotonicity violation on {kg.dataset_name}: {d}"
        for a, a_films in kg.by_actor.items():
            hop2 = kg.movies_by_collaborators_of(a, entity_role="actor")
            assert a_films.issubset(hop2), f"Actor monotonicity violation on {kg.dataset_name}: {a}"


def test_same_lattice_solvers_and_exact_ucs_dominance(inspired_kg: KnowledgeGraphEngine) -> None:
    """P0-4 Verification: Greedy-Lattice and FastDiag-Lattice operate on the exact same
    lattice as Exact-UCS, always preserve CORE constraints, and Exact-UCS achieves <= cost
    on every query.
    """
    tau = 3
    exact = ExactKGRelaxationEngine(inspired_kg, min_candidates_tau=tau)
    greedy = GreedyLatticeRelaxationEngine(inspired_kg, min_candidates_tau=tau)
    fastdiag = FastDiagLatticeRelaxationEngine(inspired_kg, min_candidates_tau=tau)
    static = StaticSequentialRelaxationEngine(inspired_kg, min_candidates_tau=tau)

    queries, _ = build_crs_hardconst_benchmark(
        inspired_kg,
        seed=99,
        tau=tau,
        target_counts={
            "C1_conjunctive": 2,
            "C2_exclusion": 2,
            "C3_multihop": 2,
            "C4_overconstrained_soft": 25,
            "C5_entity_conflict": 20,
            "C6_core_infeasible": 5,
        },
        num_multiturn=4,
    )
    for q in queries:
        cs = q.to_constraint_set().symbolic
        cores = [c for c in cs if c.priority == PriorityTier.CORE]
        core_sat = evaluate_constraint_conjunction(inspired_kg, cores) if cores else inspired_kg.all_ids
        r_ex = exact.relax(cs, tau=tau)
        for eng in (greedy, fastdiag, static):
            r_b = eng.relax(cs, tau=tau)
            assert r_b.matched_ids.issubset(core_sat)
            if r_ex.status == "infeasible_core":
                assert r_b.status == "infeasible_core"
            else:
                assert r_ex.total_cost <= r_b.total_cost + 1e-9


def test_external_gold_optimality_gap_strictly_nonnegative(inspired_kg: KnowledgeGraphEngine) -> None:
    """P0-5 Verification: External Gold-Evaluated Relaxation Cost guarantees optimality_gap >= 0
    ALWAYS, even when a system omits a SOFT constraint and returns loose movies!
    """
    queries, _ = build_crs_hardconst_benchmark(
        inspired_kg,
        seed=42,
        tau=3,
        target_counts={
            "C1_conjunctive": 2,
            "C2_exclusion": 2,
            "C3_multihop": 2,
            "C4_overconstrained_soft": 20,
            "C5_entity_conflict": 15,
            "C6_core_infeasible": 2,
        },
        num_multiturn=0,
    )
    for q in queries:
        if q.category not in ("C4_overconstrained_soft", "C5_entity_conflict"):
            continue
        gold_cs = q.to_constraint_set().symbolic
        # 1. Exact optimal candidates must yield gap == 0.0
        m_opt = evaluate_hardconst_record(
            kg=inspired_kg,
            recommended_ids=q.gold_candidate_ids[:5],
            gold_constraints=gold_cs,
            is_satisfiable=q.is_satisfiable,
            is_core_feasible=q.is_core_feasible,
            optimal_relax_cost=q.optimal_relax_cost,
            eval_k=5,
            tau=3,
        )
        assert m_opt["zrr"] == 1.0
        assert abs(m_opt["optimality_gap"]) < 1e-6

        # 2. Arbitrary core-only candidates (simulating an E2E LLM that omitted ALL soft constraints!)
        cores = [c for c in gold_cs if c.priority == PriorityTier.CORE]
        core_only = sorted(evaluate_constraint_conjunction(inspired_kg, cores))[:5]
        m_loose = evaluate_hardconst_record(
            kg=inspired_kg,
            recommended_ids=core_only,
            gold_constraints=gold_cs,
            is_satisfiable=q.is_satisfiable,
            is_core_feasible=q.is_core_feasible,
            optimal_relax_cost=q.optimal_relax_cost,
            reported_relax_cost=0.0,  # would previously have caused a negative gap!
            relax_status="relaxed_optimal",
            eval_k=5,
            tau=3,
        )
        assert m_loose["optimality_gap"] >= 0.0, f"Negative gap on {q.query_id}: {m_loose['optimality_gap']}"


def test_strict_causal_strip_and_natural_benchmark_and_mvsb_params(
    redial_kg: KnowledgeGraphEngine, inspired_kg: KnowledgeGraphEngine
) -> None:
    """Verify P0-1 causal stripping, P0-3 MV-SBNet parameter count, P0-4 Natural benchmark,
    col_only 0-LLM-call mode, and Holm-Bonferroni correction.
    """
    # 1. Causal stripping drops masked target turns AND INSPIRED strategy tags
    raw = [
        "RECOMMENDER: <opinion_inquiry> What genres do you like?",
        "SEEKER: I love sci-fi thrillers.",
        "RECOMMENDER: <self_modeling> Try [SUGGESTED_MOVIE], a great heist thriller!",
    ]
    cleaned = strip_target_turn_causal(raw)
    assert len(cleaned) == 2
    assert all("suggested_movie" not in ln.lower() for ln in cleaned)
    assert all("<" not in ln for ln in cleaned)

    # 2. Unconfounded 4-stream router modes
    r_stat = QPPRouter(mode="static_4stream")
    r_llm4 = QPPRouter(mode="llm_4stream")
    sigs = {
        "sem": compute_stream_signals("sem", [("1", 0.9), ("2", 0.7)]),
        "con": compute_stream_signals("con", []),
        "col": compute_stream_signals("col", [("1", 1.0), ("3", 0.5)]),
        "par": compute_stream_signals("par", [("2", 0.8), ("4", 0.4)]),
    }
    w_s = r_stat.predict_weights(sigs)
    assert w_s["con"] == 0.0 and w_s["par"] > 0.0 and abs(sum(w_s.values()) - 1.0) < 1e-9
    w_l = r_llm4.predict_weights(sigs, llm_weights={"w_sem": 0.2, "w_con": 0.2, "w_col": 0.3, "w_par": 0.3})
    assert w_l["con"] == 0.0 and abs(w_l["par"] - 0.375) < 1e-6 and abs(sum(w_l.values()) - 1.0) < 1e-9

    # 3. Exact MV-SBNet parameter count check (~6.97M/member on ReDial, ~11.97M/member on INSPIRED)
    p_rd_1, p_rd_3 = DualSpaceSBProjector.count_mvsb_params(1024, len(redial_kg.movies), len(redial_kg.by_genre))
    p_in_1, p_in_3 = DualSpaceSBProjector.count_mvsb_params(1024, len(inspired_kg.movies), len(inspired_kg.by_genre))
    assert 6_500_000 <= p_rd_1 <= 7_500_000 and p_rd_3 == 3 * p_rd_1
    assert 11_500_000 <= p_in_1 <= 12_500_000 and p_in_3 == 3 * p_in_1

    # 4. Held-out CRS-HardConst-Natural benchmark builds cleanly with priority-reversed queries
    nat = build_crs_hardconst_natural(
        inspired_kg,
        seed=1042,
        target_counts={
            "N1_conjunctive_paraphrased": 4,
            "N2_exclusion_paraphrased": 4,
            "N3_multihop_paraphrased": 4,
            "N4_priority_reversed": 6,
            "N5_entity_conflict_paraphrased": 4,
            "N6_core_infeasible_paraphrased": 4,
        },
    )
    assert len(nat) == 26
    assert any(
        q.category == "N4_priority_reversed"
        and any(c["field"] in ("actor", "year") and c["priority"] == "core" for c in q.constraints)
        for q in nat
    )

    # 5. col_only uses ZERO LLM calls
    sem = SemanticRetriever(inspired_kg, backend="tfidf")
    col = CollaborativeRetriever(inspired_kg)
    ret = HybridRetriever(inspired_kg, sem, col, QPPRouter("qpp_zeroshot"))
    llm = RuleBasedFallbackBackend(inspired_kg)
    rr = DecoupledReranker(inspired_kg, cross_encoder_model=None, llm_backend=llm, use_cross_encoder=False, use_llm_stage2=False)
    pipe_col = ARGOSNSPipeline(inspired_kg, ret, rr, llm, PRESET_CONFIGS["col_only"])
    res_col = pipe_col.run_turn("USER: I loved The Matrix (1999)", top_k=10)
    assert res_col.llm_usage["llm_calls"] == 0
    assert res_col.stream_counts["sem"] == 0 and res_col.stream_counts["par"] == 0

    # 6. Holm-Bonferroni monotonicity
    adj = holm_bonferroni_adjust([0.001, 0.04, 0.03, 0.20])
    assert abs(adj[0] - 0.004) < 1e-12
    assert abs(adj[2] - 0.09) < 1e-12
    assert abs(adj[1] - 0.09) < 1e-12
    assert abs(adj[3] - 0.20) < 1e-12
