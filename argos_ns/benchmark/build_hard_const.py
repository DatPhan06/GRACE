"""Deterministic Generator for the CRS-HardConst Benchmark (500 Single-Turn + 50 Multi-Turn).

All queries are programmatically grounded in the real INSPIRED (16,684 movies) or
ReDial (6,310 movies) Knowledge Graph so every benchmark item carries verified
symbolic ground truth:
  - exact satisfiable item set M_G(C)
  - exact core-feasible item set M_G(C_core)
  - exact global minimum-cost relaxation C* and J(C*) (verified via ExactKGRelaxationEngine)
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from argos_ns.constraints.models import (
    ConstraintSet,
    PriorityTier,
    SymbolicConstraint,
    SymbolicField,
    SymbolicOp,
)
from argos_ns.constraints.relaxation import ExactKGRelaxationEngine
from argos_ns.constraints.verifier import evaluate_constraint_conjunction
from argos_ns.kg.engine import KnowledgeGraphEngine


@dataclass
class HardConstQuery:
    query_id: str
    category: str
    utterance: str
    constraints: List[Dict[str, Any]]
    liked_movies: List[str] = field(default_factory=list)
    exact_match_count: int = 0
    core_match_count: int = 0
    is_satisfiable: bool = True
    is_core_feasible: bool = True
    optimal_relax_status: str = "already_satisfied"
    optimal_relax_cost: float = 0.0
    optimal_relaxed_match_count: int = 0
    gold_candidate_ids: List[str] = field(default_factory=list)

    def to_constraint_set(self) -> ConstraintSet:
        return ConstraintSet(
            symbolic=[SymbolicConstraint.from_dict(c) for c in self.constraints]
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query_id": self.query_id,
            "category": self.category,
            "utterance": self.utterance,
            "constraints": self.constraints,
            "liked_movies": self.liked_movies,
            "exact_match_count": self.exact_match_count,
            "core_match_count": self.core_match_count,
            "is_satisfiable": self.is_satisfiable,
            "is_core_feasible": self.is_core_feasible,
            "optimal_relax_status": self.optimal_relax_status,
            "optimal_relax_cost": self.optimal_relax_cost,
            "optimal_relaxed_match_count": self.optimal_relaxed_match_count,
            "gold_candidate_ids": self.gold_candidate_ids,
        }


@dataclass
class MultiTurnScenario:
    scenario_id: str
    pattern: str  # accumulation | overwrite | exclusion_reversal | overconstrained_recovery
    turns: List[Dict[str, Any]]
    final_expected_constraints: List[Dict[str, Any]]
    final_match_count: int
    final_is_satisfiable: bool
    final_optimal_cost: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "scenario_id": self.scenario_id,
            "pattern": self.pattern,
            "turns": self.turns,
            "final_expected_constraints": self.final_expected_constraints,
            "final_match_count": self.final_match_count,
            "final_is_satisfiable": self.final_is_satisfiable,
            "final_optimal_cost": self.final_optimal_cost,
        }


def _pack_query(
    kg: KnowledgeGraphEngine,
    relaxer: ExactKGRelaxationEngine,
    qid: str,
    category: str,
    utterance: str,
    constraints: List[SymbolicConstraint],
    liked_movies: Optional[List[str]] = None,
    tau: int = 3,
) -> HardConstQuery:
    exact = evaluate_constraint_conjunction(kg, constraints)
    cores = [c for c in constraints if c.priority == PriorityTier.CORE]
    core_set = evaluate_constraint_conjunction(kg, cores) if cores else kg.all_ids
    rel = relaxer.relax(constraints, tau=tau)

    gold_ids = sorted(
        rel.matched_ids,
        key=lambda mid: (-(kg.movies[mid].imdb_rating or 0.0), -kg.movies[mid].imdb_votes),
    )[:100]

    return HardConstQuery(
        query_id=qid,
        category=category,
        utterance=utterance,
        constraints=[c.to_dict() for c in constraints],
        liked_movies=liked_movies or [],
        exact_match_count=len(exact),
        core_match_count=len(core_set),
        is_satisfiable=len(exact) >= tau,
        is_core_feasible=len(core_set) >= tau,
        optimal_relax_status=rel.status,
        optimal_relax_cost=(round(rel.total_cost, 6) if rel.total_cost != float("inf") else -1.0),
        optimal_relaxed_match_count=len(rel.matched_ids),
        gold_candidate_ids=gold_ids,
    )


def build_crs_hardconst_benchmark(
    kg: KnowledgeGraphEngine,
    seed: int = 42,
    tau: int = 3,
    target_counts: Optional[Dict[str, int]] = None,
    num_multiturn: int = 50,
) -> Tuple[List[HardConstQuery], List[MultiTurnScenario]]:
    """Build verified CRS-HardConst single-turn (500) + multi-turn (50) benchmark."""
    rng = random.Random(seed)
    relaxer = ExactKGRelaxationEngine(kg=kg, min_candidates_tau=tau)

    counts = target_counts or {
        "C1_conjunctive": 100,
        "C2_exclusion": 90,
        "C3_multihop": 80,
        "C4_overconstrained_soft": 100,
        "C5_entity_conflict": 80,
        "C6_core_infeasible": 50,
    }

    # Select well-populated KG entities for realistic natural-language queries
    major_genres = [g for g, s in kg.by_genre.items() if len(s) >= 250]
    major_genres.sort()
    top_directors = sorted(
        [d for d, s in kg.by_director.items() if len(s) >= 5],
        key=lambda d: (-len(kg.by_director[d]), d),
    )[:120]
    top_actors = sorted(
        [a for a, s in kg.by_actor.items() if len(s) >= 8],
        key=lambda a: (-len(kg.by_actor[a]), a),
    )[:180]
    top_countries = sorted(
        [c for c, s in kg.by_country.items() if len(s) >= 80],
        key=lambda c: (-len(kg.by_country[c]), c),
    )[:20]
    top_languages = sorted(
        [l for l, s in kg.by_language.items() if len(s) >= 80],
        key=lambda l: (-len(kg.by_language[l]), l),
    )[:15]
    top_studios = sorted(
        [st for st, s in kg.by_studio.items() if len(s) >= 40],
        key=lambda st: (-len(kg.by_studio[st]), st),
    )[:40]

    queries: List[HardConstQuery] = []
    seen_sigs: set = set()

    def _sig(cs: List[SymbolicConstraint]) -> Tuple:
        return tuple(sorted(c.normalized_tuple() for c in cs))

    # ------------------------------------------------------------------
    # C1: Multi-Constraint Conjunctive (Satisfiable, >= 3 matches)
    # ------------------------------------------------------------------
    c1_n = 0
    attempts = 0
    while c1_n < counts["C1_conjunctive"] and attempts < 5000:
        attempts += 1
        g1, g2 = rng.sample(major_genres, 2)
        yr_lo = rng.choice([1990, 1995, 2000, 2005, 2010, 2012])
        yr_hi = yr_lo + rng.choice([10, 15, 20])
        min_r = rng.choice([6.5, 7.0, 7.2, 7.5])
        max_rt = rng.choice([110, 120, 135, 150])

        cs = [
            SymbolicConstraint(SymbolicField.GENRE, SymbolicOp.ALL, (g1, g2), PriorityTier.CORE, f"Must be both {g1} and {g2}"),
            SymbolicConstraint(SymbolicField.YEAR, SymbolicOp.BETWEEN, (yr_lo, yr_hi), PriorityTier.SOFT, f"Released between {yr_lo} and {yr_hi}"),
            SymbolicConstraint(SymbolicField.IMDB_RATING, SymbolicOp.GTE, min_r, PriorityTier.SOFT, f"IMDb rating >= {min_r}"),
            SymbolicConstraint(SymbolicField.RUNTIME, SymbolicOp.LTE, max_rt, PriorityTier.OPTIONAL, f"Runtime <= {max_rt} minutes"),
        ]
        if top_countries and rng.random() < 0.45:
            ctry = rng.choice(top_countries[:10])
            cs.append(SymbolicConstraint(SymbolicField.COUNTRY, SymbolicOp.IN, (ctry,), PriorityTier.OPTIONAL, f"From {ctry}"))

        if _sig(cs) in seen_sigs:
            continue
        exact = evaluate_constraint_conjunction(kg, cs)
        if tau <= len(exact) <= 250:
            seen_sigs.add(_sig(cs))
            c1_n += 1
            ctry_txt = f" from {cs[-1].value[0].title()}" if len(cs) == 5 else ""
            utt = (
                f"USER: I want a {g1} and {g2} movie{ctry_txt} released between {yr_lo} and {yr_hi}, "
                f"with an IMDb rating of at least {min_r} and runtime under {max_rt} minutes."
            )
            queries.append(_pack_query(kg, relaxer, f"C1_{c1_n:03d}", "C1_conjunctive", utt, cs, tau=tau))

    # ------------------------------------------------------------------
    # C2: Explicit Exclusions & Family Safety (Satisfiable)
    # ------------------------------------------------------------------
    c2_n = 0
    attempts = 0
    while c2_n < counts["C2_exclusion"] and attempts < 5000:
        attempts += 1
        g_want = rng.choice(major_genres)
        g_excl = rng.choice([g for g in major_genres if g != g_want])
        yr_lo = rng.choice([1995, 2000, 2005, 2010])
        min_r = rng.choice([6.5, 7.0, 7.5])
        use_mpaa = rng.random() < 0.55

        cs = [
            SymbolicConstraint(SymbolicField.GENRE, SymbolicOp.IN, (g_want,), PriorityTier.CORE, f"Must be {g_want}"),
            SymbolicConstraint(SymbolicField.GENRE, SymbolicOp.NOT_IN, (g_excl,), PriorityTier.CORE, f"Must NOT include {g_excl}"),
            SymbolicConstraint(SymbolicField.YEAR, SymbolicOp.GTE, yr_lo, PriorityTier.SOFT, f"Released >= {yr_lo}"),
            SymbolicConstraint(SymbolicField.IMDB_RATING, SymbolicOp.GTE, min_r, PriorityTier.SOFT, f"IMDb >= {min_r}"),
        ]
        if use_mpaa:
            max_m = rng.choice(["PG", "PG-13"])
            cs.append(SymbolicConstraint(SymbolicField.MPAA, SymbolicOp.MAX_MPAA, max_m, PriorityTier.CORE, f"MPAA <= {max_m}"))

        if _sig(cs) in seen_sigs:
            continue
        exact = evaluate_constraint_conjunction(kg, cs)
        if tau <= len(exact) <= 600:
            seen_sigs.add(_sig(cs))
            c2_n += 1
            mpaa_txt = f" Rated {cs[-1].value} or gentler for family viewing." if use_mpaa else ""
            utt = (
                f"USER: Recommend a good {g_want} film from {yr_lo} or later with IMDb at least {min_r}, "
                f"but strictly NO {g_excl}.{mpaa_txt}"
            )
            queries.append(_pack_query(kg, relaxer, f"C2_{c2_n:03d}", "C2_exclusion", utt, cs, tau=tau))

    # ------------------------------------------------------------------
    # C3: 2-Hop KG Relational Queries (Satisfiable)
    # ------------------------------------------------------------------
    c3_n = 0
    attempts = 0
    while c3_n < counts["C3_multihop"] and attempts < 5000:
        attempts += 1
        use_dir = rng.random() < 0.6
        if use_dir and top_directors:
            seed_ent = rng.choice(top_directors)
            c_hop = SymbolicConstraint(
                SymbolicField.DIRECTOR,
                SymbolicOp.HOP2_COLLAB,
                (seed_ent,),
                PriorityTier.CORE,
                f"Starring actors who collaborated with director {seed_ent.title()}",
            )
            hop_txt = f"starring actors who have worked with director {seed_ent.title()}"
        else:
            seed_ent = rng.choice(top_actors)
            c_hop = SymbolicConstraint(
                SymbolicField.ACTOR,
                SymbolicOp.HOP2_COLLAB,
                (seed_ent,),
                PriorityTier.CORE,
                f"Collaborators (co-stars/directors) of {seed_ent.title()}",
            )
            hop_txt = f"from frequent co-stars or directors of {seed_ent.title()}"

        g_want = rng.choice(major_genres)
        min_r = rng.choice([6.8, 7.0, 7.3, 7.5])
        yr_lo = rng.choice([1995, 2000, 2005, 2010])
        cs = [
            c_hop,
            SymbolicConstraint(SymbolicField.GENRE, SymbolicOp.IN, (g_want,), PriorityTier.CORE, f"Genre {g_want}"),
            SymbolicConstraint(SymbolicField.IMDB_RATING, SymbolicOp.GTE, min_r, PriorityTier.SOFT, f"IMDb >= {min_r}"),
            SymbolicConstraint(SymbolicField.YEAR, SymbolicOp.GTE, yr_lo, PriorityTier.SOFT, f"Year >= {yr_lo}"),
        ]
        if _sig(cs) in seen_sigs:
            continue
        exact = evaluate_constraint_conjunction(kg, cs)
        if tau <= len(exact) <= 400:
            seen_sigs.add(_sig(cs))
            c3_n += 1
            utt = (
                f"USER: Find me a {g_want} movie {hop_txt}, released after {yr_lo} "
                f"with an IMDb score of at least {min_r}."
            )
            queries.append(_pack_query(kg, relaxer, f"C3_{c3_n:03d}", "C3_multihop", utt, cs, tau=tau))

    # ------------------------------------------------------------------
    # C4: Over-Constrained Soft Conflict (Unsatisfiable -> Relaxable!)
    # ------------------------------------------------------------------
    c4_n = 0
    attempts = 0
    while c4_n < counts["C4_overconstrained_soft"] and attempts < 8000:
        attempts += 1
        mode = rng.choice(["director_tight", "genre_tight"])
        if mode == "director_tight" and top_directors:
            d = rng.choice(top_directors[:80])
            d_films = [kg.movies[mid] for mid in kg.by_director[d] if kg.movies[mid].year is not None]
            if len(d_films) < tau:
                continue
            max_y = max(m.year for m in d_films if m.year is not None)
            # Pick a tight year bound slightly past director's latest film + high IMDb + optional studio/runtime
            tight_y = max_y + rng.choice([2, 4, 6])
            tight_r = rng.choice([8.2, 8.5, 8.8])
            cs = [
                SymbolicConstraint(SymbolicField.DIRECTOR, SymbolicOp.IN, (d,), PriorityTier.CORE, f"Directed by {d.title()}"),
                SymbolicConstraint(SymbolicField.YEAR, SymbolicOp.GTE, tight_y, PriorityTier.SOFT, f"Released >= {tight_y}"),
                SymbolicConstraint(SymbolicField.IMDB_RATING, SymbolicOp.GTE, tight_r, PriorityTier.SOFT, f"IMDb >= {tight_r}"),
            ]
            if top_studios and rng.random() < 0.5:
                st = rng.choice(top_studios[:15])
                cs.append(SymbolicConstraint(SymbolicField.STUDIO, SymbolicOp.IN, (st,), PriorityTier.OPTIONAL, f"Studio {st.title()}"))
            utt = (
                f"USER: I really want a movie directed by {d.title()}, released from {tight_y} onward, "
                f"with IMDb rating at least {tight_r}"
                + (f", preferably from {cs[-1].value[0].title()}." if len(cs) == 4 else ".")
            )
        else:
            g1, g2 = rng.sample(major_genres, 2)
            tight_y = rng.choice([1952, 1961, 1974, 1983, 1991, 2018])
            tight_r = rng.choice([8.3, 8.6, 8.9])
            tight_rt = rng.choice([80, 85, 90])
            cs = [
                SymbolicConstraint(SymbolicField.GENRE, SymbolicOp.ALL, (g1, g2), PriorityTier.CORE, f"Must be {g1} and {g2}"),
                SymbolicConstraint(SymbolicField.YEAR, SymbolicOp.EQ, tight_y, PriorityTier.SOFT, f"Released in exactly {tight_y}"),
                SymbolicConstraint(SymbolicField.IMDB_RATING, SymbolicOp.GTE, tight_r, PriorityTier.SOFT, f"IMDb >= {tight_r}"),
                SymbolicConstraint(SymbolicField.RUNTIME, SymbolicOp.LTE, tight_rt, PriorityTier.OPTIONAL, f"Runtime <= {tight_rt} min"),
            ]
            utt = (
                f"USER: Looking for a {g1} {g2} movie released specifically in {tight_y}, "
                f"rated at least {tight_r} on IMDb, and under {tight_rt} minutes long."
            )

        if _sig(cs) in seen_sigs:
            continue
        exact = evaluate_constraint_conjunction(kg, cs)
        cores = [c for c in cs if c.priority == PriorityTier.CORE]
        core_ok = len(evaluate_constraint_conjunction(kg, cores)) >= tau
        if len(exact) < tau and core_ok:
            rel = relaxer.relax(cs, tau=tau)
            if rel.status == "relaxed_optimal" and rel.total_cost > 0:
                seen_sigs.add(_sig(cs))
                c4_n += 1
                queries.append(_pack_query(kg, relaxer, f"C4_{c4_n:03d}", "C4_overconstrained_soft", utt, cs, tau=tau))

    # ------------------------------------------------------------------
    # C5: Multi-Entity Conjunctive Conflict (AND -> OR optimal relaxation)
    # ------------------------------------------------------------------
    c5_n = 0
    attempts = 0
    while c5_n < counts["C5_entity_conflict"] and attempts < 8000:
        attempts += 1
        a1, a2 = rng.sample(top_actors[:120], 2)
        g_want = rng.choice(major_genres[:10])
        yr_lo = rng.choice([2000, 2005, 2010, 2015])
        min_r = rng.choice([6.8, 7.2, 7.5])
        cs = [
            SymbolicConstraint(SymbolicField.GENRE, SymbolicOp.IN, (g_want,), PriorityTier.CORE, f"Genre {g_want}"),
            SymbolicConstraint(SymbolicField.ACTOR, SymbolicOp.ALL, (a1, a2), PriorityTier.SOFT, f"Starring BOTH {a1.title()} and {a2.title()}"),
            SymbolicConstraint(SymbolicField.YEAR, SymbolicOp.GTE, yr_lo, PriorityTier.SOFT, f"Year >= {yr_lo}"),
            SymbolicConstraint(SymbolicField.IMDB_RATING, SymbolicOp.GTE, min_r, PriorityTier.OPTIONAL, f"IMDb >= {min_r}"),
        ]
        if _sig(cs) in seen_sigs:
            continue
        exact = evaluate_constraint_conjunction(kg, cs)
        if len(exact) < tau:
            rel = relaxer.relax(cs, tau=tau)
            if rel.status == "relaxed_optimal" and rel.total_cost > 0:
                seen_sigs.add(_sig(cs))
                c5_n += 1
                utt = (
                    f"USER: Give me a {g_want} movie starring BOTH {a1.title()} and {a2.title()} together, "
                    f"released after {yr_lo}, ideally with IMDb rating >= {min_r}."
                )
                queries.append(_pack_query(kg, relaxer, f"C5_{c5_n:03d}", "C5_entity_conflict", utt, cs, tau=tau))

    # ------------------------------------------------------------------
    # C6: Core-Infeasible Conflict (Provable Infeasibility, Theorem 2)
    # ------------------------------------------------------------------
    c6_n = 0
    attempts = 0
    while c6_n < counts["C6_core_infeasible"] and attempts < 6000:
        attempts += 1
        if rng.random() < 0.5 and top_directors:
            d = rng.choice(top_directors[:80])
            # Pick a genre the director has < tau films in and mark BOTH as CORE
            g_conflict = rng.choice(major_genres)
            cs = [
                SymbolicConstraint(SymbolicField.DIRECTOR, SymbolicOp.IN, (d,), PriorityTier.CORE, f"Must be directed by {d.title()}"),
                SymbolicConstraint(SymbolicField.GENRE, SymbolicOp.IN, (g_conflict,), PriorityTier.CORE, f"Must strictly be {g_conflict}"),
                SymbolicConstraint(SymbolicField.IMDB_RATING, SymbolicOp.GTE, 7.0, PriorityTier.SOFT, "IMDb >= 7.0"),
            ]
            utt = (
                f"USER: I insist on a pure {g_conflict} movie strictly directed by {d.title()} "
                f"(neither requirement is negotiable), preferably IMDb >= 7.0."
            )
        else:
            # Contradictory age rating + extreme genre/exclusion core constraints
            g_adult = rng.choice([g for g in ("horror", "crime", "war", "film-noir", "thriller") if g in kg.by_genre])
            g2 = rng.choice([g for g in ("western", "sci-fi", "biography", "musical") if g in kg.by_genre and g != g_adult])
            cs = [
                SymbolicConstraint(SymbolicField.GENRE, SymbolicOp.ALL, (g_adult, g2), PriorityTier.CORE, f"Must be both {g_adult} and {g2}"),
                SymbolicConstraint(SymbolicField.MPAA, SymbolicOp.MAX_MPAA, "G", PriorityTier.CORE, "Strictly G-rated for young kids"),
                SymbolicConstraint(SymbolicField.YEAR, SymbolicOp.GTE, 2000, PriorityTier.SOFT, "Year >= 2000"),
            ]
            utt = (
                f"USER: I strictly need a G-rated (for 5-year-olds) {g_adult} {g2} movie, "
                f"ideally released after 2000."
            )

        if _sig(cs) in seen_sigs:
            continue
        cores = [c for c in cs if c.priority == PriorityTier.CORE]
        core_cnt = len(evaluate_constraint_conjunction(kg, cores))
        if core_cnt < tau:
            seen_sigs.add(_sig(cs))
            c6_n += 1
            queries.append(_pack_query(kg, relaxer, f"C6_{c6_n:03d}", "C6_core_infeasible", utt, cs, tau=tau))

    # ------------------------------------------------------------------
    # Multi-Turn Scenarios (50 scenarios across 4 patterns)
    # ------------------------------------------------------------------
    scenarios: List[MultiTurnScenario] = []
    mt_plan = [
        ("accumulation", int(num_multiturn * 0.30)),
        ("overwrite", int(num_multiturn * 0.30)),
        ("exclusion_reversal", int(num_multiturn * 0.20)),
        ("overconstrained_recovery", num_multiturn - int(num_multiturn * 0.80)),
    ]

    mt_idx = 0
    for pattern, count in mt_plan:
        built = 0
        tries = 0
        while built < count and tries < 2000:
            tries += 1
            g1, g2 = rng.sample(major_genres[:10], 2)
            if pattern == "accumulation":
                turns = [
                    {
                        "turn": 1,
                        "user": f"I'm in the mood for a {g1} movie tonight.",
                        "delta_constraints": [SymbolicConstraint(SymbolicField.GENRE, SymbolicOp.IN, (g1,), PriorityTier.CORE).to_dict()],
                    },
                    {
                        "turn": 2,
                        "user": "Make sure it came out after 2005 and has at least a 7.0 on IMDb.",
                        "delta_constraints": [
                            SymbolicConstraint(SymbolicField.YEAR, SymbolicOp.GTE, 2005, PriorityTier.SOFT).to_dict(),
                            SymbolicConstraint(SymbolicField.IMDB_RATING, SymbolicOp.GTE, 7.0, PriorityTier.SOFT).to_dict(),
                        ],
                    },
                    {
                        "turn": 3,
                        "user": f"Also, please no {g2} movies and keep it under 130 minutes.",
                        "delta_constraints": [
                            SymbolicConstraint(SymbolicField.GENRE, SymbolicOp.NOT_IN, (g2,), PriorityTier.CORE).to_dict(),
                            SymbolicConstraint(SymbolicField.RUNTIME, SymbolicOp.LTE, 130, PriorityTier.OPTIONAL).to_dict(),
                        ],
                    },
                ]
                final_cs = [
                    SymbolicConstraint(SymbolicField.GENRE, SymbolicOp.IN, (g1,), PriorityTier.CORE),
                    SymbolicConstraint(SymbolicField.YEAR, SymbolicOp.GTE, 2005, PriorityTier.SOFT),
                    SymbolicConstraint(SymbolicField.IMDB_RATING, SymbolicOp.GTE, 7.0, PriorityTier.SOFT),
                    SymbolicConstraint(SymbolicField.GENRE, SymbolicOp.NOT_IN, (g2,), PriorityTier.CORE),
                    SymbolicConstraint(SymbolicField.RUNTIME, SymbolicOp.LTE, 130, PriorityTier.OPTIONAL),
                ]
                if len(evaluate_constraint_conjunction(kg, final_cs)) < tau:
                    continue

            elif pattern == "overwrite":
                turns = [
                    {
                        "turn": 1,
                        "user": f"Show me a {g1} film released after 2016 with IMDb >= 8.0.",
                        "delta_constraints": [
                            SymbolicConstraint(SymbolicField.GENRE, SymbolicOp.IN, (g1,), PriorityTier.CORE).to_dict(),
                            SymbolicConstraint(SymbolicField.YEAR, SymbolicOp.GTE, 2016, PriorityTier.SOFT).to_dict(),
                            SymbolicConstraint(SymbolicField.IMDB_RATING, SymbolicOp.GTE, 8.0, PriorityTier.SOFT).to_dict(),
                        ],
                    },
                    {
                        "turn": 2,
                        "user": "Actually, widen the year—anything from 2000 onward is great.",
                        "delta_constraints": [
                            SymbolicConstraint(SymbolicField.YEAR, SymbolicOp.GTE, 2000, PriorityTier.SOFT).to_dict(),
                        ],
                    },
                    {
                        "turn": 3,
                        "user": "And lower the rating bar to 7.2 or higher.",
                        "delta_constraints": [
                            SymbolicConstraint(SymbolicField.IMDB_RATING, SymbolicOp.GTE, 7.2, PriorityTier.SOFT).to_dict(),
                        ],
                    },
                ]
                final_cs = [
                    SymbolicConstraint(SymbolicField.GENRE, SymbolicOp.IN, (g1,), PriorityTier.CORE),
                    SymbolicConstraint(SymbolicField.YEAR, SymbolicOp.GTE, 2000, PriorityTier.SOFT),
                    SymbolicConstraint(SymbolicField.IMDB_RATING, SymbolicOp.GTE, 7.2, PriorityTier.SOFT),
                ]
                if len(evaluate_constraint_conjunction(kg, final_cs)) < tau:
                    continue

            elif pattern == "exclusion_reversal":
                turns = [
                    {
                        "turn": 1,
                        "user": f"I want a {g1} movie from after 2000, definitely NO {g2}.",
                        "delta_constraints": [
                            SymbolicConstraint(SymbolicField.GENRE, SymbolicOp.IN, (g1,), PriorityTier.CORE).to_dict(),
                            SymbolicConstraint(SymbolicField.YEAR, SymbolicOp.GTE, 2000, PriorityTier.SOFT).to_dict(),
                            SymbolicConstraint(SymbolicField.GENRE, SymbolicOp.NOT_IN, (g2,), PriorityTier.CORE).to_dict(),
                        ],
                    },
                    {
                        "turn": 2,
                        "user": "Make sure the IMDb rating is at least 7.0.",
                        "delta_constraints": [
                            SymbolicConstraint(SymbolicField.IMDB_RATING, SymbolicOp.GTE, 7.0, PriorityTier.SOFT).to_dict(),
                        ],
                    },
                    {
                        "turn": 3,
                        "user": f"Actually, {g2} is totally fine—in fact I'd love a mix of {g1} and {g2}!",
                        "delta_constraints": [
                            SymbolicConstraint(SymbolicField.GENRE, SymbolicOp.ALL, (g1, g2), PriorityTier.CORE).to_dict(),
                        ],
                        "lifted_exclusions": [["genre", g2]],
                    },
                ]
                final_cs = [
                    SymbolicConstraint(SymbolicField.GENRE, SymbolicOp.IN, (g1,), PriorityTier.CORE),
                    SymbolicConstraint(SymbolicField.YEAR, SymbolicOp.GTE, 2000, PriorityTier.SOFT),
                    SymbolicConstraint(SymbolicField.IMDB_RATING, SymbolicOp.GTE, 7.0, PriorityTier.SOFT),
                    SymbolicConstraint(SymbolicField.GENRE, SymbolicOp.ALL, (g1, g2), PriorityTier.CORE),
                ]
                if len(evaluate_constraint_conjunction(kg, final_cs)) < tau:
                    continue

            else:  # overconstrained_recovery
                d = rng.choice(top_directors[:60])
                d_films = [kg.movies[mid] for mid in kg.by_director[d] if kg.movies[mid].year is not None]
                if len(d_films) < tau:
                    continue
                max_y = max(m.year for m in d_films if m.year is not None)
                tight_y = max_y + 4
                turns = [
                    {
                        "turn": 1,
                        "user": f"I'm a huge fan of director {d.title()}, show me their films.",
                        "delta_constraints": [
                            SymbolicConstraint(SymbolicField.DIRECTOR, SymbolicOp.IN, (d,), PriorityTier.CORE).to_dict(),
                        ],
                    },
                    {
                        "turn": 2,
                        "user": f"Preferably released after {tight_y}.",
                        "delta_constraints": [
                            SymbolicConstraint(SymbolicField.YEAR, SymbolicOp.GTE, tight_y, PriorityTier.SOFT).to_dict(),
                        ],
                    },
                    {
                        "turn": 3,
                        "user": "And IMDb rating >= 8.4 if possible.",
                        "delta_constraints": [
                            SymbolicConstraint(SymbolicField.IMDB_RATING, SymbolicOp.GTE, 8.4, PriorityTier.SOFT).to_dict(),
                        ],
                    },
                ]
                final_cs = [
                    SymbolicConstraint(SymbolicField.DIRECTOR, SymbolicOp.IN, (d,), PriorityTier.CORE),
                    SymbolicConstraint(SymbolicField.YEAR, SymbolicOp.GTE, tight_y, PriorityTier.SOFT),
                    SymbolicConstraint(SymbolicField.IMDB_RATING, SymbolicOp.GTE, 8.4, PriorityTier.SOFT),
                ]
                if len(evaluate_constraint_conjunction(kg, final_cs)) >= tau:
                    continue

            rel = relaxer.relax(final_cs, tau=tau)
            exact_n = len(evaluate_constraint_conjunction(kg, final_cs))
            mt_idx += 1
            built += 1
            scenarios.append(
                MultiTurnScenario(
                    scenario_id=f"MT_{mt_idx:03d}_{pattern}",
                    pattern=pattern,
                    turns=turns,
                    final_expected_constraints=[c.to_dict() for c in final_cs],
                    final_match_count=exact_n,
                    final_is_satisfiable=exact_n >= tau,
                    final_optimal_cost=(round(rel.total_cost, 6) if rel.total_cost != float("inf") else -1.0),
                )
            )

    return queries, scenarios


def build_crs_hardconst_natural(
    kg: KnowledgeGraphEngine,
    seed: int = 1042,
    tau: int = 3,
    target_counts: Optional[Dict[str, int]] = None,
) -> List[HardConstQuery]:
    """Held-out Paraphrased & Priority-Reversed CRS-HardConst-Natural Benchmark (default 200 queries).

    Designed explicitly to rule out prompt-to-template overfitting:
      1. Uses diverse, natural conversational paraphrases disjoint from C1..C6 templates.
      2. Reverses default field-to-priority mappings (e.g., ACTOR=CORE with DIRECTOR/GENRE=SOFT;
         YEAR=CORE with GENRE=SOFT; IMDB=CORE with GENRE=OPTIONAL) guided purely by user phrasing.
    """
    rng = random.Random(seed)
    relaxer = ExactKGRelaxationEngine(kg=kg, min_candidates_tau=tau)

    counts = target_counts or {
        "N1_conjunctive_paraphrased": 35,
        "N2_exclusion_paraphrased": 35,
        "N3_multihop_paraphrased": 30,
        "N4_priority_reversed": 40,
        "N5_entity_conflict_paraphrased": 35,
        "N6_core_infeasible_paraphrased": 25,
    }

    major_genres = sorted([g for g, s in kg.by_genre.items() if len(s) >= 250])
    top_directors = sorted(
        [d for d, s in kg.by_director.items() if len(s) >= 5],
        key=lambda d: (-len(kg.by_director[d]), d),
    )[:120]
    top_actors = sorted(
        [a for a, s in kg.by_actor.items() if len(s) >= 8],
        key=lambda a: (-len(kg.by_actor[a]), a),
    )[:180]
    top_countries = sorted(
        [c for c, s in kg.by_country.items() if len(s) >= 80],
        key=lambda c: (-len(kg.by_country[c]), c),
    )[:15]

    queries: List[HardConstQuery] = []
    seen_sigs: set = set()

    def _sig(cs: List[SymbolicConstraint]) -> Tuple:
        return tuple(sorted(c.normalized_tuple() for c in cs))

    # N1: Paraphrased conjunctive queries with varied priorities (including CORE year/rating)
    n1 = 0
    attempts = 0
    while n1 < counts["N1_conjunctive_paraphrased"] and attempts < 5000:
        attempts += 1
        g1, g2 = rng.sample(major_genres, 2)
        yr_lo = rng.choice([1992, 1998, 2002, 2008, 2011])
        yr_hi = yr_lo + rng.choice([12, 16, 22])
        min_r = rng.choice([6.6, 7.0, 7.3])
        max_rt = rng.choice([115, 125, 140])
        year_is_core = rng.random() < 0.45
        cs = [
            SymbolicConstraint(SymbolicField.GENRE, SymbolicOp.ALL, (g1, g2), PriorityTier.CORE, f"Both {g1} and {g2}"),
            SymbolicConstraint(
                SymbolicField.YEAR,
                SymbolicOp.BETWEEN,
                (yr_lo, yr_hi),
                PriorityTier.CORE if year_is_core else PriorityTier.SOFT,
                f"Year in [{yr_lo}, {yr_hi}]",
            ),
            SymbolicConstraint(SymbolicField.IMDB_RATING, SymbolicOp.GTE, min_r, PriorityTier.SOFT, f"IMDb >= {min_r}"),
            SymbolicConstraint(SymbolicField.RUNTIME, SymbolicOp.LTE, max_rt, PriorityTier.OPTIONAL, f"Runtime <= {max_rt}m"),
        ]
        if top_countries and rng.random() < 0.35:
            ctry = rng.choice(top_countries[:8])
            cs.append(SymbolicConstraint(SymbolicField.COUNTRY, SymbolicOp.IN, (ctry,), PriorityTier.OPTIONAL, f"Country {ctry}"))
        if _sig(cs) in seen_sigs:
            continue
        exact = evaluate_constraint_conjunction(kg, cs)
        if tau <= len(exact) <= 250:
            seen_sigs.add(_sig(cs))
            n1 += 1
            ctry_bit = f" If possible, something produced in {cs[-1].value[0].title()}." if len(cs) == 5 else ""
            if year_is_core:
                templates = [
                    f"USER: Tonight I'm hunting for a blend of {g1} and {g2}. It strictly has to be from the {yr_lo}-{yr_hi} window (non-negotiable). Aim for IMDb {min_r}+ and ideally keep it shorter than {max_rt} minutes.{ctry_bit}",
                    f"USER: Could you suggest a title that crosses {g1} with {g2}? One hard requirement: release year must fall strictly between {yr_lo} and {yr_hi}. A score of {min_r} or above on IMDb would be nice, and preferably under {max_rt} min.{ctry_bit}",
                ]
            else:
                templates = [
                    f"USER: Can you recommend something combining both {g1} and {g2}? Around {yr_lo} to {yr_hi} with at least a {min_r} IMDb score, and ideally running no longer than {max_rt} minutes.{ctry_bit}",
                    f"USER: My partner and I want a {g1}-{g2} hybrid—maybe from {yr_lo}-{yr_hi}, scoring {min_r}+ on IMDb, and if possible under {max_rt} minutes.{ctry_bit}",
                ]
            utt = rng.choice(templates)
            queries.append(_pack_query(kg, relaxer, f"N1_{n1:03d}", "N1_conjunctive_paraphrased", utt, cs, tau=tau))

    # N2: Paraphrased exclusions & family-safety ceilings
    n2 = 0
    attempts = 0
    while n2 < counts["N2_exclusion_paraphrased"] and attempts < 5000:
        attempts += 1
        g_want = rng.choice(major_genres)
        g_excl = rng.choice([g for g in major_genres if g != g_want])
        yr_lo = rng.choice([1996, 2001, 2006, 2011])
        min_r = rng.choice([6.6, 7.1, 7.4])
        use_mpaa = rng.random() < 0.60
        cs = [
            SymbolicConstraint(SymbolicField.GENRE, SymbolicOp.IN, (g_want,), PriorityTier.CORE, f"Genre {g_want}"),
            SymbolicConstraint(SymbolicField.GENRE, SymbolicOp.NOT_IN, (g_excl,), PriorityTier.CORE, f"Exclude {g_excl}"),
            SymbolicConstraint(SymbolicField.YEAR, SymbolicOp.GTE, yr_lo, PriorityTier.SOFT, f"Year >= {yr_lo}"),
            SymbolicConstraint(SymbolicField.IMDB_RATING, SymbolicOp.GTE, min_r, PriorityTier.SOFT, f"IMDb >= {min_r}"),
        ]
        if use_mpaa:
            max_m = rng.choice(["PG", "PG-13"])
            cs.append(SymbolicConstraint(SymbolicField.MPAA, SymbolicOp.MAX_MPAA, max_m, PriorityTier.CORE, f"MPAA <= {max_m}"))
        if _sig(cs) in seen_sigs:
            continue
        exact = evaluate_constraint_conjunction(kg, cs)
        if tau <= len(exact) <= 600:
            seen_sigs.add(_sig(cs))
            n2 += 1
            if use_mpaa:
                m_val = cs[-1].value
                m_phrase = rng.choice([
                    f" Kids are watching so nothing rated higher than {m_val}.",
                    f" Please keep the rating at {m_val} or lower for a family night.",
                ])
            else:
                m_phrase = ""
            utt = rng.choice([
                f"USER: Pick a solid {g_want} movie from {yr_lo} onward (IMDb {min_r}+), and please steer completely clear of any {g_excl}.{m_phrase}",
                f"USER: We're in the mood for {g_want}—skip anything tagged {g_excl}! Ideally {yr_lo} or newer with at least a {min_r} IMDb rating.{m_phrase}",
            ])
            queries.append(_pack_query(kg, relaxer, f"N2_{n2:03d}", "N2_exclusion_paraphrased", utt, cs, tau=tau))

    # N3: Paraphrased 2-hop KG relational queries (zero verbatim "actors who worked with director X")
    n3 = 0
    attempts = 0
    while n3 < counts["N3_multihop_paraphrased"] and attempts < 5000:
        attempts += 1
        use_dir = rng.random() < 0.55
        if use_dir and top_directors:
            seed_ent = rng.choice(top_directors)
            c_hop = SymbolicConstraint(
                SymbolicField.DIRECTOR,
                SymbolicOp.HOP2_COLLAB,
                (seed_ent,),
                PriorityTier.CORE,
                f"Collaborator circle of director {seed_ent.title()}",
            )
            hop_phrase = rng.choice([
                f"featuring cast members from director {seed_ent.title()}'s filmography",
                f"connected to performers who have acted in a {seed_ent.title()} directed film",
            ])
        else:
            seed_ent = rng.choice(top_actors)
            c_hop = SymbolicConstraint(
                SymbolicField.ACTOR,
                SymbolicOp.HOP2_COLLAB,
                (seed_ent,),
                PriorityTier.CORE,
                f"Collaborator circle of actor {seed_ent.title()}",
            )
            hop_phrase = rng.choice([
                f"involving filmmakers or screen partners who shared a set with {seed_ent.title()}",
                f"from the creative circle of co-stars and directors connected to {seed_ent.title()}",
            ])
        g_want = rng.choice(major_genres)
        min_r = rng.choice([6.8, 7.1, 7.4])
        yr_lo = rng.choice([1996, 2002, 2008])
        cs = [
            c_hop,
            SymbolicConstraint(SymbolicField.GENRE, SymbolicOp.IN, (g_want,), PriorityTier.CORE, f"Genre {g_want}"),
            SymbolicConstraint(SymbolicField.IMDB_RATING, SymbolicOp.GTE, min_r, PriorityTier.SOFT, f"IMDb >= {min_r}"),
            SymbolicConstraint(SymbolicField.YEAR, SymbolicOp.GTE, yr_lo, PriorityTier.SOFT, f"Year >= {yr_lo}"),
        ]
        if _sig(cs) in seen_sigs:
            continue
        exact = evaluate_constraint_conjunction(kg, cs)
        if tau <= len(exact) <= 400:
            seen_sigs.add(_sig(cs))
            n3 += 1
            utt = (
                f"USER: I'd love a {g_want} film {hop_phrase}. "
                f"Something from {yr_lo} or later with an IMDb rating of at least {min_r} would be great."
            )
            queries.append(_pack_query(kg, relaxer, f"N3_{n3:03d}", "N3_multihop_paraphrased", utt, cs, tau=tau))

    # N4: Priority-Reversed Over-Constrained Queries (ACTOR=CORE + DIRECTOR/GENRE=SOFT, or YEAR=CORE + GENRE=SOFT!)
    n4 = 0
    attempts = 0
    while n4 < counts["N4_priority_reversed"] and attempts < 8000:
        attempts += 1
        submode = rng.choice(["actor_core_dir_soft", "year_core_genre_soft"])
        if submode == "actor_core_dir_soft" and top_actors and top_directors:
            a = rng.choice(top_actors[:90])
            a_films = [kg.movies[m] for m in kg.by_actor[a] if kg.movies[m].year is not None]
            if len(a_films) < tau:
                continue
            d = rng.choice(top_directors[:80])
            tight_r = rng.choice([8.1, 8.4, 8.7])
            cs = [
                SymbolicConstraint(SymbolicField.ACTOR, SymbolicOp.IN, (a,), PriorityTier.CORE, f"Must star {a.title()}"),
                SymbolicConstraint(SymbolicField.DIRECTOR, SymbolicOp.IN, (d,), PriorityTier.SOFT, f"Preferably directed by {d.title()}"),
                SymbolicConstraint(SymbolicField.IMDB_RATING, SymbolicOp.GTE, tight_r, PriorityTier.OPTIONAL, f"Ideally IMDb >= {tight_r}"),
            ]
            utt = rng.choice([
                f"USER: One absolute requirement: the movie MUST star {a.title()} (strictly non-negotiable). If possible, I'd prefer something directed by {d.title()} and ideally rated at least {tight_r} on IMDb.",
                f"USER: I strictly insist on watching a film starring {a.title()}. Secondary preferences that can be relaxed: directed by {d.title()}, and ideally IMDb {tight_r}+.",
            ])
        else:
            yr = rng.choice([1994, 1999, 2004, 2009, 2014, 2017])
            g1, g2 = rng.sample(major_genres, 2)
            tight_r = rng.choice([8.2, 8.5, 8.8])
            tight_rt = rng.choice([82, 88])
            cs = [
                SymbolicConstraint(SymbolicField.YEAR, SymbolicOp.EQ, yr, PriorityTier.CORE, f"Strictly released in {yr}"),
                SymbolicConstraint(SymbolicField.GENRE, SymbolicOp.ALL, (g1, g2), PriorityTier.SOFT, f"Preferably {g1} and {g2}"),
                SymbolicConstraint(SymbolicField.IMDB_RATING, SymbolicOp.GTE, tight_r, PriorityTier.SOFT, f"IMDb >= {tight_r}"),
                SymbolicConstraint(SymbolicField.RUNTIME, SymbolicOp.LTE, tight_rt, PriorityTier.OPTIONAL, f"Ideally under {tight_rt}m"),
            ]
            utt = rng.choice([
                f"USER: For a themed marathon, the release year MUST be strictly {yr} (non-negotiable!). Beyond that, I'd prefer a {g1} and {g2} mix with IMDb {tight_r}+ and ideally under {tight_rt} minutes.",
                f"USER: Only films released specifically in {yr} are acceptable—that year is a strict must. Soft preferences: {g1} combined with {g2}, IMDb at least {tight_r}, ideally shorter than {tight_rt} minutes.",
            ])

        if _sig(cs) in seen_sigs:
            continue
        exact = evaluate_constraint_conjunction(kg, cs)
        cores = [c for c in cs if c.priority == PriorityTier.CORE]
        if len(exact) < tau and len(evaluate_constraint_conjunction(kg, cores)) >= tau:
            rel = relaxer.relax(cs, tau=tau)
            if rel.status == "relaxed_optimal" and rel.total_cost > 0:
                seen_sigs.add(_sig(cs))
                n4 += 1
                queries.append(_pack_query(kg, relaxer, f"N4_{n4:03d}", "N4_priority_reversed", utt, cs, tau=tau))

    # N5: Paraphrased multi-entity conflict (no literal "starring BOTH X and Y" wording)
    n5 = 0
    attempts = 0
    while n5 < counts["N5_entity_conflict_paraphrased"] and attempts < 8000:
        attempts += 1
        a1, a2 = rng.sample(top_actors[:120], 2)
        g_want = rng.choice(major_genres[:10])
        yr_lo = rng.choice([2000, 2006, 2012])
        min_r = rng.choice([6.9, 7.3, 7.6])
        cs = [
            SymbolicConstraint(SymbolicField.GENRE, SymbolicOp.IN, (g_want,), PriorityTier.CORE, f"Must be {g_want}"),
            SymbolicConstraint(SymbolicField.ACTOR, SymbolicOp.ALL, (a1, a2), PriorityTier.SOFT, f"Co-starring {a1.title()} and {a2.title()}"),
            SymbolicConstraint(SymbolicField.YEAR, SymbolicOp.GTE, yr_lo, PriorityTier.SOFT, f"Year >= {yr_lo}"),
            SymbolicConstraint(SymbolicField.IMDB_RATING, SymbolicOp.GTE, min_r, PriorityTier.OPTIONAL, f"Ideally IMDb >= {min_r}"),
        ]
        if _sig(cs) in seen_sigs:
            continue
        if len(evaluate_constraint_conjunction(kg, cs)) < tau:
            rel = relaxer.relax(cs, tau=tau)
            if rel.status == "relaxed_optimal" and rel.total_cost > 0:
                seen_sigs.add(_sig(cs))
                n5 += 1
                utt = rng.choice([
                    f"USER: I definitely need a {g_want} flick. Do you know anything where {a1.title()} shares the screen with {a2.title()}, from {yr_lo} onward, ideally rated {min_r}+ on IMDb?",
                    f"USER: Looking for a strict {g_want} pick—bonus if {a1.title()} and {a2.title()} appear together in the cast, released {yr_lo} or later, and preferably with an IMDb score of {min_r} or more.",
                ])
                queries.append(_pack_query(kg, relaxer, f"N5_{n5:03d}", "N5_entity_conflict_paraphrased", utt, cs, tau=tau))

    # N6: Paraphrased Core-Infeasible conflicts (including actor+genre and MPAA+genre)
    n6 = 0
    attempts = 0
    while n6 < counts["N6_core_infeasible_paraphrased"] and attempts < 6000:
        attempts += 1
        if rng.random() < 0.5 and top_actors:
            a = rng.choice(top_actors[:80])
            g_conflict = rng.choice(major_genres)
            cs = [
                SymbolicConstraint(SymbolicField.ACTOR, SymbolicOp.IN, (a,), PriorityTier.CORE, f"Strictly stars {a.title()}"),
                SymbolicConstraint(SymbolicField.GENRE, SymbolicOp.IN, (g_conflict,), PriorityTier.CORE, f"Strictly {g_conflict}"),
                SymbolicConstraint(SymbolicField.MPAA, SymbolicOp.MAX_MPAA, "G", PriorityTier.CORE, "Strictly G-rated"),
                SymbolicConstraint(SymbolicField.YEAR, SymbolicOp.GTE, 2005, PriorityTier.SOFT, "Year >= 2005"),
            ]
            utt = (
                f"USER: Every one of these three rules is completely non-negotiable: it must star {a.title()}, "
                f"must be a {g_conflict} film, and must be strictly G-rated for young children. Preferably from 2005 or newer."
            )
        else:
            d = rng.choice(top_directors[:80])
            g_conflict = rng.choice(major_genres)
            cs = [
                SymbolicConstraint(SymbolicField.DIRECTOR, SymbolicOp.IN, (d,), PriorityTier.CORE, f"Strictly directed by {d.title()}"),
                SymbolicConstraint(SymbolicField.GENRE, SymbolicOp.IN, (g_conflict,), PriorityTier.CORE, f"Strictly {g_conflict}"),
                SymbolicConstraint(SymbolicField.IMDB_RATING, SymbolicOp.GTE, 7.2, PriorityTier.SOFT, "IMDb >= 7.2"),
            ]
            utt = (
                f"USER: Two hard requirements I cannot compromise on: it must have {d.title()} in the director's chair "
                f"AND it must strictly belong to the {g_conflict} genre. Ideally rated at least 7.2 on IMDb."
            )
        if _sig(cs) in seen_sigs:
            continue
        cores = [c for c in cs if c.priority == PriorityTier.CORE]
        if len(evaluate_constraint_conjunction(kg, cores)) < tau:
            seen_sigs.add(_sig(cs))
            n6 += 1
            queries.append(_pack_query(kg, relaxer, f"N6_{n6:03d}", "N6_core_infeasible_paraphrased", utt, cs, tau=tau))

    return queries


def save_benchmark(
    queries: Sequence[HardConstQuery],
    scenarios: Sequence[MultiTurnScenario],
    output_dir: Path | str,
    tag: str = "inspired",
) -> Tuple[Path, Path]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    p_single = out / f"crs_hardconst_single_{tag}.json"
    p_multi = out / f"crs_hardconst_multiturn_{tag}.json"
    with open(p_single, "w", encoding="utf-8") as f:
        json.dump([q.to_dict() for q in queries], f, indent=2, ensure_ascii=False)
    with open(p_multi, "w", encoding="utf-8") as f:
        json.dump([s.to_dict() for s in scenarios], f, indent=2, ensure_ascii=False)
    return p_single, p_multi


def load_benchmark(
    single_path: Path | str,
    multi_path: Optional[Path | str] = None,
) -> Tuple[List[HardConstQuery], List[MultiTurnScenario]]:
    with open(single_path, encoding="utf-8") as f:
        s_raw = json.load(f)
    queries = [HardConstQuery(**row) for row in s_raw]
    scenarios: List[MultiTurnScenario] = []
    if multi_path and Path(multi_path).exists():
        with open(multi_path, encoding="utf-8") as f:
            m_raw = json.load(f)
        scenarios = [MultiTurnScenario(**row) for row in m_raw]
    return queries, scenarios
