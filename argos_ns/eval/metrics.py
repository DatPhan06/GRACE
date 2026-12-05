"""Comprehensive Q1 Evaluation Metrics for Standard CRS and CRS-HardConst Benchmarks."""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set

import numpy as np

from argos_ns.constraints.models import PRIORITY_WEIGHTS, PriorityTier, SymbolicConstraint, SymbolicOp
from argos_ns.constraints.relaxation import build_relaxation_lattice
from argos_ns.constraints.verifier import evaluate_constraint_conjunction, evaluate_symbolic_constraint
from argos_ns.kg.engine import KnowledgeGraphEngine
from argos_ns.kg.schema import normalize_title, strip_leading_article


def _title_key(title: str) -> str:
    return strip_leading_article(normalize_title(title))


def compute_ranking_metrics_for_item(
    recommended_titles: Sequence[str],
    ground_truth_titles: Sequence[str],
    ks: Sequence[int] = (1, 5, 10, 50),
    catalog_title_keys: Optional[Set[str]] = None,
) -> Dict[str, float]:
    """Compute exact per-example Recall@K, NDCG@K, MRR@K, and Out-of-Catalog rate."""
    gt_keys = [_title_key(g) for g in ground_truth_titles if _title_key(g)]
    gt_set = set(gt_keys)
    rec_keys = [_title_key(r) for r in recommended_titles]

    out: Dict[str, float] = {}
    if not gt_set:
        for k in ks:
            out[f"recall@{k}"] = 0.0
            out[f"ndcg@{k}"] = 0.0
            out[f"mrr@{k}"] = 0.0
        out["ooc_rate"] = 0.0
        return out

    # Deduplicate recommended list preserving rank order
    dedup_recs: List[str] = []
    seen: Set[str] = set()
    for rk in rec_keys:
        if rk and rk not in seen:
            seen.add(rk)
            dedup_recs.append(rk)

    for k in ks:
        topk = dedup_recs[:k]
        hits = sum(1 for g in gt_keys if g in topk)
        out[f"recall@{k}"] = hits / len(gt_keys)

        # MRR@K
        rr = 0.0
        for rank, rk in enumerate(topk, start=1):
            if rk in gt_set:
                rr = 1.0 / rank
                break
        out[f"mrr@{k}"] = rr

        # NDCG@K (binary relevance)
        dcg = 0.0
        for rank, rk in enumerate(topk, start=1):
            if rk in gt_set:
                dcg += 1.0 / math.log2(rank + 1.0)
        ideal_hits = min(len(gt_set), k)
        idcg = sum(1.0 / math.log2(r + 1.0) for r in range(1, ideal_hits + 1))
        out[f"ndcg@{k}"] = (dcg / idcg) if idcg > 0 else 0.0

    # Out-of-catalog (hallucination) rate on top-10
    if catalog_title_keys is not None and dedup_recs[:10]:
        ooc = sum(1 for rk in dedup_recs[:10] if rk not in catalog_title_keys)
        out["ooc_rate"] = ooc / len(dedup_recs[:10])
    else:
        out["ooc_rate"] = 0.0

    return out


def aggregate_ranking_records(
    records: Sequence[Dict[str, Any]],
    ks: Sequence[int] = (1, 5, 10, 50),
) -> Dict[str, Any]:
    """Aggregate per-example CRS ranking logs, including Tail-Recall and Latency/Token stats."""
    if not records:
        return {"count": 0}

    metric_keys = [f"recall@{k}" for k in ks] + [f"ndcg@{k}" for k in ks] + [f"mrr@{k}" for k in ks] + ["ooc_rate"]
    summary: Dict[str, Any] = {"count": len(records)}

    for mk in metric_keys:
        vals = [float(r["metrics"].get(mk, 0.0)) for r in records]
        summary[mk] = round(float(np.mean(vals)), 5)

    # Strict non-repeated split (excludes targets already mentioned verbatim in prior context)
    non_rep = [r for r in records if not r.get("target_in_context", False)]
    summary["non_repeated_count"] = len(non_rep)
    if non_rep:
        for k in ks:
            summary[f"non_repeated_recall@{k}"] = round(
                float(np.mean([float(r["metrics"].get(f"recall@{k}", 0.0)) for r in non_rep])), 5
            )
            summary[f"non_repeated_ndcg@{k}"] = round(
                float(np.mean([float(r["metrics"].get(f"ndcg@{k}", 0.0)) for r in non_rep])), 5
            )

    # Long-tail stratification (bottom 80% / tail items by train frequency)
    tail_recs = [r for r in records if r.get("is_tail_target", False)]
    summary["tail_count"] = len(tail_recs)
    if tail_recs:
        summary["tail_recall@10"] = round(
            float(np.mean([float(r["metrics"].get("recall@10", 0.0)) for r in tail_recs])), 5
        )
        summary["tail_ndcg@10"] = round(
            float(np.mean([float(r["metrics"].get("ndcg@10", 0.0)) for r in tail_recs])), 5
        )

    # Efficiency & trajectory diagnostics
    lats = [float(r.get("total_latency_ms", 0.0)) for r in records]
    toks = [float(r.get("llm_usage", {}).get("total_tokens", 0.0)) for r in records]
    calls = [float(r.get("llm_usage", {}).get("llm_calls", 0.0)) for r in records]
    rel_trig = [1.0 if r.get("relaxation_triggered", False) else 0.0 for r in records]

    summary["latency_mean_ms"] = round(float(np.mean(lats)), 2)
    summary["latency_p95_ms"] = round(float(np.percentile(lats, 95)), 2)
    summary["avg_total_tokens"] = round(float(np.mean(toks)), 1)
    summary["avg_llm_calls"] = round(float(np.mean(calls)), 3)
    summary["relaxation_trigger_rate"] = round(float(np.mean(rel_trig)), 4)

    return summary


def compute_external_gold_relaxation_cost(
    kg: KnowledgeGraphEngine,
    recommended_ids: Sequence[str],
    gold_constraints: Sequence[SymbolicConstraint],
    tau: int = 3,
    eval_k: int = 5,
    alpha_opt: Optional[float] = None,
) -> float:
    """Compute External Gold-Evaluated Relaxation Cost J_ext(R_K; C_gold) strictly from
    the returned Top-K movies against the gold constraints C_gold.

    Mathematical Guarantee:
      Let S be the deduplicated in-catalog Top-K items (|S| >= tau) satisfying all gold CORE constraints.
      For each gold constraint c_j, l_j*(S) = min{l in L(c_j) : S subseteq M_G(c_j^(l))}.
      Since S subseteq intersect_j M_G(c_j^(l_j*(S))), the induced relaxation vector l*(S) is
      FEASIBLE with cardinality >= |S| >= tau. Therefore J_ext(S; C_gold) >= J*(C_gold) ALWAYS,
      making negative optimality gaps mathematically impossible even when an E2E LLM omits soft constraints.
    """
    dedup_topk: List[str] = []
    seen: Set[str] = set()
    for mid in recommended_ids[:eval_k]:
        if mid in kg.movies and mid not in seen:
            seen.add(mid)
            dedup_topk.append(mid)
    if len(dedup_topk) < tau:
        return float("nan")

    topk_set = set(dedup_topk)
    cores = [c for c in gold_constraints if c.priority == PriorityTier.CORE]
    if cores:
        core_sat = evaluate_constraint_conjunction(kg, cores)
        if not topk_set.issubset(core_sat):
            return float("nan")

    w_map = dict(PRIORITY_WEIGHTS)
    if alpha_opt is not None:
        w_map[PriorityTier.OPTIONAL] = float(alpha_opt)

    total_cost = 0.0
    for c in gold_constraints:
        if c.priority == PriorityTier.CORE or c.op == SymbolicOp.DROP:
            continue
        lat = build_relaxation_lattice(kg, c, priority_weights=w_map)
        matched_cost = lat[-1].weighted_cost
        for opt in lat:
            sat = evaluate_symbolic_constraint(kg, opt.constraint)
            if topk_set.issubset(sat):
                matched_cost = opt.weighted_cost
                break
        total_cost += matched_cost
    return float(total_cost)


def evaluate_hardconst_record(
    kg: KnowledgeGraphEngine,
    recommended_ids: Sequence[str],
    gold_constraints: Sequence[SymbolicConstraint],
    is_satisfiable: bool,
    is_core_feasible: bool,
    optimal_relax_cost: float,
    reported_relax_cost: Optional[float] = None,
    relax_status: Optional[str] = None,
    eval_k: int = 5,
    tau: int = 3,
    alpha_opt: Optional[float] = None,
) -> Dict[str, float]:
    """Deterministic constraint-compliance evaluation on a single CRS-HardConst query."""
    # Deduplicate recommended IDs while preserving rank order
    raw_topk = list(recommended_ids[:eval_k])
    topk: List[str] = []
    seen_ids: Set[str] = set()
    for mid in raw_topk:
        if mid in kg.movies and mid not in seen_ids:
            seen_ids.add(mid)
            topk.append(mid)
    ooc_count = sum(1 for mid in raw_topk if mid not in kg.movies)
    ooc_rate = (ooc_count / len(raw_topk)) if raw_topk else 0.0

    # Exact full constraint satisfaction
    exact_sat = evaluate_constraint_conjunction(kg, gold_constraints)
    # Exact CORE-only satisfaction
    cores = [c for c in gold_constraints if c.priority == PriorityTier.CORE]
    core_sat = evaluate_constraint_conjunction(kg, cores) if cores else kg.all_ids

    if topk:
        full_csr = sum(1 for mid in topk if mid in exact_sat) / len(topk)
        core_item_rate = sum(1 for mid in topk if mid in core_sat) / len(topk)
        core_preserved = 1.0 if all(mid in core_sat for mid in topk) else 0.0
    else:
        full_csr = 0.0
        core_item_rate = 1.0 if not is_core_feasible else 0.0
        # On provably core-infeasible queries, returning 0 violating items preserves core!
        core_preserved = 1.0 if not is_core_feasible else 0.0

    # Zero-result recovery on over-constrained relaxable queries (!is_satisfiable and is_core_feasible):
    # Strict Core-Safe ZRR requires >= tau distinct returned items with ZERO core violations in Top-K!
    zrr = 0.0
    zrr_any_core3 = 0.0
    if (not is_satisfiable) and is_core_feasible:
        valid_core_returned = sum(1 for mid in topk if mid in core_sat)
        zrr = 1.0 if (len(topk) >= tau and core_preserved == 1.0) else 0.0
        zrr_any_core3 = 1.0 if valid_core_returned >= tau else 0.0

    # Core-infeasibility detection on C6 (!is_core_feasible)
    infeasible_handled = 0.0
    if not is_core_feasible:
        infeasible_handled = 1.0 if core_preserved == 1.0 else 0.0

    # External Gold-Evaluated Relaxation Cost & Non-Negative Optimality Gap (fixes P0-5!)
    is_relaxable = (not is_satisfiable) and is_core_feasible
    if is_relaxable and zrr == 1.0:
        ext_cost = compute_external_gold_relaxation_cost(
            kg=kg,
            recommended_ids=topk,
            gold_constraints=gold_constraints,
            tau=tau,
            eval_k=eval_k,
            alpha_opt=alpha_opt,
        )
        if math.isfinite(ext_cost) and optimal_relax_cost >= 0.0:
            raw_gap = ext_cost - optimal_relax_cost
            # Clamp only tiny float representation noise (< 1e-7); mathematically guaranteed >= 0
            opt_gap = 0.0 if (-1e-7 < raw_gap < 0.0) else raw_gap
        else:
            opt_gap = float("nan")
        cost_val = ext_cost
    else:
        cost_val = float("nan")
        opt_gap = float("nan")

    return {
        "full_csr": float(full_csr),
        "core_item_rate": float(core_item_rate),
        "core_preserved": float(core_preserved),
        "zrr": float(zrr),
        "zrr_any_core3": float(zrr_any_core3),
        "infeasible_handled": float(infeasible_handled),
        "ooc_rate": float(ooc_rate),
        "returned_count": float(len(topk)),
        "relax_cost": cost_val,
        "optimality_gap": opt_gap,
    }


def aggregate_hardconst_records(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate CRS-HardConst metrics globally and broken down by category."""
    if not records:
        return {"count": 0}

    sat_recs = [r for r in records if r["is_satisfiable"]]
    relax_recs = [r for r in records if (not r["is_satisfiable"]) and r["is_core_feasible"]]
    infeas_recs = [r for r in records if not r["is_core_feasible"]]
    trig_relax_recs = [
        r for r in relax_recs if r.get("relaxation_status") not in (None, "none", "already_satisfied")
    ]

    def _mean(sub: Sequence[Dict[str, Any]], key: str) -> Optional[float]:
        vals = [float(r["metrics"][key]) for r in sub if key in r["metrics"] and math.isfinite(float(r["metrics"][key]))]
        return round(float(np.mean(vals)), 5) if vals else None

    valid_cost_n = sum(
        1 for r in relax_recs if math.isfinite(float(r["metrics"].get("relax_cost", float("nan"))))
    )

    summary: Dict[str, Any] = {
        "count": len(records),
        "satisfiable_count": len(sat_recs),
        "relaxable_count": len(relax_recs),
        "infeasible_count": len(infeas_recs),
        "overconstrained_valid_cost_count": valid_cost_n,
        # Headline reliability metrics
        "satisfiable_full_csr": _mean(sat_recs, "full_csr"),
        "overall_core_preserved_rate": _mean(records, "core_preserved"),
        "overall_core_item_rate": _mean(records, "core_item_rate"),
        "overconstrained_zrr": _mean(relax_recs, "zrr"),
        "overconstrained_zrr_any_core3": _mean(relax_recs, "zrr_any_core3"),
        "overconstrained_mean_relax_cost": _mean(relax_recs, "relax_cost"),
        "overconstrained_mean_opt_gap": _mean(relax_recs, "optimality_gap"),
        "core_infeasible_handled_rate": _mean(infeas_recs, "infeasible_handled"),
        "ooc_rate": _mean(records, "ooc_rate"),
        "latency_mean_ms": round(float(np.mean([float(r.get("total_latency_ms", 0.0)) for r in records])), 2),
        "relax_latency_mean_ms": round(
            float(np.mean([float(r.get("stage_latencies_ms", {}).get("relaxation", 0.0)) for r in relax_recs])), 3
        )
        if relax_recs
        else 0.0,
        "relax_latency_triggered_mean_ms": round(
            float(np.mean([float(r.get("stage_latencies_ms", {}).get("relaxation", 0.0)) for r in trig_relax_recs])), 3
        )
        if trig_relax_recs
        else 0.0,
        "relax_triggered_count": len(trig_relax_recs),
        "by_category": {},
    }

    cats = sorted({r["category"] for r in records})
    for cat in cats:
        sub = [r for r in records if r["category"] == cat]
        summary["by_category"][cat] = {
            "count": len(sub),
            "full_csr": _mean(sub, "full_csr"),
            "core_preserved": _mean(sub, "core_preserved"),
            "zrr": _mean(sub, "zrr"),
            "mean_relax_cost": _mean(sub, "relax_cost"),
            "mean_opt_gap": _mean(sub, "optimality_gap"),
            "infeasible_handled": _mean(sub, "infeasible_handled"),
        }

    return summary
