#!/usr/bin/env python3
"""Comprehensive Statistical Verification, Diagnostic Error Taxonomy, and
Publication-Grade Vector Figure Generator for ARGOS-NS (Knowledge-Based Systems).

Reads ONLY verified JSON/JSONL logs from `experiments/q1_final/` and produces:
  1. `paper/verified_analysis.json` (100% traceable metrics, 95% CIs, paired tests,
     TraceBound diagnostics, B&B efficiency stats, and error taxonomy).
  2. Five publication-grade vector PDF figures in `paper/figures/` (+ PNG previews).
"""

from __future__ import annotations

import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from argos_ns.eval.stats import (
    bootstrap_ci,
    compare_runs,
    load_jsonl_metrics,
    mcnemar_test,
    paired_bootstrap_test,
    wilcoxon_paired_test,
)

Q1_DIR = REPO_ROOT / "experiments" / "q1_final"
OUT_JSON = REPO_ROOT / "paper" / "verified_analysis.json"
FIG_DIR = REPO_ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
PREVIEW_DIR = REPO_ROOT / "experiments" / "fig_previews"
PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

# Colorblind-safe Okabe-Ito publication palette
PALETTE = {
    "argos": "#0072B2",       # rich blue
    "argos_cal": "#56B4E9",   # sky blue
    "stage1": "#009E73",      # bluish green
    "macs": "#E69F00",        # amber orange
    "argos_v1": "#D55E00",    # vermilion
    "static": "#CC79A7",      # reddish purple
    "zeroshot": "#7F7F7F",    # neutral gray
    "nover": "#2B2D42",       # charcoal
    "hardall": "#B8336A",     # crimson-magenta
}

# Global publication styling
mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Liberation Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9.0,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.0,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
    "legend.fontsize": 7.8,
    "legend.frameon": True,
    "legend.framealpha": 0.92,
    "legend.edgecolor": "#CCCCCC",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.linestyle": "--",
    "grid.alpha": 0.35,
    "grid.linewidth": 0.6,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def load_summary(rel_path: str) -> Dict[str, Any]:
    with open(Q1_DIR / rel_path, encoding="utf-8") as f:
        return json.load(f)


def load_jsonl_rows(rel_path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(Q1_DIR / rel_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def compute_suite_cis(rel_dir: str, configs: Sequence[str], metrics: Sequence[str], n_resamples: int = 10000) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for cfg in configs:
        s_path = Q1_DIR / rel_dir / cfg / "summary.json"
        j_path = Q1_DIR / rel_dir / cfg / "predictions.jsonl"
        if not s_path.exists():
            continue
        summary = json.load(open(s_path, encoding="utf-8"))
        cis: Dict[str, Any] = {}
        if j_path.exists():
            rows = load_jsonl_rows(f"{rel_dir}/{cfg}/predictions.jsonl")
            for mk in metrics:
                vals = [float(r["metrics"].get(mk, float("nan"))) for r in rows]
                vals = [v for v in vals if math.isfinite(v)]
                if vals:
                    m, lo, hi = bootstrap_ci(vals, n_resamples=n_resamples, seed=42)
                    cis[mk] = {"mean": round(m, 5), "ci95": [round(lo, 5), round(hi, 5)], "n": len(vals)}
            # Also tail recall@10 CI if present
            tail_vals = [float(r["metrics"].get("recall@10", 0.0)) for r in rows if r.get("is_tail_target", False)]
            if tail_vals:
                m, lo, hi = bootstrap_ci(tail_vals, n_resamples=n_resamples, seed=42)
                cis["tail_recall@10"] = {"mean": round(m, 5), "ci95": [round(lo, 5), round(hi, 5)], "n": len(tail_vals)}
        out[cfg] = {"summary": summary, "cis": cis}
    return out


def compute_hardconst_suite(rel_dir: str, configs: Sequence[str], n_resamples: int = 10000) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for cfg in configs:
        s_path = Q1_DIR / rel_dir / cfg / "summary.json"
        j_path = Q1_DIR / rel_dir / cfg / "predictions.jsonl"
        if not s_path.exists():
            continue
        summary = json.load(open(s_path, encoding="utf-8"))
        rows = load_jsonl_rows(f"{rel_dir}/{cfg}/predictions.jsonl")
        sat = [r for r in rows if r["is_satisfiable"]]
        rel = [r for r in rows if (not r["is_satisfiable"]) and r["is_core_feasible"]]
        inf = [r for r in rows if not r["is_core_feasible"]]

        cis: Dict[str, Any] = {}
        for label, subset, mk in [
            ("satisfiable_full_csr", sat, "full_csr"),
            ("overall_core_preserved_rate", rows, "core_preserved"),
            ("overconstrained_zrr", rel, "zrr"),
            ("overconstrained_mean_relax_cost", rel, "relax_cost"),
            ("overconstrained_mean_opt_gap", rel, "optimality_gap"),
            ("core_infeasible_handled_rate", inf, "infeasible_handled"),
        ]:
            vals = [float(r["metrics"].get(mk, float("nan"))) for r in subset]
            vals = [v for v in vals if math.isfinite(v)]
            if vals:
                m, lo, hi = bootstrap_ci(vals, n_resamples=n_resamples, seed=42)
                cis[label] = {"mean": round(m, 5), "ci95": [round(lo, 5), round(hi, 5)], "n": len(vals)}

        # B&B efficiency diagnostics on relaxable subset
        oracles = [float(r.get("oracle_calls", 0)) for r in rel]
        states = [float(r.get("states_expanded", 0)) for r in rel]
        rel_lats = [float(r.get("stage_latencies_ms", {}).get("relaxation", 0.0)) for r in rel]
        eff = {
            "oracle_calls_mean": round(float(np.mean(oracles)), 2) if oracles else 0.0,
            "oracle_calls_median": round(float(np.median(oracles)), 2) if oracles else 0.0,
            "oracle_calls_p95": round(float(np.percentile(oracles, 95)), 2) if oracles else 0.0,
            "oracle_calls_max": int(np.max(oracles)) if oracles else 0,
            "states_expanded_mean": round(float(np.mean(states)), 2) if states else 0.0,
            "states_expanded_median": round(float(np.median(states)), 2) if states else 0.0,
            "states_expanded_p95": round(float(np.percentile(states, 95)), 2) if states else 0.0,
            "states_expanded_max": int(np.max(states)) if states else 0,
            "relax_lat_mean_ms": round(float(np.mean(rel_lats)), 3) if rel_lats else 0.0,
            "relax_lat_median_ms": round(float(np.median(rel_lats)), 3) if rel_lats else 0.0,
            "relax_lat_p95_ms": round(float(np.percentile(rel_lats, 95)), 3) if rel_lats else 0.0,
            "relax_lat_max_ms": round(float(np.max(rel_lats)), 3) if rel_lats else 0.0,
        }
        out[cfg] = {"summary": summary, "cis": cis, "bnb_efficiency": eff}
    return out


def compare_hardconst_runs(rel_dir: str, cfg_a: str, cfg_b: str, n_resamples: int = 10000) -> Dict[str, Any]:
    rows_a = {r["id"]: r for r in load_jsonl_rows(f"{rel_dir}/{cfg_a}/predictions.jsonl")}
    rows_b = {r["id"]: r for r in load_jsonl_rows(f"{rel_dir}/{cfg_b}/predictions.jsonl")}
    common = sorted(set(rows_a) & set(rows_b))

    specs = [
        ("satisfiable_full_csr", [i for i in common if rows_a[i]["is_satisfiable"]], "full_csr", False),
        ("overall_core_preserved_rate", common, "core_preserved", True),
        ("overconstrained_zrr", [i for i in common if (not rows_a[i]["is_satisfiable"]) and rows_a[i]["is_core_feasible"]], "zrr", True),
        ("overconstrained_mean_relax_cost", [i for i in common if (not rows_a[i]["is_satisfiable"]) and rows_a[i]["is_core_feasible"]], "relax_cost", False),
        ("core_infeasible_handled_rate", [i for i in common if not rows_a[i]["is_core_feasible"]], "infeasible_handled", True),
    ]
    n_tests = len(specs)
    res: Dict[str, Any] = {}
    for label, subset, mk, is_bin in specs:
        va = [float(rows_a[i]["metrics"].get(mk, float("nan"))) for i in subset]
        vb = [float(rows_b[i]["metrics"].get(mk, float("nan"))) for i in subset]
        pairs = [(a, b) for a, b in zip(va, vb) if math.isfinite(a) and math.isfinite(b)]
        if not pairs:
            continue
        aa, bb = [p[0] for p in pairs], [p[1] for p in pairs]
        pb = paired_bootstrap_test(aa, bb, n_resamples=n_resamples, seed=42)
        ex = mcnemar_test(aa, bb) if is_bin else wilcoxon_paired_test(aa, bb)
        p_raw = ex["p_value"]
        p_bonf = min(1.0, p_raw * n_tests)
        res[label] = {
            "paired_n": len(pairs),
            "mean_a": round(float(np.mean(aa)), 5),
            "mean_b": round(float(np.mean(bb)), 5),
            "delta": round(pb["delta"], 5),
            "delta_ci95": [round(pb["ci_low"], 5), round(pb["ci_high"], 5)],
            "p_bootstrap": round(pb["p_value"], 6),
            "p_paired_test": round(p_raw, 6),
            "p_bonferroni": round(p_bonf, 6),
            "sig_05": p_bonf < 0.05,
            "sig_01": p_bonf < 0.01,
        }
    return res


def compute_diagnostics_and_error_taxonomy() -> Dict[str, Any]:
    """Deep QPP weight audit, latency breakdown, and honest Error Taxonomy across CRS & HardConst."""
    diag: Dict[str, Any] = {}

    # 1. QPP Weight & Stage Latency Distribution on ReDial Full 4,623 & INSPIRED 267
    for label, rel in [
        ("redial_full4623", "redial_full4623_32b/redial/argos_ns/predictions.jsonl"),
        ("inspired_267", "main_32b/inspired/argos_ns/predictions.jsonl"),
    ]:
        rows = load_jsonl_rows(rel)
        weights_agg = {k: [] for k in ("sem", "con", "col", "par")}
        stages_agg = defaultdict(list)
        stream_nonzero = {k: 0 for k in ("sem", "con", "col", "par")}
        rel_status = Counter()
        for r in rows:
            w = r.get("weights", {})
            for k in weights_agg:
                if k in w:
                    weights_agg[k].append(float(w[k]))
            sc = r.get("stream_counts", {})
            for k in stream_nonzero:
                if sc.get(k, 0) > 0:
                    stream_nonzero[k] += 1
            for sk, sv in r.get("stage_latencies_ms", {}).items():
                stages_agg[sk].append(float(sv))
            rel_status[str(r.get("relaxation_status"))] += 1

        diag[label] = {
            "n": len(rows),
            "weights_mean_std": {
                k: [round(float(np.mean(v)), 4), round(float(np.std(v)), 4)]
                for k, v in weights_agg.items() if v
            },
            "stream_active_rate": {k: round(v / len(rows), 4) for k, v in stream_nonzero.items()},
            "stage_latency_mean_ms": {
                k: round(float(np.mean(v)), 2) for k, v in stages_agg.items()
            },
            "stage_latency_p95_ms": {
                k: round(float(np.percentile(v, 95)), 2) for k, v in stages_agg.items()
            },
            "relaxation_status_counts": dict(rel_status),
        }

    # 2. CRS Error Taxonomy (paired argos_ns vs ablation_no_verifier on ReDial Full 4,623 & INSPIRED 267)
    crs_err: Dict[str, Any] = {}
    for label, path_a, path_nv in [
        (
            "redial_full4623",
            "redial_full4623_32b/redial/argos_ns/predictions.jsonl",
            "redial_full4623_32b/redial/ablation_no_verifier/predictions.jsonl",
        ),
        (
            "inspired_267",
            "main_32b/inspired/argos_ns/predictions.jsonl",
            "main_32b/inspired/ablation_no_verifier/predictions.jsonl",
        ),
    ]:
        ra = {r["id"]: r for r in load_jsonl_rows(path_a)}
        rnv = {r["id"]: r for r in load_jsonl_rows(path_nv)}
        common = sorted(set(ra) & set(rnv))
        n = len(common)
        hit10 = 0
        rank_miss_11_50 = 0
        verifier_pruned_hit10 = 0
        verifier_pruned_hit50 = 0
        verifier_rescued_hit10 = 0
        retrieval_miss_tail = 0
        retrieval_miss_head = 0
        for cid in common:
            m_a = ra[cid]["metrics"]
            m_nv = rnv[cid]["metrics"]
            h10_a = m_a["recall@10"] > 0.5
            h50_a = m_a["recall@50"] > 0.5
            h10_nv = m_nv["recall@10"] > 0.5
            h50_nv = m_nv["recall@50"] > 0.5
            is_tail = bool(ra[cid].get("is_tail_target", False))
            if h10_a:
                hit10 += 1
                if not h10_nv:
                    verifier_rescued_hit10 += 1
            elif h50_a:
                rank_miss_11_50 += 1
            elif h50_nv:
                verifier_pruned_hit50 += 1
                if h10_nv:
                    verifier_pruned_hit10 += 1
            else:
                if is_tail:
                    retrieval_miss_tail += 1
                else:
                    retrieval_miss_head += 1

        total_misses_10 = n - hit10
        crs_err[label] = {
            "n": n,
            "hit_at_10": hit10,
            "miss_at_10_total": total_misses_10,
            "reranking_miss_in_top50": rank_miss_11_50,
            "reranking_miss_pct_of_misses": round(100.0 * rank_miss_11_50 / max(total_misses_10, 1), 2),
            "verifier_pruned_from_top50": verifier_pruned_hit50,
            "verifier_pruned_from_top10": verifier_pruned_hit10,
            "verifier_pruned_pct_of_misses": round(100.0 * verifier_pruned_hit50 / max(total_misses_10, 1), 2),
            "verifier_rescued_into_top10": verifier_rescued_hit10,
            "pool_retrieval_miss_head": retrieval_miss_head,
            "pool_retrieval_miss_tail": retrieval_miss_tail,
            "pool_retrieval_miss_total": retrieval_miss_head + retrieval_miss_tail,
            "pool_retrieval_miss_pct_of_misses": round(100.0 * (retrieval_miss_head + retrieval_miss_tail) / max(total_misses_10, 1), 2),
        }
    diag["crs_error_taxonomy"] = crs_err

    # 3. HardConst E2E 500 Error Taxonomy (every single failure decomposed by category & mechanism)
    hc_rows = load_jsonl_rows("main_32b_hce2e/hardconst/argos_ns/predictions.jsonl")
    bench_items = {
        q["query_id"]: q
        for q in json.load(open(Q1_DIR / "main_32b_hce2e/benchmark/crs_hardconst_single_inspired.json", encoding="utf-8"))
    }
    by_cat_fail = defaultdict(Counter)
    sample_failures: List[Dict[str, Any]] = []
    total_hc_failures = 0
    for r in hc_rows:
        cat = r["category"]
        m = r["metrics"]
        is_sat = r["is_satisfiable"]
        is_cf = r["is_core_feasible"]
        failed = False
        reason = "pass"
        if is_sat and m["full_csr"] < 1.0 - 1e-6:
            failed = True
            if m["core_preserved"] < 0.5:
                reason = "E1_missed_or_misparsed_core"
            elif m["returned_count"] == 0:
                reason = "E2_false_infeasible_core"
            else:
                reason = "E3_missed_soft_or_2hop_constraint"
        elif (not is_sat) and is_cf and (m["zrr"] < 0.5 or m["core_preserved"] < 0.5):
            failed = True
            if r.get("relaxation_status") == "infeasible_core" or m["returned_count"] == 0:
                reason = "E2_false_infeasible_core_tier_promotion"
            elif m["core_preserved"] < 0.5:
                reason = "E1_missed_or_misparsed_core"
            else:
                reason = "E4_insufficient_recovery_lt_tau"
        elif (not is_cf) and m["infeasible_handled"] < 0.5:
            failed = True
            reason = "E5_false_satisfiable_core_demotion"

        by_cat_fail[cat][reason] += 1
        if failed:
            total_hc_failures += 1
            if len(sample_failures) < 12 and sum(1 for x in sample_failures if x["category"] == cat) < 2:
                q = bench_items.get(r["id"], {})
                sample_failures.append({
                    "id": r["id"],
                    "category": cat,
                    "reason": reason,
                    "utterance": q.get("utterance", ""),
                    "relaxation_status": r.get("relaxation_status"),
                    "full_csr": m["full_csr"],
                    "core_preserved": m["core_preserved"],
                    "zrr": m["zrr"],
                    "infeasible_handled": m["infeasible_handled"],
                    "returned_count": m["returned_count"],
                })

    reason_totals = Counter()
    for c_cnt in by_cat_fail.values():
        for k, v in c_cnt.items():
            if k != "pass":
                reason_totals[k] += v

    diag["hardconst_e2e_error_taxonomy"] = {
        "total_queries": len(hc_rows),
        "total_perfect_pass": len(hc_rows) - total_hc_failures,
        "total_failures": total_hc_failures,
        "overall_failure_rate_pct": round(100.0 * total_hc_failures / len(hc_rows), 2),
        "by_reason_counts": dict(reason_totals),
        "by_reason_pct_of_failures": {
            k: round(100.0 * v / max(total_hc_failures, 1), 2) for k, v in reason_totals.items()
        },
        "by_category": {k: dict(v) for k, v in sorted(by_cat_fail.items())},
        "representative_cases": sample_failures,
    }

    return diag


def save_fig(fig: plt.Figure, name: str) -> None:
    pdf_path = FIG_DIR / f"{name}.pdf"
    png_path = PREVIEW_DIR / f"{name}.png"
    fig.savefig(pdf_path, format="pdf", dpi=300)
    fig.savefig(png_path, format="png", dpi=220)
    plt.close(fig)
    print(f"  Saved {pdf_path.name} & preview {png_path.name}")


def attach_true_e2e_cost(analysis: Dict[str, Any]) -> None:
    """Compute honest uncached end-to-end latency, tokens, and LLM calls by adding back the
    measured Stage-1 Profiler cost whenever downstream ablations reused frozen Stage-1 caches
    for zero-variance paired evaluation."""
    suite_map = [
        ("redial_full4623", "redial_full4623_32b/redial"),
        ("redial_500", "main_32b/redial"),
        ("inspired_267", "main_32b/inspired"),
    ]
    for s_key, rel_dir in suite_map:
        d = analysis[s_key]
        # Measure Stage-1 profiler cost from argos_ns (always executed cold on Stage-1)
        ref_rows = load_jsonl_rows(f"{rel_dir}/argos_ns/predictions.jsonl")
        prof_ms = float(np.mean([r.get("stage_latencies_ms", {}).get("profiler", 0.0) for r in ref_rows]))
        # Measure Stage-1 token cost: argos_ns total_tokens minus argos_ns_calibrated (or stage-2-only) tokens
        if "ablation_no_verifier" in d and s_key == "redial_full4623":
            s2_toks = float(d["ablation_no_verifier"]["summary"].get("avg_total_tokens", 0.0))
        elif "argos_ns_calibrated" in d:
            s2_toks = float(d["argos_ns_calibrated"]["summary"].get("avg_total_tokens", 0.0))
        else:
            s2_toks = 0.0
        ref_toks = float(d["argos_ns"]["summary"].get("avg_total_tokens", 0.0))
        prof_toks = max(0.0, ref_toks - s2_toks) if s2_toks > 0 else 0.0

        for cfg, entry in d.items():
            s = entry["summary"]
            j_path = Q1_DIR / rel_dir / cfg / "predictions.jsonl"
            if cfg == "zero_shot_llm" or not j_path.exists():
                s["true_e2e_latency_ms"] = round(float(s["latency_mean_ms"]), 2)
                s["true_e2e_tokens"] = round(float(s.get("avg_total_tokens", 0.0)), 1)
                s["true_e2e_llm_calls"] = round(float(s.get("avg_llm_calls", 1.0)), 3)
                continue
            rows = load_jsonl_rows(f"{rel_dir}/{cfg}/predictions.jsonl")
            c_prof_ms = float(np.mean([r.get("stage_latencies_ms", {}).get("profiler", 0.0) for r in rows]))
            cache_hit = c_prof_ms < 5.0
            add_ms = prof_ms if cache_hit else 0.0
            add_toks = prof_toks if cache_hit else 0.0
            add_calls = 1.0 if cache_hit else 0.0
            s["true_e2e_latency_ms"] = round(float(s["latency_mean_ms"]) + add_ms, 2)
            s["true_e2e_tokens"] = round(float(s.get("avg_total_tokens", 0.0)) + add_toks, 1)
            s["true_e2e_llm_calls"] = round(float(s.get("avg_llm_calls", 0.0)) + add_calls, 3)


def generate_figures(analysis: Dict[str, Any]) -> None:
    print("\nGenerating publication-grade vector PDF figures...")

    ins = analysis["inspired_267"]
    rd5 = analysis["redial_500"]
    hc_e2e = analysis["hardconst_e2e_500"]
    hc_gold = analysis["hardconst_gold_500"]

    # =========================================================================
    # FIG 1: Reliability vs Open-Chat Recall Pareto Frontier (2-panel)
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.5, 3.25), sharey=False)

    pts = [
        ("ARGOS-NS (Ours)", hc_e2e["argos_ns"]["summary"]["satisfiable_full_csr"] * 100,
         ins["argos_ns"]["summary"]["recall@50"] * 100, rd5["argos_ns"]["summary"]["recall@10"] * 100,
         PALETTE["argos"], "*", 165, (-68, 12), (-68, 9)),
        ("Stage-1 Only", hc_e2e["ablation_stage1_only"]["summary"]["satisfiable_full_csr"] * 100,
         ins["ablation_stage1_only"]["summary"]["recall@50"] * 100, rd5["ablation_stage1_only"]["summary"]["recall@10"] * 100,
         PALETTE["stage1"], "D", 55, (-82, -2), (-86, 4)),
        ("Hard-All Verifier", hc_e2e["argos_ns"]["summary"]["satisfiable_full_csr"] * 100,
         ins["ablation_hard_all_verifier"]["summary"]["recall@50"] * 100, rd5["ablation_hard_all_verifier"]["summary"]["recall@10"] * 100,
         PALETTE["hardall"], "X", 78, (-88, -14), (-92, -10)),
        ("MACS-Style", hc_e2e["macs_style"]["summary"]["satisfiable_full_csr"] * 100,
         ins["macs_style"]["summary"]["recall@50"] * 100, rd5["macs_style"]["summary"]["recall@10"] * 100,
         PALETTE["macs"], "s", 64, (-66, 8), (-66, 8)),
        ("ARGOS-v1 (Pure-LLM)", hc_e2e["argos_v1"]["summary"]["satisfiable_full_csr"] * 100,
         ins["argos_v1"]["summary"]["recall@50"] * 100, rd5["argos_v1"]["summary"]["recall@10"] * 100,
         PALETTE["argos_v1"], "^", 68, (-34, 10), (-34, 10)),
        ("Static-Hybrid (32B)", hc_e2e["grace_local"]["summary"]["satisfiable_full_csr"] * 100,
         ins["grace_local"]["summary"]["recall@50"] * 100, rd5["grace_local"]["summary"]["recall@10"] * 100,
         PALETTE["static"], "o", 64, (6, 8), (6, 8)),
    ]

    for ax, idx_y, ylabel, title, nv_val in [
        (ax1, 2, "INSPIRED Full Recall@50 (%)", "(a) Sparse Open-Chat (INSPIRED, n=267)", ins["ablation_no_verifier"]["summary"]["recall@50"] * 100),
        (ax2, 3, "ReDial Recall@10 (%)", "(b) Dense Open-Chat (ReDial, n=500)", rd5["ablation_no_verifier"]["summary"]["recall@10"] * 100),
    ]:
        ax.axhline(nv_val, color=PALETTE["nover"], linestyle=":", linewidth=1.15, alpha=0.85)
        ax.text(46.2, nv_val + (0.65 if idx_y == 2 else 0.35),
                f"No-Verifier Ceiling ({nv_val:.1f}%)", fontsize=7.2, color=PALETTE["nover"], style="italic")

        x_tg = hc_e2e["argos_ns"]["summary"]["satisfiable_full_csr"] * 100
        y_ha = ins["ablation_hard_all_verifier"]["summary"]["recall@50"] * 100 if idx_y == 2 else rd5["ablation_hard_all_verifier"]["summary"]["recall@10"] * 100
        y_tg = ins["argos_ns"]["summary"]["recall@50"] * 100 if idx_y == 2 else rd5["argos_ns"]["summary"]["recall@10"] * 100
        ax.annotate(
            "", xy=(x_tg, y_tg - 0.7), xytext=(x_tg, y_ha + 0.7),
            arrowprops=dict(arrowstyle="->", color=PALETTE["argos"], lw=1.45, ls="--"),
        )
        # Put Tier-Gate callout cleanly on the RIGHT side of the arrow (extra room x=96..106)
        ax.text(x_tg + 1.8, (y_ha + y_tg) / 2.0, f"+{y_tg - y_ha:.1f}\nTier-\nGate", fontsize=6.8,
                color=PALETTE["argos"], fontweight="bold", va="center", ha="left")

        for name, xv, y1, y2, col, mk, sz, off1, off2 in pts:
            yv = y1 if idx_y == 2 else y2
            off = off1 if idx_y == 2 else off2
            ax.scatter([xv], [yv], color=col, marker=mk, s=sz, zorder=5, edgecolors="white", linewidth=0.6)
            weight = "bold" if "Ours" in name else "normal"
            ap = dict(arrowstyle="-", color="#999999", lw=0.6) if ("Stage-1" in name or "Hard-All" in name) else None
            ax.annotate(name, (xv, yv), xytext=off, textcoords="offset points",
                        fontsize=7.3, fontweight=weight, color="#1A1A1A", arrowprops=ap)

        ax.set_xlabel("CRS-HardConst E2E Sat-CSR (%)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_xlim(44, 106.5)
        ax.set_ylim((10, 49.5) if idx_y == 2 else (16.5, 34.0))

    fig.tight_layout(w_pad=1.6)
    save_fig(fig, "fig1_pareto_frontier")

    # =========================================================================
    # FIG 2: CRS-HardConst E2E Category Breakdown & Minimum-Cost Relaxation
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.35), gridspec_kw={"width_ratios": [1.38, 1.0]})

    cats = [
        ("C1_conjunctive", "C1\nConj.", "full_csr"),
        ("C2_exclusion", "C2\nExcl.", "full_csr"),
        ("C3_multihop", "C3\n2-Hop", "full_csr"),
        ("C4_overconstrained_soft", "C4\nSoft-OC", "zrr"),
        ("C5_entity_conflict", "C5\nEnt-OC", "zrr"),
        ("C6_core_infeasible", "C6\nInfeas.", "infeasible_handled"),
    ]
    x = np.arange(len(cats))
    width = 0.20
    sys_bars = [
        ("ARGOS-NS (Ours)", "argos_ns", PALETTE["argos"]),
        ("MACS-Style", "macs_style", PALETTE["macs"]),
        ("ARGOS-v1 (Pure-LLM)", "argos_v1", PALETTE["argos_v1"]),
        ("Static-Hybrid", "grace_local", PALETTE["static"]),
    ]
    for i, (lbl, key, col) in enumerate(sys_bars):
        vals = [hc_e2e[key]["summary"]["by_category"][c][mk] * 100.0 for c, _, mk in cats]
        ax1.bar(x + (i - 1.5) * width, vals, width, label=lbl, color=col, edgecolor="white", linewidth=0.4)

    ax1.set_xticks(x)
    ax1.set_xticklabels([c[1] for c in cats])
    ax1.set_ylabel("Primary Compliance Metric (%)")
    ax1.set_ylim(0, 128)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_title("(a) CRS-HardConst E2E by Category (n=500)")
    ax1.legend(loc="upper center", ncol=2, fontsize=6.9, columnspacing=0.9, handlelength=1.2, bbox_to_anchor=(0.5, 1.00))

    # Panel B: Mean Relaxation Cost & Optimality Gap (Gold vs E2E)
    regimes = ["Gold Spec.\n(n=180)", "Natural Lang. E2E\n(n=180)"]
    rx = np.arange(len(regimes))
    bw = 0.30
    argos_costs = [
        hc_gold["argos_ns"]["summary"]["overconstrained_mean_relax_cost"],
        hc_e2e["argos_ns"]["summary"]["overconstrained_mean_relax_cost"],
    ]
    macs_costs = [
        hc_gold["macs_style"]["summary"]["overconstrained_mean_relax_cost"],
        hc_e2e["macs_style"]["summary"]["overconstrained_mean_relax_cost"],
    ]
    argos_gaps = [
        abs(hc_gold["argos_ns"]["summary"]["overconstrained_mean_opt_gap"]),
        abs(hc_e2e["argos_ns"]["summary"]["overconstrained_mean_opt_gap"]),
    ]
    macs_gaps = [
        abs(hc_gold["macs_style"]["summary"]["overconstrained_mean_opt_gap"]),
        abs(hc_e2e["macs_style"]["summary"]["overconstrained_mean_opt_gap"]),
    ]
    ax2.bar(rx - bw / 2, argos_costs, bw, label="ARGOS-NS (Exact B&B)", color=PALETTE["argos"], edgecolor="white")
    ax2.bar(rx + bw / 2, macs_costs, bw, label="MACS (Static Drop)", color=PALETTE["macs"], edgecolor="white")

    for idx_r in range(2):
        red_pct = (1.0 - argos_costs[idx_r] / macs_costs[idx_r]) * 100.0
        ax2.text(rx[idx_r] - bw / 2, argos_costs[idx_r] + 0.06, f"{argos_costs[idx_r]:.2f}\n(gap={argos_gaps[idx_r]:.2f})",
                 ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=PALETTE["argos"])
        ax2.text(rx[idx_r] + bw / 2, macs_costs[idx_r] + 0.06, f"{macs_costs[idx_r]:.2f}\n(gap={macs_gaps[idx_r]:.2f})",
                 ha="center", va="bottom", fontsize=6.9, color="#8C5A00")
        ax2.annotate(f"-{red_pct:.1f}%", xy=(rx[idx_r] - bw / 2, argos_costs[idx_r] + 0.52),
                     xytext=(rx[idx_r] - 0.02, macs_costs[idx_r] + 0.56),
                     ha="center", fontsize=7.6, fontweight="bold", color="#B22222",
                     arrowprops=dict(arrowstyle="->", color="#B22222", lw=1.05))

    ax2.set_xticks(rx)
    ax2.set_xticklabels(regimes)
    ax2.set_ylabel(r"Mean Weighted Relaxation Cost $J(C^*)$")
    ax2.set_ylim(0, 3.85)
    ax2.set_yticks([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
    ax2.set_title("(b) Minimum-Cost Relaxation Fidelity")
    ax2.legend(loc="upper center", ncol=1, fontsize=6.9, bbox_to_anchor=(0.5, 1.00))

    fig.tight_layout(w_pad=1.5)
    save_fig(fig, "fig2_hardconst_category_cost")

    # =========================================================================
    # FIG 3: Leave-One-Out Ablation Impact (Delta R@10 & Delta R@50)
    # =========================================================================
    abls = [
        ("LLM-Guessed Weights\n(TraceBound)", "ablation_llm_weights"),
        ("Fixed Static WRRF", "ablation_fixed_wrrf"),
        ("Listwise Rerank\n(vs. Par+)", "ablation_listwise_rerank"),
        (r"w/o MV-SBNet + $\mathrm{EASE}^R$", "ablation_no_sb_projector"),
        ("Hard-All Verifier\n(w/o Tier-Gate)", "ablation_hard_all_verifier"),
        ("w/o Dialogue-kNN", "ablation_no_dialogue_knn"),
        ("w/o Parametric\nStream", "ablation_no_parametric"),
        ("Stage-1 Only\n(1 LLM Call)", "ablation_stage1_only"),
        ("w/o Signal Hints\nin Par+", "ablation_no_signal_rerank"),
    ]
    base_rd10 = rd5["argos_ns"]["summary"]["recall@10"] * 100
    base_ins10 = ins["argos_ns"]["summary"]["recall@10"] * 100
    base_rd50 = rd5["argos_ns"]["summary"]["recall@50"] * 100
    base_ins50 = ins["argos_ns"]["summary"]["recall@50"] * 100

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.85), sharey=True)
    y = np.arange(len(abls))
    h = 0.36

    d_rd10 = [rd5[k]["summary"]["recall@10"] * 100 - base_rd10 for _, k in abls]
    d_ins10 = [ins[k]["summary"]["recall@10"] * 100 - base_ins10 for _, k in abls]
    d_rd50 = [rd5[k]["summary"]["recall@50"] * 100 - base_rd50 for _, k in abls]
    d_ins50 = [ins[k]["summary"]["recall@50"] * 100 - base_ins50 for _, k in abls]

    ax1.axvline(0, color="#333333", linewidth=0.9)
    b1 = ax1.barh(y - h / 2, d_rd10, h, label="ReDial (n=500)", color=PALETTE["argos"], edgecolor="white")
    b2 = ax1.barh(y + h / 2, d_ins10, h, label="INSPIRED Full (n=267)", color=PALETTE["macs"], edgecolor="white")
    for idx_a in range(len(abls)):
        v1, v2 = d_rd10[idx_a], d_ins10[idx_a]
        ax1.text(v1 + (-0.18 if v1 < 0 else 0.14), y[idx_a] - h / 2, f"{v1:+.1f}", va="center",
                 ha="right" if v1 < 0 else "left", fontsize=6.9, color="#1A1A1A")
        ax1.text(v2 + (-0.18 if v2 < 0 else 0.14), y[idx_a] + h / 2, f"{v2:+.1f}", va="center",
                 ha="right" if v2 < 0 else "left", fontsize=6.9, color="#6B4400")
    ax1.set_yticks(y)
    ax1.set_yticklabels([a[0] for a in abls], fontsize=7.8)
    ax1.invert_yaxis()
    ax1.set_xlabel(r"$\Delta$ Recall@10 vs. Full ARGOS-NS (pts)")
    ax1.set_title("(a) Top-10 Ranking Impact")
    ax1.set_xlim(-7.9, 2.2)

    ax2.axvline(0, color="#333333", linewidth=0.9)
    ax2.barh(y - h / 2, d_rd50, h, color=PALETTE["argos"], edgecolor="white")
    ax2.barh(y + h / 2, d_ins50, h, color=PALETTE["macs"], edgecolor="white")
    for idx_a in range(len(abls)):
        v1, v2 = d_rd50[idx_a], d_ins50[idx_a]
        ax2.text(v1 + (-0.22 if v1 < 0 else 0.18), y[idx_a] - h / 2, f"{v1:+.1f}", va="center",
                 ha="right" if v1 < 0 else "left", fontsize=6.9, color="#1A1A1A")
        ax2.text(v2 + (-0.22 if v2 < 0 else 0.18), y[idx_a] + h / 2, f"{v2:+.1f}", va="center",
                 ha="right" if v2 < 0 else "left", fontsize=6.9, color="#6B4400")
    ax2.set_xlabel(r"$\Delta$ Recall@50 vs. Full ARGOS-NS (pts)")
    ax2.set_title("(b) Recall@50 Depth Impact")
    ax2.set_xlim(-8.8, 2.6)

    fig.legend([b1, b2], ["ReDial (n=500)", "INSPIRED Full (n=267)"],
               loc="lower center", bbox_to_anchor=(0.56, -0.04), ncol=2, fontsize=8.0)
    fig.tight_layout(w_pad=1.2, rect=(0, 0.04, 1, 1))
    save_fig(fig, "fig3_ablation_delta")

    # =========================================================================
    # FIG 4: Multi-Scale Generalization (7B -> 14B -> 32B-AWQ)
    # =========================================================================
    ms = analysis["multiscale"]
    scales = ["7B", "14B", "32B-AWQ"]
    sx = np.arange(len(scales))

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.7, 3.05))
    line_specs = [
        ("ARGOS-NS (Ours)", "argos_ns", PALETTE["argos"], "o", "-", 2.1),
        ("Stage-1 Only", "ablation_stage1_only", PALETTE["stage1"], "D", "--", 1.5),
        ("MACS-Style", "macs_style", PALETTE["macs"], "s", "-.", 1.5),
        ("Static-Hybrid", "grace_local", PALETTE["static"], "^", ":", 1.5),
        ("Zero-Shot LLM", "zero_shot_llm", PALETTE["zeroshot"], "v", ":", 1.4),
    ]

    for lbl, cfg, col, mk, ls, lw in line_specs:
        ys = [ms[sc]["redial"][cfg]["summary"]["recall@10"] * 100 for sc in scales]
        ax1.plot(sx, ys, label=lbl, color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=5.2)
    ax1.set_xticks(sx)
    ax1.set_xticklabels(scales)
    ax1.set_ylabel("Recall@10 (%)")
    ax1.set_ylim(13, 34)
    ax1.set_title("(a) ReDial (n=500)")

    for lbl, cfg, col, mk, ls, lw in line_specs:
        ys = [ms[sc]["inspired"][cfg]["summary"]["recall@10"] * 100 for sc in scales]
        ax2.plot(sx, ys, label=lbl, color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=5.2)
    ax2.set_xticks(sx)
    ax2.set_xticklabels(scales)
    ax2.set_ylabel("Recall@10 (%)")
    ax2.set_ylim(2, 27)
    ax2.set_title("(b) INSPIRED Full (n=267)")

    hc_lines = [
        ("ARGOS-NS Sat-CSR", "argos_ns", "satisfiable_full_csr", PALETTE["argos"], "o", "-", 2.1),
        ("ARGOS-NS Core-Pres.", "argos_ns", "overall_core_preserved_rate", PALETTE["argos_cal"], "D", "--", 1.8),
        ("MACS Sat-CSR", "macs_style", "satisfiable_full_csr", PALETTE["macs"], "s", "-.", 1.5),
        ("Static-Hybrid Sat-CSR", "grace_local", "satisfiable_full_csr", PALETTE["static"], "^", ":", 1.5),
    ]
    # Use strictly matched n=200 HardConst E2E cohort across 7B, 14B, and 32B-AWQ!
    ids_200 = {r["id"] for r in load_jsonl_rows("scale_14b/hardconst/argos_ns/predictions.jsonl")}
    hc32_200: Dict[str, Dict[str, float]] = {}
    for cfg in ("argos_ns", "macs_style", "grace_local"):
        rows32 = [r for r in load_jsonl_rows(f"main_32b_hce2e/hardconst/{cfg}/predictions.jsonl") if r["id"] in ids_200]
        sat32 = [r for r in rows32 if r["is_satisfiable"]]
        hc32_200[cfg] = {
            "satisfiable_full_csr": float(np.mean([r["metrics"]["full_csr"] for r in sat32])),
            "overall_core_preserved_rate": float(np.mean([r["metrics"]["core_preserved"] for r in rows32])),
        }
    for lbl, cfg, mk_name, col, mk, ls, lw in hc_lines:
        ys = [
            (hc32_200[cfg][mk_name] if sc == "32B-AWQ" else ms[sc]["hardconst_e2e"][cfg]["summary"][mk_name]) * 100
            for sc in scales
        ]
        ax3.plot(sx, ys, label=lbl, color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=5.2)
    ax3.set_xticks(sx)
    ax3.set_xticklabels(scales)
    ax3.set_ylabel("Compliance Rate (%)")
    ax3.set_ylim(0, 106)
    ax3.set_title("(c) HardConst E2E (n=200)")
    ax3.legend(loc="lower right", fontsize=6.3, handlelength=1.5, borderpad=0.35, labelspacing=0.25)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.35, -0.02), ncol=3, fontsize=7.3)
    fig.tight_layout(w_pad=1.2, rect=(0, 0.11, 1, 1))
    save_fig(fig, "fig4_multiscale_scaling")

    # =========================================================================
    # FIG 5: Accuracy vs. True Uncached End-to-End Latency (ReDial 500 & INSPIRED 267)
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.25))
    lat_cfgs = [
        ("Zero-Shot 32B", "zero_shot_llm", PALETTE["zeroshot"], "v", 60),
        ("Stage-1 Only (1 Call)", "ablation_stage1_only", PALETTE["stage1"], "D", 72),
        ("ARGOS-NS (Ours)", "argos_ns", PALETTE["argos"], "*", 175),
        ("Listwise Rerank", "ablation_listwise_rerank", "#6A5ACD", "X", 72),
        ("Static-Hybrid", "grace_local", PALETTE["static"], "o", 62),
        ("MACS-Style", "macs_style", PALETTE["macs"], "s", 62),
        ("ARGOS-v1 (Pure-LLM)", "argos_v1", PALETTE["argos_v1"], "^", 68),
        ("Best-of-3 Compute", "grace_matched_compute", "#8B4513", "h", 68),
    ]
    offsets_rd = {
        "zero_shot_llm": (-6, -24),
        "ablation_stage1_only": (-24, -28),
        "argos_ns": (14, 10),
        "ablation_listwise_rerank": (14, -4),
        "grace_local": (16, -22),
        "macs_style": (14, 14),
        "argos_v1": (-30, 14),
        "grace_matched_compute": (-76, 14),
    }
    offsets_ins = {
        "zero_shot_llm": (8, -16),
        "ablation_stage1_only": (-20, -28),
        "argos_ns": (14, 10),
        "ablation_listwise_rerank": (14, -4),
        "grace_local": (16, -10),
        "macs_style": (14, 12),
        "argos_v1": (-42, 16),
        "grace_matched_compute": (-76, 16),
    }

    for ax, suite_d, offs, title, ylim in [
        (ax1, rd5, offsets_rd, "(a) ReDial (n=500, Qwen2.5-32B)", (16.8, 34.5)),
        (ax2, ins, offsets_ins, "(b) INSPIRED Full (n=267, Qwen2.5-32B)", (5.8, 27.5)),
    ]:
        pf_keys = ["zero_shot_llm", "ablation_stage1_only", "argos_ns"]
        px = [suite_d[k]["summary"]["true_e2e_latency_ms"] / 1000.0 for k in pf_keys]
        py = [suite_d[k]["summary"]["recall@10"] * 100.0 for k in pf_keys]
        ax.plot(px, py, linestyle="--", color=PALETTE["argos"], alpha=0.60, linewidth=1.3, zorder=2)

        for lbl, key, col, mk, sz in lat_cfgs:
            xv = suite_d[key]["summary"]["true_e2e_latency_ms"] / 1000.0
            yv = suite_d[key]["summary"]["recall@10"] * 100.0
            ax.scatter([xv], [yv], color=col, marker=mk, s=sz, zorder=5, edgecolors="white", linewidth=0.5)
            wt = "bold" if key in ("argos_ns", "ablation_stage1_only") else "normal"
            ax.annotate(
                lbl, (xv, yv), xytext=offs[key], textcoords="offset points",
                fontsize=6.9, fontweight=wt,
                arrowprops=dict(arrowstyle="-", color="#999999", lw=0.55, shrinkA=0, shrinkB=4),
            )

        ax.set_xlabel("True Uncached End-to-End Latency (s/turn, A100)")
        ax.set_ylabel("Recall@10 (%)")
        ax.set_title(title)
        ax.set_xlim(0.1, 5.55)
        ax.set_ylim(*ylim)

    fig.tight_layout(w_pad=1.5)
    save_fig(fig, "fig5_latency_pareto")


def main() -> None:
    if "--plots-only" in sys.argv and OUT_JSON.exists():
        analysis = json.load(open(OUT_JSON, encoding="utf-8"))
        attach_true_e2e_cost(analysis)
        with open(OUT_JSON, "w", encoding="utf-8") as f:
            json.dump(analysis, f, indent=2)
        generate_figures(analysis)
        return
    print("Computing verified statistics, 95% Bootstrap CIs, and paired significance tests...")
    all_17 = [
        "argos_ns", "argos_ns_calibrated", "ablation_stage1_only", "ablation_no_verifier",
        "zero_shot_llm", "grace_local", "grace_matched_compute", "argos_v1", "macs_style",
        "ablation_listwise_rerank", "ablation_hard_all_verifier", "ablation_no_sb_projector",
        "ablation_no_dialogue_knn", "ablation_no_parametric", "ablation_no_signal_rerank",
        "ablation_fixed_wrrf", "ablation_llm_weights",
    ]
    crs_metrics = ("recall@1", "recall@5", "recall@10", "recall@50", "ndcg@10", "mrr@10")
    hc_cfgs = ("argos_ns", "ablation_stage1_only", "macs_style", "argos_v1", "grace_local")

    analysis: Dict[str, Any] = {}
    analysis["redial_full4623"] = compute_suite_cis(
        "redial_full4623_32b/redial",
        ("argos_ns", "ablation_stage1_only", "ablation_no_verifier", "zero_shot_llm"),
        crs_metrics,
    )
    analysis["redial_500"] = compute_suite_cis("main_32b/redial", all_17, crs_metrics)
    analysis["inspired_267"] = compute_suite_cis("main_32b/inspired", all_17, crs_metrics)
    analysis["hardconst_gold_500"] = compute_hardconst_suite("main_32b/hardconst", hc_cfgs)
    analysis["hardconst_e2e_500"] = compute_hardconst_suite("main_32b_hce2e/hardconst", hc_cfgs)

    # Multi-turn 50
    analysis["multiturn_50"] = {
        cfg: load_summary(f"main_32b/multiturn/{cfg}/summary.json")
        for cfg in hc_cfgs
    }

    # Multi-scale 7B / 14B / 32B-AWQ
    ms_cfgs = ("argos_ns", "ablation_stage1_only", "grace_local", "macs_style", "zero_shot_llm")
    ms_hc_cfgs = ("argos_ns", "macs_style", "grace_local")
    analysis["multiscale"] = {
        "7B": {
            "redial": compute_suite_cis("scale_7b/redial", ms_cfgs, crs_metrics, n_resamples=5000),
            "inspired": compute_suite_cis("scale_7b/inspired", ms_cfgs, crs_metrics, n_resamples=5000),
            "hardconst_e2e": compute_hardconst_suite("scale_7b/hardconst", ms_hc_cfgs, n_resamples=5000),
        },
        "14B": {
            "redial": compute_suite_cis("scale_14b/redial", ms_cfgs, crs_metrics, n_resamples=5000),
            "inspired": compute_suite_cis("scale_14b/inspired", ms_cfgs, crs_metrics, n_resamples=5000),
            "hardconst_e2e": compute_hardconst_suite("scale_14b/hardconst", ms_hc_cfgs, n_resamples=5000),
        },
        "32B-AWQ": {
            "redial": {k: analysis["redial_500"][k] for k in ms_cfgs},
            "inspired": {k: analysis["inspired_267"][k] for k in ms_cfgs},
            "hardconst_e2e": {k: analysis["hardconst_e2e_500"][k] for k in ms_hc_cfgs},
        },
    }

    # Paired significance tests (10,000 bootstrap + McNemar/Wilcoxon + Bonferroni)
    sig: Dict[str, Any] = {}

    # ReDial Full 4,623
    sig["redial_full4623"] = {}
    for base_cfg in ("zero_shot_llm", "ablation_stage1_only", "ablation_no_verifier"):
        sig["redial_full4623"][f"argos_ns_vs_{base_cfg}"] = compare_runs(
            Q1_DIR / "redial_full4623_32b/redial/argos_ns/predictions.jsonl",
            Q1_DIR / f"redial_full4623_32b/redial/{base_cfg}/predictions.jsonl",
            metrics=crs_metrics,
        )

    # ReDial 500 & INSPIRED 267 vs all baselines & ablations
    for s_name, rel_dir in [("redial_500", "main_32b/redial"), ("inspired_267", "main_32b/inspired")]:
        sig[s_name] = {}
        for other in all_17:
            if other == "argos_ns":
                continue
            sig[s_name][f"argos_ns_vs_{other}"] = compare_runs(
                Q1_DIR / f"{rel_dir}/argos_ns/predictions.jsonl",
                Q1_DIR / f"{rel_dir}/{other}/predictions.jsonl",
                metrics=crs_metrics,
            )

    # HardConst Gold & E2E 500
    sig["hardconst_gold_500"] = {
        f"argos_ns_vs_{b}": compare_hardconst_runs("main_32b/hardconst", "argos_ns", b)
        for b in ("macs_style", "argos_v1", "grace_local")
    }
    sig["hardconst_e2e_500"] = {
        f"argos_ns_vs_{b}": compare_hardconst_runs("main_32b_hce2e/hardconst", "argos_ns", b)
        for b in ("macs_style", "argos_v1", "grace_local")
    }

    analysis["significance"] = sig
    analysis["diagnostics"] = compute_diagnostics_and_error_taxonomy()
    attach_true_e2e_cost(analysis)

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(analysis, f, indent=2)
    print(f"Saved complete verified analysis to {OUT_JSON}")

    generate_figures(analysis)

    # Print key headline significance & diagnostic summary
    print("\n=== KEY VERIFIED SIGNIFICANCE HIGHLIGHTS ===")
    for suite_k in ("redial_full4623", "redial_500", "inspired_267"):
        print(f"\n[{suite_k}]")
        for pair_k, res in sig[suite_k].items():
            if any(t in pair_k for t in ("zero_shot", "grace_local", "macs_style", "argos_v1", "matched_compute", "llm_weights", "listwise", "hard_all", "sb_projector", "stage1_only", "no_verifier")):
                c10 = res["comparisons"]["recall@10"]
                c50 = res["comparisons"]["recall@50"]
                cn = res["comparisons"]["ndcg@10"]
                print(
                    f"  {pair_k:36s}: dR@10={c10['delta']:+.4f} (p_bonf={c10['p_bonferroni']:.4g}), "
                    f"dR@50={c50['delta']:+.4f} (p_bonf={c50['p_bonferroni']:.4g}), "
                    f"dNDCG@10={cn['delta']:+.4f} (p_bonf={cn['p_bonferroni']:.4g})"
                )

    print("\n[hardconst_e2e_500]")
    for pair_k, res in sig["hardconst_e2e_500"].items():
        parts = [f"{k}: d={v['delta']:+.4f} (p_b={v['p_bonferroni']:.4g}, n={v['paired_n']})" for k, v in res.items()]
        print(f"  {pair_k}: " + " | ".join(parts))

    print("\n[B&B Efficiency (Gold / E2E)]")
    for lbl, d in [("Gold", analysis["hardconst_gold_500"]), ("E2E", analysis["hardconst_e2e_500"])]:
        print(f"  {lbl} ARGOS-NS:", d["argos_ns"]["bnb_efficiency"])
        print(f"  {lbl} MACS    :", d["macs_style"]["bnb_efficiency"])

    print("\n[Error Taxonomy Summary]")
    print("  CRS:", json.dumps(analysis["diagnostics"]["crs_error_taxonomy"], indent=2))
    hc_et = analysis["diagnostics"]["hardconst_e2e_error_taxonomy"]
    print("  HardConst E2E failures:", hc_et["total_failures"], "/", hc_et["total_queries"], hc_et["by_reason_counts"])


if __name__ == "__main__":
    main()
