"""Statistical Rigor Suite: Paired Bootstrap 95% CI, McNemar's Test, Wilcoxon Signed-Rank,
Bonferroni Correction, and Automated LaTeX Table Generation from Verified JSONL Logs.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from scipy import stats


def bootstrap_ci(
    values: Sequence[float],
    n_resamples: int = 10000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Compute (mean, ci_low, ci_high) via non-parametric percentile bootstrap."""
    arr = np.asarray([float(v) for v in values if math.isfinite(float(v))], dtype=np.float64)
    if len(arr) == 0:
        return 0.0, 0.0, 0.0
    mean_val = float(np.mean(arr))
    if len(arr) == 1:
        return mean_val, mean_val, mean_val
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_resamples, len(arr)))
    means = np.mean(arr[idx], axis=1)
    lo = float(np.percentile(means, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(means, 100.0 * (1.0 - alpha / 2.0)))
    return mean_val, lo, hi


def paired_bootstrap_test(
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    n_resamples: int = 10000,
    seed: int = 42,
) -> Dict[str, float]:
    """Two-sided paired bootstrap significance test for delta = mean(A) - mean(B)."""
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    mask = np.isfinite(a) & np.isfinite(b)
    a, b = a[mask], b[mask]
    if len(a) == 0:
        return {"delta": 0.0, "ci_low": 0.0, "ci_high": 0.0, "p_value": 1.0}
    diff = a - b
    obs_delta = float(np.mean(diff))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_resamples, len(diff)))
    boot_deltas = np.mean(diff[idx], axis=1)
    lo = float(np.percentile(boot_deltas, 2.5))
    hi = float(np.percentile(boot_deltas, 97.5))
    # Centered permutation-equivalent p-value
    centered = boot_deltas - obs_delta
    p_val = float(np.mean(np.abs(centered) >= abs(obs_delta)))
    p_val = max(p_val, 1.0 / (n_resamples + 1))
    return {"delta": obs_delta, "ci_low": lo, "ci_high": hi, "p_value": p_val}


def mcnemar_test(binary_a: Sequence[float], binary_b: Sequence[float]) -> Dict[str, float]:
    """Exact binomial McNemar's test for paired binary outcomes (e.g., Recall@K, ZRR, CPR)."""
    a = np.asarray(binary_a, dtype=np.float64) > 0.5
    b = np.asarray(binary_b, dtype=np.float64) > 0.5
    n10 = int(np.sum(a & (~b)))  # A right, B wrong
    n01 = int(np.sum((~a) & b))  # A wrong, B right
    n_disc = n10 + n01
    if n_disc == 0:
        return {"n10": 0.0, "n01": 0.0, "p_value": 1.0}
    res = stats.binomtest(min(n10, n01), n_disc, p=0.5, alternative="two-sided")
    return {"n10": float(n10), "n01": float(n01), "p_value": float(res.pvalue)}


def wilcoxon_paired_test(vals_a: Sequence[float], vals_b: Sequence[float]) -> Dict[str, float]:
    """Paired two-sided Wilcoxon signed-rank test for continuous per-item scores."""
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    mask = np.isfinite(a) & np.isfinite(b)
    diff = a[mask] - b[mask]
    nz = diff[np.abs(diff) > 1e-12]
    if len(nz) < 5:
        return {"statistic": 0.0, "p_value": 1.0}
    stat, p_val = stats.wilcoxon(nz, alternative="two-sided")
    return {"statistic": float(stat), "p_value": float(p_val)}


def load_jsonl_metrics(jsonl_path: Path | str) -> Dict[str, Dict[str, Any]]:
    """Load per-example predictions keyed by example id for strict paired alignment."""
    by_id: Dict[str, Dict[str, Any]] = {}
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            by_id[str(row["id"])] = row
    return by_id


def holm_bonferroni_adjust(p_values: Sequence[float]) -> List[float]:
    """Step-down Holm-Bonferroni family-wise error rate (FWER) correction."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(float(p) for p in p_values), key=lambda kv: kv[1])
    adjusted = [1.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, p * (m - rank))
        running_max = max(running_max, val)
        adjusted[orig_idx] = running_max
    return adjusted


def compare_runs(
    jsonl_a: Path | str,
    jsonl_b: Path | str,
    metrics: Sequence[str] = ("recall@1", "recall@5", "recall@10", "recall@50", "ndcg@10", "mrr@10"),
    binary_metrics: Sequence[str] = ("recall@1", "recall@5", "recall@10", "recall@50", "core_preserved", "zrr"),
    n_resamples: int = 10000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run full paired statistical comparison between Run A (ours) and Run B (baseline)."""
    rec_a = load_jsonl_metrics(jsonl_a)
    rec_b = load_jsonl_metrics(jsonl_b)
    common_ids = sorted(set(rec_a.keys()) & set(rec_b.keys()))
    if not common_ids:
        return {"common_n": 0, "comparisons": {}}

    comparisons: Dict[str, Any] = {}
    raw_ps: List[float] = []
    mk_list = list(metrics)
    for mk in mk_list:
        va = [float(rec_a[i]["metrics"].get(mk, float("nan"))) for i in common_ids]
        vb = [float(rec_b[i]["metrics"].get(mk, float("nan"))) for i in common_ids]
        ma, lo_a, hi_a = bootstrap_ci(va, n_resamples=n_resamples, seed=seed)
        mb, lo_b, hi_b = bootstrap_ci(vb, n_resamples=n_resamples, seed=seed)
        pboot = paired_bootstrap_test(va, vb, n_resamples=n_resamples, seed=seed)
        extra = mcnemar_test(va, vb) if mk in binary_metrics else wilcoxon_paired_test(va, vb)
        p_raw = extra["p_value"]
        raw_ps.append(p_raw)
        comparisons[mk] = {
            "mean_a": round(ma, 5),
            "ci95_a": [round(lo_a, 5), round(hi_a, 5)],
            "mean_b": round(mb, 5),
            "ci95_b": [round(lo_b, 5), round(hi_b, 5)],
            "delta": round(pboot["delta"], 5),
            "delta_ci95": [round(pboot["ci_low"], 5), round(pboot["ci_high"], 5)],
            "p_bootstrap": round(pboot["p_value"], 6),
            "p_paired_test": round(p_raw, 6),
        }

    holm_ps = holm_bonferroni_adjust(raw_ps)
    n_tests = len(mk_list)
    for mk, p_raw, p_holm in zip(mk_list, raw_ps, holm_ps):
        p_bonf = min(1.0, p_raw * n_tests)
        comparisons[mk]["p_holm"] = round(p_holm, 6)
        comparisons[mk]["p_bonferroni"] = round(p_bonf, 6)
        comparisons[mk]["sig_05"] = p_holm < 0.05
        comparisons[mk]["sig_01"] = p_holm < 0.01

    return {"common_n": len(common_ids), "comparisons": comparisons}


def generate_latex_table(
    rows: Sequence[Tuple[str, Dict[str, Any]]],
    columns: Sequence[Tuple[str, str]],
    caption: str,
    label: str,
) -> str:
    """Auto-generate a verified Elsevier/KBS booktabs LaTeX table directly from summary dicts."""
    col_spec = "l" + "c" * len(columns)
    header = " & ".join(["\\textbf{Method}"] + [f"\\textbf{{{col_title}}}" for _, col_title in columns])
    lines = [
        "\\begin{table}[htbp]",
        "\\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        f"\\begin{{tabular}}{{{col_spec}}}",
        "\\toprule",
        f"{header} \\\\",
        "\\midrule",
    ]

    # Identify best value per column (higher is better except latency/cost/gap/ooc)
    lower_is_better = ("latency", "cost", "gap", "ooc", "tokens")
    best_per_col: Dict[str, float] = {}
    for key, _ in columns:
        clean = [
            float(s[key])
            for _, s in rows
            if s.get(key) is not None and math.isfinite(float(s[key]))
        ]
        if clean:
            is_low = any(tok in key.lower() for tok in lower_is_better)
            best_per_col[key] = min(clean) if is_low else max(clean)

    for name, summary in rows:
        cells = [name]
        for key, _ in columns:
            val = summary.get(key)
            if val is None or (isinstance(val, float) and math.isnan(val)):
                cells.append("--")
            else:
                fval = float(val)
                fmt = f"{fval:.2f}" if "ms" in key or "tokens" in key else f"{fval:.4f}"
                if key in best_per_col and abs(fval - best_per_col[key]) < 1e-9:
                    fmt = f"\\textbf{{{fmt}}}"
                cells.append(fmt)
        lines.append(" & ".join(cells) + " \\\\")

    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    return "\n".join(lines)
