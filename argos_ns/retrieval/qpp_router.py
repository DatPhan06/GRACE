"""QPP-Calibrated Dynamic WRRF Router (Proposition 3: Signal-Aware Rank-Dilution Control).

Replaces uncalibrated LLM-guessed weights with unsupervised Query Performance Prediction
(NQC, top-k score margin, normalized rank entropy, candidate coverage) plus an optional
lightweight dev-calibrated softmax router (< 30 parameters, zero LLM fine-tuning).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize

STREAMS = ("sem", "con", "col", "par")


@dataclass(frozen=True)
class StreamSignals:
    """Unsupervised post-retrieval Query Performance Prediction (QPP) signals for a stream."""

    stream: str
    count: int
    nqc: float           # Normalized Query Commitment: std(top-k) / (|mean(top-k)| + eps)
    top_gap: float       # Relative score sharpness: (s_1 - s_10) / (|s_1| + eps)
    entropy: float       # Normalized Shannon entropy of softmaxed top-k scores in [0, 1]
    coverage: float      # min(1.0, count / target_k)
    signal_strength: float  # Combined specificity proxy in [0, 1]


def compute_stream_signals(
    stream_name: str,
    ranked_items: Sequence[Tuple[str, float]],
    target_k: int = 50,
    qpp_k: int = 20,
    catalog_size: int = 0,
    exact_match_count: Optional[int] = None,
) -> StreamSignals:
    """Compute scale-invariant unsupervised QPP indicators for a retrieval stream.

    For ranked scoring streams ('sem', 'col'), specificity is measured via Normalized
    Query Commitment (NQC), top-k score gap, and normalized entropy.
    For the structured symbolic KG stream ('con'), scores are bounded satisfaction ratios,
    so specificity is measured via KG Selectivity: 1 - log(1 + |M_G(C)|) / log(1 + |V|).
    """
    n = len(ranked_items)
    if n == 0:
        return StreamSignals(
            stream=stream_name,
            count=0,
            nqc=0.0,
            top_gap=0.0,
            entropy=1.0,
            coverage=0.0,
            signal_strength=0.0,
        )

    scores = np.array([float(sc) for _, sc in ranked_items[:qpp_k]], dtype=np.float64)
    mean_abs = float(np.mean(np.abs(scores))) + 1e-8
    std_s = float(np.std(scores))
    nqc = min(2.0, std_s / mean_abs)

    s_top = float(scores[0])
    s_ref = float(scores[min(9, len(scores) - 1)])
    top_gap = max(0.0, min(1.0, (s_top - s_ref) / (abs(s_top) + 1e-8)))

    if len(scores) > 1 and std_s > 1e-9:
        z = (scores - np.max(scores)) / (std_s + 1e-8)
        probs = np.exp(z)
        probs = probs / np.sum(probs)
        h = float(-np.sum(probs * np.log(probs + 1e-12)))
        norm_entropy = h / math.log(len(scores))
    else:
        norm_entropy = 0.0 if len(scores) == 1 else 1.0

    coverage = min(1.0, n / max(target_k, 1))

    if stream_name == "con" and catalog_size > 1:
        # Scale-invariant KG selectivity: tighter symbolic filter = higher information gain
        m_cnt = exact_match_count if (exact_match_count is not None and exact_match_count > 0) else n
        selectivity = 1.0 - (math.log1p(min(m_cnt, catalog_size)) / math.log1p(catalog_size))
        # Also blend mild top_gap from satisfaction ratio tiers
        sharpness = 0.70 * max(0.0, min(1.0, selectivity)) + 0.30 * max(top_gap, 0.25)
        nqc = float(selectivity)  # store selectivity in nqc slot for router features
    elif stream_name == "par":
        # KG-grounded parametric world-knowledge stream: richness scales with grounded coverage
        par_cov = min(1.0, n / 25.0)
        sharpness = 0.65 * par_cov + 0.35 * top_gap
        coverage = par_cov
    else:
        sharpness = 0.45 * min(1.0, nqc) + 0.35 * top_gap + 0.20 * (1.0 - norm_entropy)

    signal_strength = float(max(0.10, min(1.0, sharpness * (0.5 + 0.5 * coverage))))

    return StreamSignals(
        stream=stream_name,
        count=n,
        nqc=float(nqc),
        top_gap=float(top_gap),
        entropy=float(norm_entropy),
        coverage=float(coverage),
        signal_strength=signal_strength,
    )


def _get_signal(signals: Dict[str, StreamSignals], name: str) -> StreamSignals:
    if name in signals:
        return signals[name]
    return StreamSignals(stream=name, count=0, nqc=0.0, top_gap=0.0, entropy=1.0, coverage=0.0, signal_strength=0.0)


def extract_feature_vector(
    signals: Dict[str, StreamSignals],
    num_symbolic_constraints: int,
    num_seed_movies: int,
    num_semantic_queries: int,
    num_parametric: int = 0,
) -> np.ndarray:
    """Build compact per-stream feature matrix F of shape (4, 7) for calibrated routing."""
    feats = np.zeros((len(STREAMS), 7), dtype=np.float64)
    query_cues = [
        min(1.0, num_semantic_queries / 3.0),
        min(1.0, num_symbolic_constraints / 3.0),
        min(1.0, num_seed_movies / 3.0),
        min(1.0, num_parametric / 25.0),
    ]
    for i, name in enumerate(STREAMS):
        sig = _get_signal(signals, name)
        feats[i] = [
            1.0,                        # stream bias
            1.0 if sig.count > 0 else 0.0,
            sig.nqc,
            sig.top_gap,
            1.0 - sig.entropy,
            sig.coverage,
            query_cues[i],
        ]
    return feats


class QPPRouter:
    """Adaptive 4-Stream WRRF weight router supporting unconfounded experimental modes:
      - 'fixed': Legacy GRACE static 3-stream weights (0.40, 0.35, 0.25, 0.0)
      - 'llm': Legacy 3-stream LLM-predicted weights
      - 'static_4stream': Static 4-stream prior b=(0.12, 0.14, 0.44, 0.30) WITH active_mask
      - 'static_4stream_nomask': Static 4-stream prior b=(0.12, 0.14, 0.44, 0.30) WITHOUT active_mask
      - 'llm_4stream': Unconfounded 4-stream LLM-predicted weights WITH active_mask
      - 'qpp_zeroshot': Zero-shot QPP/Entropy-gated 4-stream weights
      - 'qpp_calibrated': Regularized 9-parameter shared-feature softmax router with
                          dev-CV shrinkage toward qpp_zeroshot (prevents dev overfitting)
    """

    def __init__(
        self,
        mode: str = "qpp_zeroshot",
        base_prior: Tuple[float, float, float, float] = (0.12, 0.14, 0.44, 0.30),
        temperature: float = 1.0,
    ) -> None:
        self.mode = mode
        self.base_prior = np.array(base_prior, dtype=np.float64)
        self.temperature = temperature
        # Shared 9-parameter model: [b_sem, b_con, b_col, b_par, w_nqc, w_gap, w_neg_ent, w_cov, w_qcue]
        self.theta: np.ndarray = np.array([0.08, 0.04, 0.48, 0.40, 0.35, 0.25, 0.20, 0.15, 0.45], dtype=np.float64)
        self.shrinkage: float = 0.5
        self.is_calibrated: bool = False

    def _zeroshot_weights(
        self,
        signals: Dict[str, StreamSignals],
        active_mask: np.ndarray,
        num_symbolic_constraints: int,
        num_seed_movies: int,
        num_semantic_queries: int,
        num_parametric: int = 0,
    ) -> np.ndarray:
        query_boost = np.array(
            [
                1.0 + 0.15 * min(3, num_semantic_queries),
                1.0 + 0.55 * min(3, num_symbolic_constraints),
                1.0 + 0.50 * min(3, num_seed_movies),
                1.0 + 0.40 * min(1.0, num_parametric / 20.0),
            ],
            dtype=np.float64,
        )
        sig_vec = np.array([_get_signal(signals, s).signal_strength for s in STREAMS], dtype=np.float64)
        raw = active_mask * self.base_prior * query_boost * (0.4 + 0.6 * sig_vec)
        tot = float(np.sum(raw))
        return raw / tot if tot > 1e-9 else active_mask / np.sum(active_mask)

    @staticmethod
    def _shared_softmax(theta: np.ndarray, feats: np.ndarray, active_mask: np.ndarray, temperature: float = 1.0) -> np.ndarray:
        n_s = len(STREAMS)
        biases = theta[:n_s]
        shared_w = theta[n_s : n_s + 5]
        logits = (biases + feats[:, 2:7] @ shared_w) / max(temperature, 1e-6)
        logits = np.where(active_mask > 0.5, logits, -1e9)
        logits -= np.max(logits)
        exps = np.exp(logits) * active_mask
        tot = float(np.sum(exps))
        return exps / tot if tot > 1e-9 else active_mask / np.sum(active_mask)

    def predict_weights(
        self,
        signals: Dict[str, StreamSignals],
        num_symbolic_constraints: int = 0,
        num_seed_movies: int = 0,
        num_semantic_queries: int = 1,
        num_parametric: int = 0,
        llm_weights: Optional[Dict[str, float]] = None,
    ) -> Dict[str, float]:
        """Compute simplex weight vector w = (w_sem, w_con, w_col, w_par) summing to 1.0."""
        active_mask = np.array([1.0 if _get_signal(signals, s).count > 0 else 0.0 for s in STREAMS], dtype=np.float64)

        if self.mode == "fixed":
            w = np.array([0.40, 0.35, 0.25, 0.0], dtype=np.float64)
            return {s: float(w[i]) for i, s in enumerate(STREAMS)}

        if self.mode == "static_4stream_nomask":
            w = self.base_prior / np.sum(self.base_prior)
            return {s: float(w[i]) for i, s in enumerate(STREAMS)}

        if self.mode == "static_4stream":
            if float(np.sum(active_mask)) == 0.0:
                w = self.base_prior / np.sum(self.base_prior)
            else:
                raw = active_mask * self.base_prior
                tot = float(np.sum(raw))
                w = raw / tot if tot > 1e-9 else active_mask / np.sum(active_mask)
            return {s: float(w[i]) for i, s in enumerate(STREAMS)}

        if self.mode == "llm" and llm_weights is not None:
            raw = np.array(
                [
                    max(0.0, float(llm_weights.get("w_sem", 0.40))),
                    max(0.0, float(llm_weights.get("w_con", 0.30))),
                    max(0.0, float(llm_weights.get("w_col", 0.30))),
                    0.0,
                ],
                dtype=np.float64,
            )
            tot = float(np.sum(raw))
            w = raw / tot if tot > 1e-9 else np.array([0.40, 0.30, 0.30, 0.0], dtype=np.float64)
            return {s: float(w[i]) for i, s in enumerate(STREAMS)}

        if self.mode == "llm_4stream":
            if llm_weights is not None:
                raw = np.array(
                    [
                        max(0.0, float(llm_weights.get("w_sem", 0.25))),
                        max(0.0, float(llm_weights.get("w_con", 0.25))),
                        max(0.0, float(llm_weights.get("w_col", 0.25))),
                        max(0.0, float(llm_weights.get("w_par", 0.25))),
                    ],
                    dtype=np.float64,
                )
            else:
                raw = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float64)
            if float(np.sum(active_mask)) > 0.0:
                raw = raw * active_mask
            tot = float(np.sum(raw))
            if tot > 1e-9:
                w = raw / tot
            elif float(np.sum(active_mask)) > 0.0:
                w = active_mask / np.sum(active_mask)
            else:
                w = self.base_prior / np.sum(self.base_prior)
            return {s: float(w[i]) for i, s in enumerate(STREAMS)}

        if float(np.sum(active_mask)) == 0.0:
            w = self.base_prior / np.sum(self.base_prior)
            return {s: float(w[i]) for i, s in enumerate(STREAMS)}

        w_zs = self._zeroshot_weights(
            signals, active_mask, num_symbolic_constraints, num_seed_movies, num_semantic_queries, num_parametric
        )
        if self.mode == "qpp_zeroshot":
            return {s: float(w_zs[i]) for i, s in enumerate(STREAMS)}

        feats = extract_feature_vector(
            signals,
            num_symbolic_constraints=num_symbolic_constraints,
            num_seed_movies=num_seed_movies,
            num_semantic_queries=num_semantic_queries,
            num_parametric=num_parametric,
        )
        w_cal = self._shared_softmax(self.theta, feats, active_mask, self.temperature)
        w = (1.0 - self.shrinkage) * w_zs + self.shrinkage * w_cal
        w = w / max(float(np.sum(w)), 1e-12)
        return {s: float(w[i]) for i, s in enumerate(STREAMS)}

    def fit_on_dev(
        self,
        dev_examples: Sequence[Dict[str, object]],
        rrf_k: int = 60,
        l2_reg: float = 0.5,
        max_iter: int = 80,
    ) -> Dict[str, float]:
        """Calibrate the 8-parameter shared QPP router strictly on dev split with
        internal 3-fold CV for shrinkage lambda selection (zero test leakage).
        """
        if not dev_examples:
            return {"dev_mrr_before": 0.0, "dev_mrr_after": 0.0}

        precomp = []
        for ex in dev_examples:
            targets = set(ex["target_ids"])  # type: ignore[arg-type]
            if not targets:
                continue
            s_lists: Dict[str, List[Tuple[str, float]]] = ex["stream_lists"]  # type: ignore[assignment]
            signals: Dict[str, StreamSignals] = ex["signals"]  # type: ignore[assignment]
            active_mask = np.array([1.0 if _get_signal(signals, s).count > 0 else 0.0 for s in STREAMS], dtype=np.float64)
            if float(np.sum(active_mask)) == 0.0:
                continue
            n_sym = int(ex.get("num_symbolic", 0))  # type: ignore[arg-type]
            n_seed = int(ex.get("num_seeds", 0))  # type: ignore[arg-type]
            n_sq = int(ex.get("num_sem_queries", 1))  # type: ignore[arg-type]
            n_par = int(ex.get("num_parametric", 0))  # type: ignore[arg-type]
            feats = extract_feature_vector(signals, n_sym, n_seed, n_sq, n_par)
            w_zs = self._zeroshot_weights(signals, active_mask, n_sym, n_seed, n_sq, n_par)

            cand_set = set()
            rank_inv: Dict[str, Dict[str, float]] = {}
            for s in STREAMS:
                rmap: Dict[str, float] = {}
                for r, (mid, _) in enumerate(s_lists.get(s, ()), start=1):
                    rmap[mid] = 1.0 / (rrf_k + r)
                    cand_set.add(mid)
                rank_inv[s] = rmap
            if not (cand_set & targets):
                continue
            cands = list(cand_set)
            R = np.zeros((len(cands), len(STREAMS)), dtype=np.float64)
            is_pos = np.zeros(len(cands), dtype=np.bool_)
            for idx, cid in enumerate(cands):
                for s_i, s in enumerate(STREAMS):
                    R[idx, s_i] = rank_inv[s].get(cid, 0.0)
                if cid in targets:
                    is_pos[idx] = True
            precomp.append((feats, active_mask, w_zs, R, is_pos))

        if len(precomp) < 9:
            return {"dev_usable_examples": float(len(precomp)), "dev_mrr_before": 0.0, "dev_mrr_after": 0.0}

        def _eval_mrr(subset, theta_vec: np.ndarray, lam: float) -> float:
            mrr_sum = 0.0
            for feats, active_mask, w_zs, R, is_pos in subset:
                w_cal = self._shared_softmax(theta_vec, feats, active_mask, self.temperature)
                w = (1.0 - lam) * w_zs + lam * w_cal
                scores = R @ w
                best_pos = float(np.max(scores[is_pos]))
                rank = 1 + int(np.sum(scores > best_pos))
                mrr_sum += 1.0 / rank
            return mrr_sum / len(subset)

        def _fit_theta(subset, reg: float) -> np.ndarray:
            t0 = self.theta.copy()

            def _loss(th: np.ndarray) -> float:
                loss = 0.0
                for feats, active_mask, _, R, is_pos in subset:
                    w = self._shared_softmax(th, feats, active_mask, self.temperature)
                    scores = (R @ w) * 100.0
                    best_pos = float(np.max(scores[is_pos]))
                    neg_scores = scores[~is_pos]
                    if len(neg_scores) == 0:
                        continue
                    diffs = neg_scores - best_pos
                    m = float(np.max(diffs))
                    loss += math.log1p(float(np.sum(np.exp(diffs - m))) * math.exp(m)) if m < 20 else m
                return (loss / len(subset)) + reg * float(np.sum((th - t0) ** 2))

            res = minimize(_loss, t0, method="BFGS", options={"maxiter": max_iter})
            return res.x

        # 3-fold internal CV on dev to pick optimal shrinkage lambda in {0.0, 0.25, 0.5, 0.75, 1.0}
        mrr_zs = _eval_mrr(precomp, self.theta, 0.0)
        best_lam = 0.0
        best_cv_mrr = mrr_zs
        folds = [precomp[i::3] for i in range(3)]
        fold_thetas = []
        for k in range(3):
            tr = [ex for j in range(3) if j != k for ex in folds[j]]
            fold_thetas.append(_fit_theta(tr, l2_reg))

        for lam in (0.0, 0.25, 0.50, 0.75, 1.0):
            cv_scores = [_eval_mrr(folds[k], fold_thetas[k], lam) for k in range(3)]
            mean_cv = float(np.mean(cv_scores))
            if mean_cv > best_cv_mrr + 1e-5:
                best_cv_mrr = mean_cv
                best_lam = lam

        full_theta = _fit_theta(precomp, l2_reg) if best_lam > 0 else self.theta.copy()
        self.theta = full_theta
        self.shrinkage = best_lam
        self.is_calibrated = True

        return {
            "dev_usable_examples": float(len(precomp)),
            "dev_mrr_zeroshot": round(mrr_zs, 5),
            "dev_cv_mrr_selected": round(best_cv_mrr, 5),
            "selected_shrinkage_lambda": float(best_lam),
        }
