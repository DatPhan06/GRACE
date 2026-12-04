"""Reproducible CLI Experiment Runner for ARGOS-NS (CPU Pilot & Google Colab GPU Full Runs).

Guarantees zero-fabrication evidence traceability:
  - Writes run_meta.json (git_commit, model_id, prompt_hash, seed, temperature, timestamp)
  - Appends raw per-example JSONL logs with incremental --resume support
  - Computes summary.json + Bootstrap 95% CIs + paired significance tests
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import subprocess

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from tqdm import tqdm

from argos_ns.benchmark.build_hard_const import (
    HardConstQuery,
    MultiTurnScenario,
    build_crs_hardconst_benchmark,
    save_benchmark,
)
from argos_ns.constraints.models import ConstraintSet, SymbolicConstraint, SymbolicField
from argos_ns.eval.metrics import (
    aggregate_hardconst_records,
    aggregate_ranking_records,
    compute_ranking_metrics_for_item,
    evaluate_hardconst_record,
)
from argos_ns.eval.stats import compare_runs, generate_latex_table
from argos_ns.kg.engine import KnowledgeGraphEngine
from argos_ns.kg.schema import normalize_title, strip_leading_article
from argos_ns.llm.backend import LocalLLMBackend, ProfileOutput, RuleBasedFallbackBackend
from argos_ns.llm.prompts import compute_prompt_bundle_hash
from argos_ns.pipeline import (
    ARGOSNSPipeline,
    PRESET_CONFIGS,
    PipelineConfig,
    SessionConstraintState,
)
from argos_ns.reranking.decoupled import DecoupledReranker
from argos_ns.retrieval.collaborative import CollaborativeRetriever
from argos_ns.retrieval.hybrid import HybridRetriever
from argos_ns.retrieval.qpp_router import QPPRouter
from argos_ns.retrieval.semantic import SemanticRetriever


def _git_commit_hash(repo_root: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out
    except Exception:
        return "unknown"


def _load_dialog_dataset(
    repo_root: Path,
    dataset: str,
) -> Tuple[List[Dict[str, Any]], Path]:
    if dataset == "redial":
        test_path = repo_root / "dataset/REDIAL/processed/dialog_data/data_test_with_liked_movies.json"
        if not test_path.exists():
            test_path = repo_root / "dataset/REDIAL/processed/dialog_data/test_data.json"
        train_path = repo_root / "dataset/REDIAL/processed/dialog_data/train_data.json"
    elif dataset == "inspired":
        test_path = repo_root / "dataset/INSPIRED/processed/dialog_data/test_processed_unmasked.json"
        if not test_path.exists():
            test_path = repo_root / "dataset/INSPIRED/processed/dialog_data/test_new_processed.json"
        train_path = repo_root / "dataset/INSPIRED/processed/dialog_data/train_new_processed.json"
    else:
        raise ValueError(f"Unknown CRS dataset: {dataset}")

    with open(test_path, encoding="utf-8") as f:
        dialogs = json.load(f)
    return dialogs, train_path


def _sample_dialogs(
    dialogs: Sequence[Dict[str, Any]],
    sample_size: int,
    seed: int,
) -> List[Tuple[int, Dict[str, Any]]]:
    indexed = list(enumerate(dialogs))
    if sample_size <= 0 or sample_size >= len(indexed):
        return indexed
    rng = random.Random(seed)
    picked = rng.sample(indexed, sample_size)
    picked.sort(key=lambda x: x[0])
    return picked


def _build_dev_examples_for_qpp(
    kg: KnowledgeGraphEngine,
    retriever: HybridRetriever,
    rule_backend: RuleBasedFallbackBackend,
    train_path: Path,
    dev_size: int = 300,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Extract a clean validation subset strictly from train_path for calibrating the 21-param QPPRouter."""
    if not train_path.exists() or dev_size <= 0:
        return []
    with open(train_path, encoding="utf-8") as f:
        train_dialogs = json.load(f)
    rng = random.Random(seed)
    # Use the tail slice of train as held-out dev split (never overlaps test)
    dev_slice = train_dialogs[-min(len(train_dialogs), max(dev_size * 2, 500)) :]
    sampled = rng.sample(dev_slice, min(dev_size, len(dev_slice)))

    dev_examples: List[Dict[str, Any]] = []
    avail_genres = sorted(kg.by_genre.keys())
    for rec in sampled:
        turns = rec.get("dialog", [])
        raw_t = rec.get("target", "")
        targets = [raw_t] if isinstance(raw_t, str) else list(raw_t)
        target_ids: Set[str] = set()
        for t in targets:
            target_ids.update(kg.resolve_title(str(t)))
        if not target_ids:
            continue
        ctx = "\n".join(turns)
        prof = rule_backend.profile_conversation(ctx, avail_genres)
        ret = retriever.retrieve(
            semantic_queries=prof.semantic_queries or [prof.user_preferences],
            constraints=prof.constraints,
            liked_movies=prof.liked_movies,
            dialog_text=ctx,
            pool_size=150,
        )
        dev_examples.append(
            {
                "stream_lists": ret.stream_lists,
                "signals": ret.signals,
                "target_ids": target_ids,
                "num_symbolic": len(prof.constraints.active_symbolic()),
                "num_seeds": len(prof.liked_movies),
                "num_sem_queries": len(prof.semantic_queries),
            }
        )
    return dev_examples


def _profile_to_dict(p: ProfileOutput) -> Dict[str, Any]:
    return {
        "user_preferences": p.user_preferences,
        "liked_movies": list(p.liked_movies),
        "disliked_movies": list(p.disliked_movies),
        "semantic_queries": list(p.semantic_queries),
        "constraints": p.constraints.to_dict(),
        "llm_weights": dict(p.llm_weights),
        "parametric_candidates": list(p.parametric_candidates),
    }


def _profile_from_dict(d: Dict[str, Any]) -> ProfileOutput:
    from argos_ns.constraints.models import SemanticConstraint

    raw_c = d.get("constraints", {})
    sym = [SymbolicConstraint.from_dict(c) for c in raw_c.get("symbolic", [])]
    sem = [SemanticConstraint.from_dict(c) for c in raw_c.get("semantic", [])]
    return ProfileOutput(
        user_preferences=str(d.get("user_preferences", "")),
        liked_movies=list(d.get("liked_movies", [])),
        disliked_movies=list(d.get("disliked_movies", [])),
        semantic_queries=list(d.get("semantic_queries", [])),
        constraints=ConstraintSet(symbolic=sym, semantic=sem),
        llm_weights=dict(d.get("llm_weights", {"w_sem": 0.40, "w_con": 0.30, "w_col": 0.30})),
        parametric_candidates=list(d.get("parametric_candidates", [])),
    )


def _load_profile_cache(path: Path) -> Dict[str, ProfileOutput]:
    if not path.exists():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return {str(k): _profile_from_dict(v) for k, v in raw.items()}
    except Exception:
        return {}


def _save_profile_cache(path: Path, cache: Dict[Any, ProfileOutput]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {str(k): _profile_to_dict(v) for k, v in cache.items()}
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _load_existing_ids(jsonl_path: Path) -> Set[str]:
    if not jsonl_path.exists():
        return set()
    done: Set[str] = set()
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                done.add(str(json.loads(line)["id"]))
            except Exception:
                continue
    return done


def run_standard_crs_eval(
    kg: KnowledgeGraphEngine,
    retriever: HybridRetriever,
    reranker: DecoupledReranker,
    llm_backend: Any,
    collab: CollaborativeRetriever,
    dialogs: Sequence[Tuple[int, Dict[str, Any]]],
    config: PipelineConfig,
    run_dir: Path,
    meta: Dict[str, Any],
    profile_cache: Optional[Dict[int, ProfileOutput]] = None,
    resume: bool = True,
    batch_size: int = 200,
) -> Tuple[Path, Dict[str, Any]]:
    """Run controlled evaluation on ReDial or INSPIRED and log full JSONL traces (batched)."""
    run_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = run_dir / "predictions.jsonl"
    meta_path = run_dir / "run_meta.json"
    summary_path = run_dir / "summary.json"

    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump({**meta, "pipeline_config": config.to_dict()}, f, indent=2)

    done_ids = _load_existing_ids(jsonl_path) if resume else set()
    if not resume and jsonl_path.exists():
        jsonl_path.unlink()

    pipeline = ARGOSNSPipeline(
        kg=kg,
        retriever=retriever,
        reranker=reranker,
        llm_backend=llm_backend,
        config=config,
    )

    catalog_title_keys = {strip_leading_article(m.canonical_title) for m in kg.movies.values()}
    # Determine tail threshold (80th percentile of train frequency -> bottom 80% is tail)
    freqs = sorted(collab.train_popularity(mid) for mid in kg.movies.keys())
    tail_cutoff = freqs[int(0.80 * len(freqs))] if freqs else 0

    pending = [(orig_idx, rec) for orig_idx, rec in dialogs if str(orig_idx) not in done_ids]
    mode = "a" if resume and jsonl_path.exists() else "w"
    bs = max(1, int(batch_size))
    with open(jsonl_path, mode, encoding="utf-8") as out_f:
        for start in range(0, len(pending), bs):
            chunk = pending[start : start + bs]
            batch_items: List[Dict[str, Any]] = []
            chunk_meta: List[Tuple[int, List[str], bool, bool]] = []
            for orig_idx, rec in chunk:
                turns = rec.get("dialog", [])
                ctx = "\n".join(turns)
                raw_t = rec.get("target", "")
                targets = [raw_t] if isinstance(raw_t, str) else list(raw_t)

                ctx_low = ctx.lower()
                target_in_ctx = any(
                    (re.sub(r"\s*\(\d{4}\)", "", str(t)).strip().lower() in ctx_low)
                    for t in targets
                    if str(t).strip()
                )
                target_ids = [tid for t in targets for tid in kg.resolve_title(str(t))[:1]]
                is_tail = bool(target_ids and all(collab.train_popularity(tid) <= tail_cutoff for tid in target_ids))

                cached_prof = profile_cache.get(orig_idx) if profile_cache is not None else None
                batch_items.append(
                    {
                        "conversation": ctx,
                        "explicit_liked_movies": rec.get("liked_movies"),
                        "precomputed_profile": cached_prof,
                        "top_k": config.top_k,
                    }
                )
                chunk_meta.append((orig_idx, targets, target_in_ctx, is_tail))

            results = pipeline.run_batch(batch_items)
            for (orig_idx, targets, target_in_ctx, is_tail), res in zip(chunk_meta, results):
                if profile_cache is not None and orig_idx not in profile_cache:
                    profile_cache[orig_idx] = res.profile

                metrics = compute_ranking_metrics_for_item(
                    recommended_titles=res.ranked_titles,
                    ground_truth_titles=targets,
                    ks=(1, 5, 10, 50),
                    catalog_title_keys=catalog_title_keys,
                )

                row = {
                    "id": str(orig_idx),
                    "targets": targets,
                    "target_in_context": target_in_ctx,
                    "is_tail_target": is_tail,
                    "ranked_ids": res.ranked_ids[:50],
                    "ranked_titles": res.ranked_titles[:10],
                    "pool_size": len(res.candidate_pool_ids),
                    "weights": res.retrieval_weights,
                    "stream_counts": res.stream_counts,
                    "relaxation_triggered": res.relaxation_triggered,
                    "relaxation_status": res.relaxation.status if res.relaxation else "none",
                    "total_latency_ms": round(res.total_latency_ms, 2),
                    "stage_latencies_ms": {k: round(v, 2) for k, v in res.stage_latencies_ms.items()},
                    "llm_usage": res.llm_usage,
                    "metrics": metrics,
                }
                out_f.write(json.dumps(row, ensure_ascii=False) + "\n")
            out_f.flush()

    # Load all written rows to compute exact summary
    all_rows = []
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                all_rows.append(json.loads(line))
    summary = aggregate_ranking_records(all_rows)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return jsonl_path, summary


def run_hardconst_eval(
    kg: KnowledgeGraphEngine,
    retriever: HybridRetriever,
    reranker: DecoupledReranker,
    llm_backend: Any,
    queries: Sequence[HardConstQuery],
    config: PipelineConfig,
    run_dir: Path,
    meta: Dict[str, Any],
    use_gold_constraints: bool = True,
    profile_cache: Optional[Dict[str, ProfileOutput]] = None,
    batch_size: int = 200,
) -> Tuple[Path, Dict[str, Any]]:
    """Run deterministic reliability & minimum-cost relaxation evaluation on CRS-HardConst (batched)."""
    run_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = run_dir / "predictions.jsonl"
    meta_path = run_dir / "run_meta.json"
    summary_path = run_dir / "summary.json"

    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(
            {**meta, "pipeline_config": config.to_dict(), "use_gold_constraints": use_gold_constraints},
            f,
            indent=2,
        )

    pipeline = ARGOSNSPipeline(
        kg=kg,
        retriever=retriever,
        reranker=reranker,
        llm_backend=llm_backend,
        config=config,
    )

    all_rows: List[Dict[str, Any]] = []
    bs = max(1, int(batch_size))
    with open(jsonl_path, "w", encoding="utf-8") as out_f:
        for start in range(0, len(queries), bs):
            chunk = queries[start : start + bs]
            gold_list = [q.to_constraint_set() for q in chunk]
            batch_items = [
                {
                    "conversation": q.utterance,
                    "explicit_liked_movies": q.liked_movies,
                    "explicit_constraints": gcs if use_gold_constraints else None,
                    "precomputed_profile": profile_cache.get(q.query_id) if profile_cache is not None else None,
                    "top_k": 10,
                }
                for q, gcs in zip(chunk, gold_list)
            ]
            results = pipeline.run_batch(batch_items)
            for q, gold_cs, res in zip(chunk, gold_list, results):
                if profile_cache is not None and q.query_id not in profile_cache:
                    profile_cache[q.query_id] = res.profile

                reported_cost = res.relaxation.total_cost if res.relaxation else 0.0
                relax_status = res.relaxation.status if res.relaxation else "none"
                metrics = evaluate_hardconst_record(
                    kg=kg,
                    recommended_ids=res.ranked_ids,
                    gold_constraints=gold_cs.symbolic,
                    is_satisfiable=q.is_satisfiable,
                    is_core_feasible=q.is_core_feasible,
                    optimal_relax_cost=q.optimal_relax_cost,
                    reported_relax_cost=reported_cost,
                    relax_status=relax_status,
                    eval_k=5,
                    tau=config.min_valid_tau,
                )

                row = {
                    "id": q.query_id,
                    "category": q.category,
                    "is_satisfiable": q.is_satisfiable,
                    "is_core_feasible": q.is_core_feasible,
                    "optimal_relax_cost": q.optimal_relax_cost,
                    "reported_relax_cost": reported_cost if reported_cost != float("inf") else -1.0,
                    "relaxation_status": relax_status,
                    "oracle_calls": res.relaxation.oracle_calls if res.relaxation else 0,
                    "states_expanded": res.relaxation.states_expanded if res.relaxation else 0,
                    "ranked_ids": res.ranked_ids[:10],
                    "total_latency_ms": round(res.total_latency_ms, 2),
                    "stage_latencies_ms": {k: round(v, 3) for k, v in res.stage_latencies_ms.items()},
                    "llm_usage": res.llm_usage,
                    "metrics": metrics,
                }
                out_f.write(json.dumps(row, ensure_ascii=False) + "\n")
                all_rows.append(row)
            out_f.flush()

    summary = aggregate_hardconst_records(all_rows)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return jsonl_path, summary


def run_multiturn_eval(
    kg: KnowledgeGraphEngine,
    retriever: HybridRetriever,
    reranker: DecoupledReranker,
    llm_backend: Any,
    scenarios: Sequence[MultiTurnScenario],
    config: PipelineConfig,
    run_dir: Path,
    meta: Dict[str, Any],
    profile_cache: Optional[Dict[Tuple[str, int], ProfileOutput]] = None,
) -> Tuple[Path, Dict[str, Any]]:
    """Evaluate Multi-Turn Session Constraint Persistence, Overwrites, and Exclusion Reversals (turn-batched)."""
    run_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = run_dir / "predictions.jsonl"
    summary_path = run_dir / "summary.json"

    pipeline = ARGOSNSPipeline(
        kg=kg,
        retriever=retriever,
        reranker=reranker,
        llm_backend=llm_backend,
        config=config,
    )

    states = [SessionConstraintState() for _ in scenarios]
    convo_lines_all: List[List[str]] = [[] for _ in scenarios]
    final_results: List[Optional[Any]] = [None] * len(scenarios)
    max_turns = max((len(sc.turns) for sc in scenarios), default=0)

    # Synchronized turn-level batching across all scenarios (runs 50 multi-turn dialogs in ~3 vLLM batches!)
    for t_idx in range(max_turns):
        active_indices: List[int] = []
        batch_items: List[Dict[str, Any]] = []
        for s_idx, sc in enumerate(scenarios):
            if t_idx >= len(sc.turns):
                continue
            turn = sc.turns[t_idx]
            convo_lines_all[s_idx].append(f"USER: {turn['user']}")
            delta_sym = [SymbolicConstraint.from_dict(c) for c in turn.get("delta_constraints", [])]
            lifted = [(SymbolicField(f), v) for f, v in turn.get("lifted_exclusions", [])]
            cur_cs = states[s_idx].update(ConstraintSet(symbolic=delta_sym), lifted_exclusions=lifted)
            cache_key = (sc.scenario_id, t_idx)
            batch_items.append(
                {
                    "conversation": "\n".join(convo_lines_all[s_idx]),
                    "explicit_constraints": cur_cs,
                    "precomputed_profile": profile_cache.get(cache_key) if profile_cache is not None else None,
                    "top_k": 5,
                }
            )
            active_indices.append(s_idx)

        if batch_items:
            res_list = pipeline.run_batch(batch_items)
            for s_idx, res in zip(active_indices, res_list):
                final_results[s_idx] = res
                if profile_cache is not None:
                    ck = (scenarios[s_idx].scenario_id, t_idx)
                    if ck not in profile_cache:
                        profile_cache[ck] = res.profile

    rows: List[Dict[str, Any]] = []
    with open(jsonl_path, "w", encoding="utf-8") as out_f:
        for sc, final_res in zip(scenarios, final_results):
            assert final_res is not None
            gold_final = [SymbolicConstraint.from_dict(c) for c in sc.final_expected_constraints]
            m = evaluate_hardconst_record(
                kg=kg,
                recommended_ids=final_res.ranked_ids,
                gold_constraints=gold_final,
                is_satisfiable=sc.final_is_satisfiable,
                is_core_feasible=True,
                optimal_relax_cost=sc.final_optimal_cost,
                reported_relax_cost=(final_res.relaxation.total_cost if final_res.relaxation else 0.0),
                relax_status=(final_res.relaxation.status if final_res.relaxation else "none"),
                eval_k=5,
                tau=config.min_valid_tau,
            )
            passed = 1.0 if ((sc.final_is_satisfiable and m["full_csr"] == 1.0) or ((not sc.final_is_satisfiable) and m["zrr"] == 1.0 and m["core_preserved"] == 1.0)) else 0.0
            row = {
                "id": sc.scenario_id,
                "pattern": sc.pattern,
                "final_is_satisfiable": sc.final_is_satisfiable,
                "passed": passed,
                "metrics": {**m, "scenario_pass": passed},
            }
            out_f.write(json.dumps(row, ensure_ascii=False) + "\n")
            rows.append(row)

    by_pattern: Dict[str, Dict[str, float]] = {}
    for pat in sorted({r["pattern"] for r in rows}):
        sub = [r for r in rows if r["pattern"] == pat]
        by_pattern[pat] = {
            "count": float(len(sub)),
            "pass_rate": round(sum(r["passed"] for r in sub) / len(sub), 5),
            "core_preserved": round(sum(r["metrics"]["core_preserved"] for r in sub) / len(sub), 5),
        }

    summary = {
        "count": len(rows),
        "macro_pass_rate": round(sum(r["passed"] for r in rows) / max(len(rows), 1), 5),
        "core_preserved_rate": round(sum(r["metrics"]["core_preserved"] for r in rows) / max(len(rows), 1), 5),
        "by_pattern": by_pattern,
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return jsonl_path, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="ARGOS-NS Q1 Reproducible Experiment Runner")
    parser.add_argument("--repo-root", type=str, default=".", help="Path to GRACE repository root")
    parser.add_argument(
        "--suite",
        type=str,
        default="all",
        choices=["redial", "inspired", "hardconst", "multiturn", "all"],
    )
    parser.add_argument(
        "--configs",
        nargs="+",
        default=["grace_local", "argos_v1", "macs_style", "argos_ns"],
        help=f"Preset config names from: {list(PRESET_CONFIGS.keys())}",
    )
    parser.add_argument("--llm-engine", type=str, default="rule", choices=["vllm", "transformers", "rule"])
    parser.add_argument("--llm-model", type=str, default="Qwen/Qwen2.5-14B-Instruct")
    parser.add_argument("--quantization", type=str, default=None)
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--gpu-mem-util", type=float, default=0.72, help="vLLM GPU memory utilization")
    parser.add_argument("--semantic-backend", type=str, default="tfidf", choices=["bge", "tfidf"])
    parser.add_argument("--embedding-model", type=str, default="BAAI/bge-large-en-v1.5")
    parser.add_argument("--cross-encoder", type=str, default="BAAI/bge-reranker-v2-m3")
    parser.add_argument("--no-cross-encoder", action="store_true")
    parser.add_argument("--sample", type=int, default=200, help="Samples per CRS dataset (0 = full 100%%)")
    parser.add_argument("--batch-size", type=int, default=200, help="Batch size for continuous vLLM batching")
    parser.add_argument("--hardconst-n", type=int, default=500, help="Total CRS-HardConst single-turn queries")
    parser.add_argument("--calibrate-dev", type=int, default=250, help="Dev examples to fit QPP router (0=off)")
    parser.add_argument("--hardconst-e2e", action="store_true", help="Parse constraints with LLM instead of gold")
    parser.add_argument("--also-hardconst-e2e", action="store_true", help="Also run end-to-end NL HardConst in same process")
    parser.add_argument("--hardconst-e2e-n", type=int, default=120, help="Queries for --also-hardconst-e2e")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=str, default="experiments/pilot_runs")
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    repo_root = Path(args.repo_root).resolve()
    out_root = repo_root / args.output_dir
    out_root.mkdir(parents=True, exist_ok=True)
    cache_dir = out_root / "_cache"

    base_meta = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_commit_hash(repo_root),
        "llm_engine": args.llm_engine,
        "llm_model": args.llm_model if args.llm_engine != "rule" else "rule_fallback",
        "semantic_backend": args.semantic_backend,
        "embedding_model": args.embedding_model if args.semantic_backend == "bge" else "bm25_tfidf",
        "cross_encoder": None if args.no_cross_encoder else args.cross_encoder,
        "seed": args.seed,
        "temperature": 0.0,
        "prompt_hash": compute_prompt_bundle_hash(),
    }

    # Initialize LLM once across suites (crucial on GPU!)
    shared_llm = None
    if args.llm_engine != "rule":
        shared_llm = LocalLLMBackend(
            model_name=args.llm_model,
            engine=args.llm_engine,
            temperature=0.0,
            seed=args.seed,
            gpu_memory_utilization=args.gpu_mem_util,
            quantization=args.quantization,
            load_in_4bit=args.load_in_4bit,
        )

    suites_to_run = ["redial", "inspired", "hardconst", "multiturn"] if args.suite == "all" else [args.suite]

    # 1. Standard CRS Suites (ReDial & INSPIRED)
    for ds in [s for s in suites_to_run if s in ("redial", "inspired")]:
        print(f"\n========== Loading KG & Dataset: {ds.upper()} ==========")
        kg = KnowledgeGraphEngine.from_redial(repo_root) if ds == "redial" else KnowledgeGraphEngine.from_inspired(repo_root)
        dialogs_all, train_path = _load_dialog_dataset(repo_root, ds)
        sampled = _sample_dialogs(dialogs_all, args.sample, args.seed)
        print(f"KG stats: {kg.summary_stats()} | Eval dialogs: {len(sampled)}/{len(dialogs_all)}")

        sem = SemanticRetriever(
            kg=kg,
            backend=args.semantic_backend,
            model_name=args.embedding_model,
            cache_dir=cache_dir,
        )
        collab = CollaborativeRetriever(kg=kg)
        cf_stats = collab.fit_from_train_dialogs(
            train_path,
            dense_model=sem._st_model,
            cache_dir=cache_dir,
            item_embeddings=sem._embeddings,
            movie_ids=sem.movie_ids,
            fit_neural_cf=True,
            seed=args.seed,
        )
        print(f"Train-split CF stats (zero test leakage): {cf_stats}")

        router = QPPRouter(mode="qpp_zeroshot")
        retriever = HybridRetriever(kg=kg, semantic=sem, collaborative=collab, router=router)
        llm_backend = shared_llm if shared_llm is not None else RuleBasedFallbackBackend(kg)

        if args.calibrate_dev > 0 and any("calibrated" in c for c in args.configs):
            print(f"Calibrating 9-param shared QPP router with strictly leak-free 3-fold dev CV ({args.calibrate_dev} examples)...")
            dev_holdout = max(args.calibrate_dev * 2, 500)
            dev_collab = CollaborativeRetriever(kg=kg)
            dev_collab.fit_from_train_dialogs(
                train_path,
                exclude_tail_n=dev_holdout,
                dense_model=sem._st_model,
                cache_dir=cache_dir,
                item_embeddings=sem._embeddings,
                movie_ids=sem.movie_ids,
                precomputed_dlg_emb=collab._dlg_emb,
                precomputed_last_emb=collab._last_emb,
                fit_neural_cf=True,
                seed=args.seed,
            )
            dev_retriever = HybridRetriever(kg=kg, semantic=sem, collaborative=dev_collab, router=router)
            dev_ex = _build_dev_examples_for_qpp(
                kg=kg,
                retriever=dev_retriever,
                rule_backend=RuleBasedFallbackBackend(kg),
                train_path=train_path,
                dev_size=args.calibrate_dev,
                seed=args.seed,
            )
            cal_info = router.fit_on_dev(dev_ex)
            print(f"Dev calibration result (zero dev-CF leakage): {cal_info}")

        reranker = DecoupledReranker(
            kg=kg,
            cross_encoder_model=None if args.no_cross_encoder else args.cross_encoder,
            llm_backend=llm_backend,
            use_cross_encoder=not args.no_cross_encoder,
            use_llm_stage2=(args.llm_engine != "rule"),
        )

        # Share & persist identical profiler cache keyed by model+prompt_hash+seed across configs/resumes
        model_slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(base_meta["llm_model"]))
        pcache_path = cache_dir / f"profiles_{ds}_{model_slug}_{base_meta['prompt_hash']}_s{args.seed}.json"
        profile_cache: Dict[int, ProfileOutput] = {
            int(k): v for k, v in _load_profile_cache(pcache_path).items() if k.isdigit()
        }
        if profile_cache:
            print(f"Loaded {len(profile_cache)} cached Stage-1 profiles from {pcache_path.name}")
        run_paths: Dict[str, Path] = {}
        summary_rows: List[Tuple[str, Dict[str, Any]]] = []

        for cfg_name in args.configs:
            if cfg_name == "zero_shot_llm":
                rdir = out_root / ds / cfg_name
                rdir.mkdir(parents=True, exist_ok=True)
                jp = rdir / "predictions.jsonl"
                sp = rdir / "summary.json"
                if (not args.no_resume) and sp.exists() and jp.exists():
                    summ = json.loads(sp.read_text(encoding="utf-8"))
                    if int(summ.get("count", 0)) >= len(sampled):
                        run_paths[cfg_name] = jp
                        summary_rows.append((cfg_name, summ))
                        print(
                            f"  [{cfg_name:22s}] (RESUMED) R@1={summ['recall@1']:.4f} R@5={summ['recall@5']:.4f} "
                            f"R@10={summ['recall@10']:.4f} R@50={summ['recall@50']:.4f} "
                            f"NDCG@10={summ['ndcg@10']:.4f} MRR@10={summ['mrr@10']:.4f} OOC={summ['ooc_rate']:.4f}"
                        )
                        continue
                catalog_title_keys = {strip_leading_article(m.canonical_title) for m in kg.movies.values()}
                freqs = sorted(collab.train_popularity(mid) for mid in kg.movies.keys())
                tail_cutoff = freqs[int(0.80 * len(freqs))] if freqs else 0
                zs_rows = []
                bs = max(1, int(args.batch_size))
                with open(jp, "w", encoding="utf-8") as zf:
                    for start in range(0, len(sampled), bs):
                        chunk = sampled[start : start + bs]
                        convs = ["\n".join(rec.get("dialog", [])) for _, rec in chunk]
                        titles_batch, usages_batch = llm_backend.zero_shot_recommend_batch(convs, top_k=50)
                        for (orig_idx, rec), ctx, titles, u in zip(chunk, convs, titles_batch, usages_batch):
                            raw_t = rec.get("target", "")
                            targets = [raw_t] if isinstance(raw_t, str) else list(raw_t)
                            ctx_low = ctx.lower()
                            target_in_ctx = any((re.sub(r"\s*\(\d{4}\)", "", str(t)).strip().lower() in ctx_low) for t in targets if str(t).strip())
                            target_ids = [tid for t in targets for tid in kg.resolve_title(str(t))[:1]]
                            is_tail = bool(target_ids and all(collab.train_popularity(tid) <= tail_cutoff for tid in target_ids))
                            metrics = compute_ranking_metrics_for_item(titles, targets, ks=(1, 5, 10, 50), catalog_title_keys=catalog_title_keys)
                            row = {
                                "id": str(orig_idx),
                                "targets": targets,
                                "target_in_context": target_in_ctx,
                                "is_tail_target": is_tail,
                                "ranked_titles": titles[:10],
                                "relaxation_triggered": False,
                                "total_latency_ms": round(float(u.get("llm_latency_ms", 0.0)), 2),
                                "llm_usage": u,
                                "metrics": metrics,
                            }
                            zf.write(json.dumps(row, ensure_ascii=False) + "\n")
                            zs_rows.append(row)
                        zf.flush()
                summ = aggregate_ranking_records(zs_rows)
                with open(rdir / "summary.json", "w", encoding="utf-8") as sf:
                    json.dump(summ, sf, indent=2)
                run_paths[cfg_name] = jp
                summary_rows.append((cfg_name, summ))
                print(
                    f"  [{cfg_name:22s}] R@1={summ['recall@1']:.4f} R@5={summ['recall@5']:.4f} "
                    f"R@10={summ['recall@10']:.4f} R@50={summ['recall@50']:.4f} "
                    f"NDCG@10={summ['ndcg@10']:.4f} MRR@10={summ['mrr@10']:.4f} "
                    f"OOC={summ['ooc_rate']:.4f} Lat={summ['latency_mean_ms']:.1f}ms"
                )
                continue
            cfg = PRESET_CONFIGS[cfg_name]
            rdir = out_root / ds / cfg_name
            jp, summ = run_standard_crs_eval(
                kg=kg,
                retriever=retriever,
                reranker=reranker,
                llm_backend=llm_backend,
                collab=collab,
                dialogs=sampled,
                config=cfg,
                run_dir=rdir,
                meta={**base_meta, "dataset": ds, "sample_size": len(sampled)},
                profile_cache=profile_cache,
                resume=not args.no_resume,
                batch_size=args.batch_size,
            )
            if profile_cache:
                _save_profile_cache(pcache_path, profile_cache)
            run_paths[cfg_name] = jp
            summary_rows.append((cfg_name, summ))
            print(
                f"  [{cfg_name:22s}] R@1={summ['recall@1']:.4f} R@5={summ['recall@5']:.4f} "
                f"R@10={summ['recall@10']:.4f} R@50={summ['recall@50']:.4f} "
                f"NDCG@10={summ['ndcg@10']:.4f} MRR@10={summ['mrr@10']:.4f} "
                f"TailR@10={summ.get('tail_recall@10', 0):.4f} Lat={summ['latency_mean_ms']:.1f}ms"
            )

        # Paired significance tests against all main baselines
        for base_cfg in ("grace_local", "grace_matched_compute", "zero_shot_llm", "argos_v1", "macs_style"):
            if base_cfg in run_paths:
                for target_cfg in ("argos_ns", "argos_ns_calibrated"):
                    if target_cfg in run_paths and target_cfg != base_cfg:
                        sig = compare_runs(run_paths[target_cfg], run_paths[base_cfg])
                        with open(out_root / ds / f"sig_{target_cfg}_vs_{base_cfg}.json", "w") as f:
                            json.dump(sig, f, indent=2)

        tex = generate_latex_table(
            summary_rows,
            columns=[
                ("recall@1", "R@1"),
                ("recall@5", "R@5"),
                ("recall@10", "R@10"),
                ("recall@50", "R@50"),
                ("ndcg@10", "NDCG@10"),
                ("mrr@10", "MRR@10"),
                ("latency_mean_ms", "Lat (ms)"),
            ],
            caption=f"Controlled evaluation on {ds.upper()} ({len(sampled)} dialogs).",
            label=f"tab:{ds}_results",
        )
        (out_root / ds / f"table_{ds}.tex").write_text(tex, encoding="utf-8")

    # 2. CRS-HardConst Single-Turn & Multi-Turn Suites (on rich 16,684-movie INSPIRED KG)
    if any(s in suites_to_run for s in ("hardconst", "multiturn")):
        print("\n========== Building & Running CRS-HardConst (INSPIRED 16.7k KG) ==========")
        kg = KnowledgeGraphEngine.from_inspired(repo_root)
        scale = args.hardconst_n / 500.0
        target_counts = {
            "C1_conjunctive": max(5, round(100 * scale)),
            "C2_exclusion": max(5, round(90 * scale)),
            "C3_multihop": max(5, round(80 * scale)),
            "C4_overconstrained_soft": max(5, round(100 * scale)),
            "C5_entity_conflict": max(5, round(80 * scale)),
            "C6_core_infeasible": max(5, round(50 * scale)),
        }
        queries, scenarios = build_crs_hardconst_benchmark(
            kg=kg,
            seed=args.seed,
            target_counts=target_counts,
            num_multiturn=50,
        )
        p_s, p_m = save_benchmark(queries, scenarios, out_root / "benchmark", tag="inspired")
        print(f"Saved CRS-HardConst: {len(queries)} single-turn ({p_s.name}), {len(scenarios)} multi-turn ({p_m.name})")

        sem = SemanticRetriever(kg=kg, backend=args.semantic_backend, model_name=args.embedding_model, cache_dir=cache_dir)
        collab = CollaborativeRetriever(kg=kg)
        router = QPPRouter(mode="qpp_zeroshot")
        retriever = HybridRetriever(kg=kg, semantic=sem, collaborative=collab, router=router)
        llm_backend = shared_llm if shared_llm is not None else RuleBasedFallbackBackend(kg)
        reranker = DecoupledReranker(
            kg=kg,
            cross_encoder_model=None if args.no_cross_encoder else args.cross_encoder,
            llm_backend=llm_backend,
            use_cross_encoder=not args.no_cross_encoder,
            use_llm_stage2=(args.llm_engine != "rule"),
        )

        # Filter configs meaningful for HardConst/MultiTurn (skip duplicate argos_ns_calibrated when argos_ns present)
        hc_configs = [
            c for c in args.configs
            if c in PRESET_CONFIGS and not (c == "argos_ns_calibrated" and "argos_ns" in args.configs)
        ]

        if "hardconst" in suites_to_run:
            hc_paths: Dict[str, Path] = {}
            hc_rows: List[Tuple[str, Dict[str, Any]]] = []
            model_slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(base_meta["llm_model"]))
            hc_pcache_path = cache_dir / f"profiles_hc_{args.hardconst_n}_{model_slug}_{base_meta['prompt_hash']}_s{args.seed}.json"
            hc_prof_cache: Dict[str, ProfileOutput] = _load_profile_cache(hc_pcache_path)
            for cfg_name in hc_configs:
                cfg = PRESET_CONFIGS[cfg_name]
                jp, summ = run_hardconst_eval(
                    kg=kg,
                    retriever=retriever,
                    reranker=reranker,
                    llm_backend=llm_backend,
                    queries=queries,
                    config=cfg,
                    run_dir=out_root / "hardconst" / cfg_name,
                    meta={**base_meta, "dataset": "crs_hardconst_inspired"},
                    use_gold_constraints=not args.hardconst_e2e,
                    profile_cache=hc_prof_cache,
                    batch_size=args.batch_size,
                )
                if hc_prof_cache:
                    _save_profile_cache(hc_pcache_path, hc_prof_cache)
                hc_paths[cfg_name] = jp
                hc_rows.append((cfg_name, summ))
                rc_s = f"{summ['overconstrained_mean_relax_cost']:.4f}" if summ["overconstrained_mean_relax_cost"] is not None else "   N/A"
                og_s = f"{summ['overconstrained_mean_opt_gap']:.4f}" if summ["overconstrained_mean_opt_gap"] is not None else "   N/A"
                print(
                    f"  [HC:{cfg_name:18s}] SatCSR={summ['satisfiable_full_csr']:.4f} "
                    f"CPR={summ['overall_core_preserved_rate']:.4f} "
                    f"ZRR={summ['overconstrained_zrr']:.4f} "
                    f"RelaxCost={rc_s} "
                    f"OptGap={og_s} "
                    f"InfeasOK={summ['core_infeasible_handled_rate']:.4f} "
                    f"RelaxLat={summ['relax_latency_mean_ms']:.2f}ms"
                )

            if "argos_ns" in hc_paths and "macs_style" in hc_paths:
                sig = compare_runs(
                    hc_paths["argos_ns"],
                    hc_paths["macs_style"],
                    metrics=("full_csr", "core_preserved", "zrr", "relax_cost", "optimality_gap"),
                )
                with open(out_root / "hardconst" / "sig_argos_ns_vs_macs.json", "w") as f:
                    json.dump(sig, f, indent=2)

            tex = generate_latex_table(
                hc_rows,
                columns=[
                    ("satisfiable_full_csr", "Sat-CSR"),
                    ("overall_core_preserved_rate", "Core-Pres"),
                    ("overconstrained_zrr", "ZRR"),
                    ("overconstrained_mean_relax_cost", "RelaxCost"),
                    ("overconstrained_mean_opt_gap", "OptGap"),
                    ("core_infeasible_handled_rate", "Infeas-Acc"),
                    ("relax_latency_mean_ms", "RelLat (ms)"),
                ],
                caption=f"Reliability and minimum-cost relaxation on CRS-HardConst ({len(queries)} queries).",
                label="tab:hardconst_results",
            )
            (out_root / "hardconst" / "table_hardconst.tex").write_text(tex, encoding="utf-8")

        if "multiturn" in suites_to_run:
            mt_prof_cache: Dict[Tuple[str, int], ProfileOutput] = {}
            for cfg_name in hc_configs:
                cfg = PRESET_CONFIGS[cfg_name]
                _, summ = run_multiturn_eval(
                    kg=kg,
                    retriever=retriever,
                    reranker=reranker,
                    llm_backend=llm_backend,
                    scenarios=scenarios,
                    config=cfg,
                    run_dir=out_root / "multiturn" / cfg_name,
                    meta={**base_meta, "dataset": "crs_hardconst_multiturn"},
                    profile_cache=mt_prof_cache,
                )
                print(
                    f"  [MT:{cfg_name:18s}] MacroPass={summ['macro_pass_rate']:.4f} "
                    f"CorePres={summ['core_preserved_rate']:.4f} | {summ['by_pattern']}"
                )

        if args.also_hardconst_e2e and not args.hardconst_e2e:
            print("\n========== Running End-to-End Natural Language CRS-HardConst (LLM Extraction) ==========")
            e2e_scale = args.hardconst_e2e_n / 500.0
            e2e_counts = {
                "C1_conjunctive": max(5, round(100 * e2e_scale)),
                "C2_exclusion": max(5, round(90 * e2e_scale)),
                "C3_multihop": max(5, round(80 * e2e_scale)),
                "C4_overconstrained_soft": max(5, round(100 * e2e_scale)),
                "C5_entity_conflict": max(5, round(80 * e2e_scale)),
                "C6_core_infeasible": max(5, round(50 * e2e_scale)),
            }
            e2e_queries, _ = build_crs_hardconst_benchmark(
                kg=kg,
                seed=args.seed,
                target_counts=e2e_counts,
                num_multiturn=0,
            )
            model_slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(base_meta["llm_model"]))
            e2e_pcache_path = cache_dir / f"profiles_hce2e_{args.hardconst_e2e_n}_{model_slug}_{base_meta['prompt_hash']}_s{args.seed}.json"
            e2e_prof_cache: Dict[str, ProfileOutput] = _load_profile_cache(e2e_pcache_path)
            e2e_paths: Dict[str, Path] = {}
            e2e_rows: List[Tuple[str, Dict[str, Any]]] = []
            for cfg_name in hc_configs:
                cfg = PRESET_CONFIGS[cfg_name]
                jp, summ = run_hardconst_eval(
                    kg=kg,
                    retriever=retriever,
                    reranker=reranker,
                    llm_backend=llm_backend,
                    queries=e2e_queries,
                    config=cfg,
                    run_dir=out_root / "hardconst_e2e" / cfg_name,
                    meta={**base_meta, "dataset": "crs_hardconst_inspired_e2e"},
                    use_gold_constraints=False,
                    profile_cache=e2e_prof_cache,
                    batch_size=args.batch_size,
                )
                if e2e_prof_cache:
                    _save_profile_cache(e2e_pcache_path, e2e_prof_cache)
                e2e_paths[cfg_name] = jp
                e2e_rows.append((cfg_name, summ))
                rc_s = f"{summ['overconstrained_mean_relax_cost']:.4f}" if summ["overconstrained_mean_relax_cost"] is not None else "   N/A"
                og_s = f"{summ['overconstrained_mean_opt_gap']:.4f}" if summ["overconstrained_mean_opt_gap"] is not None else "   N/A"
                print(
                    f"  [HC-E2E:{cfg_name:14s}] SatCSR={summ['satisfiable_full_csr']:.4f} "
                    f"CPR={summ['overall_core_preserved_rate']:.4f} "
                    f"ZRR={summ['overconstrained_zrr']:.4f} "
                    f"RelaxCost={rc_s} "
                    f"OptGap={og_s} "
                    f"InfeasOK={summ['core_infeasible_handled_rate']:.4f} "
                    f"RelaxLat={summ['relax_latency_mean_ms']:.2f}ms"
                )
            if "argos_ns" in e2e_paths and "macs_style" in e2e_paths:
                sig = compare_runs(
                    e2e_paths["argos_ns"],
                    e2e_paths["macs_style"],
                    metrics=("full_csr", "core_preserved", "zrr", "relax_cost", "optimality_gap"),
                )
                with open(out_root / "hardconst_e2e" / "sig_argos_ns_vs_macs.json", "w") as f:
                    json.dump(sig, f, indent=2)


if __name__ == "__main__":
    main()
