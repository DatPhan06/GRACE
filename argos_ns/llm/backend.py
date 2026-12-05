"""Unified Local Open-Weights LLM Backend (vLLM / Transformers / CPU Rule Fallback).

Tracks exact token counts, API/inference call counts, and wall-clock latency for
reproducible Q1 efficiency reporting with deterministic seed & temperature=0.0.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from argos_ns.constraints.models import (
    ConstraintSet,
    PriorityTier,
    SemanticConstraint,
    SymbolicConstraint,
    SymbolicField,
    SymbolicOp,
)
from argos_ns.kg.engine import KnowledgeGraphEngine
from argos_ns.kg.schema import MovieNode, normalize_genre, normalize_text, normalize_title
from argos_ns.llm.prompts import (
    GENERATIVE_REFINE_SYSTEM_PROMPT,
    GENERATIVE_REFINE_USER_PROMPT,
    PROFILER_SYSTEM_PROMPT,
    PROFILER_USER_PROMPT,
    PURE_LLM_CRITIC_SYSTEM_PROMPT,
    PURE_LLM_CRITIC_USER_PROMPT,
    PURE_LLM_RELAX_SYSTEM_PROMPT,
    PURE_LLM_RELAX_USER_PROMPT,
    RERANKER_SYSTEM_PROMPT,
    RERANKER_USER_PROMPT,
    ZERO_SHOT_SYSTEM_PROMPT,
    ZERO_SHOT_USER_PROMPT,
)


@dataclass
class LLMUsageStats:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_latency_ms: float = 0.0

    def add(self, prompt_toks: int, comp_toks: int, latency_ms: float) -> None:
        self.calls += 1
        self.prompt_tokens += int(prompt_toks)
        self.completion_tokens += int(comp_toks)
        self.total_latency_ms += float(latency_ms)

    def reset(self) -> None:
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_latency_ms = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "llm_calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.prompt_tokens + self.completion_tokens,
            "llm_latency_ms": round(self.total_latency_ms, 2),
        }


@dataclass
class ProfileOutput:
    user_preferences: str
    liked_movies: List[str] = field(default_factory=list)
    disliked_movies: List[str] = field(default_factory=list)
    semantic_queries: List[str] = field(default_factory=list)
    constraints: ConstraintSet = field(default_factory=ConstraintSet)
    lifted_exclusions: List[Tuple[SymbolicField, str]] = field(default_factory=list)
    llm_weights: Dict[str, float] = field(
        default_factory=lambda: {"w_sem": 0.25, "w_con": 0.25, "w_col": 0.25, "w_par": 0.25}
    )
    parametric_candidates: List[str] = field(default_factory=list)


def _extract_json_object(raw: str) -> Dict[str, Any]:
    """Robustly parse JSON from an LLM completion, tolerating stray fences/text."""
    text = raw.strip()
    # Strip markdown code fences if present
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    # Fallback: find outermost {...}
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(text[start : end + 1])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    return {}


def _safe_parse_symbolic_list(raw_list: Any) -> List[SymbolicConstraint]:
    out: List[SymbolicConstraint] = []
    if not isinstance(raw_list, list):
        return out
    for item in raw_list:
        if not isinstance(item, dict):
            continue
        try:
            out.append(SymbolicConstraint.from_dict(item))
        except Exception:
            continue
    return out


def _safe_parse_semantic_list(raw_list: Any) -> List[SemanticConstraint]:
    out: List[SemanticConstraint] = []
    if not isinstance(raw_list, list):
        return out
    for item in raw_list:
        if not isinstance(item, dict) or not item.get("predicate"):
            continue
        try:
            out.append(SemanticConstraint.from_dict(item))
        except Exception:
            continue
    return out


class LocalLLMBackend:
    """Open-weights local LLM inference wrapper supporting vLLM and HuggingFace Transformers.

    Recommended models for Google Colab GPU:
      - A100 40GB/80GB: 'Qwen/Qwen2.5-14B-Instruct' (bf16), 'mistralai/Mistral-Nemo-Instruct-2407'
      - L4 24GB:        'Qwen/Qwen2.5-7B-Instruct' (bf16) or 'Qwen/Qwen2.5-14B-Instruct-AWQ'
      - T4 16GB:        'Qwen/Qwen2.5-7B-Instruct' (4bit via transformers)
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-14B-Instruct",
        engine: str = "vllm",
        temperature: float = 0.0,
        seed: int = 42,
        max_model_len: int = 8192,
        gpu_memory_utilization: float = 0.85,
        quantization: Optional[str] = None,
        load_in_4bit: bool = False,
        tensor_parallel_size: int = 1,
    ) -> None:
        self.model_name = model_name
        self.engine = engine
        self.temperature = temperature
        self.seed = seed
        self.max_model_len = max_model_len
        self.gpu_memory_utilization = gpu_memory_utilization
        self.quantization = quantization
        self.load_in_4bit = load_in_4bit
        self.tensor_parallel_size = tensor_parallel_size
        self.usage = LLMUsageStats()

        self._llm = None
        self._tokenizer = None
        self._init_engine()

    def _init_engine(self) -> None:
        if self.engine == "vllm":
            from vllm import LLM

            kwargs: Dict[str, Any] = {
                "model": self.model_name,
                "max_model_len": self.max_model_len,
                "gpu_memory_utilization": self.gpu_memory_utilization,
                "tensor_parallel_size": self.tensor_parallel_size,
                "seed": self.seed,
                "trust_remote_code": True,
            }
            if self.quantization:
                kwargs["quantization"] = self.quantization
            self._llm = LLM(**kwargs)
            self._tokenizer = self._llm.get_tokenizer()
        elif self.engine == "transformers":
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name, trust_remote_code=True)
            model_kwargs: Dict[str, Any] = {
                "device_map": "auto",
                "trust_remote_code": True,
            }
            if self.load_in_4bit:
                from transformers import BitsAndBytesConfig

                model_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
                    bnb_4bit_quant_type="nf4",
                )
            else:
                model_kwargs["torch_dtype"] = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            self._llm = AutoModelForCausalLM.from_pretrained(self.model_name, **model_kwargs)
        else:
            raise ValueError(f"Unsupported engine: {self.engine}")

    def _format_chat(self, system_prompt: str, user_prompt: str) -> str:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        return self._tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

    def generate_text(
        self,
        system_prompt: str,
        user_prompt: str,
        max_new_tokens: int = 768,
        temperature: Optional[float] = None,
        seed: Optional[int] = None,
    ) -> str:
        temp = self.temperature if temperature is None else temperature
        cur_seed = self.seed if seed is None else seed
        formatted = self._format_chat(system_prompt, user_prompt)
        t0 = time.perf_counter()

        if self.engine == "vllm":
            from vllm import SamplingParams

            params = SamplingParams(
                temperature=temp,
                top_p=1.0 if temp == 0.0 else 0.9,
                max_tokens=max_new_tokens,
                seed=cur_seed,
            )
            outputs = self._llm.generate([formatted], params, use_tqdm=False)
            out = outputs[0]
            text = out.outputs[0].text
            p_toks = len(out.prompt_token_ids)
            c_toks = len(out.outputs[0].token_ids)
        else:
            import torch

            inputs = self._tokenizer(formatted, return_tensors="pt").to(self._llm.device)
            p_toks = int(inputs["input_ids"].shape[1])
            gen_kwargs: Dict[str, Any] = {
                "max_new_tokens": max_new_tokens,
                "do_sample": temp > 0.0,
                "pad_token_id": self._tokenizer.eos_token_id,
            }
            if temp > 0.0:
                gen_kwargs["temperature"] = temp
                gen_kwargs["top_p"] = 0.9
            with torch.no_grad():
                out_ids = self._llm.generate(**inputs, **gen_kwargs)
            new_ids = out_ids[0][p_toks:]
            c_toks = int(new_ids.shape[0])
            text = self._tokenizer.decode(new_ids, skip_special_tokens=True)

        self.usage.add(p_toks, c_toks, (time.perf_counter() - t0) * 1000.0)
        return text

    def generate_batch(
        self,
        prompts: Sequence[Tuple[str, str]],
        max_new_tokens: int = 768,
        temperature: Optional[float] = None,
        seed: Optional[int] = None,
    ) -> Tuple[List[str], List[Dict[str, Any]]]:
        """Batched inference exploiting vLLM continuous batching on GPU (10-20x faster than serial).

        Returns `(texts, per_item_usage)` with bit-identical prompts, seed, and temperature to `generate_text`.
        """
        if not prompts:
            return [], []
        temp = self.temperature if temperature is None else temperature
        cur_seed = self.seed if seed is None else seed
        formatted = [self._format_chat(sys_p, usr_p) for sys_p, usr_p in prompts]
        t0 = time.perf_counter()

        texts: List[str] = []
        usages: List[Dict[str, Any]] = []

        if self.engine == "vllm":
            from vllm import SamplingParams

            params = SamplingParams(
                temperature=temp,
                top_p=1.0 if temp == 0.0 else 0.9,
                max_tokens=max_new_tokens,
                seed=cur_seed,
            )
            outputs = self._llm.generate(formatted, params, use_tqdm=len(formatted) >= 16)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            per_ms = elapsed_ms / max(len(outputs), 1)
            for out in outputs:
                txt = out.outputs[0].text
                p_toks = len(out.prompt_token_ids)
                c_toks = len(out.outputs[0].token_ids)
                self.usage.add(p_toks, c_toks, per_ms)
                texts.append(txt)
                usages.append(
                    {
                        "llm_calls": 1,
                        "prompt_tokens": p_toks,
                        "completion_tokens": c_toks,
                        "total_tokens": p_toks + c_toks,
                        "llm_latency_ms": round(per_ms, 2),
                    }
                )
            return texts, usages

        for sys_p, usr_p in prompts:
            u0 = (self.usage.prompt_tokens, self.usage.completion_tokens, self.usage.total_latency_ms)
            txt = self.generate_text(sys_p, usr_p, max_new_tokens=max_new_tokens, temperature=temp, seed=cur_seed)
            dp = self.usage.prompt_tokens - u0[0]
            dc = self.usage.completion_tokens - u0[1]
            dl = self.usage.total_latency_ms - u0[2]
            texts.append(txt)
            usages.append(
                {
                    "llm_calls": 1,
                    "prompt_tokens": dp,
                    "completion_tokens": dc,
                    "total_tokens": dp + dc,
                    "llm_latency_ms": round(dl, 2),
                }
            )
        return texts, usages

    # ------------------------------------------------------------------
    # High-level Task Methods (Single + Batched Parity)
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_profile_raw(raw: str, conversation: str) -> ProfileOutput:
        data = _extract_json_object(raw)
        user_pref = str(data.get("user_preferences") or conversation[-300:])
        liked = [str(x).strip() for x in data.get("liked_movies", []) if str(x).strip()]
        disliked = [str(x).strip() for x in data.get("disliked_movies", []) if str(x).strip()]
        sem_q = [str(x).strip() for x in data.get("semantic_queries", []) if str(x).strip()]
        if not sem_q:
            sem_q = [user_pref]

        sym_c = _safe_parse_symbolic_list(data.get("symbolic_constraints", []))
        sem_c = _safe_parse_semantic_list(data.get("semantic_constraints", []))

        lifted: List[Tuple[SymbolicField, str]] = []
        raw_lifted = data.get("lifted_exclusions", [])
        if isinstance(raw_lifted, list):
            for item in raw_lifted:
                try:
                    if isinstance(item, dict) and item.get("field") and item.get("value"):
                        lifted.append((SymbolicField(str(item["field"]).lower()), str(item["value"]).strip()))
                    elif isinstance(item, (list, tuple)) and len(item) >= 2:
                        lifted.append((SymbolicField(str(item[0]).lower()), str(item[1]).strip()))
                except Exception:
                    continue

        raw_w = data.get("llm_weights", {})
        if isinstance(raw_w, dict):
            llm_w = {
                "w_sem": float(raw_w.get("w_sem", 0.25)),
                "w_con": float(raw_w.get("w_con", 0.25)),
                "w_col": float(raw_w.get("w_col", 0.25)),
                "w_par": float(raw_w.get("w_par", 0.25)),
            }
        else:
            llm_w = {"w_sem": 0.25, "w_con": 0.25, "w_col": 0.25, "w_par": 0.25}

        par_cands = [str(x).strip() for x in data.get("parametric_candidates", []) if str(x).strip()]

        return ProfileOutput(
            user_preferences=user_pref,
            liked_movies=liked,
            disliked_movies=disliked,
            semantic_queries=sem_q[:3],
            constraints=ConstraintSet(symbolic=sym_c, semantic=sem_c),
            lifted_exclusions=lifted,
            llm_weights=llm_w,
            parametric_candidates=par_cands[:40],
        )

    def profile_conversation(
        self,
        conversation: str,
        available_genres: Sequence[str],
        temperature: Optional[float] = None,
        seed: Optional[int] = None,
    ) -> ProfileOutput:
        sys_p = PROFILER_SYSTEM_PROMPT.replace("{available_genres}", ", ".join(sorted(available_genres)))
        usr_p = PROFILER_USER_PROMPT.replace("{conversation}", conversation)
        raw = self.generate_text(sys_p, usr_p, max_new_tokens=1280, temperature=temperature, seed=seed)
        return self._parse_profile_raw(raw, conversation)

    def profile_conversation_batch(
        self,
        conversations: Sequence[str],
        available_genres: Sequence[str],
        temperature: Optional[float] = None,
        seed: Optional[int] = None,
    ) -> Tuple[List[ProfileOutput], List[Dict[str, Any]]]:
        sys_p = PROFILER_SYSTEM_PROMPT.replace("{available_genres}", ", ".join(sorted(available_genres)))
        prompts = [(sys_p, PROFILER_USER_PROMPT.replace("{conversation}", c)) for c in conversations]
        raws, usages = self.generate_batch(prompts, max_new_tokens=1280, temperature=temperature, seed=seed)
        return [self._parse_profile_raw(r, c) for r, c in zip(raws, conversations)], usages

    @staticmethod
    def _build_rerank_prompt(
        conversation: str,
        user_preferences: str,
        candidates: Sequence[MovieNode],
        top_k: int,
        candidate_signals: Optional[Dict[str, str]] = None,
        exemplars: Sequence[Tuple[str, str]] = (),
    ) -> Tuple[str, str]:
        lines = []
        compact = len(candidates) > 30
        sig_map = candidate_signals or {}
        for idx, m in enumerate(candidates, start=1):
            ev = sig_map.get(m.movie_id, "")
            ev_s = f" | Ev:{ev}" if ev else ""
            if compact:
                dir_s = m.directors[0] if m.directors else "-"
                rat_s = f"{m.imdb_rating:.1f}" if m.imdb_rating else "-"
                lines.append(
                    f"{idx}. [ID={m.movie_id}] {m.display_title} | {', '.join(m.genres[:3])} "
                    f"| Dir:{dir_s} | IMDb:{rat_s}{ev_s}"
                )
            else:
                plot_snip = m.plot[:160] + ("..." if len(m.plot) > 160 else "")
                lines.append(
                    f"{idx}. [ID={m.movie_id}] {m.display_title} | Genres: {', '.join(m.genres)} "
                    f"| Rated: {m.rated or 'N/A'} | IMDb: {m.imdb_rating or 'N/A'} "
                    f"| Dir: {', '.join(m.directors[:2])} | Cast: {', '.join(m.actors[:3])}{ev_s} | Plot: {plot_snip}"
                )

        ex_block = ""
        if exemplars:
            ex_lines = [f"- Past dialog: \"{snip}\" => Recommended: {title}" for snip, title in exemplars[:2]]
            ex_block = "\n\nSimilar Historical Dialogues (for collaborative taste calibration):\n" + "\n".join(ex_lines)

        sys_p = RERANKER_SYSTEM_PROMPT.replace("{top_k}", str(top_k))
        usr_p = (
            RERANKER_USER_PROMPT.replace("{conversation}", conversation[-1800:])
            .replace("{user_preferences}", user_preferences)
            .replace("{exemplars_block}", ex_block)
            .replace("{candidates_str}", "\n".join(lines))
        )
        return sys_p, usr_p

    @staticmethod
    def _parse_rerank_raw(raw: str, candidates: Sequence[MovieNode]) -> List[str]:
        data = _extract_json_object(raw)
        ranked = data.get("ranked_ids", [])
        if isinstance(ranked, list) and ranked:
            return [str(x).strip() for x in ranked]
        return [m.movie_id for m in candidates]

    def rerank_shortlist(
        self,
        conversation: str,
        user_preferences: str,
        candidates: Sequence[MovieNode],
        top_k: int = 30,
        temperature: Optional[float] = None,
        seed: Optional[int] = None,
        candidate_signals: Optional[Dict[str, str]] = None,
        exemplars: Sequence[Tuple[str, str]] = (),
    ) -> List[str]:
        sys_p, usr_p = self._build_rerank_prompt(
            conversation, user_preferences, candidates, top_k, candidate_signals, exemplars
        )
        raw = self.generate_text(sys_p, usr_p, max_new_tokens=512, temperature=temperature, seed=seed)
        return self._parse_rerank_raw(raw, candidates)

    def rerank_shortlist_batch(
        self,
        items: Sequence[Tuple[Any, ...]],
        temperature: Optional[float] = None,
        seed: Optional[int] = None,
    ) -> Tuple[List[List[str]], List[Dict[str, Any]]]:
        prompts = []
        for item in items:
            conv, pref, cands, tk = item[0], item[1], item[2], item[3]
            csig = item[4] if len(item) > 4 else None
            exem = item[5] if len(item) > 5 else ()
            prompts.append(self._build_rerank_prompt(conv, pref, cands, tk, csig, exem))
        raws, usages = self.generate_batch(prompts, max_new_tokens=512, temperature=temperature, seed=seed)
        return [self._parse_rerank_raw(r, item[2]) for r, item in zip(raws, items)], usages

    @staticmethod
    def _build_critic_prompt(
        user_preferences: str,
        constraints: Sequence[str],
        candidates: Sequence[MovieNode],
    ) -> Tuple[str, str]:
        lines = [
            f"- [ID={m.movie_id}] {m.display_title} | Genres: {', '.join(m.genres)} "
            f"| Rated: {m.rated or 'N/A'} | IMDb: {m.imdb_rating or 'N/A'} "
            f"| Runtime: {m.runtime or 'N/A'}m | Dir: {', '.join(m.directors[:2])} "
            f"| Cast: {', '.join(m.actors[:4])} | Country: {', '.join(m.countries[:2])} "
            f"| Studio: {', '.join(m.studios[:2])} | Plot: {m.plot[:150]}"
            for m in candidates
        ]
        usr_p = (
            PURE_LLM_CRITIC_USER_PROMPT.replace("{user_preferences}", user_preferences)
            .replace("{constraints}", "; ".join(constraints) if constraints else "None")
            .replace("{candidates_str}", "\n".join(lines))
        )
        return PURE_LLM_CRITIC_SYSTEM_PROMPT, usr_p

    @staticmethod
    def _parse_critic_raw(raw: str, candidates: Sequence[MovieNode]) -> Set[str]:
        data = _extract_json_object(raw)
        approved = data.get("approved_ids")
        if isinstance(approved, list):
            return {str(x).strip() for x in approved}
        return {m.movie_id for m in candidates}

    def critic_filter(
        self,
        user_preferences: str,
        constraints: Sequence[str],
        candidates: Sequence[MovieNode],
    ) -> Set[str]:
        sys_p, usr_p = self._build_critic_prompt(user_preferences, constraints, candidates)
        raw = self.generate_text(sys_p, usr_p, max_new_tokens=512)
        return self._parse_critic_raw(raw, candidates)

    def critic_filter_batch(
        self,
        items: Sequence[Tuple[str, Sequence[str], Sequence[MovieNode]]],
    ) -> Tuple[List[Set[str]], List[Dict[str, Any]]]:
        prompts = [self._build_critic_prompt(pref, cons, cands) for pref, cons, cands in items]
        raws, usages = self.generate_batch(prompts, max_new_tokens=512)
        return [self._parse_critic_raw(r, item[2]) for r, item in zip(raws, items)], usages

    def llm_relax_constraints(
        self,
        constraints: ConstraintSet,
        semantic_queries: Sequence[str],
        critic_reasoning: str,
    ) -> Tuple[List[SymbolicConstraint], List[str]]:
        usr_p = (
            PURE_LLM_RELAX_USER_PROMPT.replace(
                "{constraints_json}", json.dumps([c.to_dict() for c in constraints.symbolic], ensure_ascii=False)
            )
            .replace("{semantic_queries}", "; ".join(semantic_queries))
            .replace("{critic_reasoning}", critic_reasoning)
        )
        raw = self.generate_text(PURE_LLM_RELAX_SYSTEM_PROMPT, usr_p, max_new_tokens=512)
        data = _extract_json_object(raw)
        new_sym = _safe_parse_symbolic_list(data.get("symbolic_constraints", []))
        new_q = [str(x).strip() for x in data.get("semantic_queries", []) if str(x).strip()]
        return (new_sym or constraints.symbolic), (new_q or list(semantic_queries))

    def llm_relax_constraints_batch(
        self,
        items: Sequence[Tuple[ConstraintSet, Sequence[str], str]],
    ) -> Tuple[List[Tuple[List[SymbolicConstraint], List[str]]], List[Dict[str, Any]]]:
        prompts = [
            (
                PURE_LLM_RELAX_SYSTEM_PROMPT,
                PURE_LLM_RELAX_USER_PROMPT.replace(
                    "{constraints_json}", json.dumps([c.to_dict() for c in cs.symbolic], ensure_ascii=False)
                )
                .replace("{semantic_queries}", "; ".join(sq))
                .replace("{critic_reasoning}", reason),
            )
            for cs, sq, reason in items
        ]
        raws, usages = self.generate_batch(prompts, max_new_tokens=512)
        out: List[Tuple[List[SymbolicConstraint], List[str]]] = []
        for r, (cs, sq, _) in zip(raws, items):
            data = _extract_json_object(r)
            new_sym = _safe_parse_symbolic_list(data.get("symbolic_constraints", []))
            new_q = [str(x).strip() for x in data.get("semantic_queries", []) if str(x).strip()]
            out.append((new_sym or cs.symbolic, new_q or list(sq)))
        return out, usages

    def zero_shot_recommend(self, conversation: str, top_k: int = 50) -> List[str]:
        sys_p = ZERO_SHOT_SYSTEM_PROMPT.replace("{top_k}", str(top_k))
        usr_p = ZERO_SHOT_USER_PROMPT.replace("{conversation}", conversation[-2000:])
        raw = self.generate_text(sys_p, usr_p, max_new_tokens=768)
        data = _extract_json_object(raw)
        titles = data.get("titles", [])
        return [str(t).strip() for t in titles if str(t).strip()] if isinstance(titles, list) else []

    def zero_shot_recommend_batch(
        self,
        conversations: Sequence[str],
        top_k: int = 50,
    ) -> Tuple[List[List[str]], List[Dict[str, Any]]]:
        sys_p = ZERO_SHOT_SYSTEM_PROMPT.replace("{top_k}", str(top_k))
        prompts = [(sys_p, ZERO_SHOT_USER_PROMPT.replace("{conversation}", c[-2000:])) for c in conversations]
        raws, usages = self.generate_batch(prompts, max_new_tokens=768)
        parsed: List[List[str]] = []
        for r in raws:
            data = _extract_json_object(r)
            titles = data.get("titles", [])
            parsed.append([str(t).strip() for t in titles if str(t).strip()] if isinstance(titles, list) else [])
        return parsed, usages

    @staticmethod
    def _build_generative_refine_prompt(
        conversation: str,
        cf_hint_titles: Sequence[str],
        exemplars: Sequence[Tuple[str, str]] = (),
        active_constraints: Sequence[str] = (),
        gen_k: int = 50,
    ) -> Tuple[str, str]:
        ex_s = (
            "\n".join(f'- "{snip}" -> {title}' for snip, title in exemplars[:2])
            if exemplars
            else "None"
        )
        cf_s = ", ".join(cf_hint_titles[:15]) if cf_hint_titles else "None"
        cons_s = "; ".join(active_constraints) if active_constraints else "None"
        sys_p = GENERATIVE_REFINE_SYSTEM_PROMPT.replace("{gen_k}", str(gen_k))
        usr_p = (
            GENERATIVE_REFINE_USER_PROMPT.replace("{conversation}", conversation[-2000:])
            .replace("{constraints_block}", cons_s)
            .replace("{exemplars_block}", ex_s)
            .replace("{cf_hints}", cf_s)
            .replace("{gen_k}", str(gen_k))
        )
        return sys_p, usr_p

    @staticmethod
    def _parse_titles_raw(raw: str) -> List[str]:
        data = _extract_json_object(raw)
        titles = data.get("titles", [])
        if isinstance(titles, list):
            return [str(t).strip() for t in titles if str(t).strip()]
        return []

    def generative_refine(
        self,
        conversation: str,
        cf_hint_titles: Sequence[str],
        exemplars: Sequence[Tuple[str, str]] = (),
        active_constraints: Sequence[str] = (),
        gen_k: int = 50,
        temperature: Optional[float] = None,
        seed: Optional[int] = None,
    ) -> List[str]:
        sys_p, usr_p = self._build_generative_refine_prompt(
            conversation, cf_hint_titles, exemplars, active_constraints, gen_k=gen_k
        )
        max_toks = 1024 if gen_k > 20 else 384
        raw = self.generate_text(sys_p, usr_p, max_new_tokens=max_toks, temperature=temperature, seed=seed)
        return self._parse_titles_raw(raw)

    def generative_refine_batch(
        self,
        items: Sequence[Tuple[Any, ...]],
        temperature: Optional[float] = None,
        seed: Optional[int] = None,
    ) -> Tuple[List[List[str]], List[Dict[str, Any]]]:
        prompts = []
        max_gen_k = 15
        for item in items:
            conv, hints, exems, cons = item[0], item[1], item[2], item[3]
            gk = int(item[4]) if len(item) > 4 else 50
            max_gen_k = max(max_gen_k, gk)
            prompts.append(self._build_generative_refine_prompt(conv, hints, exems, cons, gen_k=gk))
        max_toks = 1024 if max_gen_k > 20 else 384
        raws, usages = self.generate_batch(prompts, max_new_tokens=max_toks, temperature=temperature, seed=seed)
        return [self._parse_titles_raw(r) for r in raws], usages


class RuleBasedFallbackBackend:
    """Zero-GPU deterministic extractor/backend for fast CPU unit tests & local retrieval pilots."""

    _MOVIE_YEAR_RE = re.compile(r"([A-Z][A-Za-z0-9':&\- ]{1,55}\(\d{4}\))")
    _DECADE_RE = re.compile(r"\b(19\d0|20\d0)s\b")
    _AFTER_YEAR_RE = re.compile(r"(?:after|since|from|post[- ]?|>=)\s*(19\d{2}|20\d{2})", re.IGNORECASE)
    _BEFORE_YEAR_RE = re.compile(r"(?:before|pre[- ]?|until|<=)\s*(19\d{2}|20\d{2})", re.IGNORECASE)
    _BETWEEN_YEAR_RE = re.compile(r"(?:between|from)\s*(19\d{2}|20\d{2})\s*(?:and|to|-)\s*(19\d{2}|20\d{2})", re.IGNORECASE)
    _RATING_RE = re.compile(r"(?:imdb|rating|rated)\s*(?:above|over|at least|>=|>)\s*(\d(?:\.\d)?)", re.IGNORECASE)

    def __init__(self, kg: KnowledgeGraphEngine) -> None:
        self.kg = kg
        self.usage = LLMUsageStats()
        self._genres = sorted(kg.by_genre.keys(), key=len, reverse=True)

    def profile_conversation(
        self,
        conversation: str,
        available_genres: Sequence[str],
        temperature: Optional[float] = None,
        seed: Optional[int] = None,
    ) -> ProfileOutput:
        text = conversation
        text_low = text.lower()

        # Extract mentioned movies with (YYYY)
        liked: List[str] = []
        seen_l: Set[str] = set()
        for m in self._MOVIE_YEAR_RE.findall(text):
            cleaned = m.strip()
            if cleaned not in seen_l and self.kg.resolve_title(cleaned):
                seen_l.add(cleaned)
                liked.append(cleaned)

        # Fallback: match capitalized spans against KG titles when no (YYYY) tags exist (INSPIRED)
        if not liked:
            for span in re.findall(r"[A-Z][A-Za-z0-9':\-]+(?:\s+[A-Z0-9][A-Za-z0-9':\-]+){0,4}", text):
                nt = normalize_title(span)
                if len(nt) >= 4 and nt in self.kg.by_canonical_title and span not in seen_l:
                    seen_l.add(span)
                    liked.append(span)

        # Extract genres (distinguishing explicit negations like "no horror", "not scary")
        pos_genres: List[str] = []
        neg_genres: List[str] = []
        for g in self._genres:
            if len(g) < 3:
                continue
            pat_neg = rf"\b(?:no|not|without|hate|dislike|avoid|exclude)\s+(?:any\s+)?{re.escape(g)}\b"
            pat_pos = rf"\b{re.escape(g)}\b"
            if re.search(pat_neg, text_low):
                neg_genres.append(g)
            elif re.search(pat_pos, text_low):
                pos_genres.append(g)

        sym: List[SymbolicConstraint] = []
        if pos_genres:
            sym.append(SymbolicConstraint(SymbolicField.GENRE, SymbolicOp.IN, tuple(pos_genres[:3]), PriorityTier.SOFT))
        if neg_genres:
            sym.append(SymbolicConstraint(SymbolicField.GENRE, SymbolicOp.NOT_IN, tuple(neg_genres), PriorityTier.CORE))

        m_bet = self._BETWEEN_YEAR_RE.search(text)
        if m_bet:
            sym.append(
                SymbolicConstraint(
                    SymbolicField.YEAR,
                    SymbolicOp.BETWEEN,
                    (int(m_bet.group(1)), int(m_bet.group(2))),
                    PriorityTier.SOFT,
                )
            )
        else:
            m_aft = self._AFTER_YEAR_RE.search(text)
            if m_aft:
                sym.append(SymbolicConstraint(SymbolicField.YEAR, SymbolicOp.GTE, int(m_aft.group(1)), PriorityTier.SOFT))
            m_bef = self._BEFORE_YEAR_RE.search(text)
            if m_bef:
                sym.append(SymbolicConstraint(SymbolicField.YEAR, SymbolicOp.LTE, int(m_bef.group(1)), PriorityTier.SOFT))
            m_dec = self._DECADE_RE.search(text_low)
            if m_dec and not m_aft and not m_bef:
                d = int(m_dec.group(1))
                sym.append(SymbolicConstraint(SymbolicField.YEAR, SymbolicOp.BETWEEN, (d, d + 9), PriorityTier.SOFT))

        m_rat = self._RATING_RE.search(text)
        if m_rat:
            sym.append(SymbolicConstraint(SymbolicField.IMDB_RATING, SymbolicOp.GTE, float(m_rat.group(1)), PriorityTier.SOFT))

        if any(kw in text_low for kw in ("for kids", "for children", "family friendly", "family-friendly", "pg or g")):
            sym.append(SymbolicConstraint(SymbolicField.MPAA, SymbolicOp.MAX_MPAA, "PG", PriorityTier.CORE))

        # Build concise seeker-focused semantic queries
        seeker_lines = [
            ln for ln in text.splitlines()
            if ln.lower().startswith(("initiator:", "seeker:", "user:"))
        ]
        summary = " ".join(seeker_lines[-4:]) if seeker_lines else text[-400:]
        queries = [summary]
        if pos_genres:
            queries.append(f"{' '.join(pos_genres)} movie")

        # Detect lifted genre exclusions in rule fallback ("actually X is fine/okay")
        lifted_rule: List[Tuple[SymbolicField, str]] = []
        for g in self._genres:
            if len(g) < 3:
                continue
            if re.search(rf"\b{re.escape(g)}\s+(?:is\s+)?(?:totally\s+)?(?:fine|okay|ok|welcome|good)\b", text_low):
                lifted_rule.append((SymbolicField.GENRE, g))

        return ProfileOutput(
            user_preferences=summary,
            liked_movies=liked[:5],
            semantic_queries=queries,
            constraints=ConstraintSet(symbolic=sym),
            lifted_exclusions=lifted_rule,
        )

    def rerank_shortlist(
        self,
        conversation: str,
        user_preferences: str,
        candidates: Sequence[MovieNode],
        top_k: int = 30,
        temperature: Optional[float] = None,
        seed: Optional[int] = None,
        candidate_signals: Optional[Dict[str, str]] = None,
        exemplars: Sequence[Tuple[str, str]] = (),
    ) -> List[str]:
        return [m.movie_id for m in candidates[:top_k]]

    def critic_filter(
        self,
        user_preferences: str,
        constraints: Sequence[str],
        candidates: Sequence[MovieNode],
    ) -> Set[str]:
        return {m.movie_id for m in candidates}

    def llm_relax_constraints(
        self,
        constraints: ConstraintSet,
        semantic_queries: Sequence[str],
        critic_reasoning: str,
    ) -> Tuple[List[SymbolicConstraint], List[str]]:
        # Drop last non-core constraint as simple fallback
        kept = list(constraints.symbolic)
        for i in range(len(kept) - 1, -1, -1):
            if kept[i].priority != PriorityTier.CORE:
                kept[i] = SymbolicConstraint(kept[i].field, SymbolicOp.DROP, None, kept[i].priority)
                break
        return kept, list(semantic_queries)

    def zero_shot_recommend(self, conversation: str, top_k: int = 50) -> List[str]:
        return []

    def generative_refine(
        self,
        conversation: str,
        cf_hint_titles: Sequence[str],
        exemplars: Sequence[Tuple[str, str]] = (),
        active_constraints: Sequence[str] = (),
        gen_k: int = 50,
        temperature: Optional[float] = None,
        seed: Optional[int] = None,
    ) -> List[str]:
        return []

    def generative_refine_batch(
        self,
        items: Sequence[Tuple[Any, ...]],
        temperature: Optional[float] = None,
        seed: Optional[int] = None,
    ) -> Tuple[List[List[str]], List[Dict[str, Any]]]:
        return [[] for _ in items], [self._zero_usage() for _ in items]

    @staticmethod
    def _zero_usage() -> Dict[str, Any]:
        return {"llm_calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "llm_latency_ms": 0.0}

    def profile_conversation_batch(
        self,
        conversations: Sequence[str],
        available_genres: Sequence[str],
        temperature: Optional[float] = None,
        seed: Optional[int] = None,
    ) -> Tuple[List[ProfileOutput], List[Dict[str, Any]]]:
        return (
            [self.profile_conversation(c, available_genres, temperature, seed) for c in conversations],
            [self._zero_usage() for _ in conversations],
        )

    def rerank_shortlist_batch(
        self,
        items: Sequence[Tuple[Any, ...]],
        temperature: Optional[float] = None,
        seed: Optional[int] = None,
    ) -> Tuple[List[List[str]], List[Dict[str, Any]]]:
        return (
            [self.rerank_shortlist(it[0], it[1], it[2], it[3], temperature, seed) for it in items],
            [self._zero_usage() for _ in items],
        )

    def critic_filter_batch(
        self,
        items: Sequence[Tuple[str, Sequence[str], Sequence[MovieNode]]],
    ) -> Tuple[List[Set[str]], List[Dict[str, Any]]]:
        return (
            [self.critic_filter(pref, cons, cands) for pref, cons, cands in items],
            [self._zero_usage() for _ in items],
        )

    def llm_relax_constraints_batch(
        self,
        items: Sequence[Tuple[ConstraintSet, Sequence[str], str]],
    ) -> Tuple[List[Tuple[List[SymbolicConstraint], List[str]]], List[Dict[str, Any]]]:
        return (
            [self.llm_relax_constraints(cs, sq, reason) for cs, sq, reason in items],
            [self._zero_usage() for _ in items],
        )

    def zero_shot_recommend_batch(
        self,
        conversations: Sequence[str],
        top_k: int = 50,
    ) -> Tuple[List[List[str]], List[Dict[str, Any]]]:
        return (
            [self.zero_shot_recommend(c, top_k=top_k) for c in conversations],
            [self._zero_usage() for _ in conversations],
        )
