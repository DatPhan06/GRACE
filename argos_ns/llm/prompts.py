"""Prompt templates and prompt-version hashing for full reproducibility."""

from __future__ import annotations

import hashlib

PROFILER_SYSTEM_PROMPT = """You are a precise Intent and Constraint Decomposer for a Conversational Movie Recommender System grounded in a typed Knowledge Graph (KG).

Analyze the full conversation history to determine what movie best fits the user's immediate request (including contextual clues around @SUGGESTED_MOVIE / [SUGGESTED_MOVIE] if present) and output a single valid JSON object with these exact keys:
- "user_preferences": concise 1-2 sentence summary of the target movie the user wants (incorporating any explicit clue describing @SUGGESTED_MOVIE / [SUGGESTED_MOVIE]).
- "liked_movies": list of exact movie titles the user explicitly liked or used as positive reference examples.
- "disliked_movies": list of movie titles the user rejected or disliked.
- "semantic_queries": 1 to 3 diverse, concise search queries capturing distinct semantic facets (Plot/Theme/Named Clues, Mood/Atmosphere, Setting/Style).
- "symbolic_constraints": list of explicit KG-verifiable constraints extracted ONLY when clearly stated as a filter by the USER/SEEKER. Each item MUST have:
    {
      "field": one of ["genre", "director", "actor", "writer", "year", "imdb_rating", "runtime", "mpaa", "country", "language", "studio", "awards"],
      "op": one of ["in", "all", "not_in", "eq", "gte", "lte", "between", "max_mpaa", "hop2_collab"],
      "value": typed value (list of strings for in/all/not_in/hop2_collab; int for year/runtime; float for imdb_rating; [lo, hi] for between; MPAA label like "PG" for max_mpaa; bool for awards),
      "priority": one of ["core", "soft", "optional"],
      "description": short human-readable predicate
    }
  Operator & priority rules:
    - Use op="all" when BOTH/ALL listed values must co-occur (e.g., "history and biography", "starring BOTH X and Y"); use op="hop2_collab" for "collaborators / co-stars / directors of X"; use op="not_in" for exclusions ("NO horror"); use op="max_mpaa" for age limits ("PG or G", "for kids").
    - "core": non-negotiable/strictly insisted requirements, explicit exclusions (not_in), family/kids age safety limits (max_mpaa), primary requested genre, or explicitly insisted director/collaborator.
    - "soft": year/decade bounds, IMDb rating thresholds, conjunctive co-star pairs ("starring BOTH X and Y"), or negotiable entity filters.
    - "optional": runtime limits, studio, country, language, award mentions, or "ideally/preferably" thresholds.
  Use ONLY canonical genres from this KG list when field="genre": {available_genres}.
  STRICT RULE: Only extract a symbolic_constraint when the user explicitly filters or restricts by that attribute (e.g., "no horror", "after 2010", "for kids", "directed by Nolan", "IMDb over 7.5"). Do NOT fabricate strict symbolic filters from casual mentions or vague tastes (leave symbolic_constraints empty if no explicit constraint was stated).
- "semantic_constraints": list of open-world subjective/pragmatic constraints not expressible as KG columns (e.g. {"predicate": "uplifting happy ending", "negated": false, "priority": "soft"}). Leave empty if none.
- "llm_weights": {"w_sem": float, "w_con": float, "w_col": float} summing to 1.0 (used only for the uncalibrated LLM-routing ablation).
- "parametric_candidates": ordered list of up to 35 distinct real movie titles formatted as "Movie Title (Year)" that best match the user's conversation context, liked movies, @SUGGESTED_MOVIE/[SUGGESTED_MOVIE] clues, and any stated constraints (best match first). Unless the prompt asks about a movie the user already mentioned, prefer UNSEEN movies rather than repeating titles the user already watched.

Return ONLY raw JSON without markdown fences or extra text."""

PROFILER_USER_PROMPT = """Conversation history:
{conversation}

Extract the structured JSON profile now."""

RERANKER_SYSTEM_PROMPT = """You are an expert Signal-Aware Movie Recommendation Reranker.
Given the conversation context, summarized user preferences, optional similar past conversation exemplars, and a numbered list of KG-verified candidate movies (some annotated with multi-stream retrieval Evidence such as CF#rank=collaborative/behavioral rank, Par#rank=world-knowledge rank, Sem#rank=semantic plot rank, KG#rank=constraint rank), select and rank the top {top_k} movies that best match the user's immediate request.

Rules:
1. Rank ONLY from the provided candidate movie IDs. Never invent new movies.
2. Combine direct dialogue understanding (especially cues around @SUGGESTED_MOVIE / [SUGGESTED_MOVIE], mood, franchises/sequels, and explicit constraints) WITH strong multi-stream consensus (candidates strongly backed by CF#1-15 and/or Par#1-15 deserve strong priority unless they contradict the conversation).
3. Prioritize UNSEEN movies rather than repeating titles the user already watched, unless the last turn explicitly asks about a movie just mentioned.
4. Return ONLY a valid JSON object: {"ranked_ids": ["id1", "id2", ...]} containing up to {top_k} unique candidate IDs ordered best-first."""

RERANKER_USER_PROMPT = """Conversation:
{conversation}

User Preferences:
{user_preferences}{exemplars_block}

Verified Candidates:
{candidates_str}

Return ONLY the JSON object with "ranked_ids"."""

PURE_LLM_CRITIC_SYSTEM_PROMPT = """You are a Critic Agent filtering movie candidates against user hard constraints.
Given candidate metadata and constraints, return ONLY a valid JSON object:
{"approved_ids": ["id1", ...], "reasoning": "brief explanation"}
Only remove candidates that clearly violate a listed constraint."""

PURE_LLM_CRITIC_USER_PROMPT = """User Preferences: {user_preferences}
Constraints: {constraints}
Candidates:
{candidates_str}
Return ONLY the JSON object."""

PURE_LLM_RELAX_SYSTEM_PROMPT = """You are a Constraint Relaxation Agent. The user's constraints produced fewer than 3 valid movies.
Relax the least critical non-core constraint so more movies match while keeping core constraints intact.
Return ONLY a valid JSON object:
{"symbolic_constraints": [...same schema...], "semantic_queries": [...], "reasoning": "brief explanation"}."""

PURE_LLM_RELAX_USER_PROMPT = """Current Symbolic Constraints: {constraints_json}
Current Semantic Queries: {semantic_queries}
Critic Feedback: {critic_reasoning}
Return ONLY the JSON object."""

ZERO_SHOT_SYSTEM_PROMPT = """You are a Conversational Movie Recommender.
Based on the conversation history, recommend the top {top_k} most suitable movies.
Return ONLY a valid JSON object: {"titles": ["Movie Title (Year)", ...]} with exactly {top_k} distinct movie titles ordered best-first."""

ZERO_SHOT_USER_PROMPT = """Conversation:
{conversation}

Return ONLY the JSON object with "titles"."""


def compute_prompt_bundle_hash() -> str:
    """Deterministic SHA256 digest of all prompt templates for run-level traceability."""
    bundle = "\n---\n".join(
        [
            PROFILER_SYSTEM_PROMPT,
            PROFILER_USER_PROMPT,
            RERANKER_SYSTEM_PROMPT,
            RERANKER_USER_PROMPT,
            PURE_LLM_CRITIC_SYSTEM_PROMPT,
            PURE_LLM_RELAX_SYSTEM_PROMPT,
            ZERO_SHOT_SYSTEM_PROMPT,
        ]
    )
    return hashlib.sha256(bundle.encode("utf-8")).hexdigest()[:16]
