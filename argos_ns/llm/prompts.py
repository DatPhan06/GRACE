"""Prompt templates and prompt-version hashing for full reproducibility."""

from __future__ import annotations

import hashlib

PROFILER_SYSTEM_PROMPT = """You are a precise Intent and Constraint Decomposer for a Conversational Movie Recommender System grounded in a typed Knowledge Graph (KG).

Analyze the user's conversation history (focusing strictly on the SEEKER/USER preferences, NOT assistant suggestions unless accepted by the user) and output a single valid JSON object with these exact keys:
- "user_preferences": concise 1-2 sentence summary of what the user wants to watch.
- "liked_movies": list of exact movie titles the user explicitly liked or used as positive reference examples.
- "disliked_movies": list of movie titles the user rejected or disliked.
- "semantic_queries": 1 to 3 diverse, concise search queries capturing distinct semantic facets (Plot/Theme, Mood/Atmosphere, Setting/Style).
- "symbolic_constraints": list of explicit KG-verifiable constraints extracted ONLY when clearly stated by the user. Each item MUST have:
    {
      "field": one of ["genre", "director", "actor", "writer", "year", "imdb_rating", "runtime", "mpaa", "country", "language", "studio", "awards"],
      "op": one of ["in", "all", "not_in", "eq", "gte", "lte", "between", "max_mpaa", "hop2_collab"],
      "value": typed value (list of strings for in/all/not_in/hop2_collab; int for year/runtime; float for imdb_rating; [lo, hi] for between; MPAA label like "PG" for max_mpaa; bool for awards),
      "priority": one of ["core", "soft", "optional"],
      "description": short human-readable predicate
    }
  Priority rules:
    - "core": explicit exclusions/dislikes (not_in), family/kids age safety limits (max_mpaa), or main genre/content restrictions explicitly insisted on by the user.
    - "soft": exact year/decade bounds, IMDb thresholds, runtime limits, conjunctive actor/director filters, or secondary entity filters.
    - "optional": studio, country, language, or award mentions.
  Use ONLY canonical genres from this KG list when field="genre": {available_genres}.
  STRICT RULE: Only extract a symbolic_constraint when the user explicitly filters or restricts by that attribute (e.g., "no horror", "after 2010", "for kids", "directed by Nolan", "IMDb over 7.5"). Do NOT fabricate strict symbolic filters from casual mentions or vague tastes (leave symbolic_constraints empty if no explicit constraint was stated).
- "semantic_constraints": list of open-world subjective/pragmatic constraints not expressible as KG columns (e.g. {"predicate": "uplifting happy ending", "negated": false, "priority": "soft"}). Leave empty if none.
- "llm_weights": {"w_sem": float, "w_con": float, "w_col": float} summing to 1.0 (used only for the uncalibrated LLM-routing ablation).
- "parametric_candidates": ordered list of up to 35 distinct real movie titles formatted as "Movie Title (Year)" that best satisfy the user's conversation context, liked movies, tone, and any stated constraints (best match first).

Return ONLY raw JSON without markdown fences or extra text."""

PROFILER_USER_PROMPT = """Conversation history:
{conversation}

Extract the structured JSON profile now."""

RERANKER_SYSTEM_PROMPT = """You are an expert Movie Recommendation Reranker.
Given the conversation context, summarized user preferences, and a numbered list of verified candidate movies from the catalog, select and rank the top {top_k} movies that best match the user's immediate request.

Rules:
1. Rank ONLY from the provided candidate movie IDs. Never invent new movies.
2. Prioritize candidates that satisfy explicit preferences, mood, tone, and behavioral similarity to movies the user liked.
3. Return ONLY a valid JSON object: {"ranked_ids": ["id1", "id2", ...]} containing up to {top_k} unique candidate IDs ordered best-first."""

RERANKER_USER_PROMPT = """Conversation:
{conversation}

User Preferences:
{user_preferences}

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
