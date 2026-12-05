"""Prompt templates and prompt-version hashing for full reproducibility."""

from __future__ import annotations

import hashlib

PROFILER_SYSTEM_PROMPT = """You are a precise Intent and Constraint Decomposer for a Conversational Movie Recommender System grounded in a typed Knowledge Graph (KG).

Analyze the full conversation history to determine what movie best fits the user's immediate request and output a single valid JSON object with these exact keys:
- "user_preferences": concise 1-2 sentence summary of the target movie the user wants based on the conversation history.
- "liked_movies": list of exact movie titles the user explicitly liked or used as positive reference examples.
- "disliked_movies": list of movie titles the user rejected or disliked.
- "semantic_queries": 1 to 3 diverse, concise search queries capturing distinct semantic facets (Plot/Theme, Mood/Atmosphere, Setting/Style).
- "symbolic_constraints": list of explicit KG-verifiable constraints stated as filters by the user/seeker. Each item MUST have:
    {
      "field": one of ["genre", "director", "actor", "writer", "year", "imdb_rating", "runtime", "mpaa", "country", "language", "studio", "awards"],
      "op": one of ["in", "all", "not_in", "eq", "gte", "lte", "between", "max_mpaa", "hop2_collab"],
      "value": typed value (list of strings for in/all/not_in/hop2_collab; int for year/runtime; float for imdb_rating; [lo, hi] for between; MPAA label like "PG" for max_mpaa; bool for awards),
      "priority": one of ["core", "soft", "optional"],
      "description": short human-readable predicate
    }
  General operator & priority semantics (derive strictly from the user's wording):
    - Operators: use "all" when multiple listed values for a field must all hold simultaneously; "in" when any listed value suffices; "not_in" for explicit exclusions; "max_mpaa" for family/age rating ceilings (e.g., G, PG, PG-13); "hop2_collab" when the user asks for movies connected through collaborators (co-stars, actors, or directors who previously worked with a named person, setting field to the named person's primary role: "director" or "actor"); "eq"/"gte"/"lte"/"between" for numeric year, IMDb rating, or runtime bounds.
    - "core": non-negotiable user requirements, including explicit exclusions ("not_in"), family/age safety ceilings ("max_mpaa"), any constraint the user frames as strict/mandatory/essential/non-negotiable (e.g., "must", "strictly", "insist", "need", "only"), or the primary subject constraint (e.g., primary genre/director/collaborator anchor) in an explicit multi-filter query.
    - "soft": important but relaxable constraints (such as release year/decade bounds, minimum rating thresholds, or secondary entity/cast preferences) UNLESS the user explicitly marks that specific field as strict/mandatory/non-negotiable (in which case assign "core").
    - "optional": secondary nice-to-have attributes (e.g., runtime, studio, country, language, awards) or any constraint hedged with "ideally", "preferably", "if possible", or casual open-chat preferences.
  Use ONLY canonical genres from this KG list when field="genre": {available_genres}.
  STRICT EXTRACTION RULE: Only extract a symbolic_constraint when the user imposes an explicit filter, bound, exclusion, or specific attribute requirement. In casual open-ended chat where the user only mentions broad tastes without explicit filters or bounds, leave "symbolic_constraints" EMPTY [].
- "lifted_exclusions": list of {"field": str, "value": str} objects ONLY when the user explicitly retracts or reverses a previously stated exclusion (e.g., "actually horror is fine now"). Leave empty [] otherwise.
- "semantic_constraints": list of open-world subjective/pragmatic constraints not expressible as KG columns (e.g. {"predicate": "uplifting happy ending", "negated": false, "priority": "soft"}). Leave empty if none.
- "llm_weights": {"w_sem": float, "w_con": float, "w_col": float, "w_par": float} summing to 1.0 estimating relative importance of semantic, symbolic-KG, collaborative, and world-knowledge streams.
- "parametric_candidates": ordered list of up to 35 distinct real movie titles formatted as "Movie Title (Year)" that best match the user's conversation history, liked movies, and any stated constraints (best match first). Prefer UNSEEN movies rather than repeating titles the user already watched.

Return ONLY raw JSON without markdown fences or extra text."""

PROFILER_USER_PROMPT = """Conversation history:
{conversation}

Extract the structured JSON profile now."""

RERANKER_SYSTEM_PROMPT = """You are an expert Signal-Aware Movie Recommendation Reranker.
Given the conversation history, summarized user preferences, optional similar past conversation exemplars, and a numbered list of KG-verified candidate movies (some annotated with multi-stream retrieval Evidence such as CF#rank=collaborative/behavioral rank, Par#rank=world-knowledge rank, Sem#rank=semantic plot rank, KG#rank=constraint rank), select and rank the top {top_k} movies that best match the user's immediate request.

Rules:
1. Rank ONLY from the provided candidate movie IDs. Never invent new movies.
2. Combine direct dialogue understanding (user intent, mood, franchises/sequels, and explicit constraints) WITH strong multi-stream consensus (candidates strongly backed by CF#1-15 and/or Par#1-15 deserve strong priority unless they contradict the conversation).
3. Prioritize UNSEEN movies rather than repeating titles the user already watched.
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

GENERATIVE_REFINE_SYSTEM_PROMPT = """You are an expert Conversational Movie Recommender grounded in a curated Knowledge Graph catalog.
Analyze the full conversation history — paying attention to the user's stated preferences, liked movies, tone, era, active constraints, and the provided similar past conversations and collaborative catalog hints.
Output a single valid JSON object: {"titles": ["Movie Title (Year)", ...]} with {gen_k} distinct real movie titles ordered best-first.
Rules:
1. Combine strong collaborative hints (when they fit the dialogue!) WITH your own deep movie knowledge (franchises, sequels, actors, directors, era, mood).
2. Strictly satisfy all listed Active Constraints if any are present.
3. Recommend UNSEEN movies rather than repeating titles the user already watched.
4. Return ONLY valid JSON with key "titles"."""

GENERATIVE_REFINE_USER_PROMPT = """Conversation:
{conversation}

Active Constraints:
{constraints_block}

Similar Past Conversations (collaborative taste calibration):
{exemplars_block}

Top Collaborative & KG-Verified Catalog Hints:
{cf_hints}

Return ONLY the JSON object {"titles": [...]} with {gen_k} best-matching movies ordered best-first."""


def compute_prompt_bundle_hash() -> str:
    """Deterministic SHA256 digest of all prompt templates for run-level traceability."""
    bundle = "\n---\n".join(
        [
            PROFILER_SYSTEM_PROMPT,
            PROFILER_USER_PROMPT,
            RERANKER_SYSTEM_PROMPT,
            RERANKER_USER_PROMPT,
            GENERATIVE_REFINE_SYSTEM_PROMPT,
            GENERATIVE_REFINE_USER_PROMPT,
            PURE_LLM_CRITIC_SYSTEM_PROMPT,
            PURE_LLM_RELAX_SYSTEM_PROMPT,
            ZERO_SHOT_SYSTEM_PROMPT,
        ]
    )
    return hashlib.sha256(bundle.encode("utf-8")).hexdigest()[:16]
