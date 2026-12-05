"""Ultra-fast in-memory Typed Knowledge Graph Engine with sub-millisecond COUNT oracle.

Supports both ReDial (6,310 movies + raw title rescue) and INSPIRED (16,684 movies +
optional long_plot enrichment) without requiring an external Neo4j daemon.
"""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple

from argos_ns.kg.schema import (
    MovieNode,
    normalize_genre,
    normalize_text,
    normalize_title,
    parse_float,
    parse_int,
    parse_mpaa,
    parse_year,
    split_csv_entities,
    strip_leading_article,
)


class KnowledgeGraphEngine:
    """In-memory typed knowledge graph with inverted indexes, 2-hop creator graph,
    and deterministic predicate evaluation for neuro-symbolic verification and
    exact minimum-cost constraint relaxation.
    """

    def __init__(self, dataset_name: str, movies: Sequence[MovieNode]) -> None:
        self.dataset_name = dataset_name
        self.movies: Dict[str, MovieNode] = {}
        self.all_ids: FrozenSet[str] = frozenset()

        # Inverted indexes: entity_key -> frozenset[movie_id]
        self.by_genre: Dict[str, FrozenSet[str]] = {}
        self.by_director: Dict[str, FrozenSet[str]] = {}
        self.by_actor: Dict[str, FrozenSet[str]] = {}
        self.by_writer: Dict[str, FrozenSet[str]] = {}
        self.by_country: Dict[str, FrozenSet[str]] = {}
        self.by_language: Dict[str, FrozenSet[str]] = {}
        self.by_studio: Dict[str, FrozenSet[str]] = {}
        self.by_rated: Dict[str, FrozenSet[str]] = {}
        self.by_mpaa_level: Dict[int, FrozenSet[str]] = {}

        # Title lookup maps
        self.by_canonical_title: Dict[str, List[str]] = defaultdict(list)
        self.by_stripped_title: Dict[str, List[str]] = defaultdict(list)

        # Graph statistics derived purely from the KG (zero hand-tuned priors)
        self.min_year: int = 1900
        self.max_year: int = 2025
        self.min_rating: float = 0.0
        self.max_rating: float = 10.0
        self.min_runtime: int = 30
        self.max_runtime: int = 300
        self.genre_similarity: Dict[str, Dict[str, float]] = {}
        self.entity_idf: Dict[Tuple[str, str], float] = {}

        # Sorted arrays for O(log N) numeric range queries (year, imdb_rating, runtime)
        self._sorted_year_vals: List[int] = []
        self._sorted_year_ids: List[str] = []
        self._sorted_rating_vals: List[float] = []
        self._sorted_rating_ids: List[str] = []
        self._sorted_runtime_vals: List[int] = []
        self._sorted_runtime_ids: List[str] = []

        self._build_indexes(movies)

    def _build_indexes(self, movies: Sequence[MovieNode]) -> None:
        g_map: Dict[str, Set[str]] = defaultdict(set)
        d_map: Dict[str, Set[str]] = defaultdict(set)
        a_map: Dict[str, Set[str]] = defaultdict(set)
        w_map: Dict[str, Set[str]] = defaultdict(set)
        c_map: Dict[str, Set[str]] = defaultdict(set)
        l_map: Dict[str, Set[str]] = defaultdict(set)
        s_map: Dict[str, Set[str]] = defaultdict(set)
        r_map: Dict[str, Set[str]] = defaultdict(set)
        lvl_map: Dict[int, Set[str]] = defaultdict(set)

        years: List[int] = []
        ratings: List[float] = []
        runtimes: List[int] = []

        for node in movies:
            mid = node.movie_id
            self.movies[mid] = node
            if node.canonical_title:
                self.by_canonical_title[node.canonical_title].append(mid)
            if node.article_stripped_title:
                self.by_stripped_title[node.article_stripped_title].append(mid)

            for g in node.genres:
                g_map[g].add(mid)
            for d in node.directors:
                d_map[d].add(mid)
            for a in node.actors:
                a_map[a].add(mid)
            for w in node.writers:
                w_map[w].add(mid)
            for c in node.countries:
                c_map[c].add(mid)
            for lang in node.languages:
                l_map[lang].add(mid)
            for st in node.studios:
                s_map[st].add(mid)
            if node.rated:
                r_map[node.rated].add(mid)
            if node.mpaa_level is not None:
                lvl_map[node.mpaa_level].add(mid)

            if node.year is not None:
                years.append(node.year)
            if node.imdb_rating is not None:
                ratings.append(node.imdb_rating)
            if node.runtime is not None and 20 <= node.runtime <= 600:
                runtimes.append(node.runtime)

        self.all_ids = frozenset(self.movies.keys())
        self.by_genre = {k: frozenset(v) for k, v in g_map.items()}
        self.by_director = {k: frozenset(v) for k, v in d_map.items()}
        self.by_actor = {k: frozenset(v) for k, v in a_map.items()}
        self.by_writer = {k: frozenset(v) for k, v in w_map.items()}
        self.by_country = {k: frozenset(v) for k, v in c_map.items()}
        self.by_language = {k: frozenset(v) for k, v in l_map.items()}
        self.by_studio = {k: frozenset(v) for k, v in s_map.items()}
        self.by_rated = {k: frozenset(v) for k, v in r_map.items()}
        self.by_mpaa_level = {k: frozenset(v) for k, v in lvl_map.items()}

        if years:
            self.min_year, self.max_year = min(years), max(years)
        if ratings:
            self.min_rating, self.max_rating = min(ratings), max(ratings)
        if runtimes:
            self.min_runtime, self.max_runtime = min(runtimes), max(runtimes)

        # Build sorted arrays for O(log N) binary-search range predicates
        y_pairs = sorted((n.year, mid) for mid, n in self.movies.items() if n.year is not None)
        self._sorted_year_vals = [v for v, _ in y_pairs]
        self._sorted_year_ids = [mid for _, mid in y_pairs]

        r_pairs = sorted((n.imdb_rating, mid) for mid, n in self.movies.items() if n.imdb_rating is not None)
        self._sorted_rating_vals = [v for v, _ in r_pairs]
        self._sorted_rating_ids = [mid for _, mid in r_pairs]

        rt_pairs = sorted((n.runtime, mid) for mid, n in self.movies.items() if n.runtime is not None)
        self._sorted_runtime_vals = [v for v, _ in rt_pairs]
        self._sorted_runtime_ids = [mid for _, mid in rt_pairs]

        # Data-driven Jaccard co-occurrence similarity between genres on this KG
        genres = sorted(self.by_genre.keys())
        for g1 in genres:
            s1 = self.by_genre[g1]
            sim_row: Dict[str, float] = {}
            for g2 in genres:
                if g1 == g2:
                    sim_row[g2] = 1.0
                    continue
                s2 = self.by_genre[g2]
                union_sz = len(s1 | s2)
                sim_row[g2] = (len(s1 & s2) / union_sz) if union_sz > 0 else 0.0
            self.genre_similarity[g1] = sim_row

        # IDF weights for creator nodes (directors, actors, writers)
        n_movies = max(len(self.movies), 1)
        for etype, index in (
            ("director", self.by_director),
            ("actor", self.by_actor),
            ("writer", self.by_writer),
        ):
            for name, mids in index.items():
                self.entity_idf[(etype, name)] = math.log((n_movies + 1.0) / (len(mids) + 1.0)) + 1.0

    # ------------------------------------------------------------------
    # Dataset Loaders
    # ------------------------------------------------------------------

    @classmethod
    def from_redial(cls, repo_root: Path | str) -> "KnowledgeGraphEngine":
        """Load the ReDial KG (movie_fix_year.json + raw title rescue)."""
        root = Path(repo_root)
        movie_jsonl = root / "dataset/REDIAL/processed/movie_data/movie_fix_year.json"
        raw_csv = root / "dataset/REDIAL/raw/movie_data/movies_with_mentions.csv"

        raw_titles: Dict[str, str] = {}
        if raw_csv.exists():
            with open(raw_csv, encoding="utf-8", errors="replace") as f:
                for row in csv.DictReader(f):
                    raw_titles[str(row["movieId"]).strip()] = str(row["movieName"]).strip()

        nodes: List[MovieNode] = []
        seen_ids: Set[str] = set()
        with open(movie_jsonl, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                mid = str(rec.get("movieId") or rec.get("row") or len(nodes))
                if mid in seen_ids:
                    continue
                seen_ids.add(mid)
                title = rec.get("title") or raw_titles.get(mid, "")
                if not title or normalize_text(title) == "":
                    continue
                nodes.append(cls._record_to_node(mid, title, rec))

        # Add any remaining movies from raw_csv not present in movie_fix_year.json
        for mid, raw_name in raw_titles.items():
            if mid not in seen_ids and raw_name:
                seen_ids.add(mid)
                nodes.append(cls._record_to_node(mid, raw_name, {"title": raw_name}))

        return cls(dataset_name="redial", movies=nodes)

    @classmethod
    def from_inspired(
        cls,
        repo_root: Path | str,
        enrich_long_plot: bool = True,
    ) -> "KnowledgeGraphEngine":
        """Load the INSPIRED KG (16,684 movies, optionally enriched with long_plot)."""
        root = Path(repo_root)
        movie_jsonl = root / "dataset/INSPIRED/processed/movie_data/movie_database_no_missing.json"
        raw_tsv = root / "dataset/INSPIRED/raw/movie_data/movie_database.tsv"

        long_plots: Dict[Tuple[str, Optional[int]], str] = {}
        if enrich_long_plot and raw_tsv.exists():
            with open(raw_tsv, encoding="utf-8", errors="replace") as f:
                reader = csv.DictReader(f, delimiter="\t")
                for row in reader:
                    t_norm = normalize_title(row.get("title"))
                    yr = parse_year(row.get("year"))
                    lp = (row.get("long_plot") or "").strip()
                    if t_norm and lp and lp.upper() != "N/A":
                        long_plots[(t_norm, yr)] = lp

        nodes: List[MovieNode] = []
        seen_ids: Set[str] = set()
        with open(movie_jsonl, encoding="utf-8") as f:
            for idx, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                mid = str(rec.get("movieId") or rec.get("imdb_id") or idx)
                if mid in seen_ids:
                    mid = f"{mid}_{idx}"
                seen_ids.add(mid)
                title = rec.get("title", "")
                if not title or normalize_text(title) == "":
                    continue
                if enrich_long_plot:
                    t_norm = normalize_title(title)
                    yr = parse_year(rec.get("year"), title)
                    lp = long_plots.get((t_norm, yr))
                    cur_plot = rec.get("plot") or ""
                    if lp and len(lp) > len(cur_plot):
                        rec = dict(rec)
                        rec["plot"] = lp
                nodes.append(cls._record_to_node(mid, title, rec))

        return cls(dataset_name="inspired", movies=nodes)

    @staticmethod
    def _record_to_node(mid: str, title: str, rec: Dict[str, object]) -> MovieNode:
        clean_title = str(title).strip()
        canon = normalize_title(clean_title)
        stripped = strip_leading_article(canon)
        year = parse_year(rec.get("year"), clean_title)  # type: ignore[arg-type]
        imdb_rating = parse_float(rec.get("imdb_rating"))  # type: ignore[arg-type]
        imdb_votes = parse_int(rec.get("imdb_votes")) or 0  # type: ignore[arg-type]
        runtime = parse_int(rec.get("runtime"))  # type: ignore[arg-type]
        rated, mpaa_level = parse_mpaa(rec.get("rated"))  # type: ignore[arg-type]

        raw_genres = split_csv_entities(rec.get("genre"))  # type: ignore[arg-type]
        norm_genres_list: List[str] = []
        seen_g: Set[str] = set()
        for g in raw_genres:
            for cg in normalize_genre(g):
                if cg not in seen_g:
                    seen_g.add(cg)
                    norm_genres_list.append(cg)

        directors = split_csv_entities(rec.get("director"))  # type: ignore[arg-type]
        actors = split_csv_entities(rec.get("actors"))  # type: ignore[arg-type]
        writers = split_csv_entities(rec.get("writer"))  # type: ignore[arg-type]
        countries = split_csv_entities(rec.get("country"))  # type: ignore[arg-type]
        languages = split_csv_entities(rec.get("language"))  # type: ignore[arg-type]
        studios = split_csv_entities(rec.get("production"))  # type: ignore[arg-type]

        awards_raw = str(rec.get("awards") or "").strip()
        awards_clean = "" if awards_raw.upper() in {"N/A", "NONE", ""} else awards_raw
        has_awards = bool(
            awards_clean
            and any(kw in awards_clean.lower() for kw in ("win", "won", "nomination", "oscar", "golden globe", "bafta"))
        )

        plot_raw = str(rec.get("plot") or "").strip()
        plot_clean = "" if plot_raw.upper() in {"N/A", "NONE"} else plot_raw

        return MovieNode(
            movie_id=mid,
            title=clean_title,
            canonical_title=canon,
            article_stripped_title=stripped,
            year=year,
            imdb_rating=imdb_rating,
            imdb_votes=imdb_votes,
            runtime=runtime,
            rated=rated,
            mpaa_level=mpaa_level,
            genres=tuple(norm_genres_list),
            directors=directors,
            actors=actors,
            writers=writers,
            countries=countries,
            languages=languages,
            studios=studios,
            awards=awards_clean,
            has_awards=has_awards,
            plot=plot_clean,
        )

    # ------------------------------------------------------------------
    # Entity Linking & Lookup Helpers
    # ------------------------------------------------------------------

    def resolve_title(self, query_title: str) -> List[str]:
        """Resolve a movie title mention to KG movie_ids (exact -> article-stripped)."""
        norm = normalize_title(query_title)
        if not norm:
            return []
        if norm in self.by_canonical_title:
            return list(self.by_canonical_title[norm])
        stripped = strip_leading_article(norm)
        if stripped in self.by_stripped_title:
            return list(self.by_stripped_title[stripped])
        return []

    def match_entity_index(
        self,
        index: Dict[str, FrozenSet[str]],
        value: str,
        allow_substring: bool = True,
    ) -> FrozenSet[str]:
        """Lookup movies matching an entity value (exact match, then safe token-substring)."""
        key = normalize_text(value)
        if not key:
            return frozenset()
        if key in index:
            return index[key]
        if not allow_substring or len(key) < 3:
            return frozenset()
        matched: Set[str] = set()
        for idx_key, mids in index.items():
            if key in idx_key or idx_key in key:
                matched.update(mids)
        return frozenset(matched)

    def nearest_genres(self, genre: str, top_k: int = 3, min_sim: float = 0.05) -> List[Tuple[str, float]]:
        """Return top-k nearest neighbor genres by KG Jaccard co-occurrence similarity."""
        g = normalize_text(genre)
        if g not in self.genre_similarity:
            return []
        neighbors = [
            (other, sim)
            for other, sim in self.genre_similarity[g].items()
            if other != g and sim >= min_sim
        ]
        neighbors.sort(key=lambda x: (-x[1], x[0]))
        return neighbors[:top_k]

    # ------------------------------------------------------------------
    # Multi-Hop Knowledge Graph Queries
    # ------------------------------------------------------------------

    def movies_by_collaborators_of(
        self,
        seed_entity: str,
        entity_role: str = "director",
    ) -> FrozenSet[str]:
        """2-hop KG traversal (reflexive / monotonic closure):
        e.g., (:Director {name})-[:DIRECTED]->(:Film)<-[:ACTED_IN]-(:Actor)-[:ACTED_IN]->(:Film2)
        Unions seed_films so that M_G(entity) subseteq M_G(HOP2_COLLAB(entity)) holds
        unconditionally even for films missing actor/director metadata (Definition 1(3)).
        """
        seed_key = normalize_text(seed_entity)
        if entity_role == "director":
            seed_films = self.match_entity_index(self.by_director, seed_key)
            collab_actors: Set[str] = set()
            for mid in seed_films:
                collab_actors.update(self.movies[mid].actors)
            out: Set[str] = set(seed_films)
            for actor in collab_actors:
                out.update(self.by_actor.get(actor, ()))
            return frozenset(out)

        if entity_role == "actor":
            seed_films = self.match_entity_index(self.by_actor, seed_key)
            collab_directors: Set[str] = set()
            collab_actors: Set[str] = set()
            for mid in seed_films:
                collab_directors.update(self.movies[mid].directors)
                collab_actors.update(self.movies[mid].actors)
            collab_actors.discard(seed_key)
            out = set(seed_films)
            for d in collab_directors:
                out.update(self.by_director.get(d, ()))
            for a in collab_actors:
                out.update(self.by_actor.get(a, ()))
            return frozenset(out)

        return frozenset()

    def expand_from_seed_movies(
        self,
        seed_titles_or_ids: Sequence[str],
        top_k: int = 100,
        exclude_seeds: bool = True,
    ) -> List[Tuple[str, float]]:
        """IDF-weighted 2-hop creator-graph collaborative expansion from liked movies."""
        seed_ids: Set[str] = set()
        for item in seed_titles_or_ids:
            if item in self.movies:
                seed_ids.add(item)
            else:
                seed_ids.update(self.resolve_title(item))

        if not seed_ids:
            return []

        scores: Dict[str, float] = defaultdict(float)
        role_weights = {"director": 2.0, "actor": 1.0, "writer": 1.2}

        for sid in seed_ids:
            node = self.movies[sid]
            for d in node.directors:
                w = role_weights["director"] * self.entity_idf.get(("director", d), 1.0)
                for mid in self.by_director.get(d, ()):
                    scores[mid] += w
            for a in node.actors[:5]:
                w = role_weights["actor"] * self.entity_idf.get(("actor", a), 1.0)
                for mid in self.by_actor.get(a, ()):
                    scores[mid] += w
            for wr in node.writers[:3]:
                w = role_weights["writer"] * self.entity_idf.get(("writer", wr), 1.0)
                for mid in self.by_writer.get(wr, ()):
                    scores[mid] += w

        if exclude_seeds:
            for sid in seed_ids:
                scores.pop(sid, None)

        ranked = sorted(
            scores.items(),
            key=lambda kv: (
                -kv[1],
                -(self.movies[kv[0]].imdb_rating or 0.0),
                -self.movies[kv[0]].imdb_votes,
            ),
        )
        return ranked[:top_k]

    def numeric_range_ids(
        self,
        field_name: str,
        lo: Optional[float] = None,
        hi: Optional[float] = None,
    ) -> FrozenSet[str]:
        """O(log N + K) range query over sorted numeric KG attributes."""
        import bisect

        if field_name == "year":
            vals, ids = self._sorted_year_vals, self._sorted_year_ids
        elif field_name == "imdb_rating":
            vals, ids = self._sorted_rating_vals, self._sorted_rating_ids
        elif field_name == "runtime":
            vals, ids = self._sorted_runtime_vals, self._sorted_runtime_ids
        else:
            return frozenset()

        left = bisect.bisect_left(vals, lo) if lo is not None else 0
        right = bisect.bisect_right(vals, hi) if hi is not None else len(vals)
        return frozenset(ids[left:right])

    def summary_stats(self) -> Dict[str, object]:
        return {
            "dataset": self.dataset_name,
            "num_movies": len(self.movies),
            "num_genres": len(self.by_genre),
            "num_directors": len(self.by_director),
            "num_actors": len(self.by_actor),
            "num_studios": len(self.by_studio),
            "year_range": (self.min_year, self.max_year),
            "rating_range": (self.min_rating, self.max_rating),
        }
