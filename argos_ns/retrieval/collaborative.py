"""Leakage-Free Dual Collaborative Retriever:
  (1) 2-Hop IDF-Weighted KG Creator Expansion (Director/Actor/Writer)
  (2) Train-Split Dialogue Co-Occurrence Collaborative Filtering (PPMI + Cosine)

Strictly fits item-item co-occurrence ONLY on training dialogues (never dev/test).
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

from argos_ns.kg.engine import KnowledgeGraphEngine
from argos_ns.kg.schema import normalize_title

_MOVIE_MENTION_YEAR_RE = re.compile(r"([A-Z][A-Za-z0-9':&\- ]{1,60}\(\d{4}\))")


class CollaborativeRetriever:
    """Combines KG 2-hop creator traversal with train-split dialogue co-occurrence CF."""

    def __init__(
        self,
        kg: KnowledgeGraphEngine,
        kg_weight: float = 0.45,
        cf_weight: float = 0.55,
    ) -> None:
        self.kg = kg
        self.kg_weight = kg_weight
        self.cf_weight = cf_weight

        # Train-only item-item co-occurrence graph: seed_id -> [(neighbor_id, ppmi_cosine)]
        self._cf_neighbors: Dict[str, List[Tuple[str, float]]] = {}
        self._train_item_freq: Counter[str] = Counter()
        self._num_train_dialogs: int = 0

    def fit_from_train_dialogs(
        self,
        train_json_path: Path | str,
        top_neighbors_per_item: int = 80,
    ) -> Dict[str, int]:
        """Build zero-leakage item-item co-occurrence matrix strictly from training split."""
        path = Path(train_json_path)
        if not path.exists():
            return {"train_dialogs": 0, "indexed_items": 0}

        with open(path, encoding="utf-8") as f:
            records = json.load(f)

        cooc: Dict[str, Counter[str]] = defaultdict(Counter)
        item_freq: Counter[str] = Counter()
        total_pairs = 0

        # Precompute normalized title set for fast matching in INSPIRED (where years aren't always inline)
        known_titles = list(self.kg.by_canonical_title.keys())
        known_titles_set = set(known_titles)

        for rec in records:
            dialog_turns = rec.get("dialog", [])
            raw_target = rec.get("target", "")
            targets = [raw_target] if isinstance(raw_target, str) else list(raw_target)

            mentioned_ids: Set[str] = set()
            # 1. Extract target movie IDs
            for t in targets:
                mentioned_ids.update(self.kg.resolve_title(str(t))[:1])

            # 2. Extract explicitly mentioned movies with years (ReDial style)
            full_text = " ".join(dialog_turns)
            for match in _MOVIE_MENTION_YEAR_RE.findall(full_text):
                ids = self.kg.resolve_title(match)
                if ids:
                    mentioned_ids.add(ids[0])

            # 3. Also check explicit liked_movies field if present
            for lm in rec.get("liked_movies", []):
                ids = self.kg.resolve_title(str(lm))
                if ids:
                    mentioned_ids.add(ids[0])

            # 4. Fallback for INSPIRED-style un-yeared title mentions via n-gram check on capitalized spans
            if len(mentioned_ids) < 2:
                for span in re.findall(r"[A-Z][A-Za-z0-9':\-]+(?:\s+[A-Z0-9][A-Za-z0-9':\-]+){0,4}", full_text):
                    nt = normalize_title(span)
                    if len(nt) >= 4 and nt in known_titles_set:
                        ids = self.kg.by_canonical_title[nt]
                        if ids:
                            mentioned_ids.add(ids[0])

            if len(mentioned_ids) < 2:
                continue

            self._num_train_dialogs += 1
            id_list = sorted(mentioned_ids)
            for mid in id_list:
                item_freq[mid] += 1
            for i in range(len(id_list)):
                a = id_list[i]
                for j in range(i + 1, len(id_list)):
                    b = id_list[j]
                    cooc[a][b] += 1
                    cooc[b][a] += 1
                    total_pairs += 1

        self._train_item_freq = item_freq
        denom_total = max(self._num_train_dialogs, 1)

        # Compute cosine-normalized Positive PMI similarity
        self._cf_neighbors.clear()
        for src, nbrs in cooc.items():
            f_src = item_freq[src]
            scored: List[Tuple[str, float]] = []
            for dst, c_ab in nbrs.items():
                f_dst = item_freq[dst]
                # Cosine-smoothed co-occurrence * dampened PPMI
                cos_sim = c_ab / math.sqrt(f_src * f_dst)
                pmi = max(0.0, math.log((c_ab * denom_total) / max(f_src * f_dst, 1e-9)))
                score = cos_sim * (1.0 + 0.25 * pmi)
                scored.append((dst, float(score)))
            scored.sort(key=lambda kv: -kv[1])
            self._cf_neighbors[src] = scored[:top_neighbors_per_item]

        return {
            "train_dialogs": self._num_train_dialogs,
            "indexed_items": len(self._cf_neighbors),
            "cooccurrence_pairs": total_pairs,
        }

    def retrieve(
        self,
        seed_movies: Sequence[str],
        top_k: int = 100,
        exclude_seeds: bool = True,
    ) -> List[Tuple[str, float]]:
        """Retrieve collaborative candidates fusing KG 2-hop creator graph + train CF."""
        seed_ids: List[str] = []
        seen_seed: Set[str] = set()
        for item in seed_movies:
            if item in self.kg.movies:
                cand_ids = [item]
            else:
                cand_ids = self.kg.resolve_title(item)[:1]
            for cid in cand_ids:
                if cid not in seen_seed:
                    seen_seed.add(cid)
                    seed_ids.append(cid)

        if not seed_ids:
            return []

        # Stream A: 2-hop KG Creator Graph Expansion
        kg_list = self.kg.expand_from_seed_movies(seed_ids, top_k=top_k, exclude_seeds=exclude_seeds)
        kg_max = max((sc for _, sc in kg_list), default=1.0) or 1.0

        # Stream B: Train-split Dialogue Co-Occurrence CF
        cf_scores: Dict[str, float] = defaultdict(float)
        for sid in seed_ids:
            for dst, sim in self._cf_neighbors.get(sid, ()):
                if exclude_seeds and dst in seen_seed:
                    continue
                cf_scores[dst] += sim
        cf_max = max(cf_scores.values(), default=1.0) or 1.0

        # Combine normalized KG and CF scores
        combined: Dict[str, float] = defaultdict(float)
        has_kg = bool(kg_list)
        has_cf = bool(cf_scores)

        w_kg = self.kg_weight if has_cf else 1.0
        w_cf = self.cf_weight if has_kg else 1.0

        for mid, sc in kg_list:
            combined[mid] += w_kg * (sc / kg_max)
        for mid, sc in cf_scores.items():
            combined[mid] += w_cf * (sc / cf_max)

        ranked = sorted(
            combined.items(),
            key=lambda kv: (
                -kv[1],
                -(self.kg.movies[kv[0]].imdb_rating or 0.0),
                -self.kg.movies[kv[0]].imdb_votes,
            ),
        )
        return [(mid, float(sc)) for mid, sc in ranked[:top_k]]

    def train_popularity(self, movie_id: str) -> int:
        """Return mention frequency in training split (used for Tail-Recall@K stratification)."""
        return int(self._train_item_freq.get(movie_id, 0))
