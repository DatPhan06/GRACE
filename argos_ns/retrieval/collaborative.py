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
    """Combines Directed Context->Target Dialogue CF, Symmetric PPMI CF, and KG 2-Hop Creator Expansion."""

    def __init__(
        self,
        kg: KnowledgeGraphEngine,
        directed_weight: float = 0.55,
        kg_weight: float = 0.25,
        cf_weight: float = 0.20,
    ) -> None:
        self.kg = kg
        self.directed_weight = directed_weight
        self.kg_weight = kg_weight
        self.cf_weight = cf_weight

        # Train-only item-item graphs:
        #   _dir_neighbors: directed context_movie -> target_movie recommendation transitions
        #   _cf_neighbors:  symmetric dialogue co-occurrence (PPMI-Cosine)
        self._dir_neighbors: Dict[str, List[Tuple[str, float]]] = {}
        self._cf_neighbors: Dict[str, List[Tuple[str, float]]] = {}
        self._train_item_freq: Counter[str] = Counter()
        self._num_train_dialogs: int = 0

    def fit_from_train_dialogs(
        self,
        train_json_path: Path | str,
        top_neighbors_per_item: int = 100,
        exclude_tail_n: int = 0,
    ) -> Dict[str, int]:
        """Build zero-leakage directed & symmetric CF graphs strictly from training split.

        When `exclude_tail_n > 0`, leaves out the final `exclude_tail_n` training records
        so held-out dev calibration has 0% overlap with CF training transitions.
        """
        path = Path(train_json_path)
        if not path.exists():
            return {"train_dialogs": 0, "indexed_items": 0}

        with open(path, encoding="utf-8") as f:
            records = json.load(f)
        if exclude_tail_n > 0 and len(records) > exclude_tail_n:
            records = records[:-exclude_tail_n]

        cooc: Dict[str, Counter[str]] = defaultdict(Counter)
        dir_cooc: Dict[str, Counter[str]] = defaultdict(Counter)
        ctx_freq: Counter[str] = Counter()
        item_freq: Counter[str] = Counter()
        total_pairs = 0
        self._num_train_dialogs = 0

        known_titles_set = set(self.kg.by_canonical_title.keys())

        for rec in records:
            dialog_turns = rec.get("dialog", [])
            raw_target = rec.get("target", "")
            targets = [raw_target] if isinstance(raw_target, str) else list(raw_target)

            target_ids: Set[str] = set()
            for t in targets:
                target_ids.update(self.kg.resolve_title(str(t))[:1])

            context_ids: Set[str] = set()
            full_text = " ".join(dialog_turns)
            for match in _MOVIE_MENTION_YEAR_RE.findall(full_text):
                ids = self.kg.resolve_title(match)
                if ids:
                    context_ids.add(ids[0])

            for lm in rec.get("liked_movies", []):
                ids = self.kg.resolve_title(str(lm))
                if ids:
                    context_ids.add(ids[0])

            if not context_ids:
                for span in re.findall(r"[A-Z][A-Za-z0-9':\-]+(?:\s+[A-Z0-9][A-Za-z0-9':\-]+){0,4}", full_text):
                    nt = normalize_title(span)
                    if len(nt) >= 4 and nt in known_titles_set:
                        ids = self.kg.by_canonical_title[nt]
                        if ids:
                            context_ids.add(ids[0])

            # Record directed context -> target transitions (asymmetric recommendation signal)
            if context_ids and target_ids:
                for cid in context_ids:
                    ctx_freq[cid] += 1
                    for tid in target_ids:
                        if cid != tid:
                            dir_cooc[cid][tid] += 1

            mentioned_ids = context_ids | target_ids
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

        # 1. Directed transition neighbors: c(seed -> target) / sqrt(ctx_freq[seed])
        self._dir_neighbors.clear()
        for src, nbrs in dir_cooc.items():
            f_src = max(ctx_freq[src], 1)
            scored_d = [(dst, float(c_st / math.sqrt(f_src))) for dst, c_st in nbrs.items()]
            scored_d.sort(key=lambda kv: -kv[1])
            self._dir_neighbors[src] = scored_d[:top_neighbors_per_item]

        # 2. Symmetric cosine-normalized Positive PMI similarity
        self._cf_neighbors.clear()
        for src, nbrs in cooc.items():
            f_src = item_freq[src]
            scored: List[Tuple[str, float]] = []
            for dst, c_ab in nbrs.items():
                f_dst = item_freq[dst]
                cos_sim = c_ab / math.sqrt(f_src * f_dst)
                pmi = max(0.0, math.log((c_ab * denom_total) / max(f_src * f_dst, 1e-9)))
                score = cos_sim * (1.0 + 0.25 * pmi)
                scored.append((dst, float(score)))
            scored.sort(key=lambda kv: -kv[1])
            self._cf_neighbors[src] = scored[:top_neighbors_per_item]

        return {
            "train_dialogs": self._num_train_dialogs,
            "indexed_items": len(self._cf_neighbors),
            "directed_sources": len(self._dir_neighbors),
            "cooccurrence_pairs": total_pairs,
        }

    def retrieve(
        self,
        seed_movies: Sequence[str],
        top_k: int = 100,
        exclude_seeds: bool = True,
    ) -> List[Tuple[str, float]]:
        """Retrieve collaborative candidates fusing directed transitions + KG 2-hop + symmetric CF."""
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

        # Stream A: Directed Context->Target CF transitions
        dir_scores: Dict[str, float] = defaultdict(float)
        for sid in seed_ids:
            for dst, sc in self._dir_neighbors.get(sid, ()):
                if exclude_seeds and dst in seen_seed:
                    continue
                dir_scores[dst] += sc
        dir_max = max(dir_scores.values(), default=1.0) or 1.0

        # Stream B: 2-hop KG Creator Graph Expansion
        kg_list = self.kg.expand_from_seed_movies(seed_ids, top_k=top_k, exclude_seeds=exclude_seeds)
        kg_max = max((sc for _, sc in kg_list), default=1.0) or 1.0

        # Stream C: Symmetric Dialogue Co-Occurrence CF
        cf_scores: Dict[str, float] = defaultdict(float)
        for sid in seed_ids:
            for dst, sim in self._cf_neighbors.get(sid, ()):
                if exclude_seeds and dst in seen_seed:
                    continue
                cf_scores[dst] += sim
        cf_max = max(cf_scores.values(), default=1.0) or 1.0

        w_dir = self.directed_weight if dir_scores else 0.0
        w_kg = self.kg_weight if kg_list else 0.0
        w_cf = self.cf_weight if cf_scores else 0.0
        w_tot = w_dir + w_kg + w_cf
        if w_tot <= 1e-9:
            return []
        w_dir /= w_tot
        w_kg /= w_tot
        w_cf /= w_tot

        combined: Dict[str, float] = defaultdict(float)
        for mid, sc in dir_scores.items():
            combined[mid] += w_dir * (sc / dir_max)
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
