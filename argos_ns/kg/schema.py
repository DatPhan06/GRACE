"""Typed Knowledge Graph node schema and deterministic attribute normalizers."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

MPAA_ORDER: Dict[str, int] = {
    "G": 0,
    "TV-G": 0,
    "TV-Y": 0,
    "TV-Y7": 0,
    "APPROVED": 1,
    "PASSED": 1,
    "PG": 1,
    "TV-PG": 1,
    "GP": 1,
    "PG-13": 2,
    "TV-14": 2,
    "R": 3,
    "TV-MA": 3,
    "M": 3,
    "NC-17": 4,
    "X": 4,
}

CANONICAL_MPAA_BY_LEVEL: Dict[int, str] = {
    0: "G",
    1: "PG",
    2: "PG-13",
    3: "R",
    4: "NC-17",
}

GENRE_SYNONYMS: Dict[str, List[str]] = {
    "science fiction": ["sci-fi"],
    "scifi": ["sci-fi"],
    "sf": ["sci-fi"],
    "rom-com": ["romance", "comedy"],
    "romcom": ["romance", "comedy"],
    "romantic comedy": ["romance", "comedy"],
    "superhero": ["action", "adventure", "sci-fi"],
    "animated": ["animation"],
    "anime": ["animation"],
    "cartoon": ["animation"],
    "kids": ["family", "animation"],
    "children": ["family", "animation"],
    "suspense": ["thriller"],
    "psychological thriller": ["thriller", "mystery"],
    "slasher": ["horror"],
    "zombie": ["horror"],
    "biopic": ["biography"],
    "historical": ["history"],
    "doc": ["documentary"],
    "docu": ["documentary"],
    "martial arts": ["action"],
    "noir": ["film-noir", "crime"],
    "film noir": ["film-noir"],
    "indie": ["drama"],
}

_YEAR_RE = re.compile(r"\b(18\d{2}|19\d{2}|20\d{2})\b")
_PAREN_YEAR_RE = re.compile(r"\s*\(\d{4}(?:[–-]\d{0,4})?\)\s*")
_NON_ALNUM_RE = re.compile(r"[^\w\s]")
_MULTI_SPACE_RE = re.compile(r"\s+")
_RUNTIME_RE = re.compile(r"(\d+)")
_ARTICLE_RE = re.compile(r"^(?:the|a|an)\s+", re.IGNORECASE)
_TRAILING_ARTICLE_RE = re.compile(r"^(.+),\s*(the|a|an)$", re.IGNORECASE)


def normalize_text(text: Optional[str]) -> str:
    """Lowercase and collapse whitespace; return empty string for N/A-like markers."""
    if text is None:
        return ""
    s = str(text).strip()
    if not s or s.upper() in {"N/A", "NA", "NONE", "NULL", "NAN"}:
        return ""
    return _MULTI_SPACE_RE.sub(" ", s).strip().lower()


def normalize_title(title: Optional[str]) -> str:
    """Normalize a movie title by removing parenthetical years and punctuation."""
    if not title:
        return ""
    s = _PAREN_YEAR_RE.sub(" ", str(title))
    # Handle "Exorcist, The" -> "The Exorcist"
    m = _TRAILING_ARTICLE_RE.match(s.strip())
    if m:
        s = f"{m.group(2)} {m.group(1)}"
    s = _NON_ALNUM_RE.sub(" ", s)
    return _MULTI_SPACE_RE.sub(" ", s).strip().lower()


def strip_leading_article(norm_title: str) -> str:
    """Strip leading English article ('the', 'a', 'an') from a normalized title."""
    stripped = _ARTICLE_RE.sub("", norm_title).strip()
    return stripped or norm_title


def normalize_genre(genre: str) -> List[str]:
    """Map a genre string to one or more lowercase canonical genre tokens."""
    g = normalize_text(genre)
    if not g:
        return []
    if g in GENRE_SYNONYMS:
        return list(GENRE_SYNONYMS[g])
    return [g]


def parse_year(raw_year: Optional[str], fallback_title: Optional[str] = None) -> Optional[int]:
    """Extract a 4-digit release year from raw year field or title fallback."""
    for src in (raw_year, fallback_title):
        if src is None:
            continue
        m = _YEAR_RE.search(str(src))
        if m:
            y = int(m.group(1))
            if 1880 <= y <= 2030:
                return y
    return None


def parse_float(raw: Optional[str]) -> Optional[float]:
    s = normalize_text(raw)
    if not s:
        return None
    try:
        return float(s.replace(",", ""))
    except ValueError:
        return None


def parse_int(raw: Optional[str]) -> Optional[int]:
    s = normalize_text(raw)
    if not s:
        return None
    m = _RUNTIME_RE.search(s.replace(",", ""))
    return int(m.group(1)) if m else None


def parse_mpaa(raw: Optional[str]) -> Tuple[Optional[str], Optional[int]]:
    """Return (canonical_mpaa_label, ordinal_level) or (None, None)."""
    if not raw:
        return None, None
    token = str(raw).strip().upper()
    if token in {"N/A", "NA", "NONE", "NOT RATED", "UNRATED", ""}:
        return None, None
    if token in MPAA_ORDER:
        lvl = MPAA_ORDER[token]
        return CANONICAL_MPAA_BY_LEVEL[lvl], lvl
    # Handle variants like "PG13"
    compact = token.replace("-", "").replace(" ", "")
    if compact == "PG13":
        return "PG-13", 2
    if compact == "NC17":
        return "NC-17", 4
    return None, None


def split_csv_entities(raw: Optional[str]) -> Tuple[str, ...]:
    """Parse comma-separated entity lists (actors, directors, genres, countries)."""
    s = normalize_text(raw)
    if not s:
        return ()
    seen = set()
    items: List[str] = []
    for part in str(raw).split(","):
        # Remove parenthetical role notes like "(screenplay)" in writer fields
        cleaned = re.sub(r"\([^)]*\)", "", part).strip()
        norm = normalize_text(cleaned)
        if norm and norm not in seen:
            seen.add(norm)
            items.append(norm)
    return tuple(items)


@dataclass(frozen=True)
class MovieNode:
    """Canonical typed representation of a movie entity in the Knowledge Graph."""

    movie_id: str
    title: str
    canonical_title: str
    article_stripped_title: str
    year: Optional[int] = None
    imdb_rating: Optional[float] = None
    imdb_votes: int = 0
    runtime: Optional[int] = None
    rated: Optional[str] = None
    mpaa_level: Optional[int] = None
    genres: Tuple[str, ...] = ()
    directors: Tuple[str, ...] = ()
    actors: Tuple[str, ...] = ()
    writers: Tuple[str, ...] = ()
    countries: Tuple[str, ...] = ()
    languages: Tuple[str, ...] = ()
    studios: Tuple[str, ...] = ()
    awards: str = ""
    has_awards: bool = False
    plot: str = ""
    raw_meta: Dict[str, str] = field(default_factory=dict, hash=False, compare=False)

    @property
    def display_title(self) -> str:
        if self.year and f"({self.year})" not in self.title:
            return f"{self.title} ({self.year})"
        return self.title

    @property
    def rich_text(self) -> str:
        """Structured text view for dense embeddings and cross-encoder reranking."""
        parts = [f"Title: {self.display_title}"]
        if self.genres:
            parts.append(f"Genres: {', '.join(self.genres)}")
        if self.rated:
            parts.append(f"Rated: {self.rated}")
        if self.runtime:
            parts.append(f"Runtime: {self.runtime} min")
        if self.imdb_rating is not None:
            parts.append(f"IMDb: {self.imdb_rating:.1f}")
        if self.directors:
            parts.append(f"Director: {', '.join(self.directors)}")
        if self.actors:
            parts.append(f"Cast: {', '.join(self.actors[:5])}")
        if self.countries:
            parts.append(f"Country: {', '.join(self.countries[:3])}")
        if self.languages:
            parts.append(f"Language: {', '.join(self.languages[:3])}")
        if self.studios:
            parts.append(f"Studio: {', '.join(self.studios[:2])}")
        if self.plot:
            parts.append(f"Plot: {self.plot}")
        return " | ".join(parts)

    def to_candidate_dict(self, score: float = 0.0) -> Dict[str, object]:
        return {
            "movie_id": self.movie_id,
            "title": self.title,
            "display_title": self.display_title,
            "year": self.year,
            "imdb_rating": self.imdb_rating,
            "runtime": self.runtime,
            "rated": self.rated,
            "genres": list(self.genres),
            "directors": list(self.directors),
            "actors": list(self.actors),
            "countries": list(self.countries),
            "languages": list(self.languages),
            "studios": list(self.studios),
            "has_awards": self.has_awards,
            "plot": self.plot,
            "score": float(score),
        }
