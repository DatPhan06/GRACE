"""Formal typed constraint DSL for Neuro-Symbolic Verification and KG Relaxation."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Tuple


class PriorityTier(str, Enum):
    """Sacrifice hierarchy tiers controlling relaxation cost alpha_j."""

    CORE = "core"
    SOFT = "soft"
    OPTIONAL = "optional"


PRIORITY_WEIGHTS: Dict[PriorityTier, float] = {
    PriorityTier.CORE: math.inf,
    PriorityTier.SOFT: 1.0,
    PriorityTier.OPTIONAL: 0.35,
}


class SymbolicField(str, Enum):
    """Knowledge-graph attributes supporting deterministic predicate evaluation."""

    GENRE = "genre"
    DIRECTOR = "director"
    ACTOR = "actor"
    WRITER = "writer"
    YEAR = "year"
    IMDB_RATING = "imdb_rating"
    RUNTIME = "runtime"
    MPAA = "mpaa"
    COUNTRY = "country"
    LANGUAGE = "language"
    STUDIO = "studio"
    AWARDS = "awards"


class SymbolicOp(str, Enum):
    """Typed relational and scalar operators over KG attributes."""

    IN = "in"                  # At least one value matches (disjunctive)
    ALL = "all"                # All values must match (conjunctive AND)
    NOT_IN = "not_in"          # Must match none of the listed values (exclusion)
    EQ = "eq"                  # Exact scalar equality
    GTE = "gte"                # >= numeric bound
    LTE = "lte"                # <= numeric bound
    BETWEEN = "between"        # [low, high] inclusive numeric range
    MAX_MPAA = "max_mpaa"      # Ordinal MPAA ceiling (e.g., <= PG)
    HOP2_COLLAB = "hop2_collab"  # 2-hop KG collaborator expansion
    DROP = "drop"              # Tautology (constraint dropped during relaxation)


@dataclass(frozen=True)
class SymbolicConstraint:
    """A deterministic, KG-executable hard or soft constraint."""

    field: SymbolicField
    op: SymbolicOp
    value: Any
    priority: PriorityTier = PriorityTier.SOFT
    description: str = ""

    def normalized_tuple(self) -> Tuple[str, str, Any, str]:
        val = tuple(self.value) if isinstance(self.value, list) else self.value
        return (self.field.value, self.op.value, val, self.priority.value)

    def to_human_str(self) -> str:
        if self.description:
            return self.description
        if self.op == SymbolicOp.DROP:
            return f"[Dropped] {self.field.value}"
        return f"{self.field.value} {self.op.value} {self.value} [{self.priority.value}]"

    def to_dict(self) -> Dict[str, Any]:
        val = list(self.value) if isinstance(self.value, tuple) else self.value
        return {
            "field": self.field.value,
            "op": self.op.value,
            "value": val,
            "priority": self.priority.value,
            "description": self.to_human_str(),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SymbolicConstraint":
        val = data.get("value")
        if isinstance(val, list):
            val = tuple(val)
        return cls(
            field=SymbolicField(str(data["field"]).lower()),
            op=SymbolicOp(str(data["op"]).lower()),
            value=val,
            priority=PriorityTier(str(data.get("priority", "soft")).lower()),
            description=str(data.get("description", "")),
        )


@dataclass(frozen=True)
class SemanticConstraint:
    """An open-world pragmatic/subjective constraint verified over text/plot."""

    predicate: str
    negated: bool = False
    priority: PriorityTier = PriorityTier.SOFT

    def to_dict(self) -> Dict[str, Any]:
        return {
            "predicate": self.predicate,
            "negated": self.negated,
            "priority": self.priority.value,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SemanticConstraint":
        return cls(
            predicate=str(data["predicate"]),
            negated=bool(data.get("negated", False)),
            priority=PriorityTier(str(data.get("priority", "soft")).lower()),
        )


@dataclass
class ConstraintSet:
    """Decomposed user intent constraints: C = C_sym U C_sem."""

    symbolic: List[SymbolicConstraint] = field(default_factory=list)
    semantic: List[SemanticConstraint] = field(default_factory=list)

    @property
    def is_empty(self) -> bool:
        return not self.symbolic and not self.semantic

    def active_symbolic(self) -> List[SymbolicConstraint]:
        return [c for c in self.symbolic if c.op != SymbolicOp.DROP]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "symbolic": [c.to_dict() for c in self.symbolic],
            "semantic": [c.to_dict() for c in self.semantic],
        }


@dataclass(frozen=True)
class RelaxationStep:
    """Audit record describing a single constraint transformation c_j -> c'_j."""

    index: int
    original: SymbolicConstraint
    relaxed: SymbolicConstraint
    level: int
    unit_cost: float      # delta(c_j, c'_j) in [0, 1]
    weighted_cost: float  # alpha_j * delta(c_j, c'_j)
    rationale: str


@dataclass
class RelaxationResult:
    """Output of KG-cardinality-constrained minimum-cost relaxation."""

    status: str  # "already_satisfied" | "relaxed_optimal" | "infeasible_core" | "budget_exhausted"
    original_constraints: List[SymbolicConstraint]
    relaxed_constraints: List[SymbolicConstraint]
    matched_ids: FrozenSet[str]
    total_cost: float
    steps: List[RelaxationStep] = field(default_factory=list)
    oracle_calls: int = 0
    states_expanded: int = 0
    latency_ms: float = 0.0
    core_preserved: bool = True

    def diff_summary(self) -> str:
        if self.status == "already_satisfied":
            return "All symbolic constraints satisfied without relaxation."
        if self.status == "infeasible_core":
            return (
                "No candidate set satisfies all non-negotiable core constraints "
                f"(found {len(self.matched_ids)} exact core matches)."
            )
        if not self.steps:
            return f"Relaxation status={self.status}, matched={len(self.matched_ids)}."
        parts = [
            f"{s.original.to_human_str()} -> {s.rationale} (cost={s.weighted_cost:.3f})"
            for s in self.steps
        ]
        return "; ".join(parts)


@dataclass
class VerificationReport:
    """Detailed output of Neuro-Symbolic Dual Verification."""

    approved_ids: List[str]
    rejected_symbolic: Dict[str, List[str]] = field(default_factory=dict)
    rejected_semantic: Dict[str, List[str]] = field(default_factory=dict)
    symbolic_pass_count: int = 0
    semantic_pass_count: int = 0
    requires_relaxation: bool = False
    hard_enforced: bool = True
    symbolic_latency_ms: float = 0.0
    semantic_latency_ms: float = 0.0
