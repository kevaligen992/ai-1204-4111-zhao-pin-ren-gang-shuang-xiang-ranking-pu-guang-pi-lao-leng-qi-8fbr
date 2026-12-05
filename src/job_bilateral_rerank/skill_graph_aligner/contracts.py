"""Public data contracts for skill taxonomy graph alignment."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class SkillNodeSpec:
    """Single node inside the directed skill taxonomy tree."""

    skill_id: str
    parent_id: str | None = None
    domain_weight: float = 1.0


@dataclass(frozen=True)
class TaxonomyPolicy:
    """Configuration controlling taxonomy matching decay and missing penalties."""

    nodes: dict[str, SkillNodeSpec]
    parent_match_decay: float = 0.72
    sibling_match_decay: float = 0.55
    missing_required_penalty: float = 0.18

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "TaxonomyPolicy":
        raw_nodes = raw.get("nodes") or {}
        parsed_nodes: dict[str, SkillNodeSpec] = {}
        for skill_key, spec in raw_nodes.items():
            norm_key = str(skill_key).strip().lower()
            parent = spec.get("parent")
            parsed_nodes[norm_key] = SkillNodeSpec(
                skill_id=norm_key,
                parent_id=str(parent).strip().lower() if parent else None,
                domain_weight=float(spec.get("weight", 1.0)),
            )
        return cls(
            nodes=parsed_nodes,
            parent_match_decay=float(raw.get("parent_match_decay", 0.72)),
            sibling_match_decay=float(raw.get("sibling_match_decay", 0.55)),
            missing_required_penalty=float(raw.get("missing_required_penalty", 0.18)),
        )


@dataclass(frozen=True)
class HistoricalApplicationRecord:
    """Historical candidate-job application event used strictly prior to cutoff."""

    application_id: str
    candidate_id: str
    job_id: str
    skills_observed: tuple[str, ...]
    event_ts: float
    outcome_positive: bool = False


@dataclass(frozen=True)
class SkillAlignmentQuery:
    """Request to score taxonomy-aware skill overlap between one candidate and one job."""

    candidate_id: str
    job_id: str
    candidate_skills: dict[str, float]
    required_skills: tuple[str, ...]
    preferred_skills: tuple[str, ...] = ()
    reference_ts: float = 0.0


@dataclass(frozen=True)
class SkillAlignmentScore:
    """Explainable skill alignment breakdown returned to downstream scorers."""

    candidate_id: str
    job_id: str
    alignment_score: float
    required_coverage: float
    preferred_coverage: float
    matched_exact: tuple[str, ...] = field(default_factory=tuple)
    matched_taxonomy: tuple[str, ...] = field(default_factory=tuple)
    missing_required: tuple[str, ...] = field(default_factory=tuple)
    leaked_records_filtered: int = 0
    idf_corpus_size: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "job_id": self.job_id,
            "alignment_score": round(self.alignment_score, 6),
            "required_coverage": round(self.required_coverage, 6),
            "preferred_coverage": round(self.preferred_coverage, 6),
            "matched_exact": list(self.matched_exact),
            "matched_taxonomy": list(self.matched_taxonomy),
            "missing_required": list(self.missing_required),
            "leaked_records_filtered": self.leaked_records_filtered,
            "idf_corpus_size": self.idf_corpus_size,
        }
