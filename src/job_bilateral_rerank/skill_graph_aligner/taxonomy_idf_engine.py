"""Leakage-free historical IDF estimator and skill taxonomy graph aligner."""

from __future__ import annotations

import math
from typing import Iterable

from job_bilateral_rerank.skill_graph_aligner.contracts import (
    HistoricalApplicationRecord,
    SkillAlignmentQuery,
    SkillAlignmentScore,
    TaxonomyPolicy,
)


def normalize_skill_token(token: str) -> str:
    """Canonicalize skill token names into lowercase underscore form."""
    cleaned = token.strip().lower().replace("-", "_").replace(" ", "_")
    while "__" in cleaned:
        cleaned = cleaned.replace("__", "_")
    return cleaned


class TaxonomyIdfEngine:
    """Computes temporal-safe skill IDF tables and directed taxonomy alignment."""

    def __init__(self, policy: TaxonomyPolicy) -> None:
        self.policy = policy
        self._children: dict[str, set[str]] = {}
        for skill_id, node in policy.nodes.items():
            if node.parent_id:
                self._children.setdefault(node.parent_id, set()).add(skill_id)

    def ancestors(self, skill_id: str) -> tuple[str, ...]:
        """Return ordered ancestor chain from immediate parent to root without cycles."""
        norm = normalize_skill_token(skill_id)
        visited: set[str] = {norm}
        chain: list[str] = []
        current = self.policy.nodes.get(norm)
        while current is not None and current.parent_id:
            parent_id = current.parent_id
            if parent_id in visited:
                break
            visited.add(parent_id)
            chain.append(parent_id)
            current = self.policy.nodes.get(parent_id)
        return tuple(chain)

    def compute_leakage_free_idf(
        self,
        history: Iterable[HistoricalApplicationRecord],
        reference_ts: float,
    ) -> tuple[dict[str, float], int, int]:
        """Build smoothed IDF weights strictly using events with event_ts < reference_ts (TRAP-42)."""
        doc_freq: dict[str, int] = {}
        valid_docs = 0
        filtered_future = 0

        for record in history:
            if record.event_ts >= reference_ts:
                filtered_future += 1
                continue
            valid_docs += 1
            unique_skills = {
                normalize_skill_token(skill)
                for skill in record.skills_observed
                if str(skill).strip()
            }
            for skill in unique_skills:
                doc_freq[skill] = doc_freq.get(skill, 0) + 1

        idf_table: dict[str, float] = {}
        for skill, df in doc_freq.items():
            idf_table[skill] = math.log((valid_docs + 1.0) / (df + 1.0)) + 1.0
        return idf_table, valid_docs, filtered_future

    def skill_idf_weight(self, skill_id: str, idf_table: dict[str, float], corpus_size: int) -> float:
        """Look up combined IDF and taxonomy domain weight for a skill."""
        norm = normalize_skill_token(skill_id)
        default_idf = math.log((corpus_size + 1.0) / 1.0) + 1.0 if corpus_size > 0 else 1.0
        idf_val = idf_table.get(norm, default_idf)
        node = self.policy.nodes.get(norm)
        domain_weight = node.domain_weight if node is not None else 1.0
        return idf_val * domain_weight

    def pair_similarity(self, candidate_skill: str, job_skill: str) -> tuple[float, str]:
        """Score similarity between one candidate skill and one target job skill."""
        cand_norm = normalize_skill_token(candidate_skill)
        job_norm = normalize_skill_token(job_skill)
        if cand_norm == job_norm:
            return 1.0, "exact"

        cand_anc = self.ancestors(cand_norm)
        job_anc = self.ancestors(job_norm)

        if job_norm in cand_anc:
            depth = cand_anc.index(job_norm) + 1
            return self.policy.parent_match_decay ** depth, "specialization"

        if cand_norm in job_anc:
            depth = job_anc.index(cand_norm) + 1
            return (self.policy.parent_match_decay * 0.85) ** depth, "generalization"

        cand_node = self.policy.nodes.get(cand_norm)
        job_node = self.policy.nodes.get(job_norm)
        if (
            cand_node is not None
            and job_node is not None
            and cand_node.parent_id is not None
            and cand_node.parent_id == job_node.parent_id
        ):
            return self.policy.sibling_match_decay, "sibling"

        return 0.0, "none"

    def score_query(
        self,
        query: SkillAlignmentQuery,
        idf_table: dict[str, float],
        corpus_size: int,
        leaked_filtered: int,
    ) -> SkillAlignmentScore:
        """Evaluate weighted required/preferred skill coverage and alignment score."""
        cand_proficiency: dict[str, float] = {}
        for raw_skill, prof in query.candidate_skills.items():
            norm = normalize_skill_token(raw_skill)
            if norm:
                cand_proficiency[norm] = max(0.1, min(1.5, float(prof)))

        req_skills = tuple(
            dict.fromkeys(normalize_skill_token(s) for s in query.required_skills if str(s).strip())
        )
        pref_skills = tuple(
            dict.fromkeys(
                normalize_skill_token(s)
                for s in query.preferred_skills
                if str(s).strip() and normalize_skill_token(s) not in req_skills
            )
        )

        matched_exact: list[str] = []
        matched_taxonomy: list[str] = []
        missing_required: list[str] = []

        req_num = 0.0
        req_den = 0.0
        for req_skill in req_skills:
            weight = self.skill_idf_weight(req_skill, idf_table, corpus_size)
            req_den += weight
            best_sim = 0.0
            best_kind = "none"
            best_prof = 1.0
            for c_skill, c_prof in cand_proficiency.items():
                sim, kind = self.pair_similarity(c_skill, req_skill)
                eff = sim * (0.75 + 0.25 * min(1.2, c_prof))
                if eff > best_sim:
                    best_sim = eff
                    best_kind = kind
                    best_prof = c_prof
            capped_match = min(1.0, best_sim)
            req_num += weight * capped_match
            if best_kind == "exact" and best_prof > 0.0:
                matched_exact.append(req_skill)
            elif best_sim >= 0.4:
                matched_taxonomy.append(req_skill)
            else:
                missing_required.append(req_skill)

        pref_num = 0.0
        pref_den = 0.0
        for pref_skill in pref_skills:
            weight = self.skill_idf_weight(pref_skill, idf_table, corpus_size)
            pref_den += weight
            best_sim = 0.0
            best_kind = "none"
            for c_skill, c_prof in cand_proficiency.items():
                sim, kind = self.pair_similarity(c_skill, pref_skill)
                eff = sim * (0.75 + 0.25 * min(1.2, c_prof))
                if eff > best_sim:
                    best_sim = eff
                    best_kind = kind
            pref_num += weight * min(1.0, best_sim)
            if best_kind == "exact":
                matched_exact.append(pref_skill)
            elif best_sim >= 0.4:
                matched_taxonomy.append(pref_skill)

        required_cov = (req_num / req_den) if req_den > 0.0 else 1.0
        preferred_cov = (pref_num / pref_den) if pref_den > 0.0 else required_cov

        missing_ratio = (len(missing_required) / len(req_skills)) if req_skills else 0.0
        raw_score = 0.78 * required_cov + 0.22 * preferred_cov
        penalized = max(0.0, min(1.0, raw_score - self.policy.missing_required_penalty * missing_ratio))

        return SkillAlignmentScore(
            candidate_id=query.candidate_id,
            job_id=query.job_id,
            alignment_score=penalized,
            required_coverage=required_cov,
            preferred_coverage=preferred_cov,
            matched_exact=tuple(matched_exact),
            matched_taxonomy=tuple(matched_taxonomy),
            missing_required=tuple(missing_required),
            leaked_records_filtered=leaked_filtered,
            idf_corpus_size=corpus_size,
        )
