"""Public service facade for M1 skill graph alignment."""

from __future__ import annotations

from typing import Any, Iterable

from job_bilateral_rerank.skill_graph_aligner.contracts import (
    HistoricalApplicationRecord,
    SkillAlignmentQuery,
    SkillAlignmentScore,
    TaxonomyPolicy,
)
from job_bilateral_rerank.skill_graph_aligner.taxonomy_idf_engine import (
    TaxonomyIdfEngine,
    normalize_skill_token,
)


class SkillGraphAlignerService:
    """High-level service aligning candidate skill graphs to target jobs."""

    def __init__(self, policy: TaxonomyPolicy) -> None:
        self.policy = policy
        self._engine = TaxonomyIdfEngine(policy)

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "SkillGraphAlignerService":
        taxonomy_cfg = config.get("taxonomy", config)
        return cls(TaxonomyPolicy.from_dict(taxonomy_cfg))

    def build_idf_snapshot(
        self,
        history: Iterable[HistoricalApplicationRecord],
        reference_ts: float,
    ) -> dict[str, Any]:
        """Compute leakage-free IDF weights and audit counts for a cutoff timestamp."""
        idf_table, corpus_size, filtered = self._engine.compute_leakage_free_idf(
            history=history,
            reference_ts=reference_ts,
        )
        return {
            "reference_ts": reference_ts,
            "corpus_size": corpus_size,
            "leaked_records_filtered": filtered,
            "idf_table": {k: round(v, 6) for k, v in sorted(idf_table.items())},
        }

    def align_pair(
        self,
        query: SkillAlignmentQuery,
        history: Iterable[HistoricalApplicationRecord] = (),
    ) -> SkillAlignmentScore:
        """Score a single candidate-job pair with strict temporal cutoff enforcement."""
        idf_table, corpus_size, filtered = self._engine.compute_leakage_free_idf(
            history=history,
            reference_ts=query.reference_ts,
        )
        return self._engine.score_query(
            query=query,
            idf_table=idf_table,
            corpus_size=corpus_size,
            leaked_filtered=filtered,
        )

    def align_batch(
        self,
        queries: Iterable[SkillAlignmentQuery],
        history: Iterable[HistoricalApplicationRecord] = (),
    ) -> dict[str, SkillAlignmentScore]:
        """Score multiple candidate-job pairs, computing leakage-free IDF per reference_ts."""
        history_list = list(history)
        idf_cache: dict[float, tuple[dict[str, float], int, int]] = {}
        results: dict[str, SkillAlignmentScore] = {}
        for query in queries:
            ts_key = float(query.reference_ts)
            if ts_key not in idf_cache:
                idf_cache[ts_key] = self._engine.compute_leakage_free_idf(
                    history=history_list,
                    reference_ts=ts_key,
                )
            idf_table, corpus_size, filtered = idf_cache[ts_key]
            results[query.job_id] = self._engine.score_query(
                query=query,
                idf_table=idf_table,
                corpus_size=corpus_size,
                leaked_filtered=filtered,
            )
        return results

    def explain_skill_relation(self, candidate_skill: str, job_skill: str) -> dict[str, Any]:
        """Inspect taxonomy relationship between two individual skills."""
        sim, kind = self._engine.pair_similarity(candidate_skill, job_skill)
        return {
            "candidate_skill": normalize_skill_token(candidate_skill),
            "job_skill": normalize_skill_token(job_skill),
            "similarity": round(sim, 6),
            "relation": kind,
        }
