"""Numerically stable bilateral probability calibration and OOD role detector."""

from __future__ import annotations

import math
from typing import Sequence

from job_bilateral_rerank.mutual_interest_scorer.contracts import (
    BilateralFeatureInput,
    BilateralScoreResult,
    CalibrationPolicy,
    OodInspectionVerdict,
)


def log_sum_exp(values: Sequence[float]) -> float:
    """Compute log(sum(exp(x))) safely for arbitrarily large/small logits (TRAP-31)."""
    if not values:
        return float("-inf")
    finite = [float(v) for v in values if math.isfinite(float(v))]
    if not finite:
        return 0.0
    max_val = max(finite)
    acc = sum(math.exp(v - max_val) for v in finite)
    return max_val + math.log(acc)


def stable_sigmoid(logit: float) -> float:
    """Numerically stable sigmoid via shifted log-sum-exp identity (TRAP-31)."""
    x = float(logit)
    if not math.isfinite(x):
        return 0.5 if math.isnan(x) else (1.0 if x > 0.0 else 0.0)
    # log(sigmoid(x)) = x - log_sum_exp([0, x]) avoids exp(+400) overflow
    log_p = x - log_sum_exp((0.0, x))
    if log_p < -700.0:
        return 0.0
    return math.exp(log_p)


def stable_softmax(logits: Sequence[float]) -> list[float]:
    """Numerically stable softmax using max-shifted log-sum-exp normalization (TRAP-31)."""
    if not logits:
        return []
    lse = log_sum_exp(logits)
    probs: list[float] = []
    for raw in logits:
        val = float(raw)
        if not math.isfinite(val):
            probs.append(0.0)
            continue
        diff = val - lse
        probs.append(0.0 if diff < -700.0 else math.exp(diff))
    total = sum(probs)
    if total <= 0.0:
        uniform = 1.0 / len(logits)
        return [uniform for _ in logits]
    return [p / total for p in probs]


def safe_logit(prob: float, eps: float = 1e-6) -> float:
    """Convert probability into bounded log-odds without domain errors."""
    clipped = max(eps, min(1.0 - eps, float(prob)))
    return math.log(clipped / (1.0 - clipped))


class CalibratedBilateralModel:
    """Scores bilateral candidate-apply and recruiter-reply interest with OOD rejection."""

    def __init__(self, policy: CalibrationPolicy) -> None:
        self.policy = policy
        self._known_industries = set(policy.known_industries)
        self._known_roles = set(policy.known_role_families)

    def inspect_ood(self, item: BilateralFeatureInput) -> OodInspectionVerdict:
        """Detect out-of-distribution industry, role family, or extreme feature vector (TRAP-44)."""
        reasons: list[str] = []
        norm_industry = item.industry.strip().lower()
        norm_role = item.role_family.strip().lower()

        if self._known_industries and norm_industry not in self._known_industries:
            reasons.append(f"unknown_industry:{norm_industry}")
        if self._known_roles and norm_role not in self._known_roles:
            reasons.append(f"unknown_role_family:{norm_role}")

        vec = (
            float(item.skill_alignment),
            float(item.career_fit),
            float(item.recruiter_responsiveness),
            float(item.salary_attractiveness),
        )
        sq_dist = 0.0
        has_nonfinite = False
        for idx, value in enumerate(vec):
            if not math.isfinite(value):
                has_nonfinite = True
                break
            mean = self.policy.feature_means[idx] if idx < len(self.policy.feature_means) else 0.5
            std = self.policy.feature_stds[idx] if idx < len(self.policy.feature_stds) else 0.25
            z = (value - mean) / max(1e-4, std)
            sq_dist += z * z

        z_dist = float("inf") if has_nonfinite else math.sqrt(sq_dist / max(1, len(vec)))
        if has_nonfinite:
            reasons.append("nonfinite_feature_vector")
        elif z_dist > self.policy.ood_distance_threshold:
            reasons.append(f"feature_z_distance:{z_dist:.2f}>{self.policy.ood_distance_threshold:.2f}")

        return OodInspectionVerdict(
            is_ood=bool(reasons),
            z_distance=99.0 if not math.isfinite(z_dist) else z_dist,
            reasons=tuple(reasons),
        )

    def score_pair(self, item: BilateralFeatureInput) -> BilateralScoreResult:
        """Compute temperature-calibrated bilateral probability with OOD abstention."""
        ood = self.inspect_ood(item)
        extreme_logit = (
            not math.isfinite(item.apply_logit)
            or not math.isfinite(item.reply_logit)
            or abs(item.apply_logit) >= 50.0
            or abs(item.reply_logit) >= 50.0
        )

        # Blend two-tower raw logits with domain signals prior to temperature scaling
        skill_delta = 1.15 * (max(0.0, min(1.0, item.skill_alignment)) - 0.5)
        salary_delta = 0.70 * (max(0.0, min(1.0, item.salary_attractiveness)) - 0.5)
        recruiter_delta = 0.85 * (max(0.0, min(1.0, item.recruiter_responsiveness)) - 0.5)
        career_delta = 0.65 * (max(0.0, min(1.0, item.career_fit)) - 0.5)

        scaled_apply_logit = (
            float(item.apply_logit) + skill_delta + salary_delta + self.policy.apply_bias
        ) / self.policy.apply_temperature
        scaled_reply_logit = (
            float(item.reply_logit) + skill_delta + recruiter_delta + career_delta + self.policy.reply_bias
        ) / self.policy.reply_temperature

        p_apply = stable_sigmoid(scaled_apply_logit)
        p_reply = stable_sigmoid(scaled_reply_logit)

        if ood.is_ood:
            fallback = max(0.01, min(0.49, self.policy.ood_fallback_probability))
            # Prevent overconfident scores on unseen industry/role combinations (TRAP-44)
            p_apply = min(p_apply, fallback * 1.15)
            p_reply = min(p_reply, fallback * 1.15)
            bilateral = min(fallback, math.sqrt(max(0.0, p_apply * p_reply)))
            return BilateralScoreResult(
                candidate_id=item.candidate_id,
                job_id=item.job_id,
                p_candidate_apply=p_apply,
                p_recruiter_reply=p_reply,
                bilateral_prob=bilateral,
                bilateral_log_odds=safe_logit(bilateral),
                is_ood=True,
                ood_reasons=ood.reasons,
                ood_distance=ood.z_distance,
                logit_clamped_safe=extreme_logit,
            )

        w_apply = self.policy.bilateral_apply_weight
        w_reply = self.policy.bilateral_reply_weight
        w_sum = max(1e-6, w_apply + w_reply)
        # Weighted geometric mean captures mutual consent (either side ~0 suppresses pair)
        log_bilateral = (
            (w_apply / w_sum) * math.log(max(1e-9, p_apply))
            + (w_reply / w_sum) * math.log(max(1e-9, p_reply))
        )
        bilateral_prob = max(0.0, min(1.0, math.exp(log_bilateral)))

        return BilateralScoreResult(
            candidate_id=item.candidate_id,
            job_id=item.job_id,
            p_candidate_apply=p_apply,
            p_recruiter_reply=p_reply,
            bilateral_prob=bilateral_prob,
            bilateral_log_odds=safe_logit(bilateral_prob),
            is_ood=False,
            ood_reasons=(),
            ood_distance=ood.z_distance,
            logit_clamped_safe=extreme_logit,
        )

    def expected_calibration_error(
        self,
        predictions: Sequence[float],
        labels: Sequence[int],
        num_bins: int = 10,
    ) -> float:
        """Compute Expected Calibration Error (ECE) over equal-width probability bins."""
        n = min(len(predictions), len(labels))
        if n == 0 or num_bins <= 0:
            return 0.0
        bins: list[list[tuple[float, int]]] = [[] for _ in range(num_bins)]
        for idx in range(n):
            prob = max(0.0, min(1.0, float(predictions[idx])))
            label = 1 if int(labels[idx]) > 0 else 0
            bin_idx = min(num_bins - 1, int(prob * num_bins))
            bins[bin_idx].append((prob, label))

        ece = 0.0
        for bucket in bins:
            if not bucket:
                continue
            avg_conf = sum(p for p, _ in bucket) / len(bucket)
            avg_acc = sum(y for _, y in bucket) / len(bucket)
            ece += (len(bucket) / n) * abs(avg_conf - avg_acc)
        return ece
