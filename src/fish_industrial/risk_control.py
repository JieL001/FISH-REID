from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


@dataclass
class ConformalIdentityCalibration:
    alpha: float
    nonconformity_quantile: float
    score_threshold: float
    calibration_size: int
    empirical_coverage: float


def score_for_id(topk: list[dict[str, Any]], fish_id: str) -> float:
    for item in topk:
        if str(item.get("fish_id")) == str(fish_id):
            try:
                return float(item.get("score", 0.0))
            except (TypeError, ValueError):
                return 0.0
    return 0.0


def conformal_quantile(nonconformity: list[float], alpha: float) -> float:
    if not nonconformity:
        raise ValueError("Cannot calibrate conformal threshold with no calibration scores.")
    scores = sorted(float(v) for v in nonconformity)
    n = len(scores)
    # Split-conformal finite-sample quantile. Clamp to the largest available
    # nonconformity score when ceil((n+1)(1-alpha)) exceeds n.
    rank = int(math.ceil((n + 1) * (1.0 - alpha)))
    rank = max(1, min(rank, n))
    return scores[rank - 1]


def calibrate_from_labeled_instances(instances: list[dict[str, Any]], alpha: float = 0.05) -> ConformalIdentityCalibration:
    nonconf: list[float] = []
    for inst in instances:
        true_id = inst.get("source_fish_id") or inst.get("fish_id")
        if not true_id:
            continue
        topk = inst.get("topk") or []
        nonconf.append(1.0 - score_for_id(topk, str(true_id)))
    qhat = conformal_quantile(nonconf, alpha)
    score_threshold = max(0.0, min(1.0, 1.0 - qhat))
    covered = sum(v <= qhat for v in nonconf)
    return ConformalIdentityCalibration(
        alpha=alpha,
        nonconformity_quantile=round(qhat, 8),
        score_threshold=round(score_threshold, 8),
        calibration_size=len(nonconf),
        empirical_coverage=round(covered / len(nonconf), 8),
    )


def prediction_set(topk: list[dict[str, Any]], score_threshold: float) -> list[dict[str, Any]]:
    out = []
    for item in topk:
        try:
            score = float(item.get("score", 0.0))
        except (TypeError, ValueError):
            score = 0.0
        if score >= score_threshold:
            out.append({"fish_id": str(item.get("fish_id")), "score": round(score, 6)})
    return out


def decide_identity_action(
    topk: list[dict[str, Any]],
    prediction: list[dict[str, Any]],
    unknown_score_threshold: float,
    auto_accept_max_set_size: int = 1,
) -> dict[str, Any]:
    if not topk:
        return {
            "action": "recapture",
            "display_id": "UNKNOWN",
            "reason": "no_reid_candidates",
            "review_required": True,
        }
    best = topk[0]
    best_id = str(best.get("fish_id", "UNKNOWN"))
    try:
        best_score = float(best.get("score", 0.0))
    except (TypeError, ValueError):
        best_score = 0.0

    if not prediction:
        if best_score < unknown_score_threshold:
            return {
                "action": "enroll_or_review_new_identity",
                "display_id": "UNKNOWN",
                "reason": "empty_conformal_set_and_low_score",
                "review_required": True,
            }
        return {
            "action": "manual_review",
            "display_id": best_id,
            "reason": "empty_conformal_set_but_candidate_score_high",
            "review_required": True,
        }

    if len(prediction) <= auto_accept_max_set_size:
        return {
            "action": "auto_accept",
            "display_id": prediction[0]["fish_id"],
            "reason": "singleton_conformal_set",
            "review_required": False,
        }

    return {
        "action": "manual_review",
        "display_id": best_id,
        "reason": "multi_identity_conformal_set",
        "review_required": True,
    }
