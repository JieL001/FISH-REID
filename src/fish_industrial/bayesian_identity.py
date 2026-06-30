from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from .geometry import FISH_TRAIT_FIELDS
from .risk_control import score_for_id


@dataclass
class IdentityPrior:
    fish_id: str
    observations: int
    traits: dict[str, dict[str, float]]


def _as_float(value: Any) -> float | None:
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _trait_value(inst: dict[str, Any], field: str) -> float | None:
    geometry = inst.get("geometry") or inst.get("metrics") or {}
    if field in geometry:
        return _as_float(geometry[field])
    legacy = {
        "total_length_cm": ["length_cm", "total_length"],
        "body_height_cm": ["width_cm", "body_height"],
        "width_cm": ["width_cm"],
        "body_length_cm": ["body_length"],
        "caudal_peduncle_length_cm": ["caudal_peduncle_length"],
        "caudal_peduncle_height_cm": ["caudal_peduncle_height"],
        "eye_diameter_cm": ["eye_diameter"],
    }
    for name in legacy.get(field, []):
        if name in inst:
            return _as_float(inst[name])
    return None


def priors_from_profiles(profile_payload: dict[str, Any], min_cv: float = 0.03, min_std: float = 0.05) -> dict[str, IdentityPrior]:
    priors: dict[str, IdentityPrior] = {}
    for profile in profile_payload.get("profiles", []):
        fish_id = str(profile.get("reid_id", "")).strip()
        if not fish_id or fish_id.upper() == "UNKNOWN":
            continue
        traits: dict[str, dict[str, float]] = {}
        for field in FISH_TRAIT_FIELDS:
            mean = _as_float(profile.get(f"{field}_mean"))
            std = _as_float(profile.get(f"{field}_std"))
            if mean is None:
                continue
            stable_std = max(float(std or 0.0), abs(mean) * min_cv, min_std)
            traits[field] = {"mean": float(mean), "std": stable_std}
        priors[fish_id] = IdentityPrior(
            fish_id=fish_id,
            observations=int(profile.get("observations") or 1),
            traits=traits,
        )
    return priors


def morphometric_log_score(inst: dict[str, Any], prior: IdentityPrior) -> tuple[float, int]:
    penalties = []
    for field, stat in prior.traits.items():
        value = _trait_value(inst, field)
        if value is None:
            continue
        z = (value - stat["mean"]) / max(stat["std"], 1e-6)
        penalties.append(z * z)
    if not penalties:
        return 0.0, 0
    # Average standardized residual keeps scale comparable across identities.
    return -0.5 * float(sum(penalties) / len(penalties)), len(penalties)


def posterior_for_instance(
    inst: dict[str, Any],
    priors: dict[str, IdentityPrior],
    visual_weight: float = 8.0,
    morphometric_weight: float = 1.0,
    prior_weight: float = 0.25,
) -> list[dict[str, Any]]:
    if not priors:
        return []
    total_obs = sum(max(prior.observations, 1) for prior in priors.values())
    logits = []
    for fish_id, prior in sorted(priors.items()):
        visual_score = score_for_id(inst.get("topk") or [], fish_id)
        morph_score, morph_fields = morphometric_log_score(inst, prior)
        log_prior = math.log(max(prior.observations, 1) / max(total_obs, 1))
        logit = visual_weight * visual_score + morphometric_weight * morph_score + prior_weight * log_prior
        logits.append(
            {
                "fish_id": fish_id,
                "visual_score": visual_score,
                "morphometric_log_score": morph_score,
                "morphometric_fields": morph_fields,
                "log_prior": log_prior,
                "logit": logit,
            }
        )
    max_logit = max(item["logit"] for item in logits)
    denom = sum(math.exp(item["logit"] - max_logit) for item in logits)
    out = []
    for item in logits:
        posterior = math.exp(item["logit"] - max_logit) / max(denom, 1e-12)
        out.append(
            {
                "fish_id": item["fish_id"],
                "posterior": round(posterior, 8),
                "visual_score": round(item["visual_score"], 6),
                "morphometric_log_score": round(item["morphometric_log_score"], 6),
                "morphometric_fields": item["morphometric_fields"],
                "logit": round(item["logit"], 6),
            }
        )
    return sorted(out, key=lambda row: row["posterior"], reverse=True)


def decide_bayesian_action(
    posterior: list[dict[str, Any]],
    topk: list[dict[str, Any]],
    unknown_score_threshold: float,
    auto_accept_posterior: float = 0.90,
    min_margin: float = 0.15,
) -> dict[str, Any]:
    if not posterior:
        return {"action": "manual_review", "display_id": "UNKNOWN", "reason": "no_identity_priors", "review_required": True}
    best = posterior[0]
    second = posterior[1] if len(posterior) > 1 else {"posterior": 0.0}
    margin = float(best["posterior"]) - float(second["posterior"])
    best_visual = float(topk[0].get("score", 0.0)) if topk else 0.0
    if best_visual < unknown_score_threshold and float(best["posterior"]) < auto_accept_posterior:
        return {
            "action": "enroll_or_review_new_identity",
            "display_id": "UNKNOWN",
            "reason": "low_visual_and_low_bayesian_posterior",
            "review_required": True,
        }
    if float(best["posterior"]) >= auto_accept_posterior and margin >= min_margin:
        return {
            "action": "auto_accept",
            "display_id": best["fish_id"],
            "reason": "high_bayesian_posterior",
            "review_required": False,
        }
    return {
        "action": "manual_review",
        "display_id": best["fish_id"],
        "reason": "ambiguous_bayesian_posterior",
        "review_required": True,
    }
