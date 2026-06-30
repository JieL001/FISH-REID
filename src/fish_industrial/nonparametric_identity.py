from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from .bayesian_identity import IdentityPrior, morphometric_log_score
from .risk_control import score_for_id


@dataclass
class NonparametricIdentityConfig:
    alpha: float = 1.0
    visual_weight: float = 8.0
    morphometric_weight: float = 0.75
    prior_weight: float = 0.25
    novelty_weight: float = 6.0
    auto_accept_posterior: float = 0.90
    new_posterior_threshold: float = 0.55
    min_margin: float = 0.15
    max_new_posterior_for_accept: float = 0.25


def identity_priors_from_payload(payload: dict[str, Any], active_ids: set[str] | None = None) -> dict[str, IdentityPrior]:
    priors: dict[str, IdentityPrior] = {}
    active_ids = set(active_ids or [])
    for fish_id, row in (payload.get("priors") or {}).items():
        if active_ids and fish_id not in active_ids:
            continue
        priors[fish_id] = IdentityPrior(
            fish_id=fish_id,
            observations=int(row.get("observations") or 1),
            traits=dict(row.get("traits") or {}),
        )
    return priors


def _softmax_from_logits(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not rows:
        return []
    max_logit = max(float(row["logit"]) for row in rows)
    denom = sum(math.exp(float(row["logit"]) - max_logit) for row in rows)
    out = []
    for row in rows:
        posterior = math.exp(float(row["logit"]) - max_logit) / max(denom, 1e-12)
        item = dict(row)
        item["posterior"] = posterior
        out.append(item)
    return sorted(out, key=lambda item: float(item["posterior"]), reverse=True)


def nonparametric_identity_posterior(
    inst: dict[str, Any],
    priors: dict[str, IdentityPrior],
    config: NonparametricIdentityConfig,
) -> list[dict[str, Any]]:
    total_observations = sum(max(prior.observations, 1) for prior in priors.values())
    alpha = max(float(config.alpha), 1e-9)
    normalizer = max(total_observations + alpha, 1e-9)
    topk = inst.get("topk") or []
    best_visual = max((float(row.get("score") or 0.0) for row in topk), default=0.0)
    rows: list[dict[str, Any]] = []
    for fish_id, prior in sorted(priors.items()):
        visual_score = score_for_id(topk, fish_id)
        morph_score, morph_fields = morphometric_log_score(inst, prior)
        count_prior = math.log(max(prior.observations, 1) / normalizer)
        logit = (
            config.visual_weight * visual_score
            + config.morphometric_weight * morph_score
            + config.prior_weight * count_prior
        )
        rows.append(
            {
                "state": "known_identity",
                "fish_id": fish_id,
                "visual_score": visual_score,
                "morphometric_log_score": morph_score,
                "morphometric_fields": morph_fields,
                "count_prior": count_prior,
                "logit": logit,
            }
        )

    new_prior = math.log(alpha / normalizer)
    novelty_score = max(0.0, min(1.0, 1.0 - best_visual))
    new_logit = config.prior_weight * new_prior + config.novelty_weight * novelty_score
    rows.append(
        {
            "state": "new_identity",
            "fish_id": "NEW",
            "visual_score": novelty_score,
            "morphometric_log_score": 0.0,
            "morphometric_fields": 0,
            "count_prior": new_prior,
            "logit": new_logit,
        }
    )
    posterior = _softmax_from_logits(rows)
    for row in posterior:
        row["posterior"] = round(float(row["posterior"]), 8)
        row["visual_score"] = round(float(row["visual_score"]), 6)
        row["morphometric_log_score"] = round(float(row["morphometric_log_score"]), 6)
        row["count_prior"] = round(float(row["count_prior"]), 6)
        row["logit"] = round(float(row["logit"]), 6)
    return posterior


def decide_nonparametric_action(
    posterior: list[dict[str, Any]],
    config: NonparametricIdentityConfig,
) -> dict[str, Any]:
    if not posterior:
        return {
            "action": "manual_review",
            "display_id": "UNKNOWN",
            "review_required": True,
            "reason": "empty_posterior",
        }
    known = [row for row in posterior if row.get("state") == "known_identity"]
    new_row = next((row for row in posterior if row.get("state") == "new_identity"), None)
    best_known = known[0] if known else None
    second_known = known[1] if len(known) > 1 else {"posterior": 0.0}
    new_posterior = float(new_row.get("posterior", 0.0)) if new_row else 0.0

    if new_posterior >= config.new_posterior_threshold:
        return {
            "action": "enroll_or_review_new_identity",
            "display_id": "NEW",
            "review_required": True,
            "reason": "dirichlet_process_new_identity_posterior",
            "new_posterior": round(new_posterior, 8),
        }
    if best_known is None:
        return {
            "action": "manual_review",
            "display_id": "UNKNOWN",
            "review_required": True,
            "reason": "no_known_candidate",
            "new_posterior": round(new_posterior, 8),
        }
    margin = float(best_known["posterior"]) - float(second_known.get("posterior", 0.0))
    if (
        float(best_known["posterior"]) >= config.auto_accept_posterior
        and margin >= config.min_margin
        and new_posterior <= config.max_new_posterior_for_accept
    ):
        return {
            "action": "auto_accept_active_identity",
            "display_id": best_known["fish_id"],
            "review_required": False,
            "reason": "high_known_posterior_low_new_posterior",
            "new_posterior": round(new_posterior, 8),
            "known_margin": round(margin, 8),
        }
    return {
        "action": "manual_review",
        "display_id": best_known["fish_id"],
        "review_required": True,
        "reason": "ambiguous_known_or_new_posterior",
        "new_posterior": round(new_posterior, 8),
        "known_margin": round(margin, 8),
    }
