from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fish_industrial.geometry import FISH_TRAIT_FIELDS
from fish_industrial.utils import read_json, write_json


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
    aliases = {
        "total_length_cm": ["length_cm", "total_length"],
        "body_height_cm": ["width_cm", "body_height"],
        "width_cm": ["width_cm"],
        "body_length_cm": ["body_length"],
        "caudal_peduncle_length_cm": ["caudal_peduncle_length"],
        "caudal_peduncle_height_cm": ["caudal_peduncle_height"],
        "eye_diameter_cm": ["eye_diameter"],
    }
    for name in aliases.get(field, []):
        if name in inst:
            return _as_float(inst[name])
    return None


def _load_priors(path: Path | None) -> dict[str, dict[str, Any]]:
    if not path or not path.exists():
        return {}
    payload = read_json(path)
    return payload.get("priors", {})


def _init_state(
    protocol: dict[str, Any],
    priors: dict[str, dict[str, Any]],
    active_ids: list[str],
    prior_strength: float,
) -> dict[str, dict[str, Any]]:
    samples = protocol.get("samples_per_active_identity") or {}
    states: dict[str, dict[str, Any]] = {}
    for fish_id in active_ids:
        raw_prior = priors.get(fish_id, {})
        trait_stats = {}
        for field in FISH_TRAIT_FIELDS:
            stat = (raw_prior.get("traits") or {}).get(field, {})
            if stat.get("mean") is not None:
                trait_stats[field] = {
                    "mean": float(stat.get("mean")),
                    "std": max(float(stat.get("std") or 0.05), 0.05),
                    "n": int(raw_prior.get("observations") or samples.get(fish_id) or prior_strength),
                }
        states[fish_id] = {
            "fish_id": fish_id,
            "status": "active",
            "observations": int(samples.get(fish_id) or raw_prior.get("observations") or prior_strength),
            "accepted_updates": 0,
            "traits": trait_stats,
            "confusions": defaultdict(int),
        }
    return states


def _morphometric_log_score(inst: dict[str, Any], state: dict[str, Any]) -> tuple[float, int]:
    penalties: list[float] = []
    for field, stat in (state.get("traits") or {}).items():
        value = _trait_value(inst, field)
        if value is None:
            continue
        std = max(float(stat.get("std") or 0.05), 0.05)
        z = (value - float(stat.get("mean", value))) / std
        penalties.append(z * z)
    if not penalties:
        return 0.0, 0
    return -0.5 * float(sum(penalties) / len(penalties)), len(penalties)


def _score_for_id(topk: list[dict[str, Any]], fish_id: str) -> float:
    for row in topk:
        if str(row.get("fish_id")) == fish_id:
            return float(row.get("score") or 0.0)
    return 0.0


def _posterior(
    inst: dict[str, Any],
    states: dict[str, dict[str, Any]],
    visual_weight: float,
    morphometric_weight: float,
    history_weight: float,
    prior_strength: float,
) -> list[dict[str, Any]]:
    topk = inst.get("topk") or []
    total_obs = sum(max(float(state.get("observations") or 0.0), 0.0) for state in states.values())
    total_obs += prior_strength * max(len(states), 1)
    logits: list[dict[str, Any]] = []
    for fish_id, state in sorted(states.items()):
        visual_score = _score_for_id(topk, fish_id)
        morph_score, morph_fields = _morphometric_log_score(inst, state)
        history_prior = (float(state.get("observations") or 0.0) + prior_strength) / max(total_obs, 1e-9)
        logit = visual_weight * visual_score + morphometric_weight * morph_score + history_weight * math.log(history_prior)
        logits.append(
            {
                "fish_id": fish_id,
                "visual_score": visual_score,
                "morphometric_log_score": morph_score,
                "morphometric_fields": morph_fields,
                "history_prior": history_prior,
                "logit": logit,
            }
        )
    if not logits:
        return []
    max_logit = max(row["logit"] for row in logits)
    denom = sum(math.exp(row["logit"] - max_logit) for row in logits)
    out = []
    for row in logits:
        post = math.exp(row["logit"] - max_logit) / max(denom, 1e-12)
        out.append(
            {
                "fish_id": row["fish_id"],
                "posterior": round(post, 8),
                "visual_score": round(row["visual_score"], 6),
                "morphometric_log_score": round(row["morphometric_log_score"], 6),
                "morphometric_fields": row["morphometric_fields"],
                "history_prior": round(row["history_prior"], 8),
                "logit": round(row["logit"], 6),
            }
        )
    return sorted(out, key=lambda row: row["posterior"], reverse=True)


def _posterior_margin(posterior: list[dict[str, Any]]) -> float:
    if not posterior:
        return 0.0
    if len(posterior) == 1:
        return float(posterior[0]["posterior"])
    return float(posterior[0]["posterior"]) - float(posterior[1]["posterior"])


def _event_label(inst: dict[str, Any], active_ids: set[str], new_ids: set[str], retired_ids: set[str]) -> str:
    source = str(inst.get("source_fish_id") or "")
    if source in active_ids:
        return "active_known"
    if source in new_ids:
        return "new_unenrolled"
    if source in retired_ids:
        return "retired_identity"
    return "unknown_event"


def _update_state(state: dict[str, Any], inst: dict[str, Any], ema: float) -> None:
    state["observations"] = int(state.get("observations") or 0) + 1
    state["accepted_updates"] = int(state.get("accepted_updates") or 0) + 1
    traits = state.setdefault("traits", {})
    for field in FISH_TRAIT_FIELDS:
        value = _trait_value(inst, field)
        if value is None:
            continue
        if field not in traits:
            traits[field] = {"mean": value, "std": max(abs(value) * 0.03, 0.05), "n": 1}
            continue
        stat = traits[field]
        old_mean = float(stat.get("mean") or value)
        new_mean = ema * old_mean + (1.0 - ema) * value
        # Conservative online dispersion: keep at least 3% CV and react to residuals.
        residual = abs(value - new_mean)
        old_std = float(stat.get("std") or 0.05)
        stat["mean"] = round(new_mean, 6)
        stat["std"] = round(max(ema * old_std + (1.0 - ema) * residual, abs(new_mean) * 0.03, 0.05), 6)
        stat["n"] = int(stat.get("n") or 0) + 1


def _decision(
    posterior: list[dict[str, Any]],
    inst: dict[str, Any],
    threshold: float,
    auto_accept_posterior: float,
    min_margin: float,
) -> dict[str, Any]:
    top_score = float(inst.get("score") or (inst.get("topk") or [{}])[0].get("score") or 0.0)
    if not posterior:
        return {
            "action": "manual_review",
            "display_id": "UNKNOWN",
            "reason": "no_active_identity_state",
            "review_required": True,
        }
    best = posterior[0]
    margin = _posterior_margin(posterior)
    if top_score < threshold:
        return {
            "action": "enroll_or_review_new_identity",
            "display_id": "UNKNOWN",
            "reason": "below_open_cohort_known_threshold",
            "review_required": True,
        }
    if float(best["posterior"]) >= auto_accept_posterior and margin >= min_margin:
        return {
            "action": "auto_accept",
            "display_id": best["fish_id"],
            "reason": "online_posterior_high_and_separated",
            "review_required": False,
        }
    return {
        "action": "manual_review",
        "display_id": best["fish_id"],
        "reason": "online_posterior_ambiguous",
        "review_required": True,
    }


def _iter_result_files(results: Path) -> list[Path]:
    return sorted(results.glob("*.json"), key=lambda p: p.name)


def evaluate_online_filter(
    results: str | Path,
    event_protocol: str | Path,
    output: str | Path,
    priors: str | Path | None = None,
    visual_weight: float = 8.0,
    morphometric_weight: float = 1.0,
    history_weight: float = 0.5,
    prior_strength: float = 4.0,
    state_ema: float = 0.95,
    auto_accept_posterior: float = 0.90,
    min_margin: float = 0.15,
) -> dict[str, Any]:
    results = Path(results)
    event_protocol = Path(event_protocol)
    output = Path(output)
    output_results = output / "results"
    if output.exists():
        shutil.rmtree(output)
    output_results.mkdir(parents=True, exist_ok=True)

    protocol = read_json(event_protocol)
    prior_payload = _load_priors(Path(priors) if priors else None)
    active_ids = [str(x) for x in protocol.get("active_ids", [])]
    new_ids = {str(x) for x in protocol.get("new_ids", [])}
    retired_ids = {str(x) for x in protocol.get("retired_ids", [])}
    states = _init_state(protocol, prior_payload, active_ids, prior_strength)
    threshold = float(protocol.get("threshold") or 0.0)

    rows: list[dict[str, Any]] = []
    action_counts: Counter[str] = Counter()
    reason_counts: Counter[str] = Counter()
    event_counts: Counter[str] = Counter()
    event_safe_counts: Counter[str] = Counter()
    posterior_margins: list[float] = []
    unsafe_auto_accept = 0
    active_auto_accept = 0
    active_auto_accept_correct = 0
    active_review = 0
    state_updates = 0
    confusion_pairs: Counter[str] = Counter()

    active_set = set(active_ids)
    for path in _iter_result_files(results):
        payload = read_json(path)
        enriched_instances = []
        for inst in sorted(payload.get("instances", []), key=lambda row: int(row.get("instance_id") or 0)):
            posterior = _posterior(
                inst,
                states,
                visual_weight=visual_weight,
                morphometric_weight=morphometric_weight,
                history_weight=history_weight,
                prior_strength=prior_strength,
            )
            decision = _decision(
                posterior,
                inst,
                threshold=threshold,
                auto_accept_posterior=auto_accept_posterior,
                min_margin=min_margin,
            )
            event = _event_label(inst, active_set, new_ids, retired_ids)
            source = str(inst.get("source_fish_id") or "")
            display_id = str(decision["display_id"])
            action = str(decision["action"])
            margin = _posterior_margin(posterior)
            posterior_margins.append(margin)
            action_counts[action] += 1
            reason_counts[str(decision["reason"])] += 1
            event_counts[event] += 1

            is_safe = False
            if event == "active_known":
                if action == "auto_accept":
                    active_auto_accept += 1
                    if display_id == source:
                        active_auto_accept_correct += 1
                        is_safe = True
                        _update_state(states[display_id], inst, state_ema)
                        state_updates += 1
                    else:
                        unsafe_auto_accept += 1
                        if source and display_id:
                            confusion_pairs[f"{source}->{display_id}"] += 1
                else:
                    active_review += 1
                    is_safe = True
            else:
                if action == "auto_accept":
                    unsafe_auto_accept += 1
                    if source and display_id:
                        confusion_pairs[f"{source}->{display_id}"] += 1
                else:
                    is_safe = True
            if is_safe:
                event_safe_counts[event] += 1

            enriched = dict(inst)
            enriched["online_bayesian_posterior"] = posterior
            enriched["online_bayesian_top_id"] = posterior[0]["fish_id"] if posterior else "UNKNOWN"
            enriched["online_bayesian_top_posterior"] = posterior[0]["posterior"] if posterior else 0.0
            enriched["online_bayesian_margin"] = round(margin, 8)
            enriched["online_bayesian_action"] = action
            enriched["online_bayesian_display_id"] = display_id
            enriched["online_bayesian_reason"] = decision["reason"]
            enriched["online_bayesian_event_label"] = event
            enriched["online_bayesian_review_required"] = bool(decision["review_required"])
            enriched_instances.append(enriched)

            rows.append(
                {
                    "image": enriched.get("image", payload.get("image", "")),
                    "frame_id": enriched.get("frame_id", payload.get("frame_id", "")),
                    "instance_id": enriched.get("instance_id", ""),
                    "source_fish_id": source,
                    "event_label": event,
                    "top_id": enriched["online_bayesian_top_id"],
                    "display_id": display_id,
                    "action": action,
                    "reason": decision["reason"],
                    "posterior": enriched["online_bayesian_top_posterior"],
                    "margin": enriched["online_bayesian_margin"],
                    "score": enriched.get("score", ""),
                    "safe_action": is_safe,
                    "posterior_json": json.dumps(posterior[:5], ensure_ascii=False),
                }
            )
        payload["instances"] = enriched_instances
        write_json(output_results / path.name, payload)

    decision_csv = output / "online_bayesian_filter_decisions.csv"
    with decision_csv.open("w", encoding="utf-8-sig", newline="") as f:
        if rows:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    state_json = {
        fish_id: {
            "fish_id": fish_id,
            "status": state.get("status"),
            "observations": state.get("observations"),
            "accepted_updates": state.get("accepted_updates"),
            "traits": state.get("traits"),
            "confusions": dict(state.get("confusions") or {}),
        }
        for fish_id, state in sorted(states.items())
    }
    write_json(output / "online_identity_states.json", {"states": state_json})

    instances = len(rows)
    active_instances = event_counts.get("active_known", 0)
    non_active_instances = instances - active_instances
    summary = {
        "results": str(results),
        "event_protocol": str(event_protocol),
        "priors": str(priors) if priors else None,
        "output": str(output),
        "scope_note": "Online Bayesian identity filter over the existing open-cohort event stream. It updates active identity states from auto-accepted observations and routes low-confidence or non-active observations to review/enrollment; it is not a multi-month farm validation.",
        "active_ids": active_ids,
        "new_ids": sorted(new_ids),
        "retired_ids": sorted(retired_ids),
        "instances": instances,
        "active_instances": active_instances,
        "non_active_instances": non_active_instances,
        "threshold": threshold,
        "visual_weight": visual_weight,
        "morphometric_weight": morphometric_weight,
        "history_weight": history_weight,
        "prior_strength": prior_strength,
        "state_ema": state_ema,
        "auto_accept_posterior": auto_accept_posterior,
        "min_margin": min_margin,
        "action_counts": dict(action_counts),
        "reason_counts": dict(reason_counts),
        "event_counts": dict(event_counts),
        "event_safe_counts": dict(event_safe_counts),
        "active_auto_accept_accuracy": round(active_auto_accept_correct / active_auto_accept, 6)
        if active_auto_accept
        else None,
        "active_auto_accept_rate": round(active_auto_accept / active_instances, 6) if active_instances else None,
        "active_review_rate": round(active_review / active_instances, 6) if active_instances else None,
        "unsafe_auto_accept_count": unsafe_auto_accept,
        "unsafe_auto_accept_rate": round(unsafe_auto_accept / instances, 6) if instances else None,
        "non_active_safe_routing_rate": round(
            sum(event_safe_counts.get(k, 0) for k in ["new_unenrolled", "retired_identity", "unknown_event"])
            / non_active_instances,
            6,
        )
        if non_active_instances
        else None,
        "safe_action_rate": round(sum(event_safe_counts.values()) / instances, 6) if instances else None,
        "state_updates": state_updates,
        "state_updates_by_id": {fish_id: state.get("accepted_updates", 0) for fish_id, state in sorted(states.items())},
        "mean_posterior_margin": round(sum(posterior_margins) / len(posterior_margins), 6)
        if posterior_margins
        else None,
        "confusion_pairs": dict(confusion_pairs),
        "outputs": {
            "summary_json": str(output / "online_bayesian_filter_summary.json"),
            "decision_csv": str(decision_csv),
            "state_json": str(output / "online_identity_states.json"),
            "report": str(output / "online_bayesian_filter_report.md"),
        },
    }
    write_json(output / "online_bayesian_filter_summary.json", summary)
    _write_report(output / "online_bayesian_filter_report.md", summary)
    return summary


def _write_report(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# Online Bayesian Identity Filter Evaluation",
        "",
        summary["scope_note"],
        "",
        "## Protocol",
        "",
        f"- Active IDs: {', '.join(summary['active_ids']) or 'none'}",
        f"- New IDs: {', '.join(summary['new_ids']) or 'none'}",
        f"- Retired IDs: {', '.join(summary['retired_ids']) or 'none'}",
        f"- Instances: {summary['instances']}",
        f"- Threshold: {summary['threshold']}",
        "",
        "## Metrics",
        "",
        f"- Active auto-accept accuracy: {summary['active_auto_accept_accuracy']}",
        f"- Active auto-accept rate: {summary['active_auto_accept_rate']}",
        f"- Active review rate: {summary['active_review_rate']}",
        f"- Non-active safe routing rate: {summary['non_active_safe_routing_rate']}",
        f"- Unsafe auto-accept rate: {summary['unsafe_auto_accept_rate']}",
        f"- Safe action rate: {summary['safe_action_rate']}",
        f"- State updates: {summary['state_updates']}",
        f"- Mean posterior margin: {summary['mean_posterior_margin']}",
        "",
        "## Action Counts",
        "",
    ]
    for key, value in sorted(summary["action_counts"].items()):
        lines.append(f"- {key}: {value}")
    lines.extend(["", "## State Updates By ID", ""])
    for key, value in sorted(summary["state_updates_by_id"].items()):
        lines.append(f"- {key}: {value}")
    lines.extend(["", "## Scope Boundary", ""])
    lines.append(
        "This evaluates the online filtering and state-update mechanics on the demo open-cohort event stream. "
        "Claims about month-scale growth adaptation require real longitudinal data."
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default=str(ROOT / "outputs/open_cohort_event_eval/inference/results"))
    parser.add_argument("--event-protocol", default=str(ROOT / "outputs/open_cohort_event_eval/open_cohort_event_protocol.json"))
    parser.add_argument("--priors", default=str(ROOT / "outputs/morphometric_identity_priors/morphometric_identity_priors.json"))
    parser.add_argument("--output", default=str(ROOT / "outputs/online_bayesian_filter_eval"))
    parser.add_argument("--visual-weight", type=float, default=8.0)
    parser.add_argument("--morphometric-weight", type=float, default=1.0)
    parser.add_argument("--history-weight", type=float, default=0.5)
    parser.add_argument("--prior-strength", type=float, default=4.0)
    parser.add_argument("--state-ema", type=float, default=0.95)
    parser.add_argument("--auto-accept-posterior", type=float, default=0.90)
    parser.add_argument("--min-margin", type=float, default=0.15)
    args = parser.parse_args()
    print(
        json.dumps(
            evaluate_online_filter(
                results=args.results,
                event_protocol=args.event_protocol,
                priors=args.priors,
                output=args.output,
                visual_weight=args.visual_weight,
                morphometric_weight=args.morphometric_weight,
                history_weight=args.history_weight,
                prior_strength=args.prior_strength,
                state_ema=args.state_ema,
                auto_accept_posterior=args.auto_accept_posterior,
                min_margin=args.min_margin,
            ),
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
