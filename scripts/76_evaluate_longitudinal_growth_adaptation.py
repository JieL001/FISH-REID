from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import sys
from copy import deepcopy
from pathlib import Path
from statistics import mean
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fish_industrial.geometry import FISH_TRAIT_FIELDS
from fish_industrial.utils import read_json, write_json


GROWTH_TRAIT_FIELDS = {
    "total_length_cm",
    "body_length_cm",
    "body_height_cm",
    "caudal_peduncle_length_cm",
    "caudal_peduncle_height_cm",
    "width_cm",
}


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _iter_instances(results: Path, active_ids: set[str]) -> list[dict[str, Any]]:
    instances: list[dict[str, Any]] = []
    for path in sorted(results.glob("*.json")):
        payload = read_json(path)
        for inst in payload.get("instances", []):
            source = str(inst.get("source_fish_id") or "")
            if source in active_ids:
                instances.append(deepcopy(inst))
    return instances


def _load_active_priors(priors_path: Path, active_ids: set[str]) -> dict[str, dict[str, Any]]:
    payload = read_json(priors_path)
    out: dict[str, dict[str, Any]] = {}
    for fish_id, raw in (payload.get("priors") or {}).items():
        if str(fish_id) not in active_ids:
            continue
        out[str(fish_id)] = {
            "fish_id": str(fish_id),
            "observations": int(raw.get("observations") or 1),
            "accepted_updates": 0,
            "traits": deepcopy(raw.get("traits") or {}),
        }
    return out


def _trait_value(inst: dict[str, Any], field: str) -> float | None:
    geometry = inst.get("geometry") or {}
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


def _score_for_id(topk: list[dict[str, Any]], fish_id: str) -> float:
    for row in topk:
        if str(row.get("fish_id") or row.get("id")) == fish_id:
            return _as_float(row.get("score"))
    return 0.0


def _nearest_competitor(true_id: str, states: dict[str, dict[str, Any]]) -> str:
    best_id = ""
    best_dist = float("inf")
    true_traits = (states.get(true_id) or {}).get("traits") or {}
    for fish_id, state in states.items():
        if fish_id == true_id:
            continue
        penalties = []
        for field in ("total_length_cm", "body_height_cm", "width_cm"):
            a = (true_traits.get(field) or {}).get("mean")
            b = ((state.get("traits") or {}).get(field) or {}).get("mean")
            if a is not None and b is not None:
                penalties.append((float(a) - float(b)) ** 2)
        dist = sum(penalties) if penalties else 0.0
        if dist < best_dist:
            best_dist = dist
            best_id = fish_id
    return best_id


def _apply_growth_and_visual_drift(
    inst: dict[str, Any],
    month: int,
    months: int,
    states: dict[str, dict[str, Any]],
    monthly_growth_rate: float,
    visual_decay_per_month: float,
    competitor_boost_per_month: float,
) -> dict[str, Any]:
    out = deepcopy(inst)
    true_id = str(out.get("source_fish_id") or "")
    growth_factor = 1.0 + monthly_growth_rate * month
    geometry = deepcopy(out.get("geometry") or {})
    for field in FISH_TRAIT_FIELDS:
        if field not in geometry:
            continue
        value = _as_float(geometry[field])
        if field in GROWTH_TRAIT_FIELDS:
            geometry[field] = round(value * growth_factor, 6)
        elif field == "eye_diameter_cm":
            geometry[field] = round(value * (1.0 + 0.25 * monthly_growth_rate * month), 6)
    out["geometry"] = geometry
    if "length_cm" in out:
        out["length_cm"] = round(_as_float(out["length_cm"]) * growth_factor, 6)
    if "width_cm" in out:
        out["width_cm"] = round(_as_float(out["width_cm"]) * growth_factor, 6)

    competitor = _nearest_competitor(true_id, states)
    topk_map: dict[str, float] = {}
    for row in out.get("topk") or []:
        fish_id = str(row.get("fish_id") or row.get("id"))
        topk_map[fish_id] = max(topk_map.get(fish_id, 0.0), _as_float(row.get("score")))
    if true_id:
        original = max(topk_map.get(true_id, _as_float(out.get("score"))), 0.05)
        topk_map[true_id] = max(0.05, original - visual_decay_per_month * month)
    if competitor:
        topk_map[competitor] = min(0.995, topk_map.get(competitor, 0.15) + competitor_boost_per_month * month)
    ranked = sorted(topk_map.items(), key=lambda item: item[1], reverse=True)
    out["topk"] = [{"fish_id": fish_id, "score": round(score, 6)} for fish_id, score in ranked]
    out["predicted_id"] = ranked[0][0] if ranked else "UNKNOWN"
    out["score"] = round(ranked[0][1], 6) if ranked else 0.0
    out["longitudinal_month"] = month
    out["longitudinal_growth_factor"] = round(growth_factor, 6)
    out["longitudinal_competitor"] = competitor
    out["longitudinal_progress"] = round(month / max(months, 1), 6)
    return out


def _morphometric_log_score(inst: dict[str, Any], state: dict[str, Any]) -> tuple[float, int]:
    penalties = []
    for field, stat in (state.get("traits") or {}).items():
        value = _trait_value(inst, field)
        if value is None:
            continue
        std = max(_as_float(stat.get("std"), 0.05), 0.05)
        z = (value - _as_float(stat.get("mean"), value)) / std
        penalties.append(z * z)
    if not penalties:
        return 0.0, 0
    return -0.5 * float(sum(penalties) / len(penalties)), len(penalties)


def _posterior(
    inst: dict[str, Any],
    states: dict[str, dict[str, Any]],
    visual_weight: float,
    morphometric_weight: float,
    history_weight: float,
    prior_strength: float,
) -> list[dict[str, Any]]:
    total_obs = sum(max(float(state.get("observations") or 0.0), 0.0) for state in states.values())
    total_obs += prior_strength * max(len(states), 1)
    logits = []
    for fish_id, state in sorted(states.items()):
        visual_score = _score_for_id(inst.get("topk") or [], fish_id)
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
        posterior = math.exp(row["logit"] - max_logit) / max(denom, 1e-12)
        out.append(
            {
                "fish_id": row["fish_id"],
                "posterior": posterior,
                "visual_score": row["visual_score"],
                "morphometric_log_score": row["morphometric_log_score"],
                "morphometric_fields": row["morphometric_fields"],
                "history_prior": row["history_prior"],
                "logit": row["logit"],
            }
        )
    return sorted(out, key=lambda row: row["posterior"], reverse=True)


def _margin(posterior: list[dict[str, Any]]) -> float:
    if not posterior:
        return 0.0
    if len(posterior) == 1:
        return float(posterior[0]["posterior"])
    return float(posterior[0]["posterior"]) - float(posterior[1]["posterior"])


def _visual_margin(topk: list[dict[str, Any]]) -> float:
    if not topk:
        return 0.0
    first = _as_float(topk[0].get("score"))
    second = _as_float(topk[1].get("score")) if len(topk) > 1 else 0.0
    return first - second


def _decision(
    posterior: list[dict[str, Any]],
    topk: list[dict[str, Any]],
    auto_accept_posterior: float,
    min_margin: float,
    min_visual_margin: float,
) -> dict[str, Any]:
    if not posterior:
        return {"action": "manual_review", "display_id": "UNKNOWN", "review_required": True}
    best = posterior[0]
    margin = _margin(posterior)
    visual_top_id = str(topk[0].get("fish_id") or topk[0].get("id") or "UNKNOWN") if topk else "UNKNOWN"
    visual_margin = _visual_margin(topk)
    if (
        float(best["posterior"]) >= auto_accept_posterior
        and margin >= min_margin
        and visual_top_id == best["fish_id"]
        and visual_margin >= min_visual_margin
    ):
        return {"action": "auto_accept", "display_id": best["fish_id"], "review_required": False}
    return {
        "action": "manual_review",
        "display_id": best["fish_id"],
        "review_required": True,
        "visual_margin": round(visual_margin, 8),
    }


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
        old_mean = _as_float(stat.get("mean"), value)
        old_std = max(_as_float(stat.get("std"), 0.05), 0.05)
        new_mean = ema * old_mean + (1.0 - ema) * value
        residual = abs(value - new_mean)
        stat["mean"] = round(new_mean, 6)
        stat["std"] = round(max(ema * old_std + (1.0 - ema) * residual, abs(new_mean) * 0.03, 0.05), 6)
        stat["n"] = int(stat.get("n") or 0) + 1


def _rate(count: int, denom: int) -> float | None:
    return round(count / denom, 6) if denom else None


def _mean(values: list[float]) -> float | None:
    return round(float(mean(values)), 6) if values else None


def evaluate_longitudinal_growth(
    results: str | Path,
    event_protocol: str | Path,
    priors: str | Path,
    output: str | Path,
    months: int = 6,
    monthly_growth_rate: float = 0.015,
    visual_decay_per_month: float = 0.035,
    competitor_boost_per_month: float = 0.025,
    visual_weight: float = 8.0,
    morphometric_weight: float = 1.0,
    history_weight: float = 0.5,
    prior_strength: float = 4.0,
    state_ema: float = 0.85,
    auto_accept_posterior: float = 0.90,
    min_margin: float = 0.15,
    min_visual_margin: float = 0.10,
) -> dict[str, Any]:
    results = Path(results)
    event_protocol = Path(event_protocol)
    priors = Path(priors)
    output = Path(output)
    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=True)

    protocol = read_json(event_protocol)
    active_ids = set(str(x) for x in protocol.get("active_ids", []))
    base_instances = _iter_instances(results, active_ids)
    base_states = _load_active_priors(priors, active_ids)
    static_states = deepcopy(base_states)
    adaptive_states = deepcopy(base_states)

    rows: list[dict[str, Any]] = []
    month_stats: dict[int, dict[str, int | list[float]]] = {}
    static_auto = static_correct = static_unsafe = static_review = 0
    adaptive_auto = adaptive_correct = adaptive_unsafe = adaptive_review = 0
    static_margins: list[float] = []
    adaptive_margins: list[float] = []
    state_updates = 0

    for month in range(months + 1):
        month_stats[month] = {
            "instances": 0,
            "static_auto_accept": 0,
            "static_correct": 0,
            "static_review": 0,
            "adaptive_auto_accept": 0,
            "adaptive_correct": 0,
            "adaptive_review": 0,
            "adaptive_state_updates": 0,
            "static_margins": [],
            "adaptive_margins": [],
        }
        for inst in base_instances:
            drifted = _apply_growth_and_visual_drift(
                inst,
                month=month,
                months=months,
                states=base_states,
                monthly_growth_rate=monthly_growth_rate,
                visual_decay_per_month=visual_decay_per_month,
                competitor_boost_per_month=competitor_boost_per_month,
            )
            true_id = str(drifted.get("source_fish_id") or "")

            static_post = _posterior(
                drifted, static_states, visual_weight, morphometric_weight, history_weight, prior_strength
            )
            adaptive_post = _posterior(
                drifted, adaptive_states, visual_weight, morphometric_weight, history_weight, prior_strength
            )
            static_dec = _decision(
                static_post, drifted.get("topk") or [], auto_accept_posterior, min_margin, min_visual_margin
            )
            adaptive_dec = _decision(
                adaptive_post, drifted.get("topk") or [], auto_accept_posterior, min_margin, min_visual_margin
            )
            static_margin = _margin(static_post)
            adaptive_margin = _margin(adaptive_post)
            static_margins.append(static_margin)
            adaptive_margins.append(adaptive_margin)

            month_row = month_stats[month]
            month_row["instances"] = int(month_row["instances"]) + 1
            month_row["static_margins"].append(static_margin)  # type: ignore[union-attr]
            month_row["adaptive_margins"].append(adaptive_margin)  # type: ignore[union-attr]

            static_is_auto = static_dec["action"] == "auto_accept"
            adaptive_is_auto = adaptive_dec["action"] == "auto_accept"
            static_is_correct = static_is_auto and static_dec["display_id"] == true_id
            adaptive_is_correct = adaptive_is_auto and adaptive_dec["display_id"] == true_id
            if static_is_auto:
                static_auto += 1
                month_row["static_auto_accept"] = int(month_row["static_auto_accept"]) + 1
                if static_is_correct:
                    static_correct += 1
                    month_row["static_correct"] = int(month_row["static_correct"]) + 1
                else:
                    static_unsafe += 1
            else:
                static_review += 1
                month_row["static_review"] = int(month_row["static_review"]) + 1
            if adaptive_is_auto:
                adaptive_auto += 1
                month_row["adaptive_auto_accept"] = int(month_row["adaptive_auto_accept"]) + 1
                if adaptive_is_correct:
                    adaptive_correct += 1
                    month_row["adaptive_correct"] = int(month_row["adaptive_correct"]) + 1
                    _update_state(adaptive_states[true_id], drifted, state_ema)
                    state_updates += 1
                    month_row["adaptive_state_updates"] = int(month_row["adaptive_state_updates"]) + 1
                else:
                    adaptive_unsafe += 1
            else:
                adaptive_review += 1
                month_row["adaptive_review"] = int(month_row["adaptive_review"]) + 1

            rows.append(
                {
                    "month": month,
                    "image": drifted.get("image", ""),
                    "frame_id": drifted.get("frame_id", ""),
                    "instance_id": drifted.get("instance_id", ""),
                    "true_id": true_id,
                    "growth_factor": drifted["longitudinal_growth_factor"],
                    "competitor": drifted.get("longitudinal_competitor", ""),
                    "visual_top_id": (drifted.get("topk") or [{}])[0].get("fish_id", "UNKNOWN"),
                    "visual_top_score": (drifted.get("topk") or [{}])[0].get("score", 0.0),
                    "static_top_id": static_post[0]["fish_id"] if static_post else "UNKNOWN",
                    "static_top_posterior": round(static_post[0]["posterior"], 8) if static_post else 0.0,
                    "static_margin": round(static_margin, 8),
                    "static_action": static_dec["action"],
                    "static_display_id": static_dec["display_id"],
                    "static_correct_auto_accept": static_is_correct,
                    "adaptive_top_id": adaptive_post[0]["fish_id"] if adaptive_post else "UNKNOWN",
                    "adaptive_top_posterior": round(adaptive_post[0]["posterior"], 8) if adaptive_post else 0.0,
                    "adaptive_margin": round(adaptive_margin, 8),
                    "adaptive_action": adaptive_dec["action"],
                    "adaptive_display_id": adaptive_dec["display_id"],
                    "adaptive_correct_auto_accept": adaptive_is_correct,
                }
            )

    decision_csv = output / "longitudinal_growth_adaptation_decisions.csv"
    with decision_csv.open("w", encoding="utf-8-sig", newline="") as f:
        if rows:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    month_rows = []
    for month, stat in sorted(month_stats.items()):
        instances = int(stat["instances"])
        month_rows.append(
            {
                "month": month,
                "instances": instances,
                "static_auto_accept_rate": _rate(int(stat["static_auto_accept"]), instances),
                "static_auto_accept_accuracy": _rate(int(stat["static_correct"]), int(stat["static_auto_accept"])),
                "static_review_rate": _rate(int(stat["static_review"]), instances),
                "adaptive_auto_accept_rate": _rate(int(stat["adaptive_auto_accept"]), instances),
                "adaptive_auto_accept_accuracy": _rate(
                    int(stat["adaptive_correct"]), int(stat["adaptive_auto_accept"])
                ),
                "adaptive_review_rate": _rate(int(stat["adaptive_review"]), instances),
                "adaptive_state_updates": int(stat["adaptive_state_updates"]),
                "static_mean_margin": _mean(stat["static_margins"]),  # type: ignore[arg-type]
                "adaptive_mean_margin": _mean(stat["adaptive_margins"]),  # type: ignore[arg-type]
            }
        )
    month_csv = output / "longitudinal_growth_adaptation_by_month.csv"
    with month_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(month_rows[0].keys()) if month_rows else [])
        if month_rows:
            writer.writeheader()
            writer.writerows(month_rows)

    instances = len(rows)
    summary = {
        "results": str(results),
        "event_protocol": str(event_protocol),
        "priors": str(priors),
        "output": str(output),
        "scope_note": "Synthetic longitudinal growth-drift stress test using the executable open-cohort event stream. This validates mechanics for adapting identity states under gradual body-size and visual-score drift; it is not a substitute for real multi-month farm data.",
        "active_ids": sorted(active_ids),
        "months": months,
        "monthly_growth_rate": monthly_growth_rate,
        "visual_decay_per_month": visual_decay_per_month,
        "competitor_boost_per_month": competitor_boost_per_month,
        "min_visual_margin": min_visual_margin,
        "instances": instances,
        "base_instances": len(base_instances),
        "static_auto_accept_rate": _rate(static_auto, instances),
        "static_auto_accept_accuracy": _rate(static_correct, static_auto),
        "static_review_rate": _rate(static_review, instances),
        "static_unsafe_auto_accept_rate": _rate(static_unsafe, instances),
        "static_mean_margin": _mean(static_margins),
        "adaptive_auto_accept_rate": _rate(adaptive_auto, instances),
        "adaptive_auto_accept_accuracy": _rate(adaptive_correct, adaptive_auto),
        "adaptive_review_rate": _rate(adaptive_review, instances),
        "adaptive_unsafe_auto_accept_rate": _rate(adaptive_unsafe, instances),
        "adaptive_mean_margin": _mean(adaptive_margins),
        "adaptive_state_updates": state_updates,
        "auto_accept_rate_delta": round(
            (_rate(adaptive_auto, instances) or 0.0) - (_rate(static_auto, instances) or 0.0), 6
        ),
        "review_rate_delta": round((_rate(adaptive_review, instances) or 0.0) - (_rate(static_review, instances) or 0.0), 6),
        "unsafe_auto_accept_rate_delta": round(
            (_rate(adaptive_unsafe, instances) or 0.0) - (_rate(static_unsafe, instances) or 0.0), 6
        ),
        "margin_delta": round((_mean(adaptive_margins) or 0.0) - (_mean(static_margins) or 0.0), 6),
        "by_month": month_rows,
        "outputs": {
            "summary_json": str(output / "longitudinal_growth_adaptation_summary.json"),
            "decision_csv": str(decision_csv),
            "month_csv": str(month_csv),
            "report": str(output / "longitudinal_growth_adaptation_report.md"),
        },
    }
    write_json(output / "longitudinal_growth_adaptation_summary.json", summary)
    _write_report(output / "longitudinal_growth_adaptation_report.md", summary)
    return summary


def _write_report(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# Longitudinal Growth Adaptation Stress Test",
        "",
        summary["scope_note"],
        "",
        "## Protocol",
        "",
        f"- Active IDs: {', '.join(summary['active_ids'])}",
        f"- Simulated months: {summary['months']}",
        f"- Monthly morphometric growth rate: {summary['monthly_growth_rate']}",
        f"- Visual true-ID decay per month: {summary['visual_decay_per_month']}",
        f"- Competitor score boost per month: {summary['competitor_boost_per_month']}",
        f"- Minimum visual margin for automatic acceptance: {summary['min_visual_margin']}",
        f"- Simulated observations: {summary['instances']}",
        "",
        "## Static vs Adaptive State",
        "",
        f"- Static auto-accept rate: {summary['static_auto_accept_rate']}",
        f"- Adaptive auto-accept rate: {summary['adaptive_auto_accept_rate']}",
        f"- Auto-accept rate delta: {summary['auto_accept_rate_delta']}",
        f"- Static review rate: {summary['static_review_rate']}",
        f"- Adaptive review rate: {summary['adaptive_review_rate']}",
        f"- Review rate delta: {summary['review_rate_delta']}",
        f"- Static unsafe auto-accept rate: {summary['static_unsafe_auto_accept_rate']}",
        f"- Adaptive unsafe auto-accept rate: {summary['adaptive_unsafe_auto_accept_rate']}",
        f"- Unsafe auto-accept rate delta: {summary['unsafe_auto_accept_rate_delta']}",
        f"- Static mean posterior margin: {summary['static_mean_margin']}",
        f"- Adaptive mean posterior margin: {summary['adaptive_mean_margin']}",
        f"- Posterior margin delta: {summary['margin_delta']}",
        f"- Adaptive state updates: {summary['adaptive_state_updates']}",
        "",
        "## Scope Boundary",
        "",
        "This is a controlled stress test for the online identity-state update mechanism. "
        "Real claims about month-scale fish growth, injury recovery, or cross-facility temporal drift require longitudinal farm data.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default=str(ROOT / "outputs/open_cohort_event_eval/inference/results"))
    parser.add_argument("--event-protocol", default=str(ROOT / "outputs/open_cohort_event_eval/open_cohort_event_protocol.json"))
    parser.add_argument("--priors", default=str(ROOT / "outputs/morphometric_identity_priors/morphometric_identity_priors.json"))
    parser.add_argument("--output", default=str(ROOT / "outputs/longitudinal_growth_adaptation_eval"))
    parser.add_argument("--months", type=int, default=6)
    parser.add_argument("--monthly-growth-rate", type=float, default=0.015)
    parser.add_argument("--visual-decay-per-month", type=float, default=0.035)
    parser.add_argument("--competitor-boost-per-month", type=float, default=0.025)
    parser.add_argument("--visual-weight", type=float, default=8.0)
    parser.add_argument("--morphometric-weight", type=float, default=1.0)
    parser.add_argument("--history-weight", type=float, default=0.5)
    parser.add_argument("--prior-strength", type=float, default=4.0)
    parser.add_argument("--state-ema", type=float, default=0.85)
    parser.add_argument("--auto-accept-posterior", type=float, default=0.90)
    parser.add_argument("--min-margin", type=float, default=0.15)
    parser.add_argument("--min-visual-margin", type=float, default=0.10)
    args = parser.parse_args()
    print(
        json.dumps(
            evaluate_longitudinal_growth(
                results=args.results,
                event_protocol=args.event_protocol,
                priors=args.priors,
                output=args.output,
                months=args.months,
                monthly_growth_rate=args.monthly_growth_rate,
                visual_decay_per_month=args.visual_decay_per_month,
                competitor_boost_per_month=args.competitor_boost_per_month,
                visual_weight=args.visual_weight,
                morphometric_weight=args.morphometric_weight,
                history_weight=args.history_weight,
                prior_strength=args.prior_strength,
                state_ema=args.state_ema,
                auto_accept_posterior=args.auto_accept_posterior,
                min_margin=args.min_margin,
                min_visual_margin=args.min_visual_margin,
            ),
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
