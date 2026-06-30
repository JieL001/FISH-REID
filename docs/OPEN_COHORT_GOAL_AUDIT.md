# Open-Cohort Research Goal Audit

This audit maps the current project state to the upgraded research target:
fish identity should not be treated only as fixed K-class crop classification.
The target is open-cohort, long-term identity maintenance with uncertainty,
new-individual handling, morphometric fusion, and risk-controlled decisions.

## Verification Commands

Run from `industrial_fish_measurement_reid/`:

```powershell
conda run -n cadl_cuda121 python scripts\check_project_readiness.py
```

Run portable-package smoke test from the repository root:

```powershell
conda run -n cadl_cuda121 powershell -ExecutionPolicy Bypass -File .\industrial_fish_measurement_reid\scripts\smoke_test_portable_release.ps1 -PackagePath .\industrial_fish_measurement_reid\dist\industrial_fish_measurement_reid_portable
```

The current smoke test passes and the portable package reports:

- `required_files_missing: []`
- `external_path_hits: []`
- `standalone_engineering_flow: true`
- `open_cohort_lifecycle_ready: true`
- `research_evidence_claims: 14`
- `research_evidence_verified_claims: 14`
- `research_evidence_missing_claims: []`
- `manuscript_claim_gate_present: true`
- `manuscript_claim_gate_ready: true`

## Requirement Coverage

| Target requirement | Current implementation | Evidence |
|---|---|---|
| Keep CLIP as a baseline or replaceable encoder, not the central scientific claim. | CADL/CLIP-ReID runtime and config are present, but encoder benchmarking is separated from the identity-maintenance method. | `configs/cadl_clipreid/`, `runtime/cadl_clipreid_runtime.py`, `scripts/61_evaluate_encoder_open_set.py` |
| Compare alternative visual encoders, including self-supervised visual features. | Common open-set protocol supports HSV, color-texture, optional DINOv2, and fish-domain SSL hooks. | `outputs/encoder_open_set_eval/`, `scripts/62_check_dinov2_encoder.py`, `scripts/63_train_fish_ssl_encoder.py` |
| Move from fixed K-class classification to open-set unknown handling. | Holdout identities are removed from gallery and evaluated as unknown instead of forced into known IDs. | `scripts/55_evaluate_open_set_holdout.py`, `outputs/open_set_holdout_eval/` |
| Use probabilistic identity representation on normalized embeddings. | vMF identity model represents fish by hyperspherical mean direction and concentration. | `scripts/56_build_vmf_identity_model.py`, `scripts/57_evaluate_vmf_open_set_holdout.py` |
| Maintain each fish as an online-updated identity state. | Online Bayesian identity filter updates active fish states and routes new/retired fish away from unsafe auto-acceptance. | `scripts/74_evaluate_online_bayesian_identity_filter.py`, `outputs/online_bayesian_filter_eval/` |
| Model new fish as a non-exhaustive posterior state. | A Dirichlet-process-style `NEW` state competes with active identity posteriors under alpha sensitivity, rather than only using a hard unknown threshold. | `src/fish_industrial/nonparametric_identity.py`, `scripts/80_evaluate_nonparametric_open_cohort.py`, `outputs/nonparametric_open_cohort_eval/` |
| Support new fish enrollment and retired fish handling. | Open-cohort event protocol includes active, new, and retired identities. | `scripts/67_evaluate_open_cohort_events.py`, `outputs/open_cohort_event_eval/` |
| Fuse visual identity with morphometric history. | Bayesian fusion combines visual scores with length/width priors; ambiguity stress tests quantify when morphometrics help. | `scripts/52_build_morphometric_identity_priors.py`, `scripts/53_apply_bayesian_identity_fusion.py`, `scripts/70_evaluate_morphometric_fusion_effect.py`, `scripts/71_evaluate_morphometric_ambiguity_challenge.py` |
| Use anatomy-canonicalized identity input rather than raw crop only. | Fish crops can be canonicalized by head-tail and body-width keypoints; raw and canonical inputs are evaluated under the same open-set protocol. | `src/fish_industrial/canonicalization.py`, `scripts/58_export_canonical_dataset.py`, `scripts/59_evaluate_canonicalization_open_set.py` |
| Represent identity as a canonical surface-texture field. | Per-fish canonical texture fields are built and evaluated for known/unknown identity routing. | `src/fish_industrial/texture_identity_field.py`, `scripts/64_build_anatomical_identity_field.py`, `scripts/65_evaluate_identity_field_open_set.py` |
| Add conformal/risk-controlled decisions. | Active-known conformal calibration produces prediction sets, review actions, unsafe auto-acceptance rate, and safe-action rate. | `scripts/68_evaluate_conformal_open_cohort_events.py`, `scripts/75_evaluate_open_set_risk_calibration.py` |
| Evaluate beyond Rank-1/mAP. | Project reports ECE, Brier, unknown AUROC, FPR@95TPR, conformal set size, review rate, IDF1, identity switches/hour, and per-day continuity. | `outputs/open_set_risk_calibration_eval/`, `outputs/video_identity_maintenance_eval/` |
| Convert persistent confusion into active data collection. | Pair-level risk is converted into target IDs, requested views, and re-imaging/update simulation. | `src/fish_industrial/active_sampling.py`, `scripts/60_build_active_sampling_plan.py`, `scripts/73_evaluate_active_sampling_closed_loop.py` |
| Test long-term growth and appearance drift. | Synthetic 6-month growth-drift stress test compares static identity states with online-updated states under risk-gated acceptance. | `scripts/76_evaluate_longitudinal_growth_adaptation.py`, `outputs/longitudinal_growth_adaptation_eval/` |
| Make the engineering folder portable. | Portable package runs the full open-cohort lifecycle without parent-directory figure/data dependencies. | `dist/industrial_fish_measurement_reid_portable`, `scripts/smoke_test_portable_release.ps1` |
| Prepare for real prospective open-cohort data collection. | A collection planner specifies capture schedule, new/retired events, annotation workload, and split protocols; a stricter study template and validator check sessions, dates, tracklets, event metadata, morphometrics, and temporal span before claims are made. | `scripts/79_plan_open_cohort_collection.py`, `scripts/77_init_open_cohort_study_template.py`, `scripts/78_validate_open_cohort_study.py`, `outputs/open_cohort_collection_plan/`, `outputs/open_cohort_study_validation/` |
| Reuse measurement/detection archives without overstating identity evidence. | Measurement-project discovery locates COCO annotations, masks, videos, weights, and configs; COCO import preserves polygon masks and converts them into mask-derived area, major/minor axes, and length/width keypoint proxies; mask-geometry validation proves measurement-readiness while flagging pseudo/category IDs. | `scripts/82_discover_measurement_assets.py`, `scripts/81_import_coco_to_open_cohort.py`, `scripts/83_validate_mask_geometry_import.py`, `outputs/measurement_asset_discovery/`, `outputs/mask_geometry_validation/` |
| Prevent manuscript overclaiming. | A claim gate translates executable evidence into allowed, conditional, and forbidden manuscript wording. It explicitly blocks real farm, real longitudinal, cross-tank, and biological-ID claims when the corresponding real-data gates are false. | `scripts/85_generate_manuscript_claim_gate.py`, `outputs/manuscript_claim_gate/` |

## Current Boundaries

These are not solved by the current demo package and must not be overclaimed:

- Real multi-month fish growth, injury recovery, and appearance drift require prospective longitudinal farm data.
- Real cross-tank and cross-facility generalization require data from additional tanks/farms.
- The portable package does not include production CADL/CLIP-ReID or production measurement-model weights by default.
- DINOv2 and fish-domain SSL are implemented as replaceable encoder hooks and local experiments; they are not yet a full-scale fish-video pretraining study.
- The canonical identity field currently uses available length/body-width geometry. Richer eye, tail, fin, and body-part masks would improve the identity-field formulation.
- `78_validate_open_cohort_study.py` is the gate for future real-data claims:
  do not claim real open-cohort validation unless `open_cohort_protocol_ready`
  is true, and do not claim real longitudinal validation unless
  `longitudinal_ready` is true.
- `79_plan_open_cohort_collection.py` is a prospective design artifact. It
  can justify a field-work plan, but it is not performance evidence until the
  planned data are collected and validated.
- `85_generate_manuscript_claim_gate.py` is the manuscript wording gate. It
  permits prototype and method claims only where executable evidence exists,
  and blocks real open-cohort, real longitudinal, cross-tank, cross-farm, or
  biological-ID claims until the corresponding validators pass.

## Manuscript Positioning

The defensible upgraded claim is:

> We reformulate fish individual identification from closed-set crop retrieval
> into open-cohort identity maintenance. Each fish is maintained as an evolving
> visual-morphometric identity state, and each observation is routed through
> Bayesian posterior inference, unknown/new/retired identity handling, and
> conformal risk control.

The current evidence supports this as an executable system prototype and
experimental protocol. It does not yet prove long-term farm deployment without
the real longitudinal and cross-site data listed above.
