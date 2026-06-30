from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .gallery import extract_feature
from .utils import list_images, read_json, write_json


def estimate_kappa(resultant_length: float, dim: int, max_kappa: float = 300.0) -> float:
    r = max(1e-6, min(float(resultant_length), 0.999999))
    if dim <= 1:
        return 1.0
    # Sra-style approximation for vMF concentration on S^{d-1}.
    kappa = (r * dim - r**3) / max(1.0 - r**2, 1e-6)
    return float(max(1e-3, min(kappa, max_kappa)))


def softmax(logits: np.ndarray) -> np.ndarray:
    logits = logits.astype("float64")
    logits = logits - np.max(logits)
    exps = np.exp(logits)
    return (exps / max(float(np.sum(exps)), 1e-12)).astype("float32")


@dataclass
class VMFIdentityModel:
    fish_ids: list[str]
    mus: np.ndarray
    kappas: np.ndarray
    priors: np.ndarray
    score_threshold: float = 0.82
    posterior_threshold: float = 0.80
    kappa_scale: float = 0.08

    @classmethod
    def load(cls, path: str | Path) -> "VMFIdentityModel":
        payload = read_json(path)
        return cls(
            fish_ids=list(payload["fish_ids"]),
            mus=np.asarray(payload["mus"], dtype="float32"),
            kappas=np.asarray(payload["kappas"], dtype="float32"),
            priors=np.asarray(payload["priors"], dtype="float32"),
            score_threshold=float(payload.get("score_threshold", 0.82)),
            posterior_threshold=float(payload.get("posterior_threshold", 0.80)),
            kappa_scale=float(payload.get("kappa_scale", 0.08)),
        )

    def save(self, path: str | Path, metadata: dict[str, Any] | None = None) -> None:
        write_json(
            path,
            {
                "model_type": "vmf_identity_model",
                "fish_ids": self.fish_ids,
                "mus": self.mus.tolist(),
                "kappas": self.kappas.tolist(),
                "priors": self.priors.tolist(),
                "score_threshold": self.score_threshold,
                "posterior_threshold": self.posterior_threshold,
                "kappa_scale": self.kappa_scale,
                "metadata": metadata or {},
            },
        )

    def posterior(self, crop_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        feat = extract_feature(crop_bgr)
        scores = self.mus @ feat
        logits = self.kappa_scale * self.kappas * scores + np.log(np.maximum(self.priors, 1e-12))
        probs = softmax(logits)
        return scores, logits, probs

    def query(self, crop_bgr: np.ndarray, topk: int = 5) -> tuple[str, float, list[dict[str, Any]]]:
        scores, logits, probs = self.posterior(crop_bgr)
        order = np.argsort(-probs)[:topk]
        candidates = []
        for i in order:
            idx = int(i)
            candidates.append(
                {
                    "fish_id": self.fish_ids[idx],
                    "score": round(float(scores[idx]), 4),
                    "posterior": round(float(probs[idx]), 6),
                    "kappa": round(float(self.kappas[idx]), 4),
                    "logit": round(float(logits[idx]), 6),
                }
            )
        best = candidates[0]
        pred = (
            best["fish_id"]
            if float(best["score"]) >= self.score_threshold
            and float(best["posterior"]) >= self.posterior_threshold
            else "UNKNOWN"
        )
        return pred, float(best["score"]), candidates


def build_vmf_identity_model(
    reference_root: str | Path,
    output: str | Path,
    score_threshold: float = 0.82,
    posterior_threshold: float = 0.80,
    kappa_scale: float = 0.08,
    max_kappa: float = 300.0,
) -> dict[str, Any]:
    reference_root = Path(reference_root)
    fish_ids: list[str] = []
    mus = []
    kappas = []
    counts = []
    dim = None
    for fish_dir in sorted(p for p in reference_root.iterdir() if p.is_dir()):
        feats = []
        for path in list_images(fish_dir):
            image = cv2.imread(str(path))
            if image is None:
                continue
            feats.append(extract_feature(image))
        if not feats:
            continue
        arr = np.stack(feats, axis=0).astype("float32")
        dim = int(arr.shape[1])
        raw_mean = np.mean(arr, axis=0)
        resultant = float(np.linalg.norm(raw_mean))
        mu = raw_mean / max(resultant, 1e-6)
        fish_ids.append(fish_dir.name)
        mus.append(mu)
        kappas.append(estimate_kappa(resultant, dim, max_kappa=max_kappa))
        counts.append(len(feats))
    if not fish_ids or dim is None:
        raise RuntimeError(f"No reference crops found under {reference_root}")
    counts_arr = np.asarray(counts, dtype="float32")
    priors = counts_arr / max(float(np.sum(counts_arr)), 1e-12)
    model = VMFIdentityModel(
        fish_ids=fish_ids,
        mus=np.stack(mus, axis=0).astype("float32"),
        kappas=np.asarray(kappas, dtype="float32"),
        priors=priors.astype("float32"),
        score_threshold=score_threshold,
        posterior_threshold=posterior_threshold,
        kappa_scale=kappa_scale,
    )
    metadata = {
        "reference_root": str(reference_root),
        "samples_per_identity": dict(zip(fish_ids, counts)),
        "feature_dim": dim,
        "mean_kappa": round(float(np.mean(kappas)), 6),
        "max_kappa": max_kappa,
    }
    model.save(output, metadata=metadata)
    return {
        "model": str(output),
        "identities": fish_ids,
        "samples_per_identity": metadata["samples_per_identity"],
        "feature_dim": dim,
        "kappas": dict(zip(fish_ids, [round(float(k), 6) for k in kappas])),
        "score_threshold": score_threshold,
        "posterior_threshold": posterior_threshold,
        "kappa_scale": kappa_scale,
    }
