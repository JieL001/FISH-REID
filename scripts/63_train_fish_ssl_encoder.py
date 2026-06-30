from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fish_industrial.canonicalization import export_canonical_dataset
from fish_industrial.fish_ssl_encoder import (
    DEFAULT_IMAGE_SIZE,
    apply_mask,
    build_tiny_fish_mae,
    image_to_tensor,
    masked_reconstruction_loss,
    random_patch_mask,
)
from fish_industrial.utils import crop_xyxy, list_images, read_json, write_json


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def _collect_ssl_samples(dataset: Path, include_reference: bool = True) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    seen: set[tuple[str, str, int]] = set()
    annotation_dir = dataset / "annotations"
    if annotation_dir.exists():
        for anno_path in sorted(annotation_dir.glob("*.json")):
            payload = read_json(anno_path)
            image_name = payload.get("image") or f"{anno_path.stem}.jpg"
            image_path = dataset / "images" / image_name
            for idx, inst in enumerate(payload.get("instances", [])):
                key = ("annotation", str(image_path), idx)
                if key in seen:
                    continue
                seen.add(key)
                samples.append(
                    {
                        "source": "annotation",
                        "image_path": str(image_path),
                        "annotation_path": str(anno_path),
                        "instance_index": idx,
                        "bbox_xyxy": inst.get("bbox_xyxy"),
                        "fish_id": str(inst.get("fish_id") or inst.get("source_fish_id") or ""),
                    }
                )

    if include_reference:
        reference_root = dataset / "reference_crops"
        if reference_root.exists():
            for fish_dir in sorted(path for path in reference_root.iterdir() if path.is_dir()):
                for crop_path in list_images(fish_dir):
                    key = ("reference", str(crop_path), 0)
                    if key in seen:
                        continue
                    seen.add(key)
                    samples.append(
                        {
                            "source": "reference",
                            "image_path": str(crop_path),
                            "annotation_path": "",
                            "instance_index": 0,
                            "bbox_xyxy": None,
                            "fish_id": fish_dir.name,
                        }
                    )
    return samples


class FishSSLDataset:
    def __init__(self, samples: list[dict[str, Any]], image_size: tuple[int, int]):
        self.samples = samples
        self.image_size = image_size

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        sample = self.samples[index]
        image = cv2.imread(sample["image_path"])
        if image is None:
            raise RuntimeError(f"Could not read image: {sample['image_path']}")
        if sample.get("bbox_xyxy"):
            image = crop_xyxy(image, sample["bbox_xyxy"])
        return image_to_tensor(image, self.image_size)


def _write_samples_csv(path: Path, samples: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["source", "image_path", "annotation_path", "instance_index", "fish_id", "bbox_xyxy"]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for sample in samples:
            row = dict(sample)
            row["bbox_xyxy"] = json.dumps(row.get("bbox_xyxy"), ensure_ascii=False)
            writer.writerow({field: row.get(field, "") for field in fields})


def _save_reconstruction_preview(path: Path, tensors, masked, recon, max_items: int = 4) -> None:
    items = min(max_items, tensors.shape[0])
    rows = []
    for idx in range(items):
        parts = []
        for tensor in (tensors[idx], masked[idx], recon[idx]):
            image = tensor.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy()
            image = (image * 255).astype("uint8")
            parts.append(cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        rows.append(np.concatenate(parts, axis=1))
    if rows:
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), np.concatenate(rows, axis=0))


def _write_markdown_report(path: Path, report: dict[str, Any]) -> None:
    lines = [
        "# Fish self-supervised encoder training",
        "",
        "This lightweight masked-reconstruction encoder is a local engineering hook",
        "for domain self-supervised fish-surface representation learning. It is not",
        "a replacement for a full-scale MAE/DINO pretraining run, but it makes the",
        "domain-SSL path executable and benchmarkable under the same open-set protocol.",
        "",
        "## Run",
        "",
        f"- Dataset: `{report['dataset']}`",
        f"- Training dataset: `{report['training_dataset']}`",
        f"- Checkpoint: `{report['checkpoint']}`",
        f"- Samples: `{report['samples']}`",
        f"- Epochs: `{report['epochs']}`",
        f"- Device: `{report['device']}`",
        f"- Feature dim: `{report['config']['feature_dim']}`",
        f"- Mask ratio: `{report['config']['mask_ratio']}`",
        f"- Final loss: `{report['final_loss']}`",
        "",
        "## Loss history",
        "",
        "| Epoch | Loss | Seconds |",
        "|---:|---:|---:|",
    ]
    for row in report["loss_history"]:
        lines.append(f"| {row['epoch']} | {row['loss']:.6f} | {row['seconds']:.2f} |")
    lines.extend(
        [
            "",
            "## Use in encoder benchmark",
            "",
            "```powershell",
            f"python scripts/61_evaluate_encoder_open_set.py --dataset data/demo_dataset --output outputs/fish_ssl_encoder_eval --encoder fish_ssl:{report['checkpoint']} --threshold 0.99",
            "```",
            "",
            "The threshold is encoder-specific. Calibrate it on real reference crops",
            "before interpreting unknown-rejection results.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def train_fish_ssl_encoder(
    dataset: str | Path,
    output: str | Path,
    epochs: int = 3,
    batch_size: int = 16,
    lr: float = 1e-3,
    feature_dim: int = 128,
    mask_ratio: float = 0.65,
    patch_size: int = 16,
    canonicalize: bool = False,
    include_reference: bool = True,
    seed: int = 2026,
    device: str = "auto",
    overwrite: bool = False,
) -> dict[str, Any]:
    import torch
    from torch.utils.data import DataLoader

    _seed_everything(seed)
    dataset = Path(dataset)
    output = Path(output)
    if output.exists() and overwrite:
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=True)

    training_dataset = dataset
    canonical_manifest = None
    if canonicalize:
        training_dataset = output / "canonical_training_dataset"
        canonical_manifest = export_canonical_dataset(dataset=dataset, output=training_dataset)

    samples = _collect_ssl_samples(training_dataset, include_reference=include_reference)
    if not samples:
        raise RuntimeError(f"No fish crops found for self-supervised training under {training_dataset}")
    _write_samples_csv(output / "ssl_training_samples.csv", samples)

    selected_device = "cuda" if device == "auto" and torch.cuda.is_available() else ("cpu" if device == "auto" else device)
    image_size = DEFAULT_IMAGE_SIZE
    train_dataset = FishSSLDataset(samples, image_size=image_size)
    loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0, drop_last=False)
    model = build_tiny_fish_mae(feature_dim=feature_dim).to(selected_device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    loss_history = []
    final_loss = None
    last_preview = None
    for epoch in range(1, epochs + 1):
        start = time.perf_counter()
        losses = []
        model.train()
        for batch in loader:
            x = batch.to(selected_device)
            mask = random_patch_mask(
                batch_size=x.shape[0],
                height=x.shape[2],
                width=x.shape[3],
                patch_size=patch_size,
                mask_ratio=mask_ratio,
                device=x.device,
            )
            x_masked = apply_mask(x, mask)
            recon, _feature = model(x_masked)
            loss = masked_reconstruction_loss(recon, x, mask)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
            last_preview = (x.detach().cpu(), x_masked.detach().cpu(), recon.detach().cpu())
        final_loss = float(np.mean(losses))
        loss_history.append({"epoch": epoch, "loss": final_loss, "seconds": round(time.perf_counter() - start, 3)})

    if last_preview is not None:
        _save_reconstruction_preview(output / "reconstruction_preview.jpg", *last_preview)

    checkpoint = output / "fish_ssl_encoder.pt"
    config = {
        "encoder_type": "tiny_fish_masked_reconstruction",
        "feature_dim": feature_dim,
        "image_size": list(image_size),
        "mask_ratio": mask_ratio,
        "patch_size": patch_size,
        "lr": lr,
        "batch_size": batch_size,
        "seed": seed,
        "canonicalize": canonicalize,
        "include_reference": include_reference,
    }
    torch.save(
        {
            "model_state": model.state_dict(),
            "config": config,
            "epochs": epochs,
            "samples": len(samples),
            "final_loss": final_loss,
            "loss_history": loss_history,
        },
        checkpoint,
    )
    report = {
        "dataset": str(dataset),
        "training_dataset": str(training_dataset),
        "output": str(output),
        "checkpoint": str(checkpoint),
        "samples": len(samples),
        "epochs": epochs,
        "device": selected_device,
        "torch": {
            "version": torch.__version__,
            "cuda_runtime": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
            "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        },
        "config": config,
        "canonical_manifest": canonical_manifest,
        "loss_history": loss_history,
        "final_loss": final_loss,
        "preview": str(output / "reconstruction_preview.jpg"),
    }
    write_json(output / "fish_ssl_training_report.json", report)
    _write_markdown_report(output / "fish_ssl_training_report.md", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a lightweight fish-domain masked-reconstruction encoder.")
    parser.add_argument("--dataset", default=str(ROOT / "data/demo_dataset"))
    parser.add_argument("--output", default=str(ROOT / "models/fish_ssl_encoder"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--feature-dim", type=int, default=128)
    parser.add_argument("--mask-ratio", type=float, default=0.65)
    parser.add_argument("--patch-size", type=int, default=16)
    parser.add_argument("--canonicalize", action="store_true")
    parser.add_argument("--no-reference", action="store_true")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    report = train_fish_ssl_encoder(
        dataset=args.dataset,
        output=args.output,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        feature_dim=args.feature_dim,
        mask_ratio=args.mask_ratio,
        patch_size=args.patch_size,
        canonicalize=args.canonicalize,
        include_reference=not args.no_reference,
        seed=args.seed,
        device=args.device,
        overwrite=args.overwrite,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
