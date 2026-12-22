"""YOLOv8 training script for RDD2022 road damage detection."""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import yaml
from ultralytics import YOLO


def resolve_device(requested_device: str) -> str:
    """Resolve auto device selection to CUDA GPU if available, otherwise CPU."""
    if requested_device.lower() != "auto":
        return requested_device
    return "0" if torch.cuda.is_available() else "cpu"


def validate_dataset_yaml(yaml_path: Path) -> dict[str, Any]:
    """Ensure dataset.yaml exists and points to non-empty train and val splits."""
    if not yaml_path.is_file():
        raise FileNotFoundError(
            f"Dataset configuration not found: {yaml_path}. "
            "Run scripts/prepare_dataset.py first to generate dataset/dataset.yaml."
        )

    config = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or config.get("nc") != 4:
        raise ValueError(
            f"Invalid dataset.yaml at {yaml_path}: expected 4 classes (D00, D10, D20, D40)."
        )

    dataset_root = Path(config.get("path", yaml_path.parent))
    train_dir = dataset_root / config.get("train", "train/images")
    val_dir = dataset_root / config.get("val", "val/images")

    train_images = [p for p in train_dir.glob("*") if p.is_file()] if train_dir.exists() else []
    val_images = [p for p in val_dir.glob("*") if p.is_file()] if val_dir.exists() else []

    if not train_images or not val_images:
        raise RuntimeError(
            f"Dataset splits are empty (train={len(train_images)}, val={len(val_images)}). "
            "Prepare the RDD2022 dataset before starting training."
        )
    return {
        "train_count": len(train_images),
        "val_count": len(val_images),
        "names": config.get("names"),
    }


def train_model(
    data_yaml: Path,
    weights: str,
    epochs: int,
    batch: int,
    imgsz: int,
    device: str,
    output_best_path: Path,
    project_dir: Path,
    run_name: str,
    patience: int = 20,
    workers: int = 4,
) -> dict[str, Any]:
    """Fine-tune pretrained YOLOv8 weights on prepared RDD2022 data and save best.pt."""
    dataset_info = validate_dataset_yaml(data_yaml)
    resolved_device = resolve_device(device)

    print(
        f"Starting YOLOv8 training | base_weights={weights} | device={resolved_device} | "
        f"epochs={epochs} | batch={batch} | imgsz={imgsz} | "
        f"train={dataset_info['train_count']} | val={dataset_info['val_count']}"
    )

    model = YOLO(weights)
    train_results = model.train(
        data=str(data_yaml.resolve()),
        epochs=epochs,
        batch=batch,
        imgsz=imgsz,
        device=resolved_device,
        project=str(project_dir.resolve()),
        name=run_name,
        patience=patience,
        workers=workers,
        exist_ok=True,
        pretrained=True,
        verbose=True,
    )

    save_dir = Path(getattr(train_results, "save_dir", project_dir / run_name))
    best_checkpoint = save_dir / "weights" / "best.pt"
    if not best_checkpoint.is_file():
        last_checkpoint = save_dir / "weights" / "last.pt"
        if last_checkpoint.is_file():
            best_checkpoint = last_checkpoint
        else:
            raise FileNotFoundError(
                f"Training completed but no checkpoint was found in {save_dir / 'weights'}."
            )

    output_best_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_checkpoint, output_best_path)

    # Extract metrics cleanly across Ultralytics versions
    metrics_dict: dict[str, Any] = {}
    results_dict = getattr(train_results, "results_dict", None)
    if isinstance(results_dict, dict):
        metrics_dict = {
            str(k): round(float(v), 5) if isinstance(v, (int, float)) else v
            for k, v in results_dict.items()
        }

    summary = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "base_weights": weights,
        "output_model_path": str(output_best_path.resolve()),
        "run_directory": str(save_dir.resolve()),
        "device": resolved_device,
        "epochs": epochs,
        "batch": batch,
        "imgsz": imgsz,
        "dataset": dataset_info,
        "metrics": metrics_dict,
    }
    metrics_path = output_best_path.parent / "training_metrics.json"
    metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved trained weights to: {output_best_path}")
    print(f"Saved training metrics to: {metrics_path}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fine-tune Ultralytics YOLOv8 on the prepared RDD2022 dataset."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("dataset/dataset.yaml"),
        help="Path to prepared dataset.yaml file.",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default="yolov8n.pt",
        help="Pretrained YOLO initialization weights (e.g., yolov8n.pt, yolov8s.pt).",
    )
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs.")
    parser.add_argument("--batch", type=int, default=16, help="Training batch size.")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image resolution.")
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device to use: 'auto', 'cpu', or GPU index like '0'.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("models/best.pt"),
        help="Target path for saving the trained best weights.",
    )
    parser.add_argument(
        "--project",
        type=Path,
        default=Path("runs/rdd2022"),
        help="Directory for Ultralytics training artifacts and plots.",
    )
    parser.add_argument(
        "--name",
        type=str,
        default="roadguard_yolov8",
        help="Run subdirectory name inside --project.",
    )
    parser.add_argument("--patience", type=int, default=20, help="Early stopping patience.")
    parser.add_argument("--workers", type=int, default=4, help="DataLoader worker processes.")

    args = parser.parse_args()
    train_model(
        data_yaml=args.data,
        weights=args.weights,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        device=args.device,
        output_best_path=args.output,
        project_dir=args.project,
        run_name=args.name,
        patience=args.patience,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
