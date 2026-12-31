"""DAViT reproduction step 16: evaluate official checkpoints consistently.

Place in source/reproduction/ and run from the activated dml_env.
No weights are trained or overwritten. Results go in a new execution_logs subfolder.
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, roc_curve, brier_score_loss,
)

ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "facebook/dinov2-large"
SPECS = {
    "detection": {
        "checkpoint": "davit_pneumonia_detection.bin",
        "names": ("NORMAL", "PNEUMONIA"),
        "counts": (234, 390),
        "paper": {"accuracy": .9615384615384616, "precision": .9597989949748744,
                  "recall": .9794871794871794, "specificity": .9316239316239316,
                  "f1": .9695431472081218, "hard_prediction_auc": .9555555555555557},
    },
    "type": {
        "checkpoint": "davit_pneumonia_type.bin",
        "names": ("BACTERIAL", "VIRAL"),
        "counts": (242, 148),
        "paper": {"accuracy": .8769230769230769, "precision": .9807692307692307,
                  "recall": .6891891891891891, "specificity": .9917355371900827,
                  "f1": .8095238095238095, "hard_prediction_auc": .8404623631896359},
    },
}


def collect_samples(test_dir: Path, task: str):
    samples = []
    folders = [("NORMAL", 0), ("PNEUMONIA", 1)] if task == "detection" else [("PNEUMONIA", None)]
    for folder, label in folders:
        directory = test_dir / folder
        if not directory.is_dir():
            raise FileNotFoundError(directory)
        # Match the original repository's .jpeg inclusion rule.
        for path in sorted(directory.rglob("*.jpeg")):
            y = label
            if task == "type":
                filename = path.name.lower()
                bacteria, virus = "bacteria" in filename, "virus" in filename
                if bacteria == virus:
                    raise ValueError(f"Ambiguous pneumonia subtype: {path}")
                y = int(virus)
            samples.append((path, y))
    counts = tuple(sum(y == k for _, y in samples) for k in (0, 1))
    if counts != SPECS[task]["counts"]:
        raise ValueError(f"{task}: expected class counts {SPECS[task]['counts']}, found {counts}")
    return samples


def calibration_bins(confidence, correct, n_bins=15):
    """Equal-width top-label calibration bins; includes confidence exactly 1."""
    confidence = np.asarray(confidence, dtype=float)
    correct = np.asarray(correct, dtype=float)
    ids = np.minimum((confidence * n_bins).astype(int), n_bins - 1)
    bins = []
    for j in range(n_bins):
        mask = ids == j
        if mask.any():
            bins.append({"lower": j / n_bins, "upper": (j + 1) / n_bins,
                         "count": int(mask.sum()), "confidence": float(confidence[mask].mean()),
                         "accuracy": float(correct[mask].mean())})
    ece = sum(b["count"] / len(confidence) * abs(b["confidence"] - b["accuracy"]) for b in bins)
    return float(ece), bins


def compute_metrics(y, pred, probs, bins=15):
    y, pred, probs = np.asarray(y), np.asarray(pred), np.asarray(probs, dtype=float)
    if not (len(y) == len(pred) == len(probs)) or not len(y):
        raise ValueError("Invalid prediction lengths")
    if probs.shape != (len(y), 2) or not np.isfinite(probs).all():
        raise ValueError("Expected finite Nx2 probabilities")
    if not np.allclose(probs.sum(axis=1), 1, atol=1e-4) or np.any((probs < 0) | (probs > 1)):
        raise ValueError("Invalid probability values")
    if not np.array_equal(pred, probs.argmax(axis=1)):
        raise ValueError("Predictions do not match argmax")
    tn, fp, fn, tp = [int(v) for v in confusion_matrix(y, pred, labels=[0, 1]).ravel()]
    ece, reliability = calibration_bins(probs.max(axis=1), y == pred, bins)
    metrics = {
        "n": int(len(y)), "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "specificity": tn / (tn + fp), "f1": float(f1_score(y, pred, zero_division=0)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "hard_prediction_auc": float(roc_auc_score(y, pred)),
        "probability_roc_auc": float(roc_auc_score(y, probs[:, 1])),
        "brier_score_binary": float(brier_score_loss(y, probs[:, 1])),
        "ece_top_label": ece, "ece_bins": bins,
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }
    return metrics, reliability


def sha256_file(path):
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def make_plots(output, task, names, y, probs, metrics, reliability):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("Matplotlib not available; skipping plots, CSV/JSON still generated.")
        return
    fig, ax = plt.subplots(1, 2, figsize=(11, 5))
    x, z, _ = roc_curve(y, probs[:, 1], pos_label=1)
    ax[0].plot(x, z, label=f"AUC = {metrics['probability_roc_auc']:.4f}")
    ax[0].plot([0, 1], [0, 1], "--", color="gray")
    ax[0].set(xlabel="False-positive rate", ylabel="True-positive rate",
              title=f"ROC: {names[1]} positive", xlim=(0, 1), ylim=(0, 1.02))
    ax[0].legend(loc="lower right")
    ax[1].plot([0, 1], [0, 1], "--", color="gray", label="Perfect calibration")
    ax[1].scatter([b["confidence"] for b in reliability], [b["accuracy"] for b in reliability],
                  s=[20 + 100 * b["count"] / len(y) for b in reliability],
                  label=f"ECE = {metrics['ece_top_label']:.4f}")
    ax[1].set(xlabel="Mean predicted confidence", ylabel="Observed accuracy",
              title="Top-label reliability", xlim=(0, 1), ylim=(0, 1.02))
    ax[1].legend(loc="lower right")
    fig.suptitle(f"DAViT baseline: {task}")
    fig.tight_layout()
    fig.savefig(output / f"{task}_roc_reliability.png", dpi=250)
    plt.close(fig)


def run_task(root, output, task, device, processor, config, args):
    import torch
    from torch.utils.data import DataLoader, Dataset
    from torchvision import transforms
    from transformers import AutoModel
    from PIL import Image
    from types import SimpleNamespace
    from model_davit import Model

    spec = SPECS[task]
    test_dir = root / "data" / "chest_xray" / "test"
    checkpoint = root / "davit" / "saved_models" / "checkpoint-best-f1" / spec["checkpoint"]
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    samples = collect_samples(test_dir, task)

    # Identical to the original TextDataset test transform: square Resize,
    # CenterCrop, ToTensor, ImageNet normalization. Not AutoImageProcessor(image).
    transform = transforms.Compose([
        transforms.Resize((args.size, args.size)),
        transforms.CenterCrop((args.size, args.size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=processor.image_mean, std=processor.image_std),
    ])

    class NamedDataset(Dataset):
        def __len__(self):
            return len(samples)
        def __getitem__(self, index):
            path, label = samples[index]
            with Image.open(path) as image:
                tensor = transform(image.convert("RGB"))
            return tensor, label, str(path.relative_to(test_dir))

    loader = DataLoader(NamedDataset(), batch_size=args.batch_size, shuffle=False, num_workers=0)
    print(f"\n=== {task.upper()} | {len(samples)} images ===", flush=True)
    # All backbone weights come from the official task checkpoint, not a new training run.
    model = Model(vit=AutoModel.from_config(config), processor=processor,
                  args=SimpleNamespace(classify_pneumonia_type=(task == "type")), num_labels=2)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if "state_dict" in state:
        state = state["state_dict"]
    result = model.load_state_dict(state, strict=True)
    state_entries = len(state)
    del state
    gc.collect()
    model.to(device).eval()
    print(f"Strict checkpoint load: {state_entries} entries, missing={len(result.missing_keys)}, "
          f"unexpected={len(result.unexpected_keys)}", flush=True)

    labels, predictions, probabilities, filenames = [], [], [], []
    start = time.perf_counter()
    with torch.no_grad():
        for x, y, paths in loader:
            p = model(pixel_values=x.to(device)).detach().cpu().numpy()
            # CPU readback completes the device work before the next iteration.
            labels.extend(y.tolist())
            predictions.extend(p.argmax(axis=1).tolist())
            probabilities.extend(p.tolist())
            filenames.extend(paths)
            if len(labels) % (args.batch_size * 10) == 0 or len(labels) == len(samples):
                print(f"Processed {len(labels)}/{len(samples)}", flush=True)
    elapsed = time.perf_counter() - start
    y, pred, probs = np.asarray(labels), np.asarray(predictions), np.asarray(probabilities)
    metrics, reliability = compute_metrics(y, pred, probs, args.ece_bins)
    metrics.update({
        "task": task, "class_names": list(spec["names"]), "input_size": args.size,
        "batch_size": args.batch_size, "device": str(device),
        "evaluation_seconds": elapsed, "evaluation_ms_per_image": 1000 * elapsed / len(y),
        "timing_scope": "image load + transforms + batching + device transfer + forward + CPU readback",
        "checkpoint": checkpoint.name, "checkpoint_sha256": sha256_file(checkpoint),
        "checkpoint_state_entries": state_entries,
        "reference_paper_metrics": spec["paper"],
        "delta_from_paper_percentage_points": {
            key: 100 * (metrics[key] - value) for key, value in spec["paper"].items()
        },
    })

    with (output / f"{task}_predictions.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["image_path", "true_label", "predicted_label", "true_class",
                         "predicted_class", "prob_class_0", "prob_class_1", "confidence", "correct"])
        for path, a, b, p in zip(filenames, y, pred, probs):
            writer.writerow([path, int(a), int(b), spec["names"][a], spec["names"][b],
                             float(p[0]), float(p[1]), float(max(p)), bool(a == b)])
    with (output / f"{task}_calibration_bins.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["lower", "upper", "count", "confidence", "accuracy"])
        writer.writeheader()
        writer.writerows(reliability)
    (output / f"{task}_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    make_plots(output, task, spec["names"], y, probs, metrics, reliability)
    print(json.dumps(metrics, indent=2), flush=True)
    del model, loader
    gc.collect()
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("both", "detection", "type"), default="both")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--size", type=int, default=256, help="Square evaluation resize (original: 256)")
    parser.add_argument("--ece-bins", type=int, default=15)
    parser.add_argument("--device", choices=("directml", "cpu"), default="directml")
    parser.add_argument("--adapter", type=int, default=0)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    if min(args.batch_size, args.size, args.ece_bins) < 1:
        parser.error("Batch size, image size and ECE bin count must be positive")
    root = args.root.resolve()
    sys.path.insert(0, str(root / "davit"))
    import torch
    import torchvision
    import transformers
    from transformers import AutoConfig, AutoImageProcessor
    if args.device == "directml":
        import torch_directml
        print("DirectML adapter:", torch_directml.device_name(args.adapter))
        device = torch_directml.device(args.adapter)
    else:
        device = torch.device("cpu")
    processor = AutoImageProcessor.from_pretrained(MODEL_ID)
    config = AutoConfig.from_pretrained(MODEL_ID)
    print("Processor defaults:", processor.size, processor.crop_size, flush=True)
    print("Evaluation size:", args.size, "x", args.size, flush=True)
    print("Device:", device, "| batch size:", args.batch_size, flush=True)
    output = root / "execution_logs" / ("baseline_audit_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    output.mkdir(parents=True, exist_ok=False)
    tasks = ["detection", "type"] if args.task == "both" else [args.task]
    summary = {
        "environment": {"python": sys.version, "torch": torch.__version__,
                        "torchvision": torchvision.__version__, "transformers": transformers.__version__},
        "processor_defaults": {"size": processor.size, "crop_size": processor.crop_size,
                               "mean": processor.image_mean, "std": processor.image_std},
        "results": {},
    }
    for task in tasks:
        summary["results"][task] = run_task(root, output, task, device, processor, config, args)
        (output / "audit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nBASELINE AUDIT COMPLETE")
    print("Results:", output)


if __name__ == "__main__":
    main()
