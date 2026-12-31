"""Step 19: ConvNeXt V2 Tiny + compact CNN head, development-only training.

Default: DirectML smoke test. --train: train both binary heads from frozen
pretrained spatial features. Uses only original train images for fitting and
grouped development validation. Never opens the official test set.
Run from source/ with the existing dml_env.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import accuracy_score, f1_score, recall_score, confusion_matrix, roc_auc_score
from transformers import AutoModel

ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "facebook/convnextv2-tiny-1k-224"
REVISION = "73314131ce53733b5b67b83d2eff570edc0319b8"
SEED = 42
SIZE = 256
CLASSES = ("NORMAL", "BACTERIAL", "VIRAL")
IMAGE_EXT = {".jpg", ".jpeg", ".png"}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def make_transform():
    return transforms.Compose([
        transforms.Resize((SIZE, SIZE)),
        transforms.CenterCrop((SIZE, SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


def collect_train(root):
    """Infer grouping from filename identifiers, not verified patient IDs."""
    base = root / "data" / "chest_xray" / "train"
    records = []
    for folder in ("NORMAL", "PNEUMONIA"):
        directory = base / folder
        if not directory.is_dir():
            raise FileNotFoundError(directory)
        for p in sorted(directory.rglob("*")):
            if not p.is_file() or p.suffix.lower() not in IMAGE_EXT or p.name.startswith("."):
                continue
            low = p.stem.lower()
            if folder == "NORMAL":
                label = 0
                match = re.match(r"((?:normal2-)?im-\d+)(?:-|$)", low, re.I)
                if match is None:
                    raise ValueError(f"Unknown normal filename grouping: {p.name}")
                group = "normal:" + match.group(1)
            else:
                bacterial, viral = "bacteria" in low, "virus" in low
                if bacterial == viral:
                    raise ValueError(f"Ambiguous pneumonia label: {p.name}")
                label = 1 if bacterial else 2
                match = re.match(r"(person\d+)(?:_|$)", low, re.I)
                if match is None:
                    raise ValueError(f"Unknown pneumonia filename grouping: {p.name}")
                group = "pneumonia:" + match.group(1)
            records.append((p, label, group))
    if len(records) != 5216:
        raise ValueError(f"Expected 5216 original training images; found {len(records)}. Audit before proceeding.")
    return records


def split_records(records):
    y = np.array([r[1] for r in records])
    groups = np.array([r[2] for r in records])
    # One predefined fold, never selected based on its performance.
    fit, dev = next(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
                    .split(np.zeros(len(y)), y, groups))
    if set(groups[fit]) & set(groups[dev]):
        raise RuntimeError("Filename group leakage between fit and development validation")
    for idx in (fit, dev):
        if len(np.unique(y[idx])) != 3:
            raise RuntimeError("All three image labels must be present in each partition")
    return fit, dev


class Images(Dataset):
    def __init__(self, records):
        self.records = records
        self.transform = make_transform()

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        with Image.open(self.records[index][0]) as img:
            x = self.transform(img.convert("RGB"))
        return x


class CompactHead(nn.Module):
    """Trainable spatial refinement; accepts [N,C,H,W] frozen features."""
    def __init__(self, channels):
        super().__init__()
        self.project = nn.Conv2d(channels, 64, 1)
        self.spatial = nn.Conv2d(64, 64, 3, padding=1, groups=64)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(0.2)
        self.classifier = nn.Linear(128, 2)

    def forward(self, x):
        x = self.activation(self.project(x))
        x = self.activation(x + self.spatial(x))
        pooled = torch.cat((x.mean(dim=(2, 3)), x.amax(dim=(2, 3))), dim=1)
        return self.classifier(self.dropout(pooled))


class Candidate(nn.Module):
    """Full inference model: original images -> backbone -> CNN head -> logits."""
    def __init__(self, backbone, head):
        super().__init__()
        self.backbone = backbone
        self.head = head

    def forward(self, x):
        return self.head(self.backbone(pixel_values=x).last_hidden_state)


def load_backbone():
    model, info = AutoModel.from_pretrained(
        MODEL_ID, revision=REVISION, trust_remote_code=False, output_loading_info=True
    )
    if info.get("missing_keys") or info.get("mismatched_keys") or info.get("error_msgs"):
        raise RuntimeError(f"Pretrained backbone load audit failed: {info}")
    print("Pretrained backbone loaded. Unused checkpoint keys:", info.get("unexpected_keys", []))
    model.eval()
    model.requires_grad_(False)
    return model


def smoke(backbone, records, device, batch_size):
    sample = [r for r in records if r[1] == 0][:4] + [r for r in records if r[1] != 0][:4]
    x = torch.stack([Images(sample)[i] for i in range(len(sample))])
    x = x[:min(batch_size, len(x))]
    with torch.no_grad():
        features = backbone(pixel_values=x.to(device)).last_hidden_state.detach().cpu()
    if features.ndim != 4 or features.shape[1] != 768 or not torch.isfinite(features).all():
        raise RuntimeError(f"Unexpected backbone features: {tuple(features.shape)}")
    print("Frozen backbone feature shape:", tuple(features.shape))
    head = CompactHead(features.shape[1])
    target = torch.tensor([int(r[1] != 0) for r in sample[:len(x)]])
    optimizer = torch.optim.AdamW(head.parameters(), lr=1e-3)
    before = head.classifier.weight.detach().clone()
    loss = nn.CrossEntropyLoss()(head(features), target)
    loss.backward()
    optimizer.step()
    if not torch.isfinite(loss) or torch.equal(before, head.classifier.weight):
        raise RuntimeError("CPU head training smoke test failed")
    print(f"CPU head forward/backward/update: PASS (loss={loss.item():.6f})")
    candidate = Candidate(backbone, head.eval().to(device)).eval()
    with torch.no_grad():
        output = candidate(x.to(device)).detach().cpu()
        expected = head.cpu()(features).detach()
    # Also verifies end-to-end DML operator support, not just backbone.
    max_delta = (output - expected).abs().max().item()
    if not torch.isfinite(output).all() or max_delta > 1e-3:
        raise RuntimeError(f"CPU / device head parity failed; max logit delta={max_delta}")
    print(f"End-to-end inference / CPU head parity: PASS, max logit delta={max_delta:.8f}")
    print(f"Backbone parameters: {sum(p.numel() for p in backbone.parameters()):,}")
    print(f"Full candidate parameters: {sum(p.numel() for p in candidate.parameters()):,}")
    return tuple(features.shape[1:])


def extract(backbone, records, device, batch_size, output, shape):
    """Float32 disk-backed features, in deterministic original image order."""
    path = output / "train_spatial_features.npy"
    store = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32,
                                     shape=(len(records), *shape))
    loader = DataLoader(Images(records), batch_size=batch_size, shuffle=False, num_workers=0)
    start = time.perf_counter()
    offset = 0
    with torch.no_grad():
        for x in loader:
            f = backbone(pixel_values=x.to(device)).last_hidden_state.detach().cpu().numpy()
            if f.shape[1:] != shape or not np.isfinite(f).all():
                raise RuntimeError("Unexpected or nonfinite feature tensor")
            store[offset:offset+len(f)] = f
            offset += len(f)
            if offset % (batch_size * 50) == 0 or offset == len(records):
                print(f"Frozen features: {offset}/{len(records)} | {time.perf_counter()-start:.1f}s", flush=True)
    store.flush()
    if offset != len(records):
        raise RuntimeError("Feature extraction incomplete")
    return store


def metrics(y, logits):
    probs = torch.from_numpy(logits).softmax(dim=1).numpy()[:, 1]
    pred = logits.argmax(axis=1)
    return {
        "n": int(len(y)),
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", labels=[0, 1], zero_division=0)),
        "positive_recall": float(recall_score(y, pred, zero_division=0)),
        "probability_roc_auc": float(roc_auc_score(y, probs)),
        "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1]).tolist(),
    }


def train_head(task, feature_store, labels, fit, dev, channels, args, output):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    if task == "detection":
        y = (labels != 0).astype(np.int64)
        names = ["NORMAL", "PNEUMONIA"]
    else:
        fit = fit[labels[fit] != 0]
        dev = dev[labels[dev] != 0]
        y = labels - 1
        names = ["BACTERIAL", "VIRAL"]
    counts = np.bincount(y[fit], minlength=2)
    weights = torch.tensor(len(fit) / (2.0 * counts), dtype=torch.float32)
    head = CompactHead(channels)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=1e-4)
    best = -1.0
    best_epoch = 0
    history = []
    start = time.perf_counter()
    checkpoint = output / f"{task}_head_best.pt"
    print(f"\n=== {task.upper()} | fit={len(fit)} dev={len(dev)} | fit class counts={counts.tolist()} ===", flush=True)
    for epoch in range(1, args.epochs+1):
        head.train()
        total_loss = 0.0
        order = rng.permutation(fit)
        for offset in range(0, len(order), args.head_batch):
            idx = order[offset:offset+args.head_batch]
            x = torch.from_numpy(np.asarray(feature_store[idx]))
            target = torch.from_numpy(y[idx])
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(head(x), target)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite training loss")
            loss.backward()
            opt.step()
            total_loss += loss.item() * len(idx)
        head.eval()
        outs = []
        with torch.no_grad():
            for offset in range(0, len(dev), args.head_batch):
                idx = dev[offset:offset+args.head_batch]
                outs.append(head(torch.from_numpy(np.asarray(feature_store[idx]))).numpy())
        v = metrics(y[dev], np.concatenate(outs))
        row = {"epoch": epoch, "train_loss_batch_weighted_mean": total_loss / len(fit), **v}
        history.append(row)
        print(f"{task}: epoch {epoch:02d} | loss {row['train_loss_batch_weighted_mean']:.4f} | dev acc {v['accuracy']:.4f} | dev macro-F1 {v['macro_f1']:.4f} | recall {v['positive_recall']:.4f}", flush=True)
        if v["macro_f1"] > best:
            best = v["macro_f1"]
            best_epoch = epoch
            torch.save(head.state_dict(), checkpoint)
        write_json(output / f"{task}_history.json", history)
        if epoch - best_epoch >= args.patience:
            print("Early stopping (development macro-F1)")
            break
    report = {
        "task": task, "class_names": names, "fit_n": len(fit), "development_n": len(dev),
        "fit_class_counts": counts.tolist(), "loss_class_weights": weights.tolist(),
        "best_epoch": best_epoch, "selection_metric": "development macro F1",
        "best_development_metrics": history[best_epoch-1],
        "training_seconds": time.perf_counter()-start, "head_checkpoint": checkpoint.name,
    }
    write_json(output / f"{task}_development_metrics.json", report)
    print(json.dumps(report, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--train", action="store_true", help="Run full frozen-feature training after smoke checks")
    parser.add_argument("--device", choices=["directml", "cpu"], default="directml")
    parser.add_argument("--adapter", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--head-batch", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--cpu-threads", type=int, default=6)
    args = parser.parse_args()
    if min(args.batch_size, args.head_batch, args.epochs, args.patience, args.cpu_threads) < 1 or args.lr <= 0:
        parser.error("Positive batch sizes, epoch count, patience, threads and LR required.")
    root = args.root.resolve()
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(args.cpu_threads)
    if args.device == "directml":
        import torch_directml
        device = torch_directml.device(args.adapter)
        adapter = torch_directml.device_name(args.adapter).strip("\x00")
    else:
        device, adapter = torch.device("cpu"), "CPU"
    print(f"Device: {device} | adapter: {adapter}", flush=True)
    print(f"Backbone: {MODEL_ID} @ {REVISION}", flush=True)
    records = collect_train(root)
    fit, dev = split_records(records)
    print("Original training counts:", dict(Counter(CLASSES[r[1]] for r in records)))
    for name, idx in [("Fit", fit), ("Development validation", dev)]:
        print(name, len(idx), dict(Counter(CLASSES[records[i][1]] for i in idx)))
    print("Official val and test sets are not opened. Filename-group split disjoint: PASS")
    backbone = load_backbone().to(device)
    shape = smoke(backbone, records, device, args.batch_size)
    if not args.train:
        print("\nSTEP 19 SMOKE TEST PASSED. Run again with --train for full development training.")
        return
    output = root / "execution_logs" / f"convnextv2_development_{datetime.now():%Y%m%d_%H%M%S_%f}"
    output.mkdir(parents=True)
    membership = {int(i): "fit" for i in fit}
    membership.update({int(i): "development" for i in dev})
    with (output / "split_manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["index", "path_relative_to_source", "label", "filename_group", "partition"])
        for i, (path, label, group) in enumerate(records):
            writer.writerow([i, path.relative_to(root).as_posix(), CLASSES[label], group, membership[i]])
    write_json(output / "experiment_config.json", {
        "model_id": MODEL_ID, "revision": REVISION, "seed": SEED, "input_size": SIZE,
        "device": str(device), "adapter": adapter, "feature_shape": shape,
        "pretraining": "ImageNet-1K; no ChestX-ray8 domain adaptation",
        "training": "frozen backbone, class-weighted CPU CNN-head training",
        "validation": "first fold of 5-fold stratified filename-group split of original train",
        "grouping_limitation": "filename-derived proxy groups, not verified patient identifiers",
        "test_accessed": False, "augmentation": "none; deterministic baseline square preprocessing",
        "epochs": args.epochs, "patience": args.patience, "head_batch": args.head_batch,
        "feature_batch": args.batch_size, "learning_rate": args.lr,
        "cpu_threads": args.cpu_threads, "torch": torch.__version__,
    })
    print("Development outputs:", output, flush=True)
    features = extract(backbone, records, device, args.batch_size, output, shape)
    backbone.cpu()
    backbone.config.save_pretrained(output / "backbone_config")
    torch.save(backbone.state_dict(), output / "frozen_backbone.pt")
    del backbone
    labels = np.array([r[1] for r in records], dtype=np.int64)
    reports = {}
    for task in ("detection", "type"):
        reports[task] = train_head(task, features, labels, fit, dev, shape[0], args, output)
    write_json(output / "development_summary.json", reports)
    print("\nSTEP 19 DEVELOPMENT TRAINING COMPLETE; official test not accessed.")
    print("Results:", output)


if __name__ == "__main__":
    main()
