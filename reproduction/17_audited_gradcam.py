"""Step 17: Generate logit Grad-CAMs from the verified Step 16 predictions.

No training, no modification of the repository or existing results.
Run in dml_env from source. Requires Step 16 outputs.
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "facebook/dinov2-large"
TASKS = ("detection", "type")
EXPECTED = {"detection": (234, 390), "type": (242, 148)}


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def pick_audit(root, supplied, tasks):
    if supplied is not None:
        folder = supplied.resolve()
        if not all((folder / f"{task}_metrics.json").is_file() and
                   (folder / f"{task}_predictions.csv").is_file() for task in tasks):
            raise FileNotFoundError(f"Missing audited predictions/metrics in {folder}")
        return folder
    candidates = sorted((root / "execution_logs").glob("baseline_audit_*"), reverse=True)
    for folder in candidates:
        if all((folder / f"{task}_metrics.json").is_file() and
               (folder / f"{task}_predictions.csv").is_file() for task in tasks):
            return folder
    raise FileNotFoundError("No complete Step 16 baseline_audit folder found")


def select_cases(rows, task):
    """One representative per confusion-matrix cell: median audit confidence.

    Selection depends only on the audit predictions, not on visual appearance.
    """
    counts = tuple(sum(int(row["true_label"]) == cls for row in rows) for cls in (0, 1))
    if counts != EXPECTED[task] or len({r["image_path"] for r in rows}) != len(rows):
        raise ValueError(f"Invalid audit rows: counts={counts}, or duplicate paths")
    selected = []
    for actual, predicted in ((0, 0), (1, 1), (0, 1), (1, 0)):
        group = [r for r in rows if int(r["true_label"]) == actual and
                 int(r["predicted_label"]) == predicted]
        if not group:
            print(f"No samples in confusion cell {(actual, predicted)}; skipping.")
            continue
        group.sort(key=lambda r: (float(r["confidence"]), r["image_path"]))
        selected.append(group[(len(group)-1)//2])
    return selected


def run_task(root, audit, output, task, args, device):
    import torch
    from torchvision import transforms
    from transformers import AutoConfig, AutoImageProcessor, AutoModel
    from PIL import Image
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from model_davit import Model

    metadata = json.loads((audit / f"{task}_metrics.json").read_text(encoding="utf-8"))
    with (audit / f"{task}_predictions.csv").open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    chosen = select_cases(rows, task)
    names = metadata["class_names"]
    size = int(metadata["input_size"])
    checkpoint = root / "davit" / "saved_models" / "checkpoint-best-f1" / metadata["checkpoint"]
    if sha256_file(checkpoint) != metadata["checkpoint_sha256"]:
        raise RuntimeError(f"Checkpoint hash differs from Step 16: {checkpoint.name}")

    processor = AutoImageProcessor.from_pretrained(MODEL_ID)
    config = AutoConfig.from_pretrained(MODEL_ID)
    settings = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.CenterCrop((size, size)),
    ])
    normalize = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=processor.image_mean, std=processor.image_std),
    ])
    model = Model(vit=AutoModel.from_config(config), processor=processor,
                  args=SimpleNamespace(classify_pneumonia_type=(task == "type")), num_labels=2)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state, strict=True)
    del state
    gc.collect()
    model.to(device).eval()

    # Freezing ViT reduces Grad-CAM memory use. CNN stays differentiable.
    # This is inference-time explainability, not model training.
    for parameter in model.vit.parameters():
        parameter.requires_grad_(False)

    captured = {}
    def save_activation(module, inputs, result):
        captured["activation"] = result
    def save_logits(module, inputs, result):
        captured["logits"] = result

    # Same CNN block targeted by the original notebook, after its final ReLU.
    h1 = model.cnn.register_forward_hook(save_activation)
    h2 = model.classifier.register_forward_hook(save_logits)
    summaries = []
    try:
        print(f"\n=== {task.upper()} | checkpoint hash verified | {len(chosen)} cases ===")
        for index, row in enumerate(chosen, 1):
            captured.clear()
            model.zero_grad(set_to_none=True)
            path = root / "data" / "chest_xray" / "test" / Path(row["image_path"])
            with Image.open(path) as im:
                displayed = settings(im.convert("RGB"))
                tensor = normalize(displayed).unsqueeze(0).to(device)
            actual = int(row["true_label"])
            expected = int(row["predicted_label"])
            audit_p = float(row["confidence"])
            # Explain the predicted class using a raw pre-softmax logit.
            with torch.enable_grad():
                probs = model(pixel_values=tensor)
                p = probs.detach().cpu().numpy()[0]
                prediction = int(p.argmax())
                activation = captured["activation"]
                logits = captured["logits"]
                gradient, = torch.autograd.grad(logits[0, expected], activation)
                activation_np = activation.detach().cpu().numpy()[0]
                gradient_np = gradient.detach().cpu().numpy()[0]
            weights = gradient_np.mean(axis=(1, 2), keepdims=True)
            raw = np.maximum((weights * activation_np).sum(axis=0), 0)
            if not np.isfinite(raw).all():
                raise RuntimeError(f"Nonfinite CAM for {path.name}")
            positive_max = float(raw.max())
            blank = positive_max <= 0
            cam = raw / positive_max if not blank else np.zeros_like(raw)
            # PIL uses width,height; model input is the exact displayed square.
            cam = np.asarray(Image.fromarray(cam.astype(np.float32)).resize(
                displayed.size, resample=Image.Resampling.BILINEAR))
            cam = np.clip(cam, 0, 1)
            current_p = float(p[expected])
            delta = abs(current_p - audit_p)
            consistent = prediction == expected and delta <= args.tolerance
            status = "PASS" if consistent else "CHECK"
            if blank:
                print(f"WARNING: no positive Grad-CAM activation for {path.name}")
            if not consistent:
                print(f"WARNING: audited prediction/confidence changed for {path.name}")
            filename = f"{task}_{index:02d}_{names[actual].lower()}_as_{names[expected].lower()}.png"
            fig, axes = plt.subplots(1, 3, figsize=(12, 4.5))
            axes[0].imshow(displayed, cmap="gray")
            axes[0].set_title("Model input")
            axes[1].imshow(cam, cmap="jet", vmin=0, vmax=1)
            axes[1].set_title("Logit Grad-CAM")
            axes[2].imshow(displayed, cmap="gray")
            axes[2].imshow(cam, cmap="jet", vmin=0, vmax=1, alpha=0.4)
            axes[2].set_title("Overlay")
            for ax in axes:
                ax.axis("off")
            fig.suptitle(
                f"Actual: {names[actual]} | Audited: {names[expected]} ({audit_p:.4f})\n"
                f"Current: {names[prediction]} | Explained: {names[expected]} ({current_p:.4f})"
                + (" | CHECK" if not consistent else ""),
                fontsize=11,
            )
            fig.tight_layout()
            fig.savefig(output / filename, dpi=300, bbox_inches="tight")
            plt.close(fig)
            summaries.append({
                "task": task, "image_path": row["image_path"],
                "actual": names[actual], "audited_prediction": names[expected],
                "recomputed_prediction": names[prediction], "explained_class": names[expected],
                "audited_confidence": audit_p, "recomputed_target_probability": current_p,
                "absolute_probability_difference": delta, "consistency": status,
                "blank_cam": bool(blank), "target_layer": "cnn",
                "score": "pre_softmax_logit", "output_image": filename,
            })
            print(f"{path.name} | {names[actual]} -> {names[expected]} | "
                  f"audit={audit_p:.6f} current={current_p:.6f} delta={delta:.6f} {status}", flush=True)
            captured.clear()
            del tensor, probs, activation, logits, gradient, activation_np, gradient_np
    finally:
        h1.remove()
        h2.remove()
        captured.clear()
    del model
    gc.collect()
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("both", "detection", "type"), default="both")
    parser.add_argument("--audit-dir", type=Path, default=None)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--device", choices=("directml", "cpu"), default="directml")
    parser.add_argument("--adapter", type=int, default=0)
    parser.add_argument("--tolerance", type=float, default=0.005,
                        help="Maximum probability difference between batch audit and single-image CAM")
    args = parser.parse_args()
    if args.tolerance < 0:
        parser.error("Tolerance must be nonnegative")
    root = args.root.resolve()
    sys.path.insert(0, str(root / "davit"))
    import torch
    if args.device == "directml":
        import torch_directml
        print("DirectML adapter:", torch_directml.device_name(args.adapter))
        device = torch_directml.device(args.adapter)
    else:
        device = torch.device("cpu")
    tasks = TASKS if args.task == "both" else (args.task,)
    audit = pick_audit(root, args.audit_dir, tasks)
    output = root / "execution_logs" / ("audited_gradcam_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    output.mkdir(parents=True, exist_ok=False)
    print("Audit:", audit)
    print("Device:", device)
    data = []
    for task in tasks:
        data.extend(run_task(root, audit, output, task, args, device))
        with (output / "gradcam_audit.csv").open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    ok = sum(row["consistency"] == "PASS" for row in data)
    blank = sum(row["blank_cam"] for row in data)
    print(f"\nGRAD-CAM AUDIT COMPLETE | {ok}/{len(data)} confidence checks passed | {blank} blank maps")
    print("Results:", output)
    if ok != len(data):
        print("Do not use CHECK figures as verified reproductions; inspect differences first.")


if __name__ == "__main__":
    main()
