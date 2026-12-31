"""Step 18: Measure verified DAViT model efficiency on local hardware.

No training. Timed input is already on the device; each output is read back to
CPU to finish pending DirectML work. Uses fixed validation images (not test).
Outputs are saved in a new execution_logs folder.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "facebook/dinov2-large"


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def latency_summary(ms, batch_size):
    values = np.asarray(ms, dtype=float)
    if not len(values) or not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Invalid latency measurements")
    return {
        "batch_size": batch_size, "repetitions": len(values),
        "mean_batch_ms": float(values.mean()), "median_batch_ms": float(np.median(values)),
        "p95_batch_ms": float(np.percentile(values, 95)),
        "std_batch_ms": float(values.std()),
        "mean_ms_per_image": float(values.mean() / batch_size),
        "throughput_images_per_second": float(batch_size * 1000 / values.mean()),
    }


def measure_latency(model, inputs, batch_size, warmup, repeats):
    """Reusable protocol for models returning a tensor: forward + CPU readback."""
    import torch
    values = []
    with torch.no_grad():
        def run(i):
            x = inputs if batch_size == len(inputs) else inputs[i % len(inputs):i % len(inputs)+1]
            return model(x).detach().cpu()
        for i in range(warmup):
            run(i)
        for i in range(repeats):
            start = time.perf_counter()
            output = run(i)
            elapsed = (time.perf_counter() - start) * 1000
            if output.shape != (batch_size, 2):
                raise ValueError(f"Unexpected model output shape {tuple(output.shape)}")
            values.append(elapsed)
    return latency_summary(values, batch_size), values


def measure_macs(model, input_tensor):
    """Estimate conv/linear MACs + QK/AV attention MACs from runtime shapes.
    Excludes normalization, softmax, activation, pooling, bias and interpolation.
    """
    import torch
    counts = {"convolution": 0, "linear": 0}
    shape = {}
    handles = []
    def conv_hook(module, args, out):
        kh, kw = module.kernel_size
        counts["convolution"] += int(out.numel()) * (module.in_channels // module.groups) * kh * kw
    def linear_hook(module, args, out):
        counts["linear"] += int(out.numel()) * module.in_features
    def vit_hook(module, args, out):
        shape["tokens"], shape["width"] = out.last_hidden_state.shape[1:]
    for submodule in model.modules():
        if isinstance(submodule, torch.nn.Conv2d):
            handles.append(submodule.register_forward_hook(conv_hook))
        elif isinstance(submodule, torch.nn.Linear):
            handles.append(submodule.register_forward_hook(linear_hook))
    handles.append(model.vit.register_forward_hook(vit_hook))
    try:
        with torch.no_grad():
            model(input_tensor).detach().cpu()
    finally:
        for handle in handles:
            handle.remove()
    # Q @ K^T and attention @ V, excluding softmax. All encoder layers have
    # identical full self-attention size in DINOv2-large.
    layers = int(model.vit.config.num_hidden_layers)
    counts["attention_matmuls"] = int(2 * layers * shape["tokens"]**2 * shape["width"])
    total = sum(counts.values())
    return {
        "estimated_macs": total, "estimated_gmacs": total / 1e9,
        "approx_gflops_two_ops_per_mac": total * 2 / 1e9,
        "mac_breakdown": counts, "token_count": int(shape["tokens"]),
        "hidden_width": int(shape["width"]), "layers": layers,
        "scope": "Conv2d + Linear + QK/AV attention matrix products; excludes other ops",
        "note": "Analytical MAC count, not identical to the paper's fvcore FLOP accounting.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--audit-dir", type=Path, default=None)
    parser.add_argument("--device", choices=("directml", "cpu"), default="directml")
    parser.add_argument("--adapter", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()
    if args.warmup < 1 or args.repeats < 2:
        parser.error("Use at least one warmup and two measured repetitions")
    root = args.root.resolve()
    sys.path.insert(0, str(root / "davit"))
    import torch
    import torchvision
    import transformers
    from torchvision import transforms
    from transformers import AutoConfig, AutoImageProcessor, AutoModel
    from PIL import Image
    from model_davit import Model
    import gc

    adapter = "CPU"
    if args.device == "directml":
        import torch_directml
        adapter = torch_directml.device_name(args.adapter)
        device = torch_directml.device(args.adapter)
    else:
        device = torch.device("cpu")
    if args.audit_dir is not None:
        audit = args.audit_dir.resolve()
    else:
        candidates = [p for p in (root / "execution_logs").glob("baseline_audit_*")
                      if (p / "detection_metrics.json").is_file()]
        if not candidates:
            raise FileNotFoundError("Run Step 16 first.")
        audit = sorted(candidates, reverse=True)[0]
    reference = json.loads((audit / "detection_metrics.json").read_text(encoding="utf-8"))
    checkpoint = root / "davit" / "saved_models" / "checkpoint-best-f1" / reference["checkpoint"]
    observed_hash = sha256_file(checkpoint)
    if observed_hash != reference["checkpoint_sha256"]:
        raise RuntimeError("Checkpoint hash differs from the verified Step 16 checkpoint")
    size = int(reference["input_size"])
    print(f"DirectML adapter / CPU: {adapter}; device: {device}")
    print(f"Checkpoint hash verified; input size {size}x{size}")

    processor = AutoImageProcessor.from_pretrained(MODEL_ID)
    config = AutoConfig.from_pretrained(MODEL_ID)
    model = Model(AutoModel.from_config(config), processor,
                  SimpleNamespace(classify_pneumonia_type=False), num_labels=2)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state, strict=True)
    del state
    gc.collect()
    model.to(device).eval()
    print("Strict checkpoint load successful.")

    val = root / "data" / "chest_xray" / "val"
    normal = sorted((val / "NORMAL").rglob("*.jpeg"))[:4]
    positive = sorted((val / "PNEUMONIA").rglob("*.jpeg"))[:4]
    if len(normal) != 4 or len(positive) != 4:
        raise ValueError("Expected at least four validation images of each class")
    paths = [p for pair in zip(normal, positive) for p in pair]
    transform = transforms.Compose([
        transforms.Resize((size, size)), transforms.CenterCrop((size, size)),
        transforms.ToTensor(), transforms.Normalize(processor.image_mean, processor.image_std),
    ])
    tensors = []
    for path in paths:
        with Image.open(path) as img:
            tensors.append(transform(img.convert("RGB")))
    inputs = torch.stack(tensors).to(device)
    print("Fixed validation input batch:", tuple(inputs.shape))

    results = {
        "model": "DAViT DINOv2-large + CNN", "adapter": adapter, "device": str(device),
        "checkpoint": checkpoint.name, "checkpoint_sha256": observed_hash,
        "audit_folder": audit.name, "input_size": size, "dtype": str(inputs.dtype),
        "python": sys.version, "torch": torch.__version__, "torchvision": torchvision.__version__,
        "transformers": transformers.__version__, "validation_images": [str(p.relative_to(val)) for p in paths],
        "parameters": int(sum(p.numel() for p in model.parameters())),
        "state_size_mib": sum(p.numel() * p.element_size() for p in model.state_dict().values()) / 2**20,
        "checkpoint_file_mib": checkpoint.stat().st_size / 2**20,
        "warmup_iterations": args.warmup,
        "timing_scope": "device-resident model forward plus CPU result readback; no image loading or preprocessing",
        "latency": [],
    }
    output = root / "execution_logs" / ("baseline_efficiency_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    output.mkdir(parents=True, exist_ok=False)
    all_times = []
    for batch_size in (1, 8):
        print(f"Benchmarking batch size {batch_size}: {args.warmup} warmups, {args.repeats} measurements", flush=True)
        summary, times = measure_latency(model, inputs, batch_size, args.warmup, args.repeats)
        results["latency"].append(summary)
        all_times += [(batch_size, i + 1, value) for i, value in enumerate(times)]
        print(json.dumps(summary, indent=2), flush=True)
    results["compute"] = measure_macs(model, inputs[:1])
    (output / "baseline_efficiency.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    with (output / "latency_measurements.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["batch_size", "repetition", "batch_latency_ms"])
        writer.writerows(all_times)
    print("\n=== BASELINE EFFICIENCY RESULTS ===")
    print(json.dumps(results, indent=2))
    print("BASELINE EFFICIENCY BENCHMARK COMPLETE")
    print("Results:", output)


if __name__ == "__main__":
    main()
