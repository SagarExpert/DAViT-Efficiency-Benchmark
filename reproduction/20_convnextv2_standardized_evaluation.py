"""Step 20: Evaluate the fixed Step 19 candidate on the official test split.

Loads saved backbone and best development-selected heads strictly, without
network downloads or training. Reports metrics and Step 18-compatible timing.
Do not tune models on these test results; use the Step 19 development split.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, roc_auc_score, roc_curve)
from transformers import AutoConfig, AutoModel

ROOT = Path(__file__).resolve().parents[1]
TRAIN = importlib.import_module("19_convnextv2_candidate_training")
BENCH = importlib.import_module("18_baseline_efficiency_benchmark")
TASKS = ("detection", "type")
METRIC_KEYS = ("accuracy", "precision", "recall", "specificity", "f1", "macro_f1",
               "hard_prediction_auc", "probability_roc_auc", "brier_score_binary",
               "ece_top_label")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for data in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(data)
    return h.hexdigest()


def latest(root, prefix, required):
    options = sorted((root / "execution_logs").glob(prefix + "*"), reverse=True)
    for p in options:
        if p.is_dir() and all((p / name).is_file() for name in required):
            return p
    raise FileNotFoundError(f"No complete {prefix} run found. Required: {required}")


def records_for_test(root):
    base = root / "data" / "chest_xray" / "test"
    records = []
    for folder in ("NORMAL", "PNEUMONIA"):
        directory = base / folder
        if not directory.is_dir():
            raise FileNotFoundError(directory)
        for p in sorted(directory.rglob("*")):
            if not p.is_file() or p.suffix.lower() not in TRAIN.IMAGE_EXT or p.name.startswith("."):
                continue
            if folder == "NORMAL":
                y = 0
            else:
                name = p.name.lower()
                b, v = "bacteria" in name, "virus" in name
                if b == v:
                    raise ValueError(f"Unknown or ambiguous test label: {p}")
                y = 1 if b else 2
            records.append((p, y, None))
    counts = np.bincount([r[1] for r in records], minlength=3).tolist()
    if counts != [234, 242, 148]:
        raise RuntimeError(f"Official test count mismatch: {counts}; expected [234,242,148]")
    print("Official test set counts (normal, bacterial, viral):", counts)
    return records


def binary_metrics(y, probabilities):
    p = np.asarray(probabilities, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    if p.shape != (len(y), 2) or not np.isfinite(p).all():
        raise RuntimeError("Invalid probability matrix")
    if not np.allclose(p.sum(axis=1), 1.0, atol=1e-5) or (p < 0).any() or (p > 1).any():
        raise RuntimeError("Probabilities are not valid binary softmax outputs")
    pred = p.argmax(axis=1)
    tn, fp, fn, tp = [int(x) for x in confusion_matrix(y, pred, labels=[0, 1]).ravel()]
    conf = p.max(axis=1)
    correct = (pred == y)
    # Fifteen equal-width top-label confidence bins, including conf=1 in last.
    index = np.minimum((conf * 15).astype(int), 14)
    ece = 0.0
    bins = []
    for i in range(15):
        mask = index == i
        n = int(mask.sum())
        avg_conf = float(conf[mask].mean()) if n else None
        avg_acc = float(correct[mask].mean()) if n else None
        if n:
            ece += n / len(y) * abs(avg_acc - avg_conf)
        bins.append({"lower": i/15, "upper": (i+1)/15, "n": n,
                     "confidence": avg_conf, "accuracy": avg_acc})
    metrics = {
        "n": len(y), "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "specificity": tn / (tn+fp),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "macro_f1": float(f1_score(y, pred, average="macro", labels=[0,1], zero_division=0)),
        "hard_prediction_auc": float(roc_auc_score(y, pred)),
        "probability_roc_auc": float(roc_auc_score(y, p[:,1])),
        "brier_score_binary": float(np.mean((p[:,1]-y)**2)),
        "ece_top_label": float(ece), "ece_bins": 15,
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }
    return metrics, pred, bins


class Probabilities(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_tensor):
        return self.model(input_tensor).softmax(dim=1)


def evaluate(task, backbone, head, records, root, device, output, baseline, metadata):
    if task == "detection":
        used = records
        labels = [int(r[1] != 0) for r in used]
        names = ["NORMAL", "PNEUMONIA"]
    else:
        used = [r for r in records if r[1] != 0]
        labels = [r[1]-1 for r in used]
        names = ["BACTERIAL", "VIRAL"]
    if baseline["n"] != len(used) or baseline["class_names"] != names:
        raise RuntimeError(f"Baseline sample count or class order mismatch for {task}")
    loader = DataLoader(TRAIN.Images(used), batch_size=8, shuffle=False, num_workers=0)
    model = Probabilities(TRAIN.Candidate(backbone, head)).to(device).eval()
    chunks = []
    start = time.perf_counter()
    with torch.no_grad():
        for i, x in enumerate(loader):
            p = model(x.to(device)).detach().cpu().numpy()
            chunks.append(p)
            if (i+1) % 10 == 0 or i+1 == len(loader):
                print(f"{task}: processed {min((i+1)*8, len(used))}/{len(used)}", flush=True)
    elapsed = time.perf_counter()-start
    probs = np.concatenate(chunks)
    metrics, predicted, bins = binary_metrics(labels, probs)
    metrics.update({
        "task": task, "class_names": names, "input_size": TRAIN.SIZE,
        "batch_size": 8, "device": str(device), "evaluation_seconds": elapsed,
        "evaluation_ms_per_image": elapsed*1000/len(used),
        "timing_scope": "image load + transforms + batching + device transfer + forward + CPU readback",
        **metadata,
    })
    write_json(output / f"{task}_metrics.json", metrics)
    write_json(output / f"{task}_calibration_bins.json", bins)
    with (output / f"{task}_predictions.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["index","image_path","true_label","predicted_label",
                    "probability_class_0","probability_class_1","confidence","correct"])
        for i, (r, y, q, p) in enumerate(zip(used, labels, predicted, probs)):
            w.writerow([i, r[0].relative_to(root).as_posix(), y, int(q),
                        float(p[0]), float(p[1]), float(p.max()), int(q == y)])
    print(json.dumps(metrics, indent=2), flush=True)
    # ROC values are saved, allowing plotting without rerunning inference.
    fpr, tpr, thresh = roc_curve(labels, probs[:,1])
    with (output / f"{task}_roc_points.csv").open("w",newline="",encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["false_positive_rate","true_positive_rate","threshold"])
        w.writerows(zip(fpr,tpr,thresh))
    return metrics, model


def conv_linear_macs(model, x):
    counts = {"convolution": 0, "linear": 0, "attention_matmuls": 0}
    handles = []
    def conv_hook(module, args, output):
        kh, kw = module.kernel_size
        counts["convolution"] += int(output.numel()) * (module.in_channels//module.groups) * kh*kw
    def linear_hook(module, args, output):
        counts["linear"] += int(output.numel()) * module.in_features
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            handles.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, nn.Linear):
            handles.append(m.register_forward_hook(linear_hook))
    try:
        with torch.no_grad():
            model(x).detach().cpu()
    finally:
        for h in handles:
            h.remove()
    total = sum(counts.values())
    return {"estimated_macs": total, "estimated_gmacs": total/1e9,
            "approx_gflops_two_ops_per_mac": 2*total/1e9, "mac_breakdown": counts,
            "scope": "Conv2d + Linear + QK/AV (none in ConvNeXt); excludes GRN, normalization, activation, pooling and other ops"}


def efficiency(model, root, run, output, device, baseline_eff):
    inputs = []
    val_records = []
    for rel in baseline_eff["validation_images"]:
        path = root / "data" / "chest_xray" / "val" / rel.replace("\\", "/")
        if not path.is_file():
            raise FileNotFoundError(path)
        val_records.append((path, 0, None))
    if len(val_records) != 8:
        raise RuntimeError("Expected Step 18 fixed batch of 8 images")
    dataset = TRAIN.Images(val_records)
    inputs = torch.stack([dataset[i] for i in range(len(dataset))]).to(device)
    model.eval()
    latency = []
    all_rows = []
    warmup = int(baseline_eff["warmup_iterations"])
    for b in (1, 8):
        reps = next(x["repetitions"] for x in baseline_eff["latency"] if x["batch_size"] == b)
        summary, ms = BENCH.measure_latency(model, inputs, b, warmup, reps)
        latency.append(summary)
        all_rows.extend((b,i+1,value) for i,value in enumerate(ms))
        print(f"Batch {b} latency:\n"+json.dumps(summary, indent=2),flush=True)
    with (output / "latency_measurements.csv").open("w",newline="",encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["batch_size","iteration","batch_ms"])
        w.writerows(all_rows)
    state_size = sum(x.numel()*x.element_size() for x in model.state_dict().values())
    files = [run/"frozen_backbone.pt", run/"detection_head_best.pt"]
    result = {"model":"ConvNeXt V2 Tiny + compact CNN head (detection)",
              "input_size": TRAIN.SIZE, "dtype": "torch.float32",
              "parameters": sum(p.numel() for p in model.parameters()),
              "state_size_mib": state_size/2**20,
              "checkpoint_file_mib": sum(p.stat().st_size for p in files)/2**20,
              "checkpoint_size_scope":"shared backbone + detection head files; excludes cache and type head",
              "validation_images":baseline_eff["validation_images"], "device":str(device),
              "timing_scope": "device-resident model forward plus CPU result readback; no image loading or preprocessing",
              "warmup_iterations":warmup, "latency":latency,
              "compute":conv_linear_macs(model, inputs[:1])}
    write_json(output / "candidate_efficiency.json", result)
    return result


def compare(output, candidate_metrics, references, candidate_eff, baseline_eff):
    rows = []
    for task in TASKS:
        for key in METRIC_KEYS:
            old, new = float(references[task][key]), float(candidate_metrics[task][key])
            rows.append([task,key,old,new,new-old,
                         "fraction; multiply by 100 for percentage-point delta" if key not in ("brier_score_binary","ece_top_label") else "absolute difference; lower is better"])
    for key in ("parameters","state_size_mib","checkpoint_file_mib"):
        old,new = baseline_eff[key],candidate_eff[key]
        rows.append(["efficiency",key,old,new,new-old,"lower is better"])
    old,new = baseline_eff["compute"]["estimated_gmacs"],candidate_eff["compute"]["estimated_gmacs"]
    rows.append(["efficiency","estimated_gmacs",old,new,new-old,"same approximate conv/linear + attention convention"])
    for b in (1,8):
        oldrow=next(x for x in baseline_eff["latency"] if x["batch_size"]==b)
        newrow=next(x for x in candidate_eff["latency"] if x["batch_size"]==b)
        for k in ("mean_batch_ms","median_batch_ms","p95_batch_ms","mean_ms_per_image","throughput_images_per_second"):
            old,new=oldrow[k],newrow[k]
            rows.append([f"batch_{b}",k,old,new,new-old,"higher is better" if k.startswith("throughput") else "lower is better"])
    with (output/"comparison.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f)
        w.writerow(["task","metric","davit_baseline","convnextv2_candidate","candidate_minus_baseline","interpretation"])
        w.writerows(rows)
    headline = {
        "parameter_reduction_percent":100*(1-candidate_eff["parameters"]/baseline_eff["parameters"]),
        "gmacs_reduction_percent":100*(1-candidate_eff["compute"]["estimated_gmacs"]/baseline_eff["compute"]["estimated_gmacs"]),
        "batch1_mean_latency_speedup":next(x for x in baseline_eff["latency"] if x["batch_size"]==1)["mean_batch_ms"]/next(x for x in candidate_eff["latency"] if x["batch_size"]==1)["mean_batch_ms"],
        "test_accuracy_delta_percentage_points":{t:100*(candidate_metrics[t]["accuracy"]-references[t]["accuracy"]) for t in TASKS},
        "test_macro_f1_delta_percentage_points":{t:100*(candidate_metrics[t]["macro_f1"]-references[t]["macro_f1"]) for t in TASKS},
        "note":"Checkpoint benchmark: medically domain-adapted published DAViT vs ImageNet-pretrained frozen ConvNeXt V2 with newly trained heads. Different training provenance; no attribution solely to backbone. Test results must not be used to tune either model."
    }
    write_json(output/"comparison_summary.json",headline)
    print("\n=== EFFICIENCY ===\n"+json.dumps(candidate_eff,indent=2))
    print("\n=== COMPARISON SUMMARY ===\n"+json.dumps(headline,indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--development-dir",type=Path)
    parser.add_argument("--baseline-efficiency-dir",type=Path)
    parser.add_argument("--adapter",type=int,default=0)
    args=parser.parse_args()
    root=args.root.resolve()
    run=(args.development_dir or latest(root,"convnextv2_development_",
        ["development_summary.json","experiment_config.json","frozen_backbone.pt","detection_head_best.pt","type_head_best.pt","backbone_config/config.json","split_manifest.csv"])).resolve()
    effdir=(args.baseline_efficiency_dir or latest(root,"baseline_efficiency_",["baseline_efficiency.json"])).resolve()
    baseline_eff=read_json(effdir/"baseline_efficiency.json")
    audit=root/"execution_logs"/baseline_eff["audit_folder"]
    references={t:read_json(audit/f"{t}_metrics.json") for t in TASKS}
    if references["detection"]["checkpoint_sha256"] != baseline_eff["checkpoint_sha256"]:
        raise RuntimeError("Baseline efficiency and classification checkpoints differ")
    config=read_json(run/"experiment_config.json")
    dev=read_json(run/"development_summary.json")
    if config["test_accessed"] is not False or config["input_size"] != TRAIN.SIZE:
        raise RuntimeError("Training provenance or input size mismatch")
    if config["model_id"] != TRAIN.MODEL_ID or config["revision"] != TRAIN.REVISION:
        raise RuntimeError("Step 19 architecture/revision mismatch")
    for t in TASKS:
        if dev[t]["selection_metric"] != "development macro F1" or dev[t]["head_checkpoint"] != f"{t}_head_best.pt":
            raise RuntimeError("Unexpected head selection provenance")
    with (run/"split_manifest.csv").open(newline="",encoding="utf-8") as f:
        manifest=list(csv.DictReader(f))
    if len(manifest)!=5216 or any(not r["path_relative_to_source"].startswith("data/chest_xray/train/") for r in manifest):
        raise RuntimeError("Unexpected data split manifest provenance")
    fit={r["filename_group"] for r in manifest if r["partition"]=="fit"}
    devgroups={r["filename_group"] for r in manifest if r["partition"]=="development"}
    if fit & devgroups or sum(r["partition"]=="fit" for r in manifest)!=4171 or sum(r["partition"]=="development" for r in manifest)!=1045:
        raise RuntimeError("Training manifest audit failed")
    import torch_directml
    adapter=torch_directml.device_name(args.adapter).strip("\x00")
    device=torch_directml.device(args.adapter)
    if adapter != baseline_eff["adapter"].strip("\x00") or str(device)!=baseline_eff["device"]:
        raise RuntimeError("Select the same DirectML adapter used by Step 18 for comparable timings")
    if baseline_eff["input_size"]!=TRAIN.SIZE or baseline_eff["dtype"]!="torch.float32":
        raise RuntimeError("Baseline size or dtype mismatch")
    print("DirectML adapter:",adapter)
    print("Development run:",run)
    print("Reference audit:",audit)
    print("Reference efficiency:",effdir)
    print("Training manifest / checkpoint selection provenance: PASS")
    backbone_path=run/"frozen_backbone.pt"
    backbone=AutoModel.from_config(AutoConfig.from_pretrained(run/"backbone_config",local_files_only=True))
    backbone.load_state_dict(torch.load(backbone_path,map_location="cpu",weights_only=True),strict=True)
    backbone.requires_grad_(False)
    backbone.eval().to(device)
    heads={}
    metadata={}
    backbone_hash=digest(backbone_path)
    channels=int(config["feature_shape"][0])
    for t in TASKS:
        head=TRAIN.CompactHead(channels)
        p=run/f"{t}_head_best.pt"
        head.load_state_dict(torch.load(p,map_location="cpu",weights_only=True),strict=True)
        heads[t]=head.eval()
        metadata[t]={"development_folder":run.name,"selected_epoch":dev[t]["best_epoch"],
                     "backbone_checkpoint_sha256":backbone_hash,"head_checkpoint_sha256":digest(p)}
    print("Backbone and both head checkpoints: strict load PASS")
    records=records_for_test(root)
    output=root/"execution_logs"/f"convnextv2_test_audit_{datetime.now():%Y%m%d_%H%M%S_%f}"
    output.mkdir(parents=True)
    write_json(output/"provenance.json",{"development_folder":run.name,"baseline_efficiency_folder":effdir.name,
        "baseline_audit_folder":audit.name,"adapter":adapter,"device":str(device),
        "test_use":"fixed development-selected checkpoints; no training, threshold optimization, or model selection on test",
        "checkpoints":metadata,"training_config":config})
    candidate_metrics={}
    detection_model=None
    for t in TASKS:
        candidate_metrics[t],model=evaluate(t,backbone,heads[t],records,root,device,output,references[t],metadata[t])
        if t=="detection":
            detection_model=model
    print("\n=== STEP 18 MATCHED EFFICIENCY PROTOCOL ===",flush=True)
    candidate_eff=efficiency(detection_model,root,run,output,device,baseline_eff)
    compare(output,candidate_metrics,references,candidate_eff,baseline_eff)
    print("\nSTEP 20 STANDARDIZED EVALUATION COMPLETE")
    print("Results:",output)


if __name__=="__main__":
    main()
