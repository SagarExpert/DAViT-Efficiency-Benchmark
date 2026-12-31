"""Step 24: Swin Transformer V2 Tiny frozen-backbone comparison.

Reuses Step 19 data loader, compact CNN head, class-weighted training and
development selection. The original Step 19 manifest is verified and
reused exactly. No official val/test image is accessed for this experiment.
Default: smoke test. --train: full development training.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
import os
import random
import shutil
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

# Work around the previously observed stalled Xet download, before HF import.
os.environ.setdefault("HF_HUB_DISABLE_XET","1")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT","120")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING","1")

import numpy as np
import torch
from torch import nn
from transformers import AutoModel

ROOT = Path(__file__).resolve().parents[1]
TRAIN = importlib.import_module("19_convnextv2_candidate_training")
MODEL_ID = "microsoft/swinv2-tiny-patch4-window8-256"
REVISION = "40213dad8563a5a916d434a1291443c0fa6358f0"


class SwinSpatialBackbone(nn.Module):
    """Map final normalized Swin sequence at 256x256 to N,C,8,8."""
    def __init__(self, model):
        super().__init__()
        self.model=model

    @property
    def config(self):
        return self.model.config

    def forward(self,pixel_values):
        if tuple(pixel_values.shape[-2:])!=(256,256):
            raise ValueError("This experiment uses fixed 256x256 inputs")
        tokens=self.model(pixel_values=pixel_values,return_dict=True).last_hidden_state
        if tokens.ndim!=3 or tuple(tokens.shape[1:])!=(64,768):
            raise RuntimeError(f"Unexpected Swin final token shape {tuple(tokens.shape)}")
        features=tokens.transpose(1,2).reshape(tokens.shape[0],768,8,8).contiguous()
        return SimpleNamespace(last_hidden_state=features)


def latest_reference(root):
    candidates=sorted((root/"execution_logs").glob("convnextv2_development_*"),reverse=True)
    for p in candidates:
        if all((p/name).is_file() for name in ("split_manifest.csv","experiment_config.json","development_summary.json")):
            return p
    raise FileNotFoundError("Complete Step 19 before Step 24")


def read_json(p):
    return json.loads(p.read_text(encoding="utf-8"))


def matched_partition(root,reference):
    records=TRAIN.collect_train(root)
    with (reference/"split_manifest.csv").open(newline="",encoding="utf-8") as f:
        rows=list(csv.DictReader(f))
    if len(rows)!=len(records):
        raise RuntimeError("Step 19 split manifest length differs")
    fit=[];dev=[]
    for i,(row,(path,label,group)) in enumerate(zip(rows,records)):
        if (int(row["index"])!=i or row["path_relative_to_source"]!=path.relative_to(root).as_posix()
                or row["label"]!=TRAIN.CLASSES[label] or row["filename_group"]!=group):
            raise RuntimeError(f"Step 19 manifest mismatch at index {i}")
        if row["partition"]=="fit":
            fit.append(i)
        elif row["partition"]=="development":
            dev.append(i)
        else:
            raise RuntimeError(f"Invalid partition at index {i}")
    if len(fit)!=4171 or len(dev)!=1045:
        raise RuntimeError("Unexpected Step 19 partition lengths")
    if {records[i][2] for i in fit}&{records[i][2] for i in dev}:
        raise RuntimeError("Filename groups overlap")
    # Also match file order and partitions from the deterministic Step 19 splitter.
    fit2,dev2=TRAIN.split_records(records)
    if set(fit)!=set(fit2) or set(dev)!=set(dev2):
        raise RuntimeError("Reference manifest differs from deterministic Step 19 split")
    for name,idx in (("Fit",fit),("Development",dev)):
        print(name,len(idx),dict(Counter(TRAIN.CLASSES[records[i][1]] for i in idx)))
    print("Exact Step 19 split manifest and filename-group separation: PASS")
    return records,np.array(fit,dtype=int),np.array(dev,dtype=int)


def load_pretrained():
    model,info=AutoModel.from_pretrained(MODEL_ID,revision=REVISION,
                       trust_remote_code=False,output_loading_info=True)
    if info.get("missing_keys") or info.get("mismatched_keys") or info.get("error_msgs"):
        raise RuntimeError(f"Pretrained Swin load audit failed: {info}")
    print("Pretrained backbone load: PASS. Unused keys:",info.get("unexpected_keys",[]))
    if model.config.model_type!="swinv2":
        raise RuntimeError("Unexpected backbone architecture")
    return SwinSpatialBackbone(model).requires_grad_(False).eval()


def feature_parity(backbone,records,device):
    sample=TRAIN.Images([records[0],next(r for r in records if r[1]!=0)])
    x=torch.stack([sample[0],sample[1]])
    with torch.no_grad():
        cpu=backbone(pixel_values=x).last_hidden_state.detach().cpu()
        backbone.to(device)
        actual=backbone(pixel_values=x.to(device)).last_hidden_state.detach().cpu()
    if not torch.isfinite(cpu).all() or not torch.isfinite(actual).all():
        raise RuntimeError("Nonfinite CPU/device Swin features")
    d=(cpu-actual).abs()
    print(f"CPU/device Swin feature parity: max abs={d.max().item():.8f}, mean abs={d.mean().item():.8f}")
    if not torch.allclose(cpu,actual,atol=5e-3,rtol=5e-3):
        raise RuntimeError("CPU/device backbone parity outside 0.005 absolute/relative tolerances")
    print("CPU/device Swin feature parity: PASS")
    return backbone


def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for data in iter(lambda:f.read(1024*1024),b""):
            h.update(data)
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--reference-dir",type=Path)
    p.add_argument("--train",action="store_true",help="Full development training after compatibility checks")
    p.add_argument("--device",choices=("directml","cpu"),default="directml")
    p.add_argument("--adapter",type=int,default=0)
    p.add_argument("--batch-size",type=int,default=None,help="Feature extraction batch; default Step 19 batch size")
    args=p.parse_args()
    root=args.root.resolve()
    reference=(args.reference_dir or latest_reference(root)).resolve()
    config=read_json(reference/"experiment_config.json")
    if (config["seed"]!=TRAIN.SEED or config["input_size"]!=256 or config["test_accessed"] is not False
            or config["augmentation"]!="none; deterministic baseline square preprocessing"
            or config["model_id"]!=TRAIN.MODEL_ID):
        raise RuntimeError("Unexpected Step 19 experiment protocol")
    # Reuse actual Step 19 optimizer and stopping settings.
    args.epochs=int(config["epochs"])
    args.patience=int(config["patience"])
    args.head_batch=int(config["head_batch"])
    args.lr=float(config["learning_rate"])
    args.cpu_threads=int(config["cpu_threads"])
    args.batch_size=args.batch_size if args.batch_size is not None else int(config["feature_batch"])
    if args.batch_size<1:
        p.error("Batch size must be positive")
    random.seed(TRAIN.SEED)
    np.random.seed(TRAIN.SEED)
    torch.manual_seed(TRAIN.SEED)
    torch.set_num_threads(args.cpu_threads)
    if args.device=="directml":
        import torch_directml
        device=torch_directml.device(args.adapter)
        adapter=torch_directml.device_name(args.adapter).strip("\x00")
    else:
        device=torch.device("cpu")
        adapter="CPU"
    print(f"Device: {device} | adapter: {adapter}\nBackbone: {MODEL_ID} @ {REVISION}\nStep 19 reference: {reference}")
    records,fit,dev=matched_partition(root,reference)
    print("Official val and test sets are not opened.")
    print(f"Matched head training: seed={TRAIN.SEED}, epochs={args.epochs}, patience={args.patience}, batch={args.head_batch}, lr={args.lr}")
    backbone=load_pretrained()
    backbone=feature_parity(backbone,records,device)
    shape=TRAIN.smoke(backbone,records,device,args.batch_size)
    if tuple(shape)!=(768,8,8):
        raise RuntimeError("Unexpected feature shape")
    if not args.train:
        print("\nSTEP 24 SWIN V2 SMOKE TEST PASSED. Run with --train for full development training.")
        return
    output=root/"execution_logs"/f"swinv2_development_{datetime.now():%Y%m%d_%H%M%S_%f}"
    output.mkdir(parents=True)
    shutil.copyfile(reference/"split_manifest.csv",output/"split_manifest.csv")
    manifest_hash=digest(output/"split_manifest.csv")
    if manifest_hash!=digest(reference/"split_manifest.csv"):
        raise RuntimeError("Split manifest copy changed")
    metadata={
        "model_id":MODEL_ID,"revision":REVISION,"seed":TRAIN.SEED,"input_size":256,
        "device":str(device),"adapter":adapter,"feature_shape":shape,
        "pretraining":"ImageNet-1K; no ChestX-ray8 domain adaptation",
        "training":"frozen backbone, same Step 19 class-weighted CPU CNN-head training",
        "validation":"exact same Step 19 fit/development filename-group split",
        "reference_development_folder":reference.name,"split_manifest_sha256":manifest_hash,
        "grouping_limitation":"filename-derived proxy groups, not verified patient identifiers",
        "test_accessed":False,"augmentation":config["augmentation"],
        "epochs":args.epochs,"patience":args.patience,"head_batch":args.head_batch,
        "feature_batch":args.batch_size,"learning_rate":args.lr,"cpu_threads":args.cpu_threads,
        "torch":torch.__version__,
        "backbone_state_format":"SwinSpatialBackbone wrapper; keys prefixed model.",
        "feature_layout":"final normalized tokens (B,64,768) -> BCHW (B,768,8,8)",
    }
    TRAIN.write_json(output/"experiment_config.json",metadata)
    print("Development outputs:",output,flush=True)
    start=time.perf_counter()
    features=TRAIN.extract(backbone,records,device,args.batch_size,output,shape)
    extraction_seconds=time.perf_counter()-start
    backbone.cpu()
    backbone.config.save_pretrained(output/"backbone_config")
    torch.save(backbone.state_dict(),output/"frozen_backbone.pt")
    del backbone
    labels=np.array([r[1] for r in records],dtype=np.int64)
    reports={}
    for task in ("detection","type"):
        reports[task]=TRAIN.train_head(task,features,labels,fit,dev,shape[0],args,output)
    TRAIN.write_json(output/"development_summary.json",reports)
    print("\nFeature extraction seconds:",extraction_seconds)
    print("STEP 24 SWIN V2 DEVELOPMENT TRAINING COMPLETE; official test not accessed.")
    print("Results:",output)


if __name__=="__main__":
    main()
