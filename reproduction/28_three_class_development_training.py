"""Step 28: direct NORMAL / BACTERIAL / VIRAL development-only training.

Train one new three-output compact CNN head for each frozen candidate using
the read-only Step 19 / 24 training feature caches and exact original split.
No official validation/test images, predictions or metrics are used.
Existing binary checkpoints are untouched. Execute from source/ in dml_env.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
import random
import shutil
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch import nn
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                             confusion_matrix, roc_auc_score, log_loss)

TRAIN = importlib.import_module("19_convnextv2_candidate_training")
SWIN = importlib.import_module("24_swinv2_candidate_training")
ROOT = Path(__file__).resolve().parents[1]
CLASSES = list(TRAIN.CLASSES)
MODELS = ("convnextv2", "swinv2")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8*1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()


class ThreeClassHead(TRAIN.CompactHead):
    """Same compact spatial refinement and pooling, exactly three outputs."""
    def __init__(self, channels=768):
        super().__init__(channels)
        self.classifier = nn.Linear(128,3)


def check_configs(conv, swin):
    a = read_json(conv/"experiment_config.json")
    b = read_json(swin/"experiment_config.json")
    for config,model_id,revision in ((a,TRAIN.MODEL_ID,TRAIN.REVISION),
                                    (b,SWIN.MODEL_ID,SWIN.REVISION)):
        if (config["model_id"]!=model_id or config["revision"]!=revision
            or config["input_size"]!=256 or tuple(config["feature_shape"])!=(768,8,8)
            or config["test_accessed"] is not False
            or config["augmentation"]!="none; deterministic baseline square preprocessing"):
            raise RuntimeError("Unexpected backbone or training protocol")
    for k in ("seed","epochs","patience","learning_rate","head_batch","cpu_threads"):
        if a[k]!=b[k]:
            raise RuntimeError(f"Training protocol differs: {k}")
    if a["seed"]!=42 or b["device"]!="cpu" or b["reference_development_folder"]!=conv.name:
        raise RuntimeError("Unexpected original experiment provenance")
    manifest_hash=sha256(conv/"split_manifest.csv")
    if (manifest_hash!=sha256(swin/"split_manifest.csv")
        or manifest_hash!=b["split_manifest_sha256"]):
        raise RuntimeError("Different candidate split manifests")
    return a,b,manifest_hash


def validate_feature_batch(x):
    if not np.isfinite(x).all():
        raise RuntimeError("Nonfinite cached features")
    return torch.from_numpy(x)


def batch_features(store, idx):
    # Advanced indexing gives a writable batch copy, leaving mmap untouched.
    batch=np.asarray(store[idx],dtype=np.float32)
    return validate_feature_batch(batch)


def probabilities(logits):
    logits=np.asarray(logits,dtype=np.float64)
    if logits.ndim!=2 or logits.shape[1]!=3 or not np.isfinite(logits).all():
        raise ValueError("Expected finite N x 3 logits")
    e=np.exp(logits-logits.max(axis=1,keepdims=True))
    return e/e.sum(axis=1,keepdims=True)


def metrics(y, probs):
    y=np.asarray(y,dtype=int)
    probs=np.asarray(probs,dtype=np.float64)
    if (probs.shape!=(len(y),3) or not np.isfinite(probs).all()
        or np.any(probs<0) or not np.allclose(probs.sum(axis=1),1,atol=1e-6)
        or set(np.unique(y))!={0,1,2}):
        raise ValueError("Invalid multiclass inputs or missing class")
    pred=probs.argmax(axis=1)
    mat=confusion_matrix(y,pred,labels=[0,1,2])
    precision=precision_score(y,pred,average=None,labels=[0,1,2],zero_division=0)
    recall=recall_score(y,pred,average=None,labels=[0,1,2],zero_division=0)
    f1=f1_score(y,pred,average=None,labels=[0,1,2],zero_division=0)
    confidence=probs.max(axis=1)
    bins=np.minimum((confidence*15).astype(int),14)
    ece=0.
    for i in range(15):
        idx=bins==i
        if idx.any():
            ece+=idx.mean()*abs((pred[idx]==y[idx]).mean()-confidence[idx].mean())
    onehot=np.eye(3)[y]
    per_class={}
    for i,name in enumerate(CLASSES):
        tp=int(mat[i,i])
        fn=int(mat[i,:].sum()-tp)
        fp=int(mat[:,i].sum()-tp)
        tn=int(len(y)-tp-fn-fp)
        per_class[name]={"support":int(mat[i,:].sum()),"precision":float(precision[i]),
            "recall":float(recall[i]),"specificity":float(tn/(tn+fp)),
            "f1":float(f1[i]),"roc_auc_ovr":float(roc_auc_score(y==i,probs[:,i]))}
    return {"n":len(y),"accuracy":float(accuracy_score(y,pred)),
        "macro_f1":float(f1.mean()),"macro_precision":float(precision.mean()),
        "macro_recall":float(recall.mean()),"balanced_accuracy":float(recall.mean()),
        "macro_roc_auc_ovr":float(np.mean([v["roc_auc_ovr"] for v in per_class.values()])),
        "multiclass_brier_sum":float(np.mean(np.sum((probs-onehot)**2,axis=1))),
        "negative_log_likelihood":float(log_loss(y,probs,labels=[0,1,2])),
        "ece_top_label":float(ece),"ece_bins":15,"confusion_matrix":mat.tolist(),
        "per_class":per_class}


def evaluate_head(head,store,indices,batch_size):
    head.eval()
    logits=[]
    with torch.no_grad():
        for start in range(0,len(indices),batch_size):
            idx=indices[start:start+batch_size]
            logits.append(head(batch_features(store,idx)).cpu().numpy())
    return np.concatenate(logits,axis=0)


def write_dev_csv(path,records,indices,y,logits,root):
    probs=probabilities(logits)
    with path.open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f)
        w.writerow(["index","image_path","filename_group","true_label","predicted_label",
                    "logit_0","logit_1","logit_2","probability_class_0",
                    "probability_class_1","probability_class_2","confidence"])
        for j,i in enumerate(indices):
            p,l,g=records[i]
            w.writerow([int(i),p.relative_to(root).as_posix(),g,int(y[i]),
                        int(probs[j].argmax()),*map(float,logits[j]),*map(float,probs[j]),
                        float(probs[j].max())])


def train_model(model,run,cfg,records,fit,dev,output,root,manifest_hash):
    feature_path=run/"train_spatial_features.npy"
    if not feature_path.is_file():
        raise FileNotFoundError(f"Missing original feature cache: {feature_path}")
    backbone_path=run/"frozen_backbone.pt"
    # Previously reported exact checkpoint hashes, recorded by Steps 20 and 25.
    expected={"convnextv2":"b3017f734f2a835802a6bd33db5f0f20f33a68316adbf41c8eb8318531649d4c",
              "swinv2":"86c4e4734145b6396d3f6fba81e3f69ce21fbab73014f02bfa3eec8d7f4169e1"}[model]
    backbone_hash=sha256(backbone_path)
    if backbone_hash!=expected:
        raise RuntimeError(f"{model}: backbone differs from original audited experiment")
    print(f"\n=== {model.upper()} | hashing read-only feature cache ===",flush=True)
    cache_hash=sha256(feature_path)
    store=np.load(feature_path,mmap_mode="r",allow_pickle=False)
    if store.shape!=(len(records),768,8,8) or store.dtype!=np.float32 or store.flags.writeable:
        raise RuntimeError("Unexpected original feature cache layout")
    print(f"Feature cache verified for shape/dtype: {tuple(store.shape)} float32; backbone hash PASS",flush=True)
    seed=int(cfg["seed"])
    torch.manual_seed(seed)
    random.seed(seed)
    rng=np.random.default_rng(seed)
    y=np.asarray([r[1] for r in records],dtype=np.int64)
    counts=np.bincount(y[fit],minlength=3)
    weights=torch.tensor(len(fit)/(3.0*counts),dtype=torch.float32)
    head=ThreeClassHead(768)
    opt=torch.optim.AdamW(head.parameters(),lr=float(cfg["learning_rate"]),weight_decay=1e-4)
    criterion=nn.CrossEntropyLoss(weight=weights)
    best=-1.
    best_epoch=0
    history=[]
    batch=int(cfg["head_batch"])
    start=time.perf_counter()
    cp=output/f"{model}_three_class_head_best.pt"
    for epoch in range(1,int(cfg["epochs"])+1):
        head.train()
        order=rng.permutation(fit)
        loss_total=0.
        for offset in range(0,len(order),batch):
            idx=order[offset:offset+batch]
            opt.zero_grad(set_to_none=True)
            logits=head(batch_features(store,idx))
            loss=criterion(logits,torch.from_numpy(y[idx]))
            if not torch.isfinite(loss):
                raise RuntimeError(f"{model}: nonfinite training loss")
            loss.backward()
            opt.step()
            loss_total+=loss.item()*len(idx)
        dev_logits=evaluate_head(head,store,dev,batch)
        v=metrics(y[dev],probabilities(dev_logits))
        row={"epoch":epoch,"train_loss_batch_weighted_mean":loss_total/len(fit),**v}
        history.append(row)
        print(f"{model}: epoch {epoch:02d} | loss {row['train_loss_batch_weighted_mean']:.4f} | "
              f"dev acc {v['accuracy']:.4f} | dev macro-F1 {v['macro_f1']:.4f} | "
              f"dev macro-AUC {v['macro_roc_auc_ovr']:.4f}",flush=True)
        if v["macro_f1"]>best:
            best=v["macro_f1"]
            best_epoch=epoch
            torch.save(head.state_dict(),cp)
        TRAIN.write_json(output/f"{model}_history.json",history)
        if epoch-best_epoch>=int(cfg["patience"]):
            print("Early stopping (development macro-F1)",flush=True)
            break
    # Reload selected checkpoint and reproduce the exact development metric.
    head.load_state_dict(torch.load(cp,map_location="cpu",weights_only=True),strict=True)
    dev_logits=evaluate_head(head,store,dev,batch)
    selected=metrics(y[dev],probabilities(dev_logits))
    if not np.isclose(selected["macro_f1"],best,atol=1e-12,rtol=0):
        raise RuntimeError("Best checkpoint failed development metric reproduction")
    write_dev_csv(output/f"{model}_development_predictions.csv",records,dev,y,dev_logits,root)
    report={"model":model,"class_names":CLASSES,"source_development_folder":run.name,
            "backbone_checkpoint_sha256":backbone_hash,"feature_cache_sha256":cache_hash,
            "feature_cache_shape":list(store.shape),"feature_extraction_device":cfg["device"],
            "split_manifest_sha256":manifest_hash,"fit_n":len(fit),"development_n":len(dev),
            "fit_class_counts":counts.tolist(),"loss_class_weights":weights.tolist(),
            "best_epoch":best_epoch,"selection_metric":"development macro F1",
            "best_development_metrics":selected,"head_parameters":sum(p.numel() for p in head.parameters()),
            "head_checkpoint":cp.name,"head_checkpoint_sha256":sha256(cp),
            "training_seconds":time.perf_counter()-start,"official_test_accessed":False}
    TRAIN.write_json(output/f"{model}_development_metrics.json",report)
    print(json.dumps(report,indent=2),flush=True)
    del store
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--convnext-development",default="convnextv2_development_20261230_160222_830301")
    p.add_argument("--swin-development",default="swinv2_development_20261230_164800_015407")
    args=p.parse_args()
    root=args.root.resolve()
    logs=root/"execution_logs"
    conv=logs/args.convnext_development
    swin=logs/args.swin_development
    a,b,mhash=check_configs(conv,swin)
    # Verifies training file order, labels, group separation, and exact split.
    records,fit,dev=SWIN.matched_partition(root,conv)
    y=np.asarray([r[1] for r in records],dtype=int)
    if np.bincount(y[fit],minlength=3).tolist()!=[1072,2012,1087] or (
        np.bincount(y[dev],minlength=3).tolist()!=[269,518,258]):
        raise RuntimeError("Unexpected split class counts")
    torch.set_num_threads(int(a["cpu_threads"]))
    torch.set_num_interop_threads(1)
    print("Matched split and training protocol: PASS")
    print("Official validation/test files are NOT used in Step 28.")
    print("CPU threads:",torch.get_num_threads(),"interop:",torch.get_num_interop_threads())
    output=logs/f"three_class_development_{datetime.now():%Y%m%d_%H%M%S_%f}"
    output.mkdir(parents=True)
    shutil.copyfile(conv/"split_manifest.csv",output/"split_manifest.csv")
    if sha256(output/"split_manifest.csv")!=mhash:
        raise RuntimeError("Split manifest copy mismatch")
    config={"class_names":CLASSES,"input_size":256,"feature_shape":[768,8,8],
        "convnext_development_folder":conv.name,"swin_development_folder":swin.name,
        "split_manifest_sha256":mhash,"seed":a["seed"],"epochs":a["epochs"],"patience":a["patience"],
        "learning_rate":a["learning_rate"],"weight_decay":1e-4,"head_batch":a["head_batch"],
        "cpu_threads":a["cpu_threads"],"device":"cpu","test_accessed":False,
        "training":"New three-output heads; same frozen feature caches; class-weighted CE; development macro F1.",
        "grouping_limit":"Filename proxy groups, not verified patient IDs.",
        "cache_limit":"Feature hash recorded now; not an independently recorded hash at initial cache creation.",
        "evaluation_scope":"Exploratory extension after prior binary benchmark; future official test evaluation is not independent confirmation."}
    TRAIN.write_json(output/"experiment_config.json",config)
    print("Outputs:",output,flush=True)
    reports={}
    for model,run,cfg in (("convnextv2",conv,a),("swinv2",swin,b)):
        reports[model]=train_model(model,run,cfg,records,fit,dev,output,root,mhash)
    TRAIN.write_json(output/"development_summary.json",reports)
    print("\n=== DEVELOPMENT SUMMARY ===")
    for m,r in reports.items():
        v=r["best_development_metrics"]
        print(f"{m}: epoch={r['best_epoch']} | acc={v['accuracy']:.4f} | "
              f"macro-F1={v['macro_f1']:.4f} | macro-AUC={v['macro_roc_auc_ovr']:.4f}")
    print("\nSTEP 28 THREE-CLASS DEVELOPMENT TRAINING COMPLETE; official test not accessed.")
    print("Results:",output)


if __name__=="__main__":
    main()
