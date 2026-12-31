"""Step 30: development-fitted temperature scaling, fixed-test evaluation.

Fits one positive temperature per candidate head (detection, subtype, direct
three-class) using original development predictions only. All six temperatures
are saved BEFORE reading any Step 29 test predictions. No weight or threshold
updates. Evaluates binary and direct/constructed-factorized three-class scores.
DAViT remains an uncalibrated reference because no independent calibration
partition for its published checkpoints has been established.
"""
from __future__ import annotations

import argparse
import csv
import importlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
from sklearn.metrics import log_loss
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TRAIN=importlib.import_module("19_convnextv2_candidate_training")
SWIN=importlib.import_module("24_swinv2_candidate_training")
EVAL=importlib.import_module("20_convnextv2_standardized_evaluation")
P=importlib.import_module("21_paired_comparison_and_integrity_audit")
M=importlib.import_module("28_three_class_development_training")
ROOT=Path(__file__).resolve().parents[1]
MODELS=("convnextv2","swinv2")
TASKS=("detection","type","direct")
EPS=1e-12
BOUNDS=(.05,20.)
BINARY_HASHES={
    "convnextv2":{"detection":"3d90fc23d857775e30262126bdd775f69946cb6f1411d94710b16068d37bc687",
                  "type":"d062f8603f19864ba57d903489edfcfecb1749bd0f2b2e2af350c6d42b38f0e7"},
    "swinv2":{"detection":"afcf9e738b594c6e7858f1a0d69f6dfc5cc2e845de9d0ce2cce6f79f272cfc58",
               "type":"139b453120760e550987a3c20204e1fbe5fe85697e29ef12684461f621832cae"}}


def save_json(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding="utf-8")


def validate_probs(p):
    p=np.asarray(p,dtype=np.float64)
    if (p.ndim!=2 or p.shape[1] not in (2,3) or not np.isfinite(p).all()
        or np.any(p<0) or np.any(p>1) or not np.allclose(p.sum(axis=1),1,atol=1e-6)):
        raise RuntimeError("Invalid probabilities")
    return p


def prob_logits(p):
    """Equivalent binary logits from saved probabilities; clip rounded zeros."""
    return np.log(np.clip(validate_probs(p),EPS,1.))


def softmax_temp(z,T):
    z=np.asarray(z,dtype=np.float64)
    if not np.isfinite(z).all() or not np.isfinite(T) or T<=0:
        raise ValueError("Invalid scores or temperature")
    q=z/T
    return np.exp(q-logsumexp(q,axis=1,keepdims=True))


def nll(z,y,T):
    q=np.asarray(z,dtype=np.float64)/T
    return float(np.mean(logsumexp(q,axis=1)-q[np.arange(len(y)),y]))


def fit_temperature(z,y):
    z=np.asarray(z,dtype=np.float64)
    y=np.asarray(y,dtype=int)
    if (z.ndim!=2 or len(z)!=len(y) or not np.isfinite(z).all()
        or set(np.unique(y))!=set(range(z.shape[1]))):
        raise ValueError("Invalid development calibration scores")
    lo,hi=np.log(BOUNDS)
    res=minimize_scalar(lambda u:nll(z,y,float(np.exp(u))),
                         bounds=(lo,hi),method="bounded",options={"xatol":1e-10})
    if not res.success or not np.isfinite(res.fun):
        raise RuntimeError("Temperature optimization failed")
    # Include the identity and bounds explicitly; development-only choice.
    candidates=[1.,BOUNDS[0],float(np.exp(res.x)),BOUNDS[1]]
    T=min(candidates,key=lambda t:nll(z,y,t))
    return {"temperature":float(T),"development_n":len(y),
        "development_nll_before":nll(z,y,1.),"development_nll_after":nll(z,y,T),
        "at_search_boundary":bool(np.isclose(T,BOUNDS[0],rtol=1e-5) or np.isclose(T,BOUNDS[1],rtol=1e-5))}


def component_joint(d,s):
    d,s=validate_probs(d),validate_probs(s)
    if d.shape!=s.shape or d.shape[1]!=2:
        raise ValueError("Invalid binary component dimensions")
    q=np.column_stack((d[:,0],d[:,1]*s[:,0],d[:,1]*s[:,1]))
    return q/q.sum(axis=1,keepdims=True)


def calibration_metrics(y,p):
    p=validate_probs(p)
    if p.shape[1]==2:
        metrics=EVAL.binary_metrics(y,p)[0]
        metrics["negative_log_likelihood"]=float(log_loss(y,p,labels=[0,1]))
        return metrics
    return M.metrics(y,p)


def reliability(y,p):
    p=validate_probs(p)
    confidence=p.max(axis=1)
    correct=p.argmax(axis=1)==y
    assignment=np.minimum((confidence*15).astype(int),14)
    rows=[]
    for j in range(15):
        idx=assignment==j
        rows.append({"bin":j,"lower":j/15,"upper":(j+1)/15,"count":int(idx.sum()),
                     "mean_confidence":float(confidence[idx].mean()) if idx.any() else None,
                     "observed_accuracy":float(correct[idx].mean()) if idx.any() else None})
    return rows


def direct_dev_scores(development,name,records,dev,root):
    rows=P.read_csv(development/f"{name}_development_predictions.csv")
    if len(rows)!=len(dev):
        raise RuntimeError("Direct development prediction count mismatch")
    by_idx={int(r["index"]):r for r in rows}
    if len(by_idx)!=len(rows) or set(by_idx)!=set(map(int,dev)):
        raise RuntimeError("Direct prediction indices mismatch")
    scores=[]
    for i in dev:
        r=by_idx[int(i)]
        path,label,group=records[i]
        if (r["image_path"].replace("\\","/")!=path.relative_to(root).as_posix()
            or r["filename_group"]!=group or int(r["true_label"])!=label):
            raise RuntimeError("Direct development path/label/group mismatch")
        scores.append([float(r[f"logit_{j}"]) for j in range(3)])
    logits=np.asarray(scores,dtype=np.float64)
    stored=np.array([[float(by_idx[int(i)][f"probability_class_{j}"]) for j in range(3)] for i in dev])
    if not np.allclose(softmax_temp(logits,1.),stored,rtol=1e-8,atol=1e-9):
        raise RuntimeError("Direct development probability reproduction failed")
    if not np.array_equal(stored.argmax(axis=1),[int(by_idx[int(i)]["predicted_label"]) for i in dev]):
        raise RuntimeError("Archived direct development prediction mismatch")
    return logits


def fit_candidate(name,run,development,records,dev,root,config,output):
    report=M.read_json(development/f"{name}_development_metrics.json")
    if (report["source_development_folder"]!=run.name or report["official_test_accessed"]
        or report["selection_metric"]!="development macro F1"):
        raise RuntimeError("Unexpected development selection metadata")
    feature=run/"train_spatial_features.npy"
    print(f"\n=== {name.upper()} | DEVELOPMENT ONLY ===",flush=True)
    if P.sha256(feature)!=report["feature_cache_sha256"]:
        raise RuntimeError("Feature cache changed since Step 28")
    if P.sha256(run/"frozen_backbone.pt")!=report["backbone_checkpoint_sha256"]:
        raise RuntimeError("Backbone checkpoint changed since Step 28")
    cache=np.load(feature,mmap_mode="r",allow_pickle=False)
    if cache.shape!=(5216,768,8,8) or cache.dtype!=np.float32 or cache.flags.writeable:
        raise RuntimeError("Unexpected feature cache")
    y=np.asarray([r[1] for r in records],dtype=int)
    yd=y[dev]
    temperatures={}
    for task in TASKS:
        if task=="direct":
            cp=development/report["head_checkpoint"]
            h=P.sha256(cp)
            if h!=report["head_checkpoint_sha256"]:
                raise RuntimeError("Direct head checkpoint hash mismatch")
            head=M.ThreeClassHead(768)
            head.load_state_dict(torch.load(cp,map_location="cpu",weights_only=True),strict=True)
            z=M.evaluate_head(head,cache,dev,int(config["head_batch"]))
            prior=direct_dev_scores(development,name,records,dev,root)
            if not np.allclose(z,prior,atol=1e-5,rtol=1e-5):
                raise RuntimeError("Direct development logits inconsistent with saved run")
            scores=prior
            labels=yd
            expected=report["best_development_metrics"]["macro_f1"]
            if not np.isclose(M.metrics(labels,softmax_temp(scores,1.))["macro_f1"],expected,atol=1e-12,rtol=0):
                raise RuntimeError("Direct development macro-F1 mismatch")
            representation="raw direct logits"
        else:
            cp=run/f"{task}_head_best.pt"
            h=P.sha256(cp)
            if h!=BINARY_HASHES[name][task]:
                raise RuntimeError(f"{name}/{task}: previous checkpoint hash mismatch")
            head=TRAIN.CompactHead(768)
            head.load_state_dict(torch.load(cp,map_location="cpu",weights_only=True),strict=True)
            idx=dev if task=="detection" else dev[yd!=0]
            labels=(y[idx]!=0).astype(int) if task=="detection" else y[idx]-1
            z=M.evaluate_head(head,cache,idx,int(config["head_batch"]))
            # Step 29 stores binary softmax probabilities, not raw logits.
            # Match that representation when fitting on development as well.
            p=torch.from_numpy(z).softmax(dim=1).numpy()
            scores=prob_logits(p)
            original=M.read_json(run/"development_summary.json")[task]["best_development_metrics"]
            computed=EVAL.binary_metrics(labels,p)[0]
            if (not np.isclose(computed["macro_f1"],original["macro_f1"],atol=1e-12,rtol=0)
                or computed["confusion_matrix"]!=original["confusion_matrix"]):
                raise RuntimeError(f"{name}/{task}: binary development metric mismatch")
            representation="log of float32 binary softmax probabilities clipped to [1e-12,1]"
        info=fit_temperature(scores,labels)
        info.update({"checkpoint_sha256":h,"score_representation":representation})
        temperatures[task]=info
        print(f"{task}: n={info['development_n']} T={info['temperature']:.6f} | "
              f"dev NLL {info['development_nll_before']:.6f} -> "
              f"{info['development_nll_after']:.6f}",flush=True)
        np.savez_compressed(output/f"{name}_{task}_development_calibration.npz",
                            scores=scores,labels=labels)
        del head
    del cache
    return temperatures


def read_test_rows(path,expected_keys=None):
    rows=P.read_csv(path)
    keys=[P.normalize_test_path(r["test_relative_path"]) for r in rows]
    if len(keys)!=624 or len(set(keys))!=624:
        raise RuntimeError("Expected 624 unique test images")
    if expected_keys is not None and keys!=expected_keys:
        raise RuntimeError("Test prediction row alignment mismatch")
    y=np.array([int(r["true_label"]) for r in rows],dtype=int)
    if np.bincount(y,minlength=3).tolist()!=[234,242,148]:
        raise RuntimeError("Unexpected test class distribution")
    p=np.array([[float(r[f"probability_class_{j}"]) for j in range(3)] for r in rows])
    if not np.array_equal(validate_probs(p).argmax(axis=1),[int(r["predicted_label"]) for r in rows]):
        raise RuntimeError("Stored test prediction mismatch")
    det=np.array([[float(r["detection_prob_normal"]),float(r["detection_prob_pneumonia"])] for r in rows])
    sub=np.array([[float(r["subtype_prob_bacterial"]),float(r["subtype_prob_viral"])] for r in rows])
    z=None
    if "logit_0" in rows[0]:
        z=np.array([[float(r[f"logit_{j}"]) for j in range(3)] for r in rows])
    return keys,y,p,validate_probs(det),validate_probs(sub),z


def check_reference(actual,reference,keys):
    for k in keys:
        if not np.isclose(actual[k],reference[k],atol=1e-8,rtol=1e-6):
            raise RuntimeError(f"Saved uncalibrated metric differs: {k}")
    if actual["confusion_matrix"]!=reference["confusion_matrix"]:
        raise RuntimeError("Saved uncalibrated confusion matrix differs")


def eval_pair(name,task,keys,y,raw,cal,parameters,reference,output):
    raw_m=calibration_metrics(y,raw)
    cal_m=calibration_metrics(y,cal)
    metric_names=("accuracy","macro_f1","negative_log_likelihood","ece_top_label")
    if task in ("detection","type"):
        check_reference(raw_m,reference,("accuracy","macro_f1","probability_roc_auc","ece_top_label","brier_score_binary"))
    else:
        check_reference(raw_m,reference,(*metric_names,"macro_roc_auc_ovr","multiclass_brier_sum"))
    changes=int((raw.argmax(1)!=cal.argmax(1)).sum())
    if task!="factorized" and changes:
        raise RuntimeError("Positive scalar temperature unexpectedly changed class argmax")
    result={"model":name,"task":task,"n":len(y),"temperatures":parameters,
            "prediction_changes":changes,"uncalibrated":raw_m,"calibrated":cal_m}
    with (output/f"{name}_{task}_test_calibration.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f)
        n=raw.shape[1]
        w.writerow(["test_relative_path","true_label","raw_prediction","calibrated_prediction"]+
                   [f"raw_p{j}" for j in range(n)]+[f"calibrated_p{j}" for j in range(n)])
        for i,k in enumerate(keys):
            w.writerow([k,int(y[i]),int(raw[i].argmax()),int(cal[i].argmax()),*map(float,raw[i]),*map(float,cal[i])])
    print(f"{name}/{task}: n={len(y)} | acc {raw_m['accuracy']:.4f}->{cal_m['accuracy']:.4f} "
          f"| ECE {raw_m['ece_top_label']:.4f}->{cal_m['ece_top_label']:.4f} "
          f"| NLL {raw_m['negative_log_likelihood']:.4f}->{cal_m['negative_log_likelihood']:.4f} "
          f"| class changes={changes}",flush=True)
    return result,{"raw":reliability(y,raw),"calibrated":reliability(y,cal)}


def make_plot(output,model,curves):
    fig,axs=plt.subplots(2,2,figsize=(9,8))
    for task,ax in zip(("detection","type","direct","factorized"),axs.flat):
        ax.plot([0,1],[0,1],"--",color="gray",lw=1)
        for name,color in (("raw","#386cb0"),("calibrated","#e6550d")):
            rows=[r for r in curves[model][task][name] if r["count"]]
            ax.scatter([r["mean_confidence"] for r in rows],[r["observed_accuracy"] for r in rows],
                       s=[15+120*r["count"]/sum(x["count"] for x in rows) for r in rows],
                       alpha=.8,label=name,color=color)
        ax.set(xlim=(0,1.02),ylim=(0,1.02),xlabel="Mean confidence",ylabel="Observed accuracy",
               title=task.replace("_"," ").title())
        ax.legend(loc="upper left",fontsize=8)
    fig.tight_layout()
    fig.savefig(output/f"{model}_test_reliability.png",dpi=300)
    fig.savefig(output/f"{model}_test_reliability.pdf")
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--development",default="three_class_development_20261230_173014_783392")
    parser.add_argument("--test",default="three_class_test_audit_20261230_174306_423734")
    args=parser.parse_args()
    root=args.root.resolve()
    logs=root/"execution_logs"
    development=logs/args.development
    cfg=M.read_json(development/"experiment_config.json")
    if cfg["test_accessed"] is not False or cfg["class_names"]!=["NORMAL","BACTERIAL","VIRAL"]:
        raise RuntimeError("Step 28 metadata mismatch")
    runs={"convnextv2":logs/cfg["convnext_development_folder"],"swinv2":logs/cfg["swin_development_folder"]}
    _,_,manifest_hash=M.check_configs(runs["convnextv2"],runs["swinv2"])
    if manifest_hash!=cfg["split_manifest_sha256"] or P.sha256(development/"split_manifest.csv")!=manifest_hash:
        raise RuntimeError("Development split provenance mismatch")
    records,fit,dev=SWIN.matched_partition(root,runs["convnextv2"])
    torch.set_num_threads(int(cfg["cpu_threads"]))
    torch.set_num_interop_threads(1)
    output=logs/f"temperature_calibration_{datetime.now():%Y%m%d_%H%M%S_%f}"
    output.mkdir(parents=True)
    print("Outputs:",output,"\nFitting temperatures on development only; no test files opened.",flush=True)
    temps={}
    for name in MODELS:
        temps[name]=fit_candidate(name,runs[name],development,records,dev,root,cfg,output)
    lock={"development_folder":development.name,"split_manifest_sha256":manifest_hash,
          "temperature_bounds":list(BOUNDS),"objective":"unweighted development NLL",
          "temperatures":temps,"test_files_opened_during_fit":False,
          "limitation":"Same development partition selected the checkpoints; no independent calibration cohort."}
    lock_path=output/"locked_temperatures.json"
    save_json(lock_path,lock)
    lock_hash=P.sha256(lock_path)
    print("\nALL SIX TEMPERATURES LOCKED | SHA256:",lock_hash,flush=True)
    # No test files are read above this line.
    test=logs/args.test
    summary=M.read_json(test/"three_class_test_summary.json")
    if summary["development_folder"]!=development.name or summary["class_names"]!=cfg["class_names"]:
        raise RuntimeError("Step 29 evaluation provenance mismatch")
    # Use the known fixed original binary audit runs.
    audits={"convnextv2":logs/"convnextv2_test_audit_20261230_161201_028775",
            "swinv2":logs/"swinv2_test_cpu_audit_20261230_170303_385602"}
    results={}
    curves={}
    common_keys=None
    common_y=None
    for name in MODELS:
        hashes=summary["fixed_model_metadata"][name]["checkpoint_sha256"]
        for task in TASKS:
            key="three_class" if task=="direct" else task
            if hashes[key]!=temps[name][task]["checkpoint_sha256"]:
                raise RuntimeError("Test checkpoint hash differs from calibration checkpoint")
        keys,y,raw_direct,det,sub,z=read_test_rows(test/f"{name}_direct_predictions.csv",common_keys)
        if common_y is not None and not np.array_equal(y,common_y):
            raise RuntimeError("Candidate test labels differ")
        common_keys,common_y=keys,y
        k2,y2,raw_joint,d2,s2,_=read_test_rows(test/f"{name}_factorized_predictions.csv",keys)
        if not np.array_equal(y,y2) or not np.array_equal(det,d2) or not np.array_equal(sub,s2):
            raise RuntimeError("Direct/factorized source probabilities disagree")
        if z is None or not np.allclose(softmax_temp(z,1.),raw_direct,rtol=1e-8,atol=1e-9):
            raise RuntimeError("Direct test logits inconsistent")
        if not np.allclose(component_joint(det,sub),raw_joint,rtol=1e-8,atol=1e-9):
            raise RuntimeError("Factorized test reconstruction failed")
        t={task:temps[name][task]["temperature"] for task in TASKS}
        cal_det=softmax_temp(prob_logits(det),t["detection"])
        cal_sub=softmax_temp(prob_logits(sub),t["type"])
        cal_direct=softmax_temp(z,t["direct"])
        cal_joint=component_joint(cal_det,cal_sub)
        idx=y!=0
        # Confirm both binary rows by path against the original audits.
        for task,p,mask,label in (("detection",det,np.ones(len(y),dtype=bool),(y!=0).astype(int)),
                                  ("type",sub,idx,y-1)):
            old,_=P.read_predictions(audits[name],task,False)
            ix=np.flatnonzero(mask)
            if set(old)!={keys[i] for i in ix}:
                raise RuntimeError("Binary test path mismatch")
            for i in ix:
                a,q,s=old[keys[i]]
                if a!=label[i] or q!=int(p[i].argmax()) or abs(s-p[i,1])>.005:
                    raise RuntimeError("Binary test prediction mismatch")
        rdet=M.read_json(audits[name]/"detection_metrics.json")
        rsub=M.read_json(audits[name]/"type_metrics.json")
        # Step 29 re-inference may differ at sub-micro probability scale. Use
        # Step 29 component metrics for exact comparisons, after checking the old audit.
        for p,label,ref in ((det,(y!=0).astype(int),rdet),(sub[idx],y[idx]-1,rsub)):
            actual=EVAL.binary_metrics(label,p)[0]
            if actual["confusion_matrix"]!=ref["confusion_matrix"] or not np.isclose(
                actual["probability_roc_auc"],ref["probability_roc_auc"],atol=1e-5,rtol=0):
                raise RuntimeError("Prior binary metrics mismatch")
        results[name]={}
        curves[name]={}
        pairs=[
            ("detection",keys,(y!=0).astype(int),det,cal_det,{"detection":t["detection"]},calibration_metrics((y!=0).astype(int),det)),
            ("type",[k for k,yes in zip(keys,idx) if yes],y[idx]-1,sub[idx],cal_sub[idx],{"type":t["type"]},calibration_metrics(y[idx]-1,sub[idx])),
            ("direct",keys,y,raw_direct,cal_direct,{"direct":t["direct"]},summary["argmax_schemes"][name+"_direct"]),
            ("factorized",keys,y,raw_joint,cal_joint,{"detection":t["detection"],"type":t["type"]},summary["argmax_schemes"][name+"_factorized"])]
        print(f"\n=== {name.upper()} | FIXED TEST CALIBRATION ===",flush=True)
        for task,k,label,raw,cal,parameters,ref in pairs:
            results[name][task],curves[name][task]=eval_pair(name,task,k,label,raw,cal,parameters,ref,output)
        make_plot(output,name,curves)
    if P.sha256(lock_path)!=lock_hash:
        raise RuntimeError("Locked temperatures changed after test opened")
    report={"locked_temperature_sha256":lock_hash,"test_folder":test.name,
            "results":results,"reliability_bins":curves,
            "uncalibrated_davit_reference":summary["argmax_schemes"]["davit_factorized"],
            "notes":["All temperatures fitted on development only, before test file access in this script.",
                     "The same development partition was used for checkpoint selection. Calibration is exploratory and not an independent cohort.",
                     "Binary probabilities are clipped at 1e-12 before log transformation; rounded zero probabilities lose original logit information.",
                     "Positive scalar temperatures preserve each branch's argmax; independent component scaling can change the factorized joint argmax.",
                     "Test reliability may deteriorate under dataset shift. No test-driven acceptance, refitting or threshold selection.",
                     "DAViT remains uncalibrated: no established independent calibration split for published checkpoints."]}
    save_json(output/"calibration_summary.json",report)
    rows=[]
    for model,items in results.items():
        for task,r in items.items():
            for phase,key in (("raw","uncalibrated"),("calibrated","calibrated")):
                v=r[key]
                brier=v.get("brier_score_binary",v.get("multiclass_brier_sum"))
                rows.append([model,task,r["n"],phase,v["accuracy"],v["macro_f1"],
                             v["ece_top_label"],v["negative_log_likelihood"],brier,
                             json.dumps(r["temperatures"]),r["prediction_changes"]])
    P.write_csv(output/"calibration_comparison.csv",["model","task","n","phase","accuracy",
        "macro_f1","ece","nll","brier_task_specific_scale","temperatures","prediction_changes"],rows)
    print("\nSTEP 30 DEVELOPMENT-FITTED TEMPERATURE CALIBRATION COMPLETE")
    print("Results:",output)


if __name__=="__main__":
    main()
