"""Step 26: Three-model fixed-checkpoint paired statistical comparison.

Reuses audited prediction files (Steps 16, 20, 25) and overlap status (Step 22).
No model inference, retraining, threshold changes or test-based selection.
Run from source: python .\reproduction\26_three_model_paired_statistics.py
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import itertools
import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import confusion_matrix, roc_curve

P = importlib.import_module("21_paired_comparison_and_integrity_audit")
S = importlib.import_module("22_group_overlap_sensitivity_analysis")
ROOT = Path(__file__).resolve().parents[1]
MODELS = ("davit", "convnextv2", "swinv2")
DISPLAY = ("DAViT", "ConvNeXt V2", "Swin V2")
COLORS = ("#386cb0", "#e6550d", "#238b45")
PAIRS = list(itertools.combinations(range(3), 2))
METRICS = ("accuracy", "macro_f1", "recall", "specificity",
           "probability_roc_auc", "brier_score_binary")


def load_status(path):
    status = {}
    for r in P.read_csv(path):
        key = P.normalize_test_path(r["test_relative_path"])
        if key in status:
            raise ValueError("Duplicate overlap record: " + key)
        if r["label"] not in ("NORMAL", "BACTERIAL", "VIRAL"):
            raise ValueError("Invalid label: " + key)
        if r["filename_group"] != (P.group_id(key) or ""):
            raise ValueError("Filename group mismatch: " + key)
        for field in ("strict_no_detected_overlap", "byte_overlap", "pixel_overlap"):
            if r[field] not in ("0", "1"):
                raise ValueError("Invalid overlap flag: " + field)
            r[field] = r[field] == "1"
        strict = r["identifier_category"] == "no_identifier_overlap" and not (
            r["byte_overlap"] or r["pixel_overlap"])
        if strict != r["strict_no_detected_overlap"]:
            raise ValueError("Inconsistent overlap flag: " + key)
        status[key] = r
    if Counter(r["label"] for r in status.values()) != {"NORMAL":234,"BACTERIAL":242,"VIRAL":148}:
        raise ValueError("Overlap status does not contain expected 624 test images")
    return status


def group_indices(names):
    d = defaultdict(list)
    for i, name in enumerate(names):
        d[name].append(i)
    return [np.asarray(v, dtype=int) for v in d.values()]


def common_bootstrap(y, pred, score, groups, reps, seed):
    """Paired cluster resampling: identical group draws for every model."""
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(reps):
        idx = np.concatenate([groups[g] for g in rng.integers(len(groups), size=len(groups))])
        if len(np.unique(y[idx])) < 2:
            continue
        draws.append(np.stack([P.metric_values(y[idx], p[idx], s[idx])
                               for p,s in zip(pred,score)]))
    if len(draws) < .95 * reps:
        raise RuntimeError("Too many single-class bootstrap samples")
    return np.stack(draws)


def holm_adjust(pvalues):
    """Holm adjustment across the six full-test pairwise accuracy tests."""
    pv = np.asarray(pvalues, dtype=float)
    order = np.argsort(pv)
    adjusted = np.empty(len(pv), dtype=float)
    running = 0.
    for rank, i in enumerate(order):
        running = max(running, min(1., (len(pv)-rank)*pv[i]))
        adjusted[i] = running
    return adjusted.tolist()


def paired_full(task, y, pred, score, names, reps, seed):
    groups = group_indices(names)
    point = np.stack([P.metric_values(y,p,s) for p,s in zip(pred,score)])
    boot = common_bootstrap(y,pred,score,groups,reps,seed)
    model_ci = np.percentile(boot,[2.5,97.5],axis=0)
    report = []
    for a,b in PAIRS:
        ca,cb = pred[a]==y,pred[b]==y
        old_only,new_only = int((ca & ~cb).sum()),int((~ca & cb).sum())
        p = float(binomtest(new_only,old_only+new_only,.5).pvalue) if old_only+new_only else 1.
        diff_ci = np.percentile(boot[:,b]-boot[:,a],[2.5,97.5],axis=0)
        metrics = {}
        for j,m in enumerate(METRICS):
            metrics[m] = {"a":float(point[a,j]),"b":float(point[b,j]),
                          "b_minus_a":float(point[b,j]-point[a,j]),
                          "a_95ci":model_ci[:,a,j].tolist(),
                          "b_95ci":model_ci[:,b,j].tolist(),
                          "difference_95ci_proxy_group":diff_ci[:,j].tolist()}
        report.append({"task":task,"model_a":MODELS[a],"model_b":MODELS[b],
                       "n":len(y),"filename_proxy_groups":len(groups),
                       "bootstrap_seed":seed,"bootstrap_replicates":len(boot),
                       "both_correct":int((ca&cb).sum()),"a_only_correct":old_only,
                       "b_only_correct":new_only,"both_wrong":int((~ca&~cb).sum()),
                       "prediction_disagreements":int((pred[a]!=pred[b]).sum()),
                       "mcnemar_exact_image_level_p_unadjusted":p,"metrics":metrics})
    return report


def sensitivity(task, y, pred, score, records, names, reps):
    """Same fixed subsets as Step 22; no new training or subset selection."""
    masks = {
        "official_full":np.ones(len(y),dtype=bool),
        "identifier_overlap":np.array([r["identifier_category"] not in
            ("no_identifier_overlap","unrecognized_identifier") for r in records]),
        "no_identifier_overlap":np.array([r["identifier_category"]=="no_identifier_overlap" for r in records]),
        "strict_no_detected_overlap":np.array([r["strict_no_detected_overlap"] for r in records]),
        "same_label_identifier_overlap":np.array([r["identifier_category"] in
            ("same_label_identifier","same_and_other_label_identifier") for r in records]),
        "other_label_identifier_only":np.array([r["identifier_category"]=="other_label_identifier_only" for r in records]),
    }
    results = {}
    for subset, mask in masks.items():
        if not mask.any():
            results[subset] = {"n":0}
            continue
        yt = y[mask]
        counts = np.bincount(yt,minlength=2).tolist()
        group_names = [names[i] for i in np.flatnonzero(mask)]
        metrics = {m:S.metrics(yt,pred[j][mask],score[j][mask]) for j,m in enumerate(MODELS)}
        pair_diffs = []
        for a,b in PAIRS:
            ma,mb = metrics[MODELS[a]],metrics[MODELS[b]]
            pair_diffs.append({"model_a":MODELS[a],"model_b":MODELS[b],
                "accuracy_difference":mb["accuracy"]-ma["accuracy"],
                "accuracy_difference_95ci_proxy_group":
                    S.bootstrap_accuracy(yt,pred[a][mask],pred[b][mask],group_names,reps,42)})
        results[subset] = {"n":len(yt),"class_counts":counts,
            "filename_proxy_groups":len(set(group_names)),"models":metrics,"pairs":pair_diffs}
        print(f"{task} | {subset} | n={len(yt)} classes={counts} | " +
              " ".join(f"{m}={metrics[m]['accuracy']:.4f}" for m in MODELS),flush=True)
    return results


def make_figures(output, task, y, pred, score):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("Matplotlib not available; tables still saved.",flush=True)
        return
    fig,ax = plt.subplots(figsize=(6.5,5))
    for i in range(3):
        fpr,tpr,_ = roc_curve(y,score[i])
        auc = P.metric_values(y,pred[i],score[i])[4]
        ax.plot(fpr,tpr,lw=2,color=COLORS[i],label=f"{DISPLAY[i]} (AUC {auc:.4f})")
    ax.plot([0,1],[0,1],"--",color="gray",lw=1)
    ax.set(xlim=(0,1),ylim=(0,1.02),xlabel="False-positive rate",ylabel="True-positive rate")
    ax.legend(loc="lower right")
    ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(output/f"{task}_three_model_roc.png",dpi=300)
    fig.savefig(output/f"{task}_three_model_roc.pdf")
    plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(10,3.4))
    cm=[confusion_matrix(y,p,labels=[0,1]) for p in pred]
    vmax=max(c.max() for c in cm)
    labels=["Normal","Pneumonia"] if task=="detection" else ["Bacterial","Viral"]
    for i,ax in enumerate(axes):
        ax.imshow(cm[i],cmap="Blues",vmin=0,vmax=vmax)
        for x,z in itertools.product(range(2),repeat=2):
            ax.text(z,x,str(cm[i][x,z]),ha="center",va="center",
                    color="white" if cm[i][x,z]>vmax/2 else "black",fontsize=14)
        ax.set(title=DISPLAY[i],xticks=[0,1],yticks=[0,1],
               xticklabels=labels,yticklabels=labels,xlabel="Predicted",ylabel="Actual")
        ax.tick_params(axis="x",labelrotation=15)
    fig.tight_layout()
    fig.savefig(output/f"{task}_three_model_confusion.png",dpi=300)
    fig.savefig(output/f"{task}_three_model_confusion.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--davit-dir",default="baseline_audit_20261230_152801_057083")
    parser.add_argument("--convnext-dir",default="convnextv2_test_audit_20261230_161201_028775")
    parser.add_argument("--swin-dir",default="swinv2_test_cpu_audit_20261230_170303_385602")
    parser.add_argument("--overlap-dir",default="group_overlap_sensitivity_20261230_162841_322764")
    parser.add_argument("--bootstrap",type=int,default=2000)
    args=parser.parse_args()
    if args.bootstrap<100:
        parser.error("Use at least 100 bootstrap repetitions")
    logs=args.root.resolve()/"execution_logs"
    dirs=[logs/args.davit_dir,logs/args.convnext_dir,logs/args.swin_dir]
    overlap=logs/args.overlap_dir/"test_overlap_status.csv"
    status=load_status(overlap)
    output=logs/f"three_model_statistics_{datetime.now():%Y%m%d_%H%M%S_%f}"
    output.mkdir(parents=True)
    print("Outputs:",output,flush=True)
    all_pairs=[]
    sensitivity_all={}
    source_hashes={}
    source_hashes[str(overlap)]=P.sha256(overlap)
    for task_idx,task in enumerate(("detection","type")):
        models=[P.read_predictions(d,task,i==0) for i,d in enumerate(dirs)]
        for d in dirs:
            for suffix in ("predictions.csv","metrics.json"):
                path=d/f"{task}_{suffix}"
                source_hashes[str(path)]=P.sha256(path)
        expected={k for k,r in status.items() if task=="detection" or r["label"]!="NORMAL"}
        keys=sorted(expected)
        y=np.asarray([int(status[k]["label"]!= "NORMAL") if task=="detection"
                      else int(status[k]["label"]=="VIRAL") for k in keys],dtype=int)
        pred,score=[],[]
        for i,(rows,metrics) in enumerate(models):
            if set(rows)!=expected:
                raise RuntimeError(f"{MODELS[i]} {task}: test image set mismatch")
            values=np.asarray([rows[k] for k in keys])
            if not np.array_equal(values[:,0],y):
                raise RuntimeError(f"{MODELS[i]} {task}: ground truth mismatch")
            pred.append(values[:,1].astype(int))
            score.append(values[:,2])
        pred,score=np.stack(pred),np.stack(score)
        names=[status[k]["filename_group"] or "unrecognized:"+k for k in keys]
        print(f"\n=== {task.upper()} | {len(keys)} images | alignment + saved metrics PASS ===",flush=True)
        all_pairs.extend(paired_full(task,y,pred,score,names,args.bootstrap,42+task_idx))
        sensitivity_all[task]=sensitivity(task,y,pred,score,[status[k] for k in keys],names,args.bootstrap)
        make_figures(output,task,y,pred,score)
        header=["test_relative_path","actual","filename_group","strict_no_detected_overlap"]
        for model in MODELS:
            header += [model+"_pred",model+"_positive_probability"]
        P.write_csv(output/f"{task}_aligned_predictions.csv",header,
            [[k,int(y[i]),names[i],int(status[k]["strict_no_detected_overlap"])] +
             [v for j in range(3) for v in (int(pred[j,i]),float(score[j,i]))]
             for i,k in enumerate(keys)])
    adjusted=holm_adjust([r["mcnemar_exact_image_level_p_unadjusted"] for r in all_pairs])
    print("\n=== FULL TEST PAIRED COMPARISONS ===",flush=True)
    metric_rows=[]
    pair_rows=[]
    for r,p_adj in zip(all_pairs,adjusted):
        r["mcnemar_exact_image_level_p_holm_six_tests"]=p_adj
        acc=r["metrics"]["accuracy"]
        lo,hi=acc["difference_95ci_proxy_group"]
        print(f"{r['task']} | {r['model_b']} minus {r['model_a']} | "
              f"accuracy delta {100*acc['b_minus_a']:+.2f} pp "
              f"(95% proxy-group CI {100*lo:+.2f}, {100*hi:+.2f}) | "
              f"discordant {r['a_only_correct']}/{r['b_only_correct']} | "
              f"McNemar p={r['mcnemar_exact_image_level_p_unadjusted']:.5g} "
              f"Holm p={p_adj:.5g}",flush=True)
        pair_rows.append([r["task"],r["model_a"],r["model_b"],r["n"],r["both_correct"],
            r["a_only_correct"],r["b_only_correct"],r["both_wrong"],r["prediction_disagreements"],
            r["mcnemar_exact_image_level_p_unadjusted"],p_adj])
        for m,d in r["metrics"].items():
            metric_rows.append([r["task"],r["model_a"],r["model_b"],m,d["a"],d["b"],
                d["b_minus_a"],*d["a_95ci"],*d["b_95ci"],*d["difference_95ci_proxy_group"]])
    P.write_csv(output/"pairwise_accuracy_tests.csv",["task","model_a","model_b","n","both_correct",
        "a_only_correct","b_only_correct","both_wrong","prediction_disagreements","mcnemar_p","holm_p"],pair_rows)
    P.write_csv(output/"paired_metric_intervals.csv",["task","model_a","model_b","metric","a","b",
        "b_minus_a","a_ci_low","a_ci_high","b_ci_low","b_ci_high","difference_ci_low","difference_ci_high"],metric_rows)
    subset_rows=[]
    for task,subsets in sensitivity_all.items():
        for subset,v in subsets.items():
            if not v["n"]:
                continue
            for model,m in v["models"].items():
                subset_rows.append([task,subset,model,v["n"],*v["class_counts"],*[m[k] for k in METRICS],m["ece_top_label"]])
    P.write_csv(output/"three_model_sensitivity.csv",["task","subset","model","n","class_0","class_1",*METRICS,"ece_top_label"],subset_rows)
    P.save_json(output/"three_model_statistics.json",{
        "source_sha256":source_hashes,"pairs":all_pairs,"sensitivity":sensitivity_all,
        "notes":["All results are fixed-checkpoint comparisons; no thresholds or weights changed.",
            "Image-level McNemar tests assume pair independence. Holm adjusts the six full-test accuracy comparisons but does not address clustering.",
            "Unadjusted percentile bootstrap intervals resample filename proxy groups, not verified patients; all comparisons are exploratory.",
            "Overlap subsets are post-hoc, not independent test sets. Exact hash checks cannot rule out near-duplicates or repeated patients.",
            "DAViT was medically domain-adapted; candidates are ImageNet-pretrained frozen backbones. Classification inference devices differ.",
            "Equal aggregate confusion matrices do not imply equal per-image predictions."]})
    print("\nSTEP 26 THREE-MODEL STATISTICAL AUDIT COMPLETE")
    print("Results:",output)


if __name__=="__main__":
    main()
