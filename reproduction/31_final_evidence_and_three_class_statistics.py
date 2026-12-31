"""Step 31: manuscript evidence package, with no model training or inference.

Audits probability normalization and recalculates NLL for Step 30; computes
paired three-class statistics from fixed Step 29 predictions; produces tables,
figures and a ZIP of selected research evidence, without dataset/checkpoint
files or per-image prediction CSVs. Grad-CAM panels included by default contain
illustrative chest radiographs from the original public benchmark.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import itertools
import json
import shutil
import zipfile
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import confusion_matrix,f1_score,roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

P=importlib.import_module("21_paired_comparison_and_integrity_audit")
S=importlib.import_module("26_three_model_paired_statistics")
ROOT=Path(__file__).resolve().parents[1]
MODELS=("davit","convnextv2","swinv2")
SCHEMES=("davit_factorized","convnextv2_factorized","swinv2_factorized",
         "convnextv2_direct","swinv2_direct")
TASKS=("detection","type","direct","factorized")
RUNS={
    "davit":"baseline_audit_20261230_152801_057083",
    "davit_gradcam":"audited_gradcam_20261230_153801_208062",
    "baseline_efficiency":"baseline_efficiency_20261230_154410_607669",
    "convnext_development":"convnextv2_development_20261230_160222_830301",
    "convnextv2":"convnextv2_test_audit_20261230_161201_028775",
    "integrity":"paired_integrity_audit_20261230_162140_832759",
    "overlap":"group_overlap_sensitivity_20261230_162841_322764",
    "convnext_gradcam":"convnextv2_audited_gradcam_20261230_163754_876267",
    "swin_development":"swinv2_development_20261230_164800_015407",
    "swinv2":"swinv2_test_cpu_audit_20261230_170303_385602",
    "binary_statistics":"three_model_statistics_20261230_172017_866160",
    "swin_gradcam":"swinv2_three_model_gradcam_20261230_172512_154718",
    "three_development":"three_class_development_20261230_173014_783392",
    "three_test":"three_class_test_audit_20261230_174306_423734",
    "calibration":"temperature_calibration_20261230_181416_561226"}
LABELS=("NORMAL","BACTERIAL","VIRAL")
BINARY_METRICS=("accuracy","precision","recall","specificity","f1","macro_f1",
                "probability_roc_auc","brier_score_binary","ece_top_label")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path,data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf-8")


def read_csv(path):
    with path.open(newline="",encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_rows(path,rows):
    with path.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def flatten_metrics(model,task,m,fields):
    return {"model":model,"task":task,"n":m["n"],**{k:m[k] for k in fields}}


def normalize(p):
    p=np.asarray(p,dtype=np.float64)
    if p.ndim!=2 or not np.isfinite(p).all() or np.any(p<0) or np.any(p>1):
        raise RuntimeError("Invalid archived probabilities")
    sums=p.sum(axis=1,keepdims=True)
    max_error=float(np.abs(sums-1).max())
    if np.any(sums<=0) or max_error>1e-6:
        raise RuntimeError(f"Probability normalization error exceeds 1e-6: {max_error}")
    q=p/sums
    if not np.array_equal(p.argmax(1),q.argmax(1)):
        raise RuntimeError("Row normalization changed predicted class")
    return q,max_error


def exact_nll(y,p):
    q,error=normalize(p)
    y=np.asarray(y,dtype=int)
    if len(y)!=len(q) or np.any(y<0) or np.any(y>=q.shape[1]):
        raise ValueError("Invalid NLL labels")
    # Same float64 clipping floor used for stable sklearn-style log loss.
    return float(-np.log(np.clip(q[np.arange(len(y)),y],np.finfo(np.float64).eps,1.)).mean()),error


def audit_calibration(folder,output,summary,status):
    rows=[]
    for name in ("convnextv2","swinv2"):
        for task in TASKS:
            records=read_csv(folder/f"{name}_{task}_test_calibration.csv")
            y=np.asarray([int(r["true_label"]) for r in records],dtype=int)
            keys=[P.normalize_test_path(r["test_relative_path"]) for r in records]
            expected={k for k in status if task!="type" or status[k]["label"]!="NORMAL"}
            if len(keys)!=len(set(keys)) or set(keys)!=expected:
                raise RuntimeError(f"{name}/{task}: calibration path mismatch")
            mapped=np.asarray([int(status[k]["label"]!="NORMAL") if task=="detection"
                else int(status[k]["label"]=="VIRAL") if task=="type" else LABELS.index(status[k]["label"])
                for k in keys])
            if not np.array_equal(y,mapped):
                raise RuntimeError(f"{name}/{task}: calibration ground truth mismatch")
            r=summary["results"][name][task]
            for phase,col in (("uncalibrated","raw"),("calibrated","calibrated")):
                nclasses=2 if task in ("detection","type") else 3
                p=np.asarray([[float(v[f"{col}_p{i}"]) for i in range(nclasses)] for v in records])
                expected_pred=[int(v[f"{col}_prediction"]) for v in records]
                if not np.array_equal(p.argmax(1),expected_pred):
                    raise RuntimeError("Calibration prediction mismatch")
                m=r[phase]
                if (not np.isclose((p.argmax(1)==y).mean(),m["accuracy"],atol=1e-12,rtol=0)
                    or confusion_matrix(y,p.argmax(1),labels=list(range(nclasses))).tolist()!=m["confusion_matrix"]):
                    raise RuntimeError("Calibration metric mismatch")
                new_nll,error=exact_nll(y,p)
                row={"model":name,"task":task,"phase":phase,"n":len(y),
                    "accuracy":m["accuracy"],"macro_f1":m["macro_f1"],"ece_top_label":m["ece_top_label"],
                    "brier_task_specific_scale":m.get("brier_score_binary",m.get("multiclass_brier_sum")),
                    "max_abs_probability_row_sum_error":error,"original_nll":m["negative_log_likelihood"],
                    "normalized_nll":new_nll,"nll_difference":new_nll-m["negative_log_likelihood"],
                    "prediction_changes_after_calibration":r["prediction_changes"],
                    "temperatures":json.dumps(r["temperatures"],sort_keys=True)}
                rows.append(row)
            print(f"{name}/{task}: max row error raw/cal = "
                  f"{rows[-2]['max_abs_probability_row_sum_error']:.3g}/"
                  f"{rows[-1]['max_abs_probability_row_sum_error']:.3g} | "
                  f"normalized NLL {rows[-2]['normalized_nll']:.6f} -> {rows[-1]['normalized_nll']:.6f}",flush=True)
    write_rows(output/"calibration_normalization_audit.csv",rows)
    return rows


def read_three_class(folder,summary,status):
    allp={}
    common_keys=sorted(status)
    y=np.asarray([LABELS.index(status[k]["label"]) for k in common_keys],dtype=int)
    for name in SCHEMES:
        rows=read_csv(folder/f"{name}_predictions.csv")
        d={}
        for r in rows:
            k=P.normalize_test_path(r["test_relative_path"])
            if k in d:
                raise RuntimeError("Duplicate three-class test path")
            d[k]=r
        if set(d)!=set(common_keys):
            raise RuntimeError("Three-class test path mismatch")
        if not np.array_equal([int(d[k]["true_label"]) for k in common_keys],y):
            raise RuntimeError("Three-class test label mismatch")
        p=np.array([[float(d[k][f"probability_class_{j}"]) for j in range(3)] for k in common_keys])
        p,_=normalize(p)
        pred=p.argmax(1)
        if not np.array_equal(pred,[int(d[k]["predicted_label"]) for k in common_keys]):
            raise RuntimeError("Three-class test prediction mismatch")
        m=summary["argmax_schemes"][name]
        cm=confusion_matrix(y,pred,labels=[0,1,2])
        if (cm.tolist()!=m["confusion_matrix"] or
            not np.isclose(np.mean(pred==y),m["accuracy"],atol=1e-12,rtol=0)):
            raise RuntimeError("Three-class test metric mismatch")
        # ROC-AUC as saved from original probability vectors (normalization
        # is used here only to audit NLL; tiny rank ties may shift after division).
        original_p=np.array([[float(d[k][f"probability_class_{j}"]) for j in range(3)] for k in common_keys])
        auc=np.mean([roc_auc_score(y==j,original_p[:,j]) for j in range(3)])
        if not np.isclose(auc,m["macro_roc_auc_ovr"],atol=1e-12,rtol=0):
            raise RuntimeError("Three-class ROC-AUC mismatch")
        strict=np.array([status[k]["strict_no_detected_overlap"] for k in common_keys])
        sm=summary["strict_no_detected_overlap"][name]
        if (int(strict.sum())!=sm["n"] or not np.isclose((pred[strict]==y[strict]).mean(),sm["accuracy"],atol=1e-12,rtol=0)):
            raise RuntimeError("Three-class strict subset mismatch")
        allp[name]=pred
    groups=[status[k]["filename_group"] or "unknown:"+k for k in common_keys]
    return y,allp,groups


def cm_metrics(cm):
    cm=np.asarray(cm,dtype=float)
    tp=np.diagonal(cm,axis1=-2,axis2=-1)
    sums=cm.sum(axis=-1)+cm.sum(axis=-2)
    f1=np.divide(2*tp,sums,out=np.zeros_like(tp),where=sums>0).mean(axis=-1)
    return np.stack((tp.sum(axis=-1)/cm.sum(axis=(-2,-1)),f1),axis=-1)


def pair_statistics(y,pred,groups,reps=2000,seed=42):
    # Aggregate confusion contributions per filename-derived proxy cluster.
    ids={}
    gi=np.array([ids.setdefault(g,len(ids)) for g in groups],dtype=int)
    n_g=len(ids)
    names=list(pred)
    arrays=np.stack([np.asarray(pred[k],dtype=int) for k in names])
    cmg=np.zeros((n_g,len(names),3,3),dtype=int)
    for i,p in enumerate(arrays):
        np.add.at(cmg[:,i],(gi,y,p),1)
    point=cm_metrics(cmg.sum(axis=0))
    rng=np.random.default_rng(seed)
    boot=[]
    for _ in range(reps):
        draws=np.bincount(rng.integers(n_g,size=n_g),minlength=n_g)
        cm=np.einsum("g,gmij->mij",draws,cmg)
        if np.any(cm[0].sum(axis=1)==0):
            continue
        boot.append(cm_metrics(cm))
    if len(boot)<.95*reps:
        raise RuntimeError("Too many bootstrap samples missing a class")
    boot=np.stack(boot)
    rows=[]
    for a,b in itertools.combinations(range(len(names)),2):
        ca=arrays[a]==y
        cb=arrays[b]==y
        ao,bo=int((ca&~cb).sum()),int((~ca&cb).sum())
        pvalue=float(binomtest(bo,ao+bo,.5).pvalue) if ao+bo else 1.
        ci=np.percentile(boot[:,b]-boot[:,a],[2.5,97.5],axis=0)
        rows.append({"model_a":names[a],"model_b":names[b],"n":len(y),"filename_proxy_groups":n_g,
            "bootstrap_replicates":len(boot),"a_only_correct":ao,"b_only_correct":bo,
            "both_correct":int((ca&cb).sum()),"both_wrong":int((~ca&~cb).sum()),
            "prediction_disagreements":int((arrays[a]!=arrays[b]).sum()),
            "accuracy_b_minus_a":float(point[b,0]-point[a,0]),
            "accuracy_ci_low":float(ci[0,0]),"accuracy_ci_high":float(ci[1,0]),
            "macro_f1_b_minus_a":float(point[b,1]-point[a,1]),
            "macro_f1_ci_low":float(ci[0,1]),"macro_f1_ci_high":float(ci[1,1]),
            "mcnemar_exact_image_level_p":pvalue})
    for r,p in zip(rows,S.holm_adjust([r["mcnemar_exact_image_level_p"] for r in rows])):
        r["mcnemar_holm_p_10_comparisons"]=p
    return rows


def overview_plot(output,binary,three,eff):
    names=("DAViT","ConvNeXt V2","Swin V2")
    cmap=("#386cb0","#e6550d","#238b45")
    fig,axs=plt.subplots(1,3,figsize=(12.5,4.2))
    for i,task in enumerate(("detection","type")):
        acc=[next(r["accuracy"] for r in binary if r["model"]==m and r["task"]==task)*100 for m in MODELS]
        ax=axs[i]
        ax.bar(range(3),acc,color=cmap)
        for j,v in enumerate(acc):
            ax.text(j,v+1,f"{v:.2f}",ha="center",fontsize=9)
        ax.set(xticks=range(3),xticklabels=names,ylim=(0,105),ylabel="Accuracy (%)",
               title="Binary "+("detection" if task=="detection" else "subtype"))
        ax.tick_params(axis="x",labelrotation=20)
    ax=axs[2]
    by={r["model"]:r for r in eff}
    base=[float(by[m]["batch1_mean_ms"]) for m in MODELS]
    ax.bar(range(3),base,color=cmap)
    for j,v in enumerate(base):
        ax.text(j,v+8,f"{v:.1f}",ha="center",fontsize=9)
    ax.set(xticks=range(3),xticklabels=names,ylim=(0,max(base)*1.15),ylabel="Mean latency (ms)",
           title="Matched CPU, batch 1 (detection)")
    ax.tick_params(axis="x",labelrotation=20)
    fig.tight_layout()
    fig.savefig(output/"binary_accuracy_cpu_efficiency.png",dpi=300)
    fig.savefig(output/"binary_accuracy_cpu_efficiency.pdf")
    plt.close(fig)
    names2=["DAViT\nfactorized","ConvNeXt\nfactorized","Swin\nfactorized","ConvNeXt\ndirect","Swin\ndirect"]
    acc=[next(r["accuracy"] for r in three if r["scheme"]==k)*100 for k in SCHEMES]
    macro=[next(r["macro_f1"] for r in three if r["scheme"]==k)*100 for k in SCHEMES]
    fig,ax=plt.subplots(figsize=(8.2,4.5))
    x=np.arange(5)
    ax.bar(x-.18,acc,.36,label="Accuracy",color="#386cb0")
    ax.bar(x+.18,macro,.36,label="Macro F1",color="#e6550d")
    for xx,vals in ((x-.18,acc),(x+.18,macro)):
        for j,v in enumerate(vals):
            ax.text(xx[j],v+1,f"{v:.1f}",ha="center",fontsize=8)
    ax.set(xticks=x,xticklabels=names2,ylim=(0,105),ylabel="Score (%)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(output/"three_class_performance.png",dpi=300)
    fig.savefig(output/"three_class_performance.pdf")
    plt.close(fig)


def select_runs(manifest_path):
    """Use the historical run names unless a complete mapping is supplied."""
    if manifest_path is None:
        return dict(RUNS)
    runs = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    if not isinstance(runs, dict) or set(runs) != set(RUNS):
        raise ValueError("Run manifest must contain exactly these keys: "
                         + ", ".join(sorted(RUNS)))
    for key, value in runs.items():
        if (not isinstance(value, str) or not value or value in (".", "..")
                or "/" in value or chr(92) in value or ":" in value
                or value != value.strip() or any(ord(c) < 32 for c in value)):
            raise ValueError(f"{key}: expected a log directory basename, not a path")
    return runs


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--run-manifest",type=Path,default=None,
                        help="JSON mapping of source run keys to execution_logs folder names")
    parser.add_argument("--bootstrap",type=int,default=2000)
    parser.add_argument("--omit-gradcam-images",action="store_true",
                        help="Exclude illustrative X-ray comparison figures from the ZIP")
    args=parser.parse_args()
    if args.bootstrap<100:
        parser.error("Use at least 100 bootstrap replicates")
    root=args.root.resolve()
    logs=root/"execution_logs"
    runs=select_runs(args.run_manifest)
    dirs={k:logs/v for k,v in runs.items()}
    for k,d in dirs.items():
        if not d.is_dir():
            raise FileNotFoundError(f"{k}: {d}")
    stamp=datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output=logs/f"final_evidence_{stamp}"
    output.mkdir(parents=True)
    print("Outputs:",output,flush=True)
    status=S.load_status(dirs["overlap"]/"test_overlap_status.csv")
    binary=[]
    binary_development=[]
    for model in MODELS:
        for task in ("detection","type"):
            _,m=P.read_predictions(dirs[model],task,model=="davit")
            binary.append({**flatten_metrics(model,task,m,BINARY_METRICS),
                           "device":m["device"],"confusion_matrix":json.dumps(m["confusion_matrix"])})
    for model,key in (("convnextv2","convnext_development"),("swinv2","swin_development")):
        dev=read_json(dirs[key]/"development_summary.json")
        for task in ("detection","type"):
            r=dev[task]
            m=r["best_development_metrics"]
            binary_development.append({"model":model,"task":task,"fit_n":r["fit_n"],
                "development_n":r["development_n"],"selected_epoch":r["best_epoch"],
                "accuracy":m["accuracy"],"macro_f1":m["macro_f1"],"roc_auc":m["probability_roc_auc"]})
    write_rows(output/"binary_test_metrics.csv",binary)
    write_rows(output/"binary_development_metrics.csv",binary_development)
    print("Step 16/20/25 binary predictions and metrics: PASS",flush=True)
    three=read_json(dirs["three_test"]/"three_class_test_summary.json")
    if three["development_folder"]!=dirs["three_development"].name or three["class_names"]!=list(LABELS):
        raise RuntimeError("Three-class evaluation provenance mismatch")
    three_rows=[]
    for k in SCHEMES:
        m=three["argmax_schemes"][k]
        strict=three["strict_no_detected_overlap"][k]
        three_rows.append({"scheme":k,"n":m["n"],"accuracy":m["accuracy"],"macro_f1":m["macro_f1"],
                           "macro_auc_ovr":m["macro_roc_auc_ovr"],"ece":m["ece_top_label"],
                           "multiclass_brier_sum":m["multiclass_brier_sum"],"nll":m["negative_log_likelihood"],
                           "normal_recall":m["per_class"]["NORMAL"]["recall"],
                           "bacterial_recall":m["per_class"]["BACTERIAL"]["recall"],
                           "viral_recall":m["per_class"]["VIRAL"]["recall"],
                           "strict_subset_n":strict["n"],"strict_subset_accuracy":strict["accuracy"],
                           "device":m["device"],"confusion_matrix":json.dumps(m["confusion_matrix"])})
    write_rows(output/"three_class_test_metrics.csv",three_rows)
    write_rows(output/"three_class_hard_cascades.csv",[
        {"model":k,"n":v["n"],"accuracy":v["accuracy"],"macro_f1":v["macro_f1"],
         "confusion_matrix":json.dumps(v["confusion_matrix"])} for k,v in three["hard_cascades"].items()])
    td=read_json(dirs["three_development"]/"development_summary.json")
    write_rows(output/"three_class_development_metrics.csv",[
        {"model":k,"selected_epoch":v["best_epoch"],"fit_n":v["fit_n"],"development_n":v["development_n"],
         "accuracy":v["best_development_metrics"]["accuracy"],"macro_f1":v["best_development_metrics"]["macro_f1"],
         "macro_auc_ovr":v["best_development_metrics"]["macro_roc_auc_ovr"]}
        for k,v in td.items()])
    yy,preds,groups=read_three_class(dirs["three_test"],three,status)
    stats=pair_statistics(yy,preds,groups,reps=args.bootstrap)
    write_rows(output/"three_class_paired_statistics.csv",stats)
    print("\n=== THREE-CLASS PAIRWISE | B MINUS A ===",flush=True)
    for r in stats:
        print(f"{r['model_b']} vs {r['model_a']} | delta={100*r['accuracy_b_minus_a']:+.2f} pp | "
              f"95% proxy-group CI [{100*r['accuracy_ci_low']:+.2f},{100*r['accuracy_ci_high']:+.2f}] | "
              f"Holm p={r['mcnemar_holm_p_10_comparisons']:.6g}",flush=True)
    calib=read_json(dirs["calibration"]/"calibration_summary.json")
    lock_hash=P.sha256(dirs["calibration"]/"locked_temperatures.json")
    if calib["test_folder"]!=dirs["three_test"].name or lock_hash!=calib["locked_temperature_sha256"]:
        raise RuntimeError("Calibration lock/test provenance mismatch")
    print("\n=== CALIBRATION NORMALIZATION AUDIT ===",flush=True)
    calibration_rows=audit_calibration(dirs["calibration"],output,calib,status)
    eff=read_json(dirs["swinv2"]/"matched_cpu_comparison.json")
    write_rows(output/"matched_cpu_detection_efficiency.csv",eff)
    # Keep separate GPU and CPU benchmark scopes.
    be=read_json(dirs["baseline_efficiency"]/"baseline_efficiency.json")
    ce=read_json(dirs["convnextv2"]/"candidate_efficiency.json")
    gpu=[]
    for name,m in (("davit",be),("convnextv2",ce)):
        for l in m["latency"]:
            gpu.append({"model":name,"device":m["device"],"batch_size":l["batch_size"],
                "mean_batch_ms":l["mean_batch_ms"],"p95_batch_ms":l["p95_batch_ms"],
                "mean_ms_per_image":l["mean_ms_per_image"],"throughput_images_per_second":l["throughput_images_per_second"],
                "parameters":m["parameters"],"estimated_gmacs":m["compute"]["estimated_gmacs"]})
    write_rows(output/"matched_directml_detection_efficiency.csv",gpu)
    overview_plot(output,binary,three_rows,eff)
    # Compact, explicit evidence; no per-image CSV, checkpoint, raw dataset,
    # feature cache, or full local path is copied into the manuscript archive.
    selected_json={
        "binary_statistics":("three_model_statistics.json","binary_paired_statistics.json"),
        "overlap":("overlap_summary.json","overlap_summary.json"),
        "convnext_gradcam":("gradcam_summary.json","convnext_gradcam_summary.json"),
        "swin_gradcam":("gradcam_summary.json","swin_gradcam_summary.json")}
    for key,(src,dst) in selected_json.items():
        obj=read_json(dirs[key]/src)
        obj.pop("source_sha256",None) # existing dictionary keys include local absolute paths
        save_json(output/dst,obj)
    # Selected plots all exist in the successful Steps 26, 27, 29, 30.
    figs=output/"figures"
    figs.mkdir()
    for key,patterns in {
        "binary_statistics":("*_three_model_roc.pdf","*_three_model_confusion.pdf"),
        "three_test":("three_class_ovr_roc.pdf","three_class_confusion_matrices.pdf"),
        "calibration":("*_test_reliability.pdf",)}.items():
        for pattern in patterns:
            matches=sorted(dirs[key].glob(pattern))
            if not matches:
                raise FileNotFoundError(f"{key}/{pattern}")
            for f in matches:
                shutil.copy2(f,figs/f.name)
    if not args.omit_gradcam_images:
        panels=sorted(dirs["swin_gradcam"].glob("*_three_model_same_target.png"))
        if len(panels)!=8:
            raise RuntimeError("Expected eight audited three-model Grad-CAM panels")
        for f in panels:
            shutil.copy2(f,figs/f.name)
    shutil.copy2(dirs["calibration"]/"locked_temperatures.json",output/"locked_temperatures.json")
    max_error=max(r["max_abs_probability_row_sum_error"] for r in calibration_rows)
    max_delta=max(abs(r["nll_difference"]) for r in calibration_rows)
    readme=(
        "I2CWN study evidence package\n"
        "============================\n"
        "Fixed-checkpoint analysis of DAViT, ConvNeXt V2 Tiny and Swin V2 Tiny.\n"
        "Binary test: 624 detection images; 390 pneumonia-only subtype images.\n"
        "Three-class test: 624 images, exploratory extension; factorized DAViT is a constructed reference.\n"
        "Accuracy and macro-F1 differences are reported in fractions; multiply by 100 for percentage points.\n"
        "Exact McNemar tests assume independent image pairs; Holm adjusts 10 three-class tests separately from the 6 binary tests.\n"
        "95% intervals are exploratory, using filename-derived proxy clusters, not verified patient IDs.\n"
        "Overlap sensitivity is post-hoc; neither exact-byte/pixel equality nor filenames establish patient identity.\n"
        "Original DAViT is medically domain-adapted, while lightweight candidates have ImageNet-pretrained frozen backbones.\n"
        "CPU and GPU efficiency results are separately labeled and measured for one detection model, not full three-class pipelines.\n"
        "Calibration reuses development data from model selection; no independent calibration or external test cohort.\n"
        "Normalized NLL audit uses explicit probability row division and float64 epsilon clipping. No model or prediction changes.\n"
        "Grad-CAM panels are illustrative relative attributions and contain benchmark chest radiographs; not validated lesion localization.\n"
        "External dataset generalization, additional backbone families, and end-to-end medical fine-tuning remain untested.\n")
    (output/"README.txt").write_text(readme,encoding="utf-8")
    manifest={"source_runs":runs,"bootstrap_replicates_requested":args.bootstrap,
              "calibration_lock_sha256":lock_hash,"max_probability_row_sum_error":max_error,
              "max_absolute_nll_correction":max_delta,"gradcam_images_included":not args.omit_gradcam_images,
              "files":[]}
    for f in sorted(output.rglob("*")):
        if f.is_file():
            manifest["files"].append({"path":f.relative_to(output).as_posix(),"bytes":f.stat().st_size,"sha256":P.sha256(f)})
    save_json(output/"evidence_manifest.json",manifest)
    archive=logs/f"I2CWN_research_evidence_{stamp}.zip"
    with zipfile.ZipFile(archive,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for f in sorted(output.rglob("*")):
            if f.is_file():
                z.write(f,f.relative_to(output).as_posix())
    with zipfile.ZipFile(archive) as z:
        if z.testzip() is not None:
            raise RuntimeError("ZIP integrity test failed")
    print("\n=== FINAL EVIDENCE ===",flush=True)
    print("Maximum probability row-sum deviation:",max_error)
    print("Maximum absolute NLL correction:",max_delta)
    print("ZIP size MiB:",round(archive.stat().st_size/2**20,2))
    print("STEP 31 FINAL EVIDENCE PACKAGE COMPLETE")
    print("Results:",output)
    print("Upload this ZIP:",archive)


if __name__=="__main__":
    main()
