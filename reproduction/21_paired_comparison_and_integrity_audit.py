"""Step 21: Read-only dataset integrity and paired statistical audit.

Matches Step 16 and Step 20 test predictions by relative path (not row order).
Checks CSV confusion matrices and probabilities against saved metrics.
Audits cross-partition exact-file duplicates and filename-group overlaps.
No model loading, retraining, threshold tuning, or test-based selection.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path, PurePosixPath

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[1]
TASKS = ("detection", "type")
EXT = {".jpg", ".jpeg", ".png"}


def read_json(p):
    return json.loads(p.read_text(encoding="utf-8"))


def save_json(p, data):
    p.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")


def read_csv(p):
    with p.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_csv(p, header, rows):
    with p.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def group_id(path):
    name = PurePosixPath(path.replace("\\", "/")).stem.lower()
    m = re.match(r"((?:normal2-)?im-\d+)(?:-|$)", name)
    if m:
        return "normal:" + m.group(1)
    m = re.match(r"(person\d+)(?:_|$)", name)
    return "pneumonia:" + m.group(1) if m else None


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def image_audit(root, manifest_path, output):
    manifest = read_csv(manifest_path)
    parts = {}
    for row in manifest:
        key = row["path_relative_to_source"].replace("\\", "/")
        if key in parts or row["partition"] not in {"fit", "development"}:
            raise RuntimeError(f"Invalid or duplicate split manifest row: {key}")
        parts[key] = row
    found = set()
    rows = []
    data_root = root/"data"/"chest_xray"
    for split in ("train","val","test"):
        for folder in ("NORMAL","PNEUMONIA"):
            directory = data_root/split/folder
            if not directory.is_dir():
                raise FileNotFoundError(directory)
            for p in sorted(directory.rglob("*")):
                if not p.is_file() or p.suffix.lower() not in EXT or p.name.startswith("."):
                    continue
                rel = p.relative_to(root).as_posix()
                label = "NORMAL"
                if folder == "PNEUMONIA":
                    b,v = "bacteria" in p.name.lower(),"virus" in p.name.lower()
                    if b == v:
                        raise ValueError(f"Ambiguous label: {rel}")
                    label = "BACTERIAL" if b else "VIRAL"
                group = group_id(rel)
                if split == "train":
                    if rel not in parts:
                        raise RuntimeError(f"Training file absent from manifest: {rel}")
                    row = parts[rel]
                    if row["label"] != label or row["filename_group"] != group:
                        raise RuntimeError(f"Manifest label/group mismatch: {rel}")
                    part = row["partition"]
                    found.add(rel)
                else:
                    part = "official_" + split
                rows.append((rel,split,part,label,group or "",sha256(p)))
        print(f"Hashed {split}: {sum(r[1]==split for r in rows)} images",flush=True)
    if found != set(parts):
        raise RuntimeError("Manifest contains missing training images")
    counts = Counter(r[2] for r in rows)
    if dict(counts) != {"fit":4171,"development":1045,"official_val":16,"official_test":624}:
        raise RuntimeError(f"Unexpected dataset partition counts: {dict(counts)}")
    by_part = defaultdict(list)
    for r in rows:
        by_part[r[2]].append(r)
    write_csv(output/"dataset_hash_manifest.csv",
              ["source_relative_path","original_split","partition","label","filename_group","sha256"],rows)
    overlap_report = []
    overlap_rows = []
    for a,b in itertools.combinations(("fit","development","official_val","official_test"),2):
        for idx,kind in ((4,"filename_group"),(5,"exact_file_sha256")):
            left = defaultdict(list)
            right = defaultdict(list)
            for r in by_part[a]:
                if r[idx]:
                    left[r[idx]].append(r[0])
            for r in by_part[b]:
                if r[idx]:
                    right[r[idx]].append(r[0])
            common = sorted(left.keys() & right.keys())
            overlap_report.append({
                "partition_a":a,"partition_b":b,"kind":kind,"shared_identifiers":len(common),
                "affected_images_a":sum(len(left[k]) for k in common),
                "affected_images_b":sum(len(right[k]) for k in common)})
            for key in common:
                overlap_rows.append([a,b,kind,key, "; ".join(left[key]), "; ".join(right[key])])
    class_conflicts = []
    hashes=defaultdict(list)
    for r in rows:
        hashes[r[5]].append(r)
    for key, members in hashes.items():
        if len({r[3] for r in members})>1:
            class_conflicts.append({"sha256":key,"files":[{"path":r[0],"label":r[3]} for r in members]})
    write_csv(output/"cross_partition_overlap_details.csv",
              ["partition_a","partition_b","kind","identifier","paths_a","paths_b"],overlap_rows)
    report = {
        "partition_counts":dict(counts),
        "class_counts":{part:dict(Counter(r[3] for r in items)) for part,items in by_part.items()},
        "filename_group_unrecognized":sum(not r[4] for r in rows),
        "exact_duplicate_hash_groups_all_partitions":sum(len(x)>1 for x in hashes.values()),
        "exact_hash_conflicting_labels":class_conflicts,
        "cross_partition_overlaps":overlap_report,
        "limitations":"Filename groups are approximate rather than verified patient IDs. Byte SHA256 does not detect all re-encodings, near-duplicates, or same-patient images under different identifiers. No files are removed or labels changed."
    }
    save_json(output/"dataset_integrity.json",report)
    print("\n=== DATASET INTEGRITY ===\n"+json.dumps(report,indent=2),flush=True)
    return report


def normalize_test_path(path):
    path = path.replace("\\","/").strip()
    prefix="data/chest_xray/test/"
    if path.startswith(prefix):
        path=path[len(prefix):]
    p=PurePosixPath(path)
    if p.is_absolute() or ".." in p.parts or len(p.parts)<2 or p.parts[0] not in ("NORMAL","PNEUMONIA"):
        raise ValueError(f"Unexpected test-relative image path: {path}")
    return p.as_posix()


def read_predictions(folder,task,baseline):
    metrics=read_json(folder/f"{task}_metrics.json")
    rows={}
    p0,p1=("prob_class_0","prob_class_1") if baseline else ("probability_class_0","probability_class_1")
    for row in read_csv(folder/f"{task}_predictions.csv"):
        key=normalize_test_path(row["image_path"])
        if key in rows:
            raise RuntimeError(f"Duplicate prediction path: {key}")
        y,p=int(row["true_label"]),int(row["predicted_label"])
        probs=np.asarray([float(row[p0]),float(row[p1])])
        if y not in (0,1) or p not in (0,1) or not np.isfinite(probs).all() or (probs<0).any() or (probs>1).any() or not np.isclose(probs.sum(),1,atol=1e-5) or p!=probs.argmax():
            raise RuntimeError(f"Invalid prediction row: {key}")
        rows[key]=(y,p,float(probs[1]))
    if len(rows)!=metrics["n"]:
        raise RuntimeError("Prediction count mismatch")
    arr=np.asarray(list(rows.values()))
    if confusion_matrix(arr[:,0],arr[:,1],labels=[0,1]).tolist()!=metrics["confusion_matrix"]:
        raise RuntimeError("CSV confusion matrix differs from metric JSON")
    if not np.isclose(roc_auc_score(arr[:,0],arr[:,2]),metrics["probability_roc_auc"],atol=1e-8):
        raise RuntimeError("CSV ROC-AUC differs from metric JSON")
    return rows,metrics


def metric_values(y,p,s):
    tn,fp,fn,tp=np.bincount(2*y+p,minlength=4)
    # Both classes are present; denominator guards also cover no predicted positives.
    div=lambda a,b: a/b if b else 0.0
    return np.asarray([np.mean(y==p),
        (div(2*tn,2*tn+fn+fp)+div(2*tp,2*tp+fn+fp))/2,
        div(tp,tp+fn),div(tn,tn+fp),roc_auc_score(y,s),np.mean((s-y)**2)],dtype=float)


def paired(task, root, baseline, candidate, output, bootstrap, seed):
    a,am=read_predictions(baseline,task,True)
    b,bm=read_predictions(candidate,task,False)
    if set(a)!=set(b):
        raise RuntimeError(f"{task}: image sets differ: only baseline={len(set(a)-set(b))}, only candidate={len(set(b)-set(a))}")
    keys=sorted(a)
    aa=np.asarray([a[k] for k in keys])
    bb=np.asarray([b[k] for k in keys])
    y=aa[:,0].astype(int)
    if not np.array_equal(y,bb[:,0]):
        raise RuntimeError(f"{task}: ground truth mismatch")
    for key in keys:
        if not (root/"data"/"chest_xray"/"test"/key).is_file():
            raise FileNotFoundError(key)
    pa,pb=aa[:,1].astype(int),bb[:,1].astype(int)
    sa,sb=aa[:,2],bb[:,2]
    ca,cb=(pa==y),(pb==y)
    old_only=int((ca & ~cb).sum())
    new_only=int((~ca & cb).sum())
    discordant=old_only+new_only
    pvalue=float(binomtest(new_only,discordant,0.5).pvalue) if discordant else 1.0
    # Resample whole filename groups to partly account for correlated images.
    group_to_idxs=defaultdict(list)
    unknown=0
    for i,k in enumerate(keys):
        g=group_id(k)
        if g is None:
            unknown+=1
            g="unrecognized:"+k
        group_to_idxs[g].append(i)
    groups=[np.array(v,dtype=int) for v in group_to_idxs.values()]
    rng=np.random.default_rng(seed)
    estimates=[]
    for _ in range(bootstrap):
        idx=np.concatenate([groups[g] for g in rng.integers(0,len(groups),size=len(groups))])
        if len(np.unique(y[idx]))<2:
            continue
        av=metric_values(y[idx],pa[idx],sa[idx])
        bv=metric_values(y[idx],pb[idx],sb[idx])
        estimates.append(np.stack([av,bv,bv-av]))
    if len(estimates)<0.95*bootstrap:
        raise RuntimeError("Too many single-class cluster-bootstrap resamples")
    ci=np.percentile(np.asarray(estimates),[2.5,97.5],axis=0)
    names=["accuracy","macro_f1","recall","specificity","probability_roc_auc","brier_score_binary"]
    av,bv=metric_values(y,pa,sa),metric_values(y,pb,sb)
    intervals={}
    for j,k in enumerate(names):
        intervals[k]={"baseline":float(av[j]),"candidate":float(bv[j]),"difference":float(bv[j]-av[j]),
                      "baseline_95ci":ci[:,0,j].tolist(),"candidate_95ci":ci[:,1,j].tolist(),
                      "difference_95ci":ci[:,2,j].tolist()}
    report={"task":task,"n":len(y),"matched_paths":len(keys),
            "both_correct":int((ca&cb).sum()),"baseline_only_correct":old_only,
            "candidate_only_correct":new_only,"both_wrong":int((~ca&~cb).sum()),
            "mcnemar_exact_image_level_p_unadjusted":pvalue,
            "filename_proxy_groups":len(groups),"unrecognized_groups":unknown,
            "cluster_bootstrap_replicates":len(estimates),"bootstrap_seed":seed,
            "metrics":intervals,
            "limitations":"Exploratory unadjusted image-level McNemar assumes independent pairs; filename-group bootstrap approximates clustered sampling but patient IDs are not confirmed. Test evaluation is not a model-selection criterion."}
    save_json(output/f"{task}_paired_statistics.json",report)
    write_csv(output/f"{task}_paired_predictions.csv",
             ["test_relative_path","actual","baseline_pred","candidate_pred","baseline_positive_probability","candidate_positive_probability","baseline_correct","candidate_correct"],
             [[k,int(y[i]),int(pa[i]),int(pb[i]),sa[i],sb[i],int(ca[i]),int(cb[i])] for i,k in enumerate(keys)])
    print(f"\n=== {task.upper()} PAIRED STATISTICS ===\n"+json.dumps(report,indent=2),flush=True)
    return report,(y,sa,sb,pa,pb)


def plots(output, task, data):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("Matplotlib unavailable; skipping optional figures")
        return
    y,sa,sb,pa,pb=data
    names=("Normal","Pneumonia") if task=="detection" else ("Bacterial","Viral")
    fig,axes=plt.subplots(1,3,figsize=(12,4))
    for ax,p,label in zip(axes[:2],[pa,pb],["DAViT","ConvNeXt V2"]):
        cm=confusion_matrix(y,p,labels=[0,1])
        ax.imshow(cm,cmap="Blues",vmin=0,vmax=max(confusion_matrix(y,pa).max(),confusion_matrix(y,pb).max()))
        for i,j in itertools.product(range(2),repeat=2):
            ax.text(j,i,str(cm[i,j]),ha="center",va="center",color="white" if cm[i,j]>cm.max()/2 else "black",fontsize=12)
        ax.set(xticks=[0,1],yticks=[0,1],xticklabels=names,yticklabels=names,xlabel="Predicted",ylabel="Actual",title=label)
        ax.tick_params(axis="x",labelrotation=20)
    for scores,label,color in ((sa,"DAViT","#386cb0"),(sb,"ConvNeXt V2","#e6550d")):
        fpr,tpr,_=roc_curve(y,scores)
        axes[2].plot(fpr,tpr,color=color,label=f"{label}: {roc_auc_score(y,scores):.4f}")
    axes[2].plot([0,1],[0,1],"--",color="grey",linewidth=1)
    axes[2].set(xlim=(0,1),ylim=(0,1.02),xlabel="False-positive rate",ylabel="True-positive rate",title="ROC curve")
    axes[2].legend(loc="lower right",fontsize=8)
    fig.tight_layout()
    fig.savefig(output/f"{task}_paired_comparison.png",dpi=300,bbox_inches="tight")
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--candidate-dir",type=Path)
    parser.add_argument("--bootstrap",type=int,default=2000)
    args=parser.parse_args()
    if args.bootstrap<100:
        parser.error("Use at least 100 bootstrap replicates")
    root=args.root.resolve()
    if args.candidate_dir:
        candidate=args.candidate_dir.resolve()
    else:
        options=sorted((root/"execution_logs").glob("convnextv2_test_audit_*"),reverse=True)
        candidate=next((p for p in options if (p/"comparison_summary.json").is_file()),None)
        if candidate is None:
            raise FileNotFoundError("Run Step 20 first")
    provenance=read_json(candidate/"provenance.json")
    baseline=root/"execution_logs"/provenance["baseline_audit_folder"]
    development=root/"execution_logs"/provenance["development_folder"]
    output=root/"execution_logs"/f"paired_integrity_audit_{datetime.now():%Y%m%d_%H%M%S_%f}"
    output.mkdir(parents=True)
    print("Candidate:",candidate, "\nBaseline:",baseline, "\nDevelopment:",development,flush=True)
    integrity=image_audit(root,development/"split_manifest.csv",output)
    reports={}
    for i,t in enumerate(TASKS):
        reports[t],data=paired(t,root,baseline,candidate,output,args.bootstrap,42+i)
        plots(output,t,data)
    save_json(output/"audit_summary.json",{"candidate_folder":candidate.name,
        "baseline_folder":baseline.name,"development_folder":development.name,
        "integrity":integrity,"paired_statistics":reports})
    print("\nSTEP 21 PAIRED COMPARISON AND INTEGRITY AUDIT COMPLETE")
    print("Results:",output)


if __name__=="__main__":
    main()
