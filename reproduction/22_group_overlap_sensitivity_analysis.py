"""Step 22: Post-hoc, read-only sensitivity analysis of fixed model predictions.

Checks exact decoded RGB pixels in addition to Step 21 byte hashes. Reports
performance on all official test images and subsets defined solely by file/group
overlap with the original train + official validation sets. No model training,
threshold tuning, or model selection. Filename groups are not verified patient IDs.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import struct
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf-8")


def write_csv(path, header, rows):
    with path.open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def pixel_digest(data):
    """Exact RGB pixel equality at native decoded dimensions; no resizing."""
    with Image.open(io.BytesIO(data)) as im:
        rgb=im.convert("RGB")
        h=hashlib.sha256()
        h.update(struct.pack(">II",rgb.width,rgb.height))
        h.update(rgb.tobytes())
        return h.hexdigest(),rgb.width,rgb.height


def audit_pixels(root,manifest,output):
    entries=read_csv(manifest)
    counts=Counter(r["partition"] for r in entries)
    expected={"fit":4171,"development":1045,"official_val":16,"official_test":624}
    if dict(counts)!=expected or len({r["source_relative_path"] for r in entries})!=5856:
        raise RuntimeError(f"Unexpected Step 21 manifest counts: {counts}")
    for i,row in enumerate(entries,1):
        p=root/row["source_relative_path"]
        data=p.read_bytes()
        if hashlib.sha256(data).hexdigest()!=row["sha256"]:
            raise RuntimeError(f"File changed since Step 21: {p}")
        ph,w,h=pixel_digest(data)
        row.update({"pixel_sha256":ph,"width":w,"height":h})
        if i%500==0 or i==len(entries):
            print(f"Decoded-pixel hashes: {i}/{len(entries)}",flush=True)
    fields=["source_relative_path","original_split","partition","label","filename_group","sha256","pixel_sha256","width","height"]
    write_csv(output/"decoded_pixel_manifest.csv",fields,[[r[k] for k in fields] for r in entries])
    return entries


def partition_test(entries,output):
    reference=[r for r in entries if r["partition"]!="official_test"]
    test=[r for r in entries if r["partition"]=="official_test"]
    groups=defaultdict(list)
    bytes_map=defaultdict(list)
    pixels=defaultdict(list)
    for r in reference:
        if r["filename_group"]:
            groups[r["filename_group"]].append(r)
        bytes_map[r["sha256"]].append(r)
        pixels[r["pixel_sha256"]].append(r)
    details=[]
    status={}
    for r in test:
        g=groups.get(r["filename_group"],[])
        bh=bytes_map.get(r["sha256"],[])
        ph=pixels.get(r["pixel_sha256"],[])
        same=any(q["label"]==r["label"] for q in g)
        other=any(q["label"]!=r["label"] for q in g)
        if same and other:
            category="same_and_other_label_identifier"
        elif same:
            category="same_label_identifier"
        elif other:
            category="other_label_identifier_only"
        elif not r["filename_group"]:
            category="unrecognized_identifier"
        else:
            category="no_identifier_overlap"
        strict=(category=="no_identifier_overlap" and not bh and not ph)
        key=r["source_relative_path"]
        prefix="data/chest_xray/test/"
        if not key.startswith(prefix):
            raise RuntimeError("Unexpected official test manifest path")
        key=key[len(prefix):]
        obj={"test_relative_path":key,"label":r["label"],"filename_group":r["filename_group"],
             "identifier_category":category,"byte_overlap":bool(bh),"pixel_overlap":bool(ph),
             "strict_no_detected_overlap":strict,
             "reference_identifier_paths":[q["source_relative_path"] for q in g],
             "reference_pixel_paths":[q["source_relative_path"] for q in ph]}
        status[key]=obj
        details.append([key,r["label"],r["filename_group"],category,int(bool(bh)),int(bool(ph)),int(strict),
                        "; ".join(obj["reference_identifier_paths"]),"; ".join(obj["reference_pixel_paths"])])
    write_csv(output/"test_overlap_status.csv",
              ["test_relative_path","label","filename_group","identifier_category","byte_overlap","pixel_overlap","strict_no_detected_overlap","reference_identifier_paths","reference_pixel_paths"],details)
    report={
        "reference_n":len(reference),"test_n":len(test),
        "identifier_status_counts":dict(Counter(s["identifier_category"] for s in status.values())),
        "test_images_with_reference_byte_match":sum(s["byte_overlap"] for s in status.values()),
        "test_images_with_reference_decoded_pixel_match":sum(s["pixel_overlap"] for s in status.values()),
        "strict_no_detected_overlap_n":sum(s["strict_no_detected_overlap"] for s in status.values()),
        "status_by_class":{label:dict(Counter(s["identifier_category"] for s in status.values() if s["label"]==label))
                           for label in ("NORMAL","BACTERIAL","VIRAL")},
        "strict_counts_by_class":dict(Counter(s["label"] for s in status.values() if s["strict_no_detected_overlap"])),
        "pixel_check_limit":"Exact RGB pixels at original dimensions, not perceptual similarity or patient identity; near-duplicates and different resized/encoded pixels can be missed.",
        "reference_scope":"Original train including fit and development plus original official validation; all comparisons are fixed-checkpoint, post-hoc sensitivity analyses."
    }
    write_json(output/"overlap_summary.json",report)
    print("\n=== OVERLAP DIAGNOSIS ===\n"+json.dumps(report,indent=2),flush=True)
    return status,report


def metrics(y,p,s):
    tn,fp,fn,tp=[int(v) for v in np.bincount(2*y+p,minlength=4)]
    div=lambda a,b: float(a/b) if b else None
    both=len(np.unique(y))==2
    f0=div(2*tn,2*tn+fn+fp)
    f1=div(2*tp,2*tp+fn+fp)
    confidence=np.maximum(s,1-s)
    ids=np.minimum((confidence*15).astype(int),14)
    ece=0.0
    for i in range(15):
        mask=ids==i
        if mask.any():
            ece+=mask.mean()*abs((y[mask]==p[mask]).mean()-confidence[mask].mean())
    return {"accuracy":float(np.mean(y==p)),"macro_f1":(f0+f1)/2 if both else None,
            "recall":div(tp,tp+fn),"specificity":div(tn,tn+fp),
            "probability_roc_auc":float(roc_auc_score(y,s)) if both else None,
            "brier_score_binary":float(np.mean((s-y)**2)),
            "ece_top_label":float(ece),"confusion_matrix":[[tn,fp],[fn,tp]]}


def bootstrap_accuracy(y,pa,pb,group_names,reps,seed):
    grouped=defaultdict(list)
    for i,g in enumerate(group_names):
        grouped[g].append(i)
    groups=[np.asarray(v,dtype=int) for v in grouped.values()]
    if len(groups)<10:
        return None
    diff=(pb==y).astype(float)-(pa==y).astype(float)
    sums=np.array([diff[idx].sum() for idx in groups])
    ns=np.array([len(idx) for idx in groups])
    rng=np.random.default_rng(seed)
    vals=[]
    for _ in range(reps):
        ids=rng.integers(0,len(groups),len(groups))
        vals.append(float(sums[ids].sum()/ns[ids].sum()))
    return np.percentile(vals,[2.5,97.5]).tolist()


def analyze_task(task,paired_path,status,output,reps):
    rows=read_csv(paired_path)
    paths=[r["test_relative_path"].replace("\\","/") for r in rows]
    if len(set(paths))!=len(paths):
        raise RuntimeError("Duplicated paired test paths")
    expected={k for k,v in status.items() if task=="detection" or v["label"]!="NORMAL"}
    if set(paths)!=expected:
        raise RuntimeError("Paired predictions do not match audited task images")
    y=np.array([int(r["actual"]) for r in rows])
    pa=np.array([int(r["baseline_pred"]) for r in rows])
    pb=np.array([int(r["candidate_pred"]) for r in rows])
    sa=np.array([float(r["baseline_positive_probability"]) for r in rows])
    sb=np.array([float(r["candidate_positive_probability"]) for r in rows])
    for i,k in enumerate(paths):
        label=status[k]["label"]
        actual=int(label!="NORMAL") if task=="detection" else int(label=="VIRAL")
        if y[i]!=actual:
            raise RuntimeError(f"Ground truth mismatch: {k}")
    for pred,score in ((pa,sa),(pb,sb)):
        if not np.isfinite(score).all() or (score<0).any() or (score>1).any() or not np.isin(pred,[0,1]).all() or np.any((np.abs(score-.5)>1e-6) & (pred!=(score>.5).astype(int))):
            # Step 21 checked full-vector argmax; allow near-tie rounding of the saved positive score.
            raise RuntimeError("Invalid paired prediction/probability")
    statuses=[status[k] for k in paths]
    masks={
        "official_full":np.ones(len(paths),dtype=bool),
        "identifier_overlap":np.asarray([s["identifier_category"] not in ("no_identifier_overlap","unrecognized_identifier") for s in statuses]),
        "no_identifier_overlap":np.asarray([s["identifier_category"]=="no_identifier_overlap" for s in statuses]),
        "strict_no_detected_overlap":np.asarray([s["strict_no_detected_overlap"] for s in statuses]),
        "same_label_identifier_overlap":np.asarray([s["identifier_category"] in ("same_label_identifier","same_and_other_label_identifier") for s in statuses]),
        "other_label_identifier_only":np.asarray([s["identifier_category"]=="other_label_identifier_only" for s in statuses]),
    }
    results={}
    csv_rows=[]
    for subset,mask in masks.items():
        n=int(mask.sum())
        if not n:
            results[subset]={"n":0,"note":"No images; metrics undefined"}
            continue
        yt,pat,pbt,sat,sbt=y[mask],pa[mask],pb[mask],sa[mask],sb[mask]
        a,b=metrics(yt,pat,sat),metrics(yt,pbt,sbt)
        group_names=[statuses[i]["filename_group"] or paths[i] for i in np.flatnonzero(mask)]
        ci=bootstrap_accuracy(yt,pat,pbt,group_names,reps,42)
        counts=np.bincount(yt,minlength=2).tolist()
        delta={k:(b[k]-a[k] if a[k] is not None and b[k] is not None else None)
               for k in a if k!="confusion_matrix"}
        results[subset]={"n":n,"class_counts":counts,"filename_proxy_groups":len(set(group_names)),
                         "baseline":a,"candidate":b,"candidate_minus_baseline":delta,
                         "accuracy_difference_95ci_proxy_group":ci,
                         "note":"Descriptive/exploratory; subset composition differs from full benchmark. Small class counts reduce precision."}
        for k,v in delta.items():
            csv_rows.append([task,subset,n,counts[0],counts[1],k,a[k],b[k],v])
        print(f"{task} | {subset} | n={n} classes={counts} | accuracy DAViT={a['accuracy']:.4f} candidate={b['accuracy']:.4f} | AUC DAViT={a['probability_roc_auc']} candidate={b['probability_roc_auc']}",flush=True)
    write_json(output/f"{task}_sensitivity_metrics.json",results)
    write_csv(output/f"{task}_sensitivity_comparison.csv",
              ["task","subset","n","class_0","class_1","metric","baseline","candidate","candidate_minus_baseline"],csv_rows)
    return results


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--audit-dir",type=Path)
    p.add_argument("--bootstrap",type=int,default=2000)
    args=p.parse_args()
    if args.bootstrap<100:
        p.error("Use at least 100 bootstrap replicates")
    root=args.root.resolve()
    if args.audit_dir:
        audit=args.audit_dir.resolve()
    else:
        candidates=sorted((root/"execution_logs").glob("paired_integrity_audit_*"),reverse=True)
        audit=next((x for x in candidates if (x/"audit_summary.json").is_file()),None)
        if audit is None:
            raise FileNotFoundError("Complete Step 21 first")
    output=root/"execution_logs"/f"group_overlap_sensitivity_{datetime.now():%Y%m%d_%H%M%S_%f}"
    output.mkdir(parents=True)
    print("Step 21 audit:",audit,"\nOutput:",output,flush=True)
    entries=audit_pixels(root,audit/"dataset_hash_manifest.csv",output)
    status,overlap=partition_test(entries,output)
    results={}
    for task in ("detection","type"):
        results[task]=analyze_task(task,audit/f"{task}_paired_predictions.csv",status,output,args.bootstrap)
    write_json(output/"sensitivity_summary.json",{"step21_audit":audit.name,
               "overlap":overlap,"tasks":results,
               "interpretation":"Post-hoc robustness analysis of identical saved predictions, not an independent test set or proof of patient-disjoint evaluation. No model parameters or classification thresholds changed."})
    print("\nSTEP 22 GROUP OVERLAP SENSITIVITY ANALYSIS COMPLETE")
    print("Results:",output)


if __name__=="__main__":
    main()
