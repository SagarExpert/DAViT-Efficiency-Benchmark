"""Step 29: fixed-checkpoint three-class evaluation and binary-head comparison.

Primary comparison: three-class argmax of direct head vs factorized
probabilities from detection and subtype heads. A hard-gated cascade is also
reported separately. No test-based fitting, selection or threshold adjustment.
"""
from __future__ import annotations

import argparse
import csv
import gc
import importlib
import json
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, f1_score, roc_curve
from transformers import AutoConfig, AutoImageProcessor, AutoModel
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TRAIN=importlib.import_module("19_convnextv2_candidate_training")
EVAL=importlib.import_module("20_convnextv2_standardized_evaluation")
P=importlib.import_module("21_paired_comparison_and_integrity_audit")
B=importlib.import_module("25_swinv2_evaluation_and_cpu_benchmark")
S=importlib.import_module("26_three_model_paired_statistics")
M=importlib.import_module("28_three_class_development_training")
ROOT=Path(__file__).resolve().parents[1]
NAMES=["NORMAL","BACTERIAL","VIRAL"]
MODELS=("davit","convnextv2","swinv2")


def json_file(path,data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf-8")


def binary_probs(p,n):
    p=np.asarray(p,dtype=np.float64)
    if p.shape!=(n,2) or not np.isfinite(p).all() or np.any(p<0) or np.any(p>1) or not np.allclose(p.sum(axis=1),1,atol=1e-5):
        raise RuntimeError("Invalid original binary probabilities")
    return p


def factorize(det,sub):
    """P(N), P(P)*P(B|P), P(P)*P(V|P); subtype model run on all images."""
    det=binary_probs(det,len(det))
    sub=binary_probs(sub,len(det))
    p=np.column_stack((det[:,0],det[:,1]*sub[:,0],det[:,1]*sub[:,1]))
    # Remove floating-point accumulation error, not a fitted calibration.
    return p/p.sum(axis=1,keepdims=True)


def hard_cascade(det,sub):
    return np.where(det.argmax(axis=1)==0,0,1+sub.argmax(axis=1))


def hard_metrics(y,pred):
    cm=confusion_matrix(y,pred,labels=[0,1,2])
    return {"n":len(y),"accuracy":float(np.mean(y==pred)),
            "macro_f1":float(f1_score(y,pred,average="macro",labels=[0,1,2],zero_division=0)),
            "per_class_recall":(np.diag(cm)/cm.sum(axis=1)).tolist(),
            "confusion_matrix":cm.tolist()}


def audited_parity(model,folder,keys,y,det,sub,tolerance):
    """Require all archived binary labels and predictions to agree."""
    details={}
    for task,probs in (("detection",det),("type",sub)):
        old,meta=P.read_predictions(folder,task,model=="davit")
        mask=np.ones(len(y),dtype=bool) if task=="detection" else y!=0
        expected={k for k,keep in zip(keys,mask) if keep}
        if set(old)!=expected:
            raise RuntimeError(f"{model}/{task}: archived image set differs")
        actual=(y!=0).astype(int) if task=="detection" else y-1
        indices=np.flatnonzero(mask)
        reference=np.asarray([old[keys[i]] for i in indices])
        if not np.array_equal(reference[:,0],actual[mask]):
            raise RuntimeError(f"{model}/{task}: archived ground truth differs")
        delta=np.abs(probs[mask,1]-reference[:,2])
        mismatch=int(np.sum(probs[mask].argmax(axis=1)!=reference[:,1]))
        info={"n":len(indices),"max_positive_probability_delta":float(delta.max()),
              "prediction_mismatches":mismatch,"tolerance":tolerance}
        details[task]=info
        print(f"{model} {task}: {len(indices)} matched images | max delta={delta.max():.8f} "
              f"| prediction changes={mismatch}",flush=True)
        if mismatch or delta.max()>tolerance:
            raise RuntimeError(f"{model}/{task}: binary audit parity failed; do not compare")
    return details


def candidate_run(name,run,development,audit,records,device):
    report=M.read_json(development/f"{name}_development_metrics.json")
    if (report["source_development_folder"]!=run.name or report["class_names"]!=NAMES
        or report["selection_metric"]!="development macro F1"
        or report["official_test_accessed"] is not False):
        raise RuntimeError(f"{name}: three-class selection provenance mismatch")
    bp=run/"frozen_backbone.pt"
    bh=P.sha256(bp)
    if bh!=report["backbone_checkpoint_sha256"]:
        raise RuntimeError(f"{name}: backbone hash differs from Step 28")
    heads=[]
    checkpoints={"backbone":bh}
    for task in ("detection","type"):
        meta=M.read_json(audit/f"{task}_metrics.json")
        hp=run/f"{task}_head_best.pt"
        hh=P.sha256(hp)
        if (meta["backbone_checkpoint_sha256"]!=bh or meta["head_checkpoint_sha256"]!=hh
            or meta["device"]!=str(device) or meta["input_size"]!=256):
            raise RuntimeError(f"{name}/{task}: prior binary model provenance mismatch")
        heads.append(B.load_head(hp).to(device))
        checkpoints[task]=hh
    hp=development/report["head_checkpoint"]
    hh=P.sha256(hp)
    if hh!=report["head_checkpoint_sha256"]:
        raise RuntimeError(f"{name}: new head hash differs from Step 28")
    head=M.ThreeClassHead(768)
    head.load_state_dict(torch.load(hp,map_location="cpu",weights_only=True),strict=True)
    head.eval().to(device)
    checkpoints["three_class"]=hh
    backbone=B.load_backbone(run,name).to(device)
    model_params=int(sum(p.numel() for p in backbone.parameters())+sum(p.numel() for p in head.parameters()))
    loader=DataLoader(TRAIN.Images(records),batch_size=8,shuffle=False,num_workers=0)
    det,sub,logits=[],[],[]
    with torch.no_grad():
        for i,x in enumerate(loader,1):
            f=backbone(pixel_values=x.to(device)).last_hidden_state
            if tuple(f.shape[1:])!=(768,8,8):
                raise RuntimeError("Unexpected spatial feature layout")
            det.append(heads[0](f).softmax(dim=1).detach().cpu().numpy())
            sub.append(heads[1](f).softmax(dim=1).detach().cpu().numpy())
            logits.append(head(f).detach().cpu().numpy())
            if i%10==0 or i==len(loader):
                print(f"{name}: {min(i*8,len(records))}/{len(records)}",flush=True)
    outputs=[np.concatenate(x) for x in (det,sub,logits)]
    del backbone,heads,head,loader,f
    gc.collect()
    return outputs[0],outputs[1],outputs[2],{"device":str(device),"parameters_direct_head_model":model_params,
                     "checkpoint_sha256":checkpoints,"selected_epoch":report["best_epoch"]}


def davit_run(root,audit,records,device):
    sys.path.insert(0,str(root/"davit"))
    from model_davit import Model
    model_id="facebook/dinov2-large"
    config=AutoConfig.from_pretrained(model_id,local_files_only=True)
    processor=AutoImageProcessor.from_pretrained(model_id,local_files_only=True)
    if (not np.allclose(processor.image_mean,[.485,.456,.406],rtol=0,atol=1e-8)
        or not np.allclose(processor.image_std,[.229,.224,.225],rtol=0,atol=1e-8)):
        raise RuntimeError("Original DAViT preprocessing differs")
    loader=DataLoader(TRAIN.Images(records),batch_size=8,shuffle=False,num_workers=0)
    outputs=[]
    hashes={}
    for task in ("detection","type"):
        meta=M.read_json(audit/f"{task}_metrics.json")
        cp=root/"davit"/"saved_models"/"checkpoint-best-f1"/meta["checkpoint"]
        h=P.sha256(cp)
        if h!=meta["checkpoint_sha256"] or meta["device"]!=str(device) or meta["input_size"]!=256:
            raise RuntimeError(f"DAViT/{task}: checkpoint/device/input provenance mismatch")
        hashes[task]=h
        model=Model(vit=AutoModel.from_config(config),processor=processor,
                    args=SimpleNamespace(classify_pneumonia_type=task=="type"),num_labels=2)
        state=torch.load(cp,map_location="cpu",weights_only=True)
        if "state_dict" in state:
            state=state["state_dict"]
        model.load_state_dict(state,strict=True)
        del state
        gc.collect()
        model.eval().to(device)
        chunks=[]
        with torch.no_grad():
            for i,x in enumerate(loader,1):
                # Model.forward already returns softmax probabilities.
                chunks.append(model(pixel_values=x.to(device)).detach().cpu().numpy())
                if i%10==0 or i==len(loader):
                    print(f"DAViT {task}: {min(i*8,len(records))}/{len(records)}",flush=True)
        outputs.append(np.concatenate(chunks))
        del model
        gc.collect()
    return outputs[0],outputs[1],{"device":str(device),"checkpoint_sha256":hashes,
                     "note":"Two separate published binary checkpoints, no direct three-class DAViT training."}


def save_predictions(path,keys,y,det,sub,probs,logits=None):
    pred=probs.argmax(axis=1)
    with path.open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f)
        header=["test_relative_path","true_label","predicted_label","probability_class_0",
            "probability_class_1","probability_class_2","confidence","detection_prob_normal",
            "detection_prob_pneumonia","subtype_prob_bacterial","subtype_prob_viral","hard_cascade_prediction"]
        if logits is not None:
            header+=["logit_0","logit_1","logit_2"]
        w.writerow(header)
        hard=hard_cascade(det,sub)
        for i,k in enumerate(keys):
            row=[k,int(y[i]),int(pred[i]),*map(float,probs[i]),float(probs[i].max()),
                 *map(float,det[i]),*map(float,sub[i]),int(hard[i])]
            if logits is not None:
                row+=list(map(float,logits[i]))
            w.writerow(row)


def plots(output,y,schemes):
    titles={"davit_factorized":"DAViT factorized","convnextv2_factorized":"ConvNeXt V2 factorized",
            "swinv2_factorized":"Swin V2 factorized","convnextv2_direct":"ConvNeXt V2 direct",
            "swinv2_direct":"Swin V2 direct"}
    labels=["Normal","Bacterial","Viral"]
    colors=["#386cb0","#e6550d","#238b45","#aa4499","#ddaa33"]
    fig,axs=plt.subplots(1,3,figsize=(13,4.2))
    for j,ax in enumerate(axs):
        for color,(name,p) in zip(colors,schemes.items()):
            fpr,tpr,_=roc_curve(y==j,p[:,j])
            auc=M.metrics(y,p)["per_class"][NAMES[j]]["roc_auc_ovr"]
            ax.plot(fpr,tpr,color=color,lw=1.6,label=f"{titles[name]} ({auc:.3f})")
        ax.plot([0,1],[0,1],"--",color="gray",lw=1)
        ax.set(xlabel="False-positive rate",ylabel="True-positive rate",xlim=(0,1),ylim=(0,1.02),title=labels[j])
        ax.grid(alpha=.15)
        ax.legend(fontsize=6,loc="lower right")
    fig.tight_layout()
    fig.savefig(output/"three_class_ovr_roc.png",dpi=300)
    fig.savefig(output/"three_class_ovr_roc.pdf")
    plt.close(fig)
    fig,axs=plt.subplots(2,3,figsize=(11,7))
    cms={k:confusion_matrix(y,p.argmax(1),labels=[0,1,2]) for k,p in schemes.items()}
    vmax=max(c.max() for c in cms.values())
    for ax,(name,cm) in zip(axs.flat,cms.items()):
        ax.imshow(cm,cmap="Blues",vmin=0,vmax=vmax)
        for i in range(3):
            for j in range(3):
                ax.text(j,i,str(cm[i,j]),ha="center",va="center",fontsize=12,
                        color="white" if cm[i,j]>vmax/2 else "black")
        ax.set(title=titles[name],xticks=range(3),yticks=range(3),xticklabels=labels,
               yticklabels=labels,xlabel="Predicted",ylabel="Actual")
        ax.tick_params(axis="x",labelrotation=20)
    axs.flat[-1].axis("off")
    fig.tight_layout()
    fig.savefig(output/"three_class_confusion_matrices.png",dpi=300)
    fig.savefig(output/"three_class_confusion_matrices.pdf")
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--development",default="three_class_development_20261230_173014_783392")
    parser.add_argument("--swin-audit",default="swinv2_test_cpu_audit_20261230_170303_385602")
    parser.add_argument("--overlap",default="group_overlap_sensitivity_20261230_162841_322764")
    parser.add_argument("--adapter",type=int,default=0)
    args=parser.parse_args()
    root=args.root.resolve()
    logs=root/"execution_logs"
    development=logs/args.development
    cfg=M.read_json(development/"experiment_config.json")
    if cfg["test_accessed"] is not False or cfg["class_names"]!=NAMES or cfg["input_size"]!=256:
        raise RuntimeError("Step 28 configuration mismatch")
    manifest_hash=P.sha256(development/"split_manifest.csv")
    if manifest_hash!=cfg["split_manifest_sha256"]:
        raise RuntimeError("Step 28 manifest hash mismatch")
    runs={name:logs/cfg[("convnext" if name=="convnextv2" else "swin")+"_development_folder"] for name in ("convnextv2","swinv2")}
    B.config_check(runs["swinv2"],runs["convnextv2"])
    for name,run in runs.items():
        if P.sha256(run/"split_manifest.csv")!=manifest_hash:
            raise RuntimeError(f"{name}: training manifest mismatch")
    swin_audit=logs/args.swin_audit
    provenance=M.read_json(swin_audit/"provenance.json")
    if provenance["swin_development_folder"]!=runs["swinv2"].name or provenance["convnext_development_folder"]!=runs["convnextv2"].name:
        raise RuntimeError("Prior candidate runs mismatch")
    audits={"davit":logs/provenance["baseline_audit_folder"],
            "convnextv2":logs/provenance["convnext_test_audit_folder"],"swinv2":swin_audit}
    import torch_directml
    device=torch_directml.device(args.adapter)
    adapter=torch_directml.device_name(args.adapter).strip("\x00")
    cprov=M.read_json(audits["convnextv2"]/"provenance.json")
    if adapter!=cprov["adapter"].strip("\x00") or str(device)!=cprov["device"]:
        raise RuntimeError("Select original Step 20 DirectML adapter")
    cpu=torch.device("cpu")
    torch.set_num_threads(int(provenance["cpu_threads"]))
    torch.set_num_interop_threads(int(provenance["cpu_interop_threads"]))
    print("DirectML adapter:",adapter,"| CPU threads:",torch.get_num_threads())
    records=EVAL.records_for_test(root)
    y=np.asarray([r[1] for r in records],dtype=int)
    keys=[r[0].relative_to(root/"data"/"chest_xray"/"test").as_posix() for r in records]
    status=S.load_status(logs/args.overlap/"test_overlap_status.csv")
    if set(keys)!=set(status) or any(status[k]["label"]!=NAMES[v] for k,v in zip(keys,y)):
        raise RuntimeError("Step 22 overlap status disagrees with test set")
    strict=np.array([status[k]["strict_no_detected_overlap"] for k in keys])
    output=logs/f"three_class_test_audit_{datetime.now():%Y%m%d_%H%M%S_%f}"
    output.mkdir(parents=True)
    print("Outputs:",output,flush=True)
    result={}
    hard={}
    schemes={}
    checks={}
    metadata={}
    for name in MODELS:
        print(f"\n=== {name.upper()} | fixed checkpoints ===",flush=True)
        if name=="davit":
            det,sub,meta=davit_run(root,audits[name],records,device)
            logits=None
        else:
            det,sub,logits,meta=candidate_run(name,runs[name],development,audits[name],
                                               records,device if name=="convnextv2" else cpu)
        det=binary_probs(det,len(y))
        sub=binary_probs(sub,len(y))
        checks[name]=audited_parity(name,audits[name],keys,y,det,sub,.005)
        print("Original binary prediction parity: PASS",flush=True)
        metadata[name]=meta
        factor=factorize(det,sub)
        k=name+"_factorized"
        schemes[k]=factor
        result[k]=M.metrics(y,factor)
        result[k]["device"]=meta["device"]
        hard[name]=hard_metrics(y,hard_cascade(det,sub))
        save_predictions(output/f"{k}_predictions.csv",keys,y,det,sub,factor)
        if logits is not None:
            direct=M.probabilities(logits)
            k=name+"_direct"
            schemes[k]=direct
            result[k]=M.metrics(y,direct)
            result[k]["device"]=meta["device"]
            result[k]["parameters"]=meta["parameters_direct_head_model"]
            save_predictions(output/f"{k}_predictions.csv",keys,y,det,sub,direct,logits)
        for k in result:
            if k.startswith(name+"_"):
                print(k+"\n"+json.dumps(result[k],indent=2),flush=True)
        print("Hard cascade:",json.dumps(hard[name]),flush=True)
    sensitivity={k:M.metrics(y[strict],p[strict]) for k,p in schemes.items()}
    plots(output,y,schemes)
    json_file(output/"three_class_test_summary.json",{"class_names":NAMES,
        "development_folder":development.name,"fixed_model_metadata":metadata,
        "binary_parity":checks,"argmax_schemes":result,"hard_cascades":hard,
        "strict_no_detected_overlap":sensitivity,
        "notes":["Factorized joint probabilities are a constructed hierarchical reference, not a published DAViT three-class model.",
                 "Hard gate and joint-probability argmax are distinct; hard-gate accuracy and macro-F1 are reported separately.",
                 "Subtype network evaluated on all images only to assemble joint probability; no normal-image subtype ground truth.",
                 "Binary scores previously observed; three-class evaluation is exploratory, not independent confirmation.",
                 "No model selection, threshold fitting or calibration on test. Devices match original binary evaluations.",
                 "No verified patient identities; strict subset is post-hoc."]})
    rows=[]
    for k,r in result.items():
        rows.append([k,r["n"],r["accuracy"],r["macro_f1"],r["macro_roc_auc_ovr"],
                     r["ece_top_label"],r["multiclass_brier_sum"],r["negative_log_likelihood"]])
    P.write_csv(output/"three_class_comparison.csv",
        ["scheme","n","accuracy","macro_f1","macro_auc_ovr","ece","multiclass_brier_sum","nll"],rows)
    print("\n=== THREE-CLASS COMPARISON | JOINT-PROBABILITY ARGMAX ===")
    for k,r in result.items():
        print(f"{k}: acc={r['accuracy']:.4f} macro-F1={r['macro_f1']:.4f} "
              f"macro-AUC={r['macro_roc_auc_ovr']:.4f} ECE={r['ece_top_label']:.4f} "
              f"| strict subset acc={sensitivity[k]['accuracy']:.4f}")
    print("\n=== HARD-GATED CASCADES ===")
    for k,r in hard.items():
        print(f"{k}: acc={r['accuracy']:.4f} macro-F1={r['macro_f1']:.4f}")
    print("\nSTEP 29 THREE-CLASS STANDARDIZED EVALUATION COMPLETE")
    print("Results:",output)


if __name__=="__main__":
    main()
