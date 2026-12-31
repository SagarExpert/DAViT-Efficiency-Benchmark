"""Step 23: verified ConvNeXt V2 Grad-CAM on the same cases as Step 17 DAViT.

Uses original test cases chosen before candidate evaluation, plus candidate
confusion-cell representatives selected by median confidence, not visual appeal.
No training or threshold changes. On DirectML, extract frozen backbone features;
perform identical head forward and Grad-CAM differentiation on CPU.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib
import json
from datetime import datetime
from pathlib import Path, PurePosixPath

import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from transformers import AutoConfig, AutoModel
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
TRAIN = importlib.import_module("19_convnextv2_candidate_training")


def read_json(p):
    return json.loads(p.read_text(encoding="utf-8"))


def read_csv(p):
    with p.open(newline="",encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def digest(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for c in iter(lambda:f.read(8*1024*1024),b""):
            h.update(c)
    return h.hexdigest()


def latest(root,prefix,required):
    for p in sorted((root/"execution_logs").glob(prefix+"*"),reverse=True):
        if p.is_dir() and all((p/name).is_file() for name in required):
            return p
    raise FileNotFoundError(f"No complete {prefix} run; required {required}")


def test_path(text):
    text=text.replace("\\","/").strip()
    prefix="data/chest_xray/test/"
    if text.startswith(prefix):
        text=text[len(prefix):]
    p=PurePosixPath(text)
    if p.is_absolute() or ".." in p.parts or len(p.parts)<2 or p.parts[0] not in ("NORMAL","PNEUMONIA"):
        raise RuntimeError(f"Invalid test-relative path: {text}")
    return p.as_posix()


def index_predictions(rows):
    result={}
    for row in rows:
        k=test_path(row["image_path"])
        if k in result:
            raise RuntimeError(f"Duplicate prediction path: {k}")
        result[k]=row
    return result


def select_candidate_cases(rows):
    out=[]
    for actual,pred in ((0,0),(1,1),(0,1),(1,0)):
        pool=[r for r in rows if int(r["true_label"])==actual and int(r["predicted_label"])==pred]
        if pool:
            pool.sort(key=lambda r:(float(r["confidence"]),test_path(r["image_path"])))
            out.append(pool[(len(pool)-1)//2])
    return out


def gradcam_for_targets(head,features,targets):
    """Final GELU activation in the compact head, at its native 8x8 resolution."""
    captured=[]
    def save_activation(module,args,out):
        captured.append(out)
    hook=head.activation.register_forward_hook(save_activation)
    try:
        with torch.enable_grad():
            # The frozen feature map is identical to the one used by inference.
            features=features.detach().requires_grad_(True)
            logits=head(features)
            if len(captured)!=2:
                raise RuntimeError(f"Expected two calls to compact-head GELU, got {len(captured)}")
            activation=captured[-1]
            if activation.ndim!=4 or activation.shape[0]!=1:
                raise RuntimeError(f"Invalid target activation: {tuple(activation.shape)}")
            result={}
            for i,target in enumerate(targets):
                grad,=torch.autograd.grad(logits[0,target],activation,retain_graph=(i<len(targets)-1))
                a=activation.detach().cpu().numpy()[0]
                g=grad.detach().cpu().numpy()[0]
                raw=np.maximum((g.mean(axis=(1,2),keepdims=True)*a).sum(axis=0),0)
                if not np.isfinite(raw).all():
                    raise RuntimeError("Nonfinite Grad-CAM")
                raw_max=float(raw.max())
                blank=raw_max<=0
                cam=raw/raw_max if not blank else np.zeros_like(raw)
                result[target]={"cam":cam,"blank":bool(blank),"raw_max":raw_max}
            probs=logits.detach().softmax(dim=1).cpu().numpy()[0]
        return probs,result
    finally:
        hook.remove()
        captured.clear()


def upsample(cam,size):
    return np.clip(np.asarray(Image.fromarray(cam.astype(np.float32)).resize(
        (size,size),resample=Image.Resampling.BILINEAR)),0,1)


def save_figure(path,image,cam,label,actual,pred,explained,pred_prob,target_prob,status,blank):
    fig,axes=plt.subplots(1,3,figsize=(12,4.5))
    axes[0].imshow(image,cmap="gray")
    axes[0].set_title("Model input")
    axes[1].imshow(cam,cmap="jet",vmin=0,vmax=1)
    axes[1].set_title("Logit Grad-CAM (8 x 8 native)")
    axes[2].imshow(image,cmap="gray")
    axes[2].imshow(cam,cmap="jet",vmin=0,vmax=1,alpha=.4)
    axes[2].set_title("Overlay")
    for ax in axes:
        ax.axis("off")
    fig.suptitle(f"{label} | actual: {actual} | predicted: {pred} ({pred_prob:.4f})\n"
                 f"Explained: {explained} ({target_prob:.4f}) | {status}"+(" | BLANK CAM" if blank else ""),fontsize=11)
    fig.tight_layout()
    fig.savefig(path,dpi=300,bbox_inches="tight")
    plt.close(fig)


def paired_panel(path,baseline_png,candidate_png,same_target_png=None,blank=False):
    source=[baseline_png,candidate_png]
    labels=["Original DAViT — predicted-class explanation","ConvNeXt V2 — predicted-class explanation"]
    if same_target_png is not None:
        source.append(same_target_png)
        labels.append("ConvNeXt V2 — same target class as DAViT")
    fig,axes=plt.subplots(len(source),1,figsize=(11,4.4*len(source)))
    for ax,p,label in zip(axes,source,labels):
        ax.imshow(plt.imread(p))
        ax.set_title(label,fontsize=12)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path,dpi=200,bbox_inches="tight")
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--candidate-dir",type=Path)
    parser.add_argument("--gradcam-dir",type=Path)
    parser.add_argument("--adapter",type=int,default=0)
    parser.add_argument("--tolerance",type=float,default=.005)
    args=parser.parse_args()
    if args.tolerance<0:
        parser.error("Tolerance must be nonnegative")
    root=args.root.resolve()
    candidate=(args.candidate_dir or latest(root,"convnextv2_test_audit_",["provenance.json","comparison_summary.json","detection_predictions.csv","type_predictions.csv"])).resolve()
    baseline_cam=(args.gradcam_dir or latest(root,"audited_gradcam_",["gradcam_audit.csv"])).resolve()
    provenance=read_json(candidate/"provenance.json")
    baseline=root/"execution_logs"/provenance["baseline_audit_folder"]
    development=root/"execution_logs"/provenance["development_folder"]
    cfg=read_json(development/"experiment_config.json")
    if cfg["input_size"]!=256 or cfg["model_id"]!=TRAIN.MODEL_ID or cfg["revision"]!=TRAIN.REVISION:
        raise RuntimeError("Candidate model/transform provenance mismatch")
    import torch_directml
    adapter=torch_directml.device_name(args.adapter).strip("\x00")
    device=torch_directml.device(args.adapter)
    if adapter!=provenance["adapter"] or str(device)!=provenance["device"]:
        raise RuntimeError("Select same DirectML adapter as Step 20")
    print("DirectML adapter:",adapter,"\nCandidate:",candidate,"\nDAViT Grad-CAM:",baseline_cam)
    backbone_path=development/"frozen_backbone.pt"
    b_hash=digest(backbone_path)
    backbone=AutoModel.from_config(AutoConfig.from_pretrained(development/"backbone_config",local_files_only=True))
    backbone.load_state_dict(torch.load(backbone_path,map_location="cpu",weights_only=True),strict=True)
    backbone.requires_grad_(False).eval().to(device)
    base_cases=read_csv(baseline_cam/"gradcam_audit.csv")
    if len(base_cases)!=8 or any(r["consistency"]!="PASS" for r in base_cases):
        raise RuntimeError("Expected all eight verified Step 17 cases")
    output=root/"execution_logs"/f"convnextv2_audited_gradcam_{datetime.now():%Y%m%d_%H%M%S_%f}"
    output.mkdir(parents=True)
    resize=transforms.Compose([transforms.Resize((256,256)),transforms.CenterCrop((256,256))])
    normalize=transforms.Compose([transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
    summaries=[]
    target_counts={"candidate_predicted":0,"matched_davit_target":0}
    for task in ("detection","type"):
        meta=read_json(candidate/f"{task}_metrics.json")
        bmeta=read_json(baseline/f"{task}_metrics.json")
        names=meta["class_names"]
        if names!=bmeta["class_names"]:
            raise RuntimeError("Class order differs")
        head_path=development/f"{task}_head_best.pt"
        if b_hash!=meta["backbone_checkpoint_sha256"] or digest(head_path)!=meta["head_checkpoint_sha256"]:
            raise RuntimeError("Candidate checkpoint hash mismatch")
        head=TRAIN.CompactHead(int(cfg["feature_shape"][0]))
        state=torch.load(head_path,map_location="cpu",weights_only=True)
        head.load_state_dict(state,strict=True)
        head.eval()
        head_gpu=TRAIN.CompactHead(int(cfg["feature_shape"][0]))
        head_gpu.load_state_dict(state,strict=True)
        head_gpu.eval().to(device)
        cp=index_predictions(read_csv(candidate/f"{task}_predictions.csv"))
        bp=index_predictions(read_csv(baseline/f"{task}_predictions.csv"))
        if set(cp)!=set(bp) or len(cp)!=meta["n"]:
            raise RuntimeError("Baseline and candidate image IDs differ")
        chosen={}
        for row in base_cases:
            if row["task"]!=task:
                continue
            key=test_path(row["image_path"])
            ref=bp[key]
            if row["actual"]!=names[int(ref["true_label"])] or row["audited_prediction"]!=names[int(ref["predicted_label"])] or abs(float(row["audited_confidence"])-float(ref["confidence"]))>1e-7:
                raise RuntimeError("Step 17 case does not match Step 16")
            baseline_png=baseline_cam/row["output_image"]
            if not baseline_png.is_file():
                raise FileNotFoundError(baseline_png)
            chosen[key]={"paired":True,"candidate_cell":False,"baseline_png":baseline_png}
        if len(chosen)!=4:
            raise RuntimeError("Expected four Step 17 cases per task")
        for row in select_candidate_cases(list(cp.values())):
            key=test_path(row["image_path"])
            chosen.setdefault(key,{"paired":False,"candidate_cell":False,"baseline_png":None})["candidate_cell"]=True
        print(f"\n=== {task.upper()} | strict checkpoint/hash PASS | {len(chosen)} unique cases ===")
        for i,(key,selection) in enumerate(chosen.items(),1):
            cr,br=cp[key],bp[key]
            actual=int(cr["true_label"])
            pred=int(cr["predicted_label"])
            base_pred=int(br["predicted_label"])
            if actual!=int(br["true_label"]):
                raise RuntimeError("Ground truth mismatch")
            audit_p=np.asarray([float(cr["probability_class_0"]),float(cr["probability_class_1"])])
            path=root/"data"/"chest_xray"/"test"/key
            with Image.open(path) as im:
                image=resize(im.convert("RGB"))
            x=normalize(image).unsqueeze(0).to(device)
            with torch.no_grad():
                features_gpu=backbone(pixel_values=x).last_hidden_state
                pp_gpu=head_gpu(features_gpu).softmax(dim=1).detach().cpu().numpy()[0]
                features=features_gpu.detach().cpu()
            targets=[pred]
            if selection["paired"] and base_pred!=pred:
                targets.append(base_pred)
            pp_cpu,maps=gradcam_for_targets(head,features,targets)
            audit_delta=float(np.max(np.abs(pp_gpu-audit_p)))
            cpu_delta=float(np.max(np.abs(pp_cpu-pp_gpu)))
            consistent=(int(pp_gpu.argmax())==pred and int(pp_cpu.argmax())==pred
                        and audit_delta<=args.tolerance and cpu_delta<=args.tolerance)
            status="PASS" if consistent else "CHECK"
            stem=f"{task}_{i:02d}"
            generated=[]
            for ti,target in enumerate(targets):
                kind="candidate_predicted" if ti==0 else "matched_davit_target"
                target_counts[kind]+=1
                entry=maps[target]
                cam=upsample(entry["cam"],256)
                png=output/f"{stem}_{kind}.png"
                save_figure(png,image,cam,"ConvNeXt V2",names[actual],names[pred],names[target],
                            float(pp_cpu[pred]),float(pp_cpu[target]),status,entry["blank"])
                np.save(output/f"{stem}_{kind}_native_cam.npy",entry["cam"])
                generated.append(png)
                summaries.append({"task":task,"test_relative_path":key,
                    "matched_step17_case":selection["paired"],"candidate_confusion_cell_case":selection["candidate_cell"],
                    "actual":names[actual],"baseline_prediction":names[base_pred],"candidate_prediction":names[pred],
                    "explained_class":names[target],"target_kind":kind,
                    "audited_candidate_target_probability":float(audit_p[target]),"cpu_target_probability":float(pp_cpu[target]),
                    "max_probability_delta_vs_step20":audit_delta,"max_cpu_vs_device_probability_delta":cpu_delta,
                    "status":status,"blank_gradcam":entry["blank"],"native_cam_shape":list(entry["cam"].shape),
                    "raw_positive_cam_max":entry["raw_max"],"png":png.name})
            if selection["paired"]:
                paired_panel(output/f"{stem}_paired_davit_convnext.png",selection["baseline_png"],generated[0],generated[1] if len(generated)>1 else None)
            print(f"{path.name} | actual={names[actual]} | DAViT={names[base_pred]} | ConvNeXt={names[pred]} | audit delta={audit_delta:.8f} CPU delta={cpu_delta:.8f} | {status} | blank maps={sum(m['blank'] for m in maps.values())}",flush=True)
        del head_gpu
    with (output/"gradcam_audit.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    report={"candidate_folder":candidate.name,"baseline_gradcam_folder":baseline_cam.name,
            "target_layer":"final compact-head GELU after residual depthwise spatial refinement",
            "score":"pre-softmax logit","native_resolution":"8x8; bilinear upscale for visualization",
            "selection":"same 8 Step 17 images plus candidate confusion-cell median-confidence representatives; matching target class also shown when models disagree",
            "maps":len(summaries),"confidence_checks_passed":sum(r["status"]=="PASS" for r in summaries),
            "blank_maps":sum(r["blank_gradcam"] for r in summaries),"target_counts":target_counts,
            "note":"Grad-CAM indicates relative attribution, not validated lesion segmentation or clinical localization. Different target-layer spatial resolutions limit visual comparison; blank or CHECK maps must be disclosed."}
    (output/"gradcam_summary.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print("\n=== EXPLAINABILITY SUMMARY ===\n"+json.dumps(report,indent=2))
    print("\nSTEP 23 AUDITED GRAD-CAM COMPLETE")
    print("Results:",output)


if __name__=="__main__":
    main()
