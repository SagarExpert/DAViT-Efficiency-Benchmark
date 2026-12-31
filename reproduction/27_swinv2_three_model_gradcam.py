"""Step 27: audited Swin V2 Grad-CAM and three-model matched-case panels.

Uses fixed CPU Swin weights from Step 25, original DAViT maps from Step 17,
and ConvNeXt V2 maps from Step 23. No training or threshold tuning.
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
from PIL import Image
from torchvision import transforms
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

G = importlib.import_module("23_convnextv2_audited_gradcam")
B = importlib.import_module("25_swinv2_evaluation_and_cpu_benchmark")
P = importlib.import_module("21_paired_comparison_and_integrity_audit")
ROOT = Path(__file__).resolve().parents[1]


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def three_panel(path, panels, caption):
    """Preserve existing published-size plots rather than interpolate raw maps."""
    fig, axes = plt.subplots(3, 1, figsize=(10, 12.5))
    for ax, (name, image) in zip(axes, panels):
        ax.imshow(plt.imread(image))
        ax.set_title(name, fontsize=11, fontweight="bold")
        ax.axis("off")
    fig.suptitle(caption, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, .96))
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def prediction_vector(row, baseline=False):
    names = ("prob_class_0", "prob_class_1") if baseline else (
        "probability_class_0", "probability_class_1")
    return np.asarray([float(row[k]) for k in names])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--swin-audit", default="swinv2_test_cpu_audit_20261230_170303_385602")
    parser.add_argument("--davit-gradcam", default="audited_gradcam_20261230_153801_208062")
    parser.add_argument("--convnext-gradcam", default="convnextv2_audited_gradcam_20261230_163754_876267")
    parser.add_argument("--tolerance", type=float, default=.005)
    args = parser.parse_args()
    if not np.isfinite(args.tolerance) or args.tolerance < 0:
        parser.error("Tolerance must be finite and nonnegative")
    root = args.root.resolve()
    logs = root / "execution_logs"
    swin = logs / args.swin_audit
    dcam = logs / args.davit_gradcam
    ccam = logs / args.convnext_gradcam
    prov = G.read_json(swin/"provenance.json")
    davit = logs/prov["baseline_audit_folder"]
    conv = logs/prov["convnext_test_audit_folder"]
    development = logs/prov["swin_development_folder"]
    cdev = logs/prov["convnext_development_folder"]
    cfg, _ = B.config_check(development, cdev)
    if tuple(cfg["feature_shape"]) != (768,8,8) or cfg["input_size"] != 256:
        raise RuntimeError("Unexpected Swin spatial feature configuration")
    drows = G.read_csv(dcam/"gradcam_audit.csv")
    crows = G.read_csv(ccam/"gradcam_audit.csv")
    cs = G.read_json(ccam/"gradcam_summary.json")
    if (cs["candidate_folder"] != conv.name or cs["baseline_gradcam_folder"] != dcam.name
        or len(drows) != 8 or len(crows) != cs["maps"]
        or any(r["consistency"] != "PASS" for r in drows)
        or any(r["status"] != "PASS" for r in crows)):
        raise RuntimeError("Grad-CAM audit provenance or consistency mismatch")
    torch.set_num_threads(int(prov["cpu_threads"]))
    torch.set_num_interop_threads(int(prov["cpu_interop_threads"]))
    print("CPU threads:", torch.get_num_threads(), "interop:", torch.get_num_interop_threads())
    print("Swin test audit:", swin)
    print("DAViT Grad-CAM:", dcam, "\nConvNeXt Grad-CAM:", ccam)
    bpath = development/"frozen_backbone.pt"
    b_hash = G.digest(bpath)
    # Strictly match the Step 25 checkpoint and use its exact CPU wrapper.
    for task in ("detection","type"):
        m = G.read_json(swin/f"{task}_metrics.json")
        if (m["device"] != "cpu" or m["development_folder"] != development.name
            or m["backbone_checkpoint_sha256"] != b_hash
            or m["head_checkpoint_sha256"] != G.digest(development/f"{task}_head_best.pt")):
            raise RuntimeError(f"{task}: fixed-checkpoint verification failed")
    backbone = B.load_backbone(development, "swinv2")
    print("Strict backbone and both head checkpoint hashes: PASS")
    resize = transforms.Compose([transforms.Resize((256,256)),transforms.CenterCrop((256,256))])
    normalize = transforms.Compose([transforms.ToTensor(),
        transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
    output=logs/f"swinv2_three_model_gradcam_{datetime.now():%Y%m%d_%H%M%S_%f}"
    output.mkdir(parents=True)
    rows=[]
    panel_rows=[]
    for task in ("detection","type"):
        dm=G.read_json(davit/f"{task}_metrics.json")
        cm=G.read_json(conv/f"{task}_metrics.json")
        sm=G.read_json(swin/f"{task}_metrics.json")
        names=sm["class_names"]
        if dm["class_names"]!=names or cm["class_names"]!=names:
            raise RuntimeError("Class order mismatch")
        audits=[P.read_predictions(folder,task,i==0)[0] for i,folder in enumerate((davit,conv,swin))]
        if not all(set(a)==set(audits[0]) for a in audits):
            raise RuntimeError("Three-model image IDs differ")
        if not all(all(a[k][0]==audits[0][k][0] for k in a) for a in audits):
            raise RuntimeError("Three-model ground truth differs")
        dp,cp,sp=[G.index_predictions(G.read_csv(folder/f"{task}_predictions.csv"))
                  for folder in (davit,conv,swin)]
        head=B.load_head(development/f"{task}_head_best.pt")
        dcase={}
        ccase={}
        for r in drows:
            if r["task"]!=task:
                continue
            k=G.test_path(r["image_path"])
            p=dp[k]
            if k in dcase or r["actual"]!=names[int(p["true_label"])] or (
                r["audited_prediction"]!=names[int(p["predicted_label"])]
                or abs(float(r["audited_confidence"])-float(p["confidence"]))>1e-7):
                raise RuntimeError("Step 17 case provenance mismatch")
            if not (dcam/r["output_image"]).is_file():
                raise FileNotFoundError(dcam/r["output_image"])
            dcase[k]=r
        if len(dcase)!=4:
            raise RuntimeError("Expected four Step 17 cases per task")
        for r in crows:
            if r["task"]!=task:
                continue
            k=G.test_path(r["test_relative_path"])
            p=cp[k]
            target=names.index(r["explained_class"])
            if (r["actual"]!=names[int(p["true_label"])]
                or r["baseline_prediction"]!=names[int(dp[k]["predicted_label"])]
                or r["candidate_prediction"]!=names[int(p["predicted_label"])]
                or abs(float(r["audited_candidate_target_probability"])-prediction_vector(p)[target])>1e-7):
                raise RuntimeError("Step 23 case provenance mismatch")
            if not (ccam/r["png"]).is_file():
                raise FileNotFoundError(ccam/r["png"])
            dest=ccase.setdefault(k,{})
            if target in dest:
                raise RuntimeError("Duplicate Step 23 target class")
            dest[target]=r
        if not set(dcase).issubset(ccase):
            raise RuntimeError("Step 23 is missing common cases")
        chosen=list(dict.fromkeys([*dcase,*ccase]))
        extra={G.test_path(r["image_path"]) for r in G.select_candidate_cases(list(sp.values()))}
        chosen.extend(sorted(extra-set(chosen)))
        print(f"\n=== {task.upper()} | {len(chosen)} cases (4 common DAViT cases) ===",flush=True)
        for i,k in enumerate(chosen,1):
            actual=int(sp[k]["true_label"])
            predictions=[int(r[k]["predicted_label"]) for r in (dp,cp,sp)]
            pred=predictions[2]
            audit_p=prediction_vector(sp[k])
            path=root/"data"/"chest_xray"/"test"/k
            with Image.open(path) as im:
                image=resize(im.convert("RGB"))
            x=normalize(image).unsqueeze(0)
            with torch.no_grad():
                features=backbone(pixel_values=x).last_hidden_state.detach()
                pp_forward=head(features).softmax(dim=1).cpu().numpy()[0]
            if tuple(features.shape)!=(1,768,8,8) or not torch.isfinite(features).all():
                raise RuntimeError("Unexpected or nonfinite Swin feature map")
            # Always explain Swin's prediction. On the fixed common cases also
            # explain DAViT's target, enabling class-matched comparisons.
            targets=[pred]
            if k in dcase and predictions[0]!=pred:
                targets.append(predictions[0])
            pp,maps=G.gradcam_for_targets(head,features,targets)
            audit_delta=float(np.max(np.abs(pp_forward-audit_p)))
            grad_delta=float(np.max(np.abs(pp-pp_forward)))
            passed=(np.isfinite(pp).all() and np.isfinite(pp_forward).all() and
                   int(pp.argmax())==pred and int(pp_forward.argmax())==pred
                   and audit_delta<=args.tolerance and grad_delta<=args.tolerance)
            status="PASS" if passed else "CHECK"
            files={}
            for target in targets:
                m=maps[target]
                kind="swin_predicted" if target==pred else "matched_davit_target"
                stem=f"{task}_{i:02d}_{kind}"
                png=output/(stem+".png")
                G.save_figure(png,image,G.upsample(m["cam"],256),"Swin V2",
                    names[actual],names[pred],names[target],float(pp[pred]),
                    float(pp[target]),status,m["blank"])
                np.save(output/(stem+"_native_cam.npy"),m["cam"])
                files[target]=png
                rows.append({"task":task,"test_relative_path":k,"matched_step17":k in dcase,
                    "matched_step23":k in ccase,"swin_median_confusion_case":k in extra,
                    "actual":names[actual],"davit_prediction":names[predictions[0]],
                    "convnext_prediction":names[predictions[1]],"swin_prediction":names[pred],
                    "explained_class":names[target],"target_kind":kind,
                    "audited_target_probability":float(audit_p[target]),
                    "recomputed_target_probability":float(pp[target]),
                    "audit_max_probability_delta":audit_delta,"gradient_forward_delta":grad_delta,
                    "status":status,"blank_gradcam":bool(m["blank"]),
                    "native_cam_shape":str(list(m["cam"].shape)),
                    "raw_positive_cam_max":float(m["raw_max"]),"png":png.name})
            if k in dcase:
                target=predictions[0]
                # Common class across all models, including misclassifications.
                if target not in ccase[k]:
                    raise RuntimeError("Missing class-matched ConvNeXt CAM")
                panel=output/f"{task}_{i:02d}_three_model_same_target.png"
                three_panel(panel,[("DAViT",dcam/dcase[k]["output_image"]),
                    ("ConvNeXt V2",ccam/ccase[k][target]["png"]),("Swin V2",files[target])],
                    f"{task.title()} | actual: {names[actual]} | explained class: {names[target]}")
                panel_rows.append({"task":task,"test_relative_path":k,"actual":names[actual],
                    "common_explained_class":names[target],
                    "davit_prediction":names[predictions[0]],"convnext_prediction":names[predictions[1]],
                    "swin_prediction":names[pred],"swin_status":status,
                    "any_blank":bool(str(dcase[k]["blank_cam"]).lower() in ("true","1")
                        or str(ccase[k][target]["blank_gradcam"]).lower() in ("true","1")
                        or maps[target]["blank"]),"panel":panel.name})
            print(f"{Path(k).name} | actual={names[actual]} | DAViT={names[predictions[0]]} "
                  f"ConvNeXt={names[predictions[1]]} Swin={names[pred]} | "
                  f"audit delta={audit_delta:.8f} grad delta={grad_delta:.8f} | {status} | "
                  f"blank maps={sum(bool(m['blank']) for m in maps.values())}",flush=True)
    write_csv(output/"gradcam_audit.csv",rows)
    write_csv(output/"matched_case_panels.csv",panel_rows)
    report={"swin_audit":swin.name,"davit_gradcam":dcam.name,"convnext_gradcam":ccam.name,
        "device":"cpu","target_layer":"final compact-head GELU after residual depthwise refinement",
        "score":"pre-softmax logit","native_resolution":"8x8; bilinear upsampling",
        "selection":"All Step 17 and Step 23 unique cases plus Swin median-confidence confusion-cell cases, deduplicated by task and path.",
        "unique_task_image_cases":len({(r["task"],r["test_relative_path"]) for r in rows}),
        "maps":len(rows),"confidence_checks_passed":sum(r["status"]=="PASS" for r in rows),
        "blank_maps":sum(r["blank_gradcam"] for r in rows),
        "class_matched_three_model_panels":len(panel_rows),
        "panels_with_blank_map":sum(r["any_blank"] for r in panel_rows),
        "limitations":"Class-matched relative attribution, not clinically validated lesion localization. DAViT and candidate target layer resolutions differ. Selected cases are illustrative rather than a representative clinical localization test."}
    (output/"gradcam_summary.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    print("\n=== EXPLAINABILITY SUMMARY ===\n"+json.dumps(report,indent=2))
    print("\nSTEP 27 SWIN V2 GRAD-CAM AND THREE-MODEL PANELS COMPLETE")
    print("Results:",output)
    if report["confidence_checks_passed"]!=report["maps"]:
        print("WARNING: CHECK maps must not be treated as verified.")


if __name__=="__main__":
    main()
