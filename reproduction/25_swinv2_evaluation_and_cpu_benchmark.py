"""Step 25: fixed Swin V2 test evaluation and three-model matched CPU benchmark.

Reuses Step 20 classification evaluation and Step 18 latency measurement.
Swin DirectML failed CPU/device feature parity in Step 24, so the Swin
classification test and ALL latency measurements here use CPU only.
Existing GPU results remain separate. No retraining or test threshold tuning.
"""
from __future__ import annotations

import argparse
import csv
import gc
import importlib
import json
import platform
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import AutoConfig, AutoImageProcessor, AutoModel

ROOT=Path(__file__).resolve().parents[1]
TRAIN=importlib.import_module("19_convnextv2_candidate_training")
SWIN=importlib.import_module("24_swinv2_candidate_training")
EVAL=importlib.import_module("20_convnextv2_standardized_evaluation")
BENCH=importlib.import_module("18_baseline_efficiency_benchmark")
PAIRED=importlib.import_module("21_paired_comparison_and_integrity_audit")
TASKS=("detection","type")


def read_json(p):
    return json.loads(p.read_text(encoding="utf-8"))


def save_json(p,data):
    p.write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf-8")


def latest(root,prefix,files):
    return EVAL.latest(root,prefix,files)


def load_head(path,channels=768):
    head=TRAIN.CompactHead(channels)
    head.load_state_dict(torch.load(path,map_location="cpu",weights_only=True),strict=True)
    return head.eval()


def load_backbone(run,architecture):
    model=AutoModel.from_config(AutoConfig.from_pretrained(run/"backbone_config",local_files_only=True))
    if architecture=="swinv2":
        model=SWIN.SwinSpatialBackbone(model)
    model.load_state_dict(torch.load(run/"frozen_backbone.pt",map_location="cpu",weights_only=True),strict=True)
    return model.requires_grad_(False).eval()


def config_check(swin_run,conv_run):
    a=read_json(swin_run/"experiment_config.json")
    b=read_json(conv_run/"experiment_config.json")
    if a["model_id"]!=SWIN.MODEL_ID or a["revision"]!=SWIN.REVISION:
        raise RuntimeError("Unexpected Swin checkpoint configuration")
    if b["model_id"]!=TRAIN.MODEL_ID or b["revision"]!=TRAIN.REVISION:
        raise RuntimeError("Unexpected ConvNeXt checkpoint configuration")
    for k in ("input_size","seed","epochs","patience","head_batch","learning_rate","augmentation","feature_shape","cpu_threads"):
        if a[k]!=b[k]:
            raise RuntimeError(f"Training protocol mismatch: {k}")
    if a["test_accessed"] is not False or b["test_accessed"] is not False or a["device"]!="cpu":
        raise RuntimeError("Unexpected development provenance or Swin feature device")
    x=EVAL.digest(swin_run/"split_manifest.csv")
    if x!=a["split_manifest_sha256"] or x!=EVAL.digest(conv_run/"split_manifest.csv"):
        raise RuntimeError("The two candidate split manifests differ")
    if a["reference_development_folder"]!=conv_run.name:
        raise RuntimeError("Swin run references a different ConvNeXt experiment")
    return a,b


def cpu_inputs(root,eff):
    records=[]
    for rel in eff["validation_images"]:
        p=root/"data"/"chest_xray"/"val"/rel.replace("\\","/")
        if not p.is_file():
            raise FileNotFoundError(p)
        records.append((p,0,None))
    if len(records)!=8:
        raise RuntimeError("Expected exactly the Step 18 fixed eight images")
    ds=TRAIN.Images(records)
    return torch.stack([ds[i] for i in range(len(ds))]).contiguous()


def swin_macs(model,x,config):
    # Runtime Conv2d/Linear hooks plus local-window QK and AV MACs.
    base=EVAL.conv_linear_macs(model,x)
    patch=int(config.patch_size)
    window=int(config.window_size)
    size=int(config.image_size)
    if size!=256 or patch!=4 or window!=8:
        raise RuntimeError("Unexpected Swin configuration for analytic attention MACs")
    stages=[]
    attention=0
    for i,depth in enumerate(config.depths):
        side=size//patch//(2**i)
        width=int(config.embed_dim)*(2**i)
        w=min(window,side)
        if side%w:
            raise RuntimeError("Padded windows require revised MAC accounting")
        n=w*w
        windows=(side//w)**2
        macs=2*windows*n*n*width*int(depth)
        attention+=macs
        stages.append({"stage":i+1,"spatial_side":side,"width":width,"windows":windows,
                       "tokens_per_window":n,"blocks":int(depth),"attention_macs":macs})
    base["mac_breakdown"]["attention_matmuls"]=attention
    total=sum(base["mac_breakdown"].values())
    base.update({"estimated_macs":total,"estimated_gmacs":total/1e9,
                 "approx_gflops_two_ops_per_mac":2*total/1e9,"attention_stages":stages,
                 "scope":"Conv2d + Linear hooks + analytic local-window QK/AV; excludes normalization, softmax, shifts, bias additions, activations, pooling and other ops"})
    return base


def measure_cpu(label,model,x,reference_eff,output,checkpoint_paths,compute):
    model.eval()
    warmup=int(reference_eff["warmup_iterations"])
    latency=[]
    samples=[]
    for b in (1,8):
        reps=next(v["repetitions"] for v in reference_eff["latency"] if v["batch_size"]==b)
        print(f"{label}: CPU batch={b}, warmup={warmup}, reps={reps}",flush=True)
        summary,raw=BENCH.measure_latency(model,x,b,warmup,reps)
        latency.append(summary)
        samples.extend((label,b,i+1,ms) for i,ms in enumerate(raw))
        print(json.dumps(summary,indent=2),flush=True)
    res={"model":label,"device":"cpu","cpu_threads":torch.get_num_threads(),
         "cpu_interop_threads":torch.get_num_interop_threads(),"dtype":"torch.float32",
         "input_size":256,"validation_images":reference_eff["validation_images"],
         "warmup_iterations":warmup,"timing_scope":reference_eff["timing_scope"],
         "parameters":sum(p.numel() for p in model.parameters()),
         "state_size_mib":sum(v.numel()*v.element_size() for v in model.state_dict().values())/2**20,
         "checkpoint_file_mib":sum(p.stat().st_size for p in checkpoint_paths)/2**20,
         "checkpoint_sha256":{p.name:EVAL.digest(p) for p in checkpoint_paths},
         "latency":latency,"compute":compute}
    save_json(output/f"{label}_cpu_efficiency.json",res)
    return res,samples


def load_davit(root,baseline):
    sys.path.insert(0,str(root/"davit"))
    from model_davit import Model
    meta=read_json(baseline/"detection_metrics.json")
    path=root/"davit"/"saved_models"/"checkpoint-best-f1"/meta["checkpoint"]
    if EVAL.digest(path)!=meta["checkpoint_sha256"]:
        raise RuntimeError("Official DAViT checkpoint differs from Step 16")
    model_id="facebook/dinov2-large"
    config=AutoConfig.from_pretrained(model_id,local_files_only=True)
    processor=AutoImageProcessor.from_pretrained(model_id,local_files_only=True)
    model=Model(vit=AutoModel.from_config(config),processor=processor,
                args=SimpleNamespace(classify_pneumonia_type=False),num_labels=2)
    state=torch.load(path,map_location="cpu",weights_only=True)
    if "state_dict" in state:
        state=state["state_dict"]
    model.load_state_dict(state,strict=True)
    return model.eval(),path


def verify_and_run_test(root,swin_run,baseline,conv_audit,output):
    cfg=read_json(swin_run/"experiment_config.json")
    dev=read_json(swin_run/"development_summary.json")
    backbone=load_backbone(swin_run,"swinv2")
    path=swin_run/"frozen_backbone.pt"
    b_hash=EVAL.digest(path)
    records=EVAL.records_for_test(root)
    references={t:read_json(baseline/f"{t}_metrics.json") for t in TASKS}
    test_metrics={}
    detection_model=None
    for task in TASKS:
        head_path=swin_run/f"{task}_head_best.pt"
        if dev[task]["selection_metric"]!="development macro F1" or dev[task]["head_checkpoint"]!=head_path.name:
            raise RuntimeError("Unexpected development selection metadata")
        meta={"development_folder":swin_run.name,"selected_epoch":dev[task]["best_epoch"],
              "backbone_checkpoint_sha256":b_hash,"head_checkpoint_sha256":EVAL.digest(head_path),
              "architecture":"Swin Transformer V2 Tiny + compact CNN","inference_device":"cpu"}
        test_metrics[task],model=EVAL.evaluate(task,backbone,load_head(head_path),records,root,
                                               torch.device("cpu"),output,references[task],meta)
        if task=="detection":
            detection_model=model
        a,_=PAIRED.read_predictions(baseline,task,True)
        b,_=PAIRED.read_predictions(output,task,False)
        c,_=PAIRED.read_predictions(conv_audit,task,False)
        if set(a)!=set(b) or set(a)!=set(c) or any(a[k][0]!=b[k][0] or a[k][0]!=c[k][0] for k in a):
            raise RuntimeError(f"{task}: test paths or labels differ between models")
        print(f"{task}: all {len(a)} test images and labels match DAViT AND ConvNeXt V2: PASS")
    return test_metrics,detection_model


def classify_comparison(output,baseline,conv_audit,swin_metrics):
    rows=[]
    for task in TASKS:
        a=read_json(baseline/f"{task}_metrics.json")
        b=read_json(conv_audit/f"{task}_metrics.json")
        c=swin_metrics[task]
        for k in EVAL.METRIC_KEYS:
            rows.append([task,k,a[k],b[k],c[k]])
        print(f"{task}: accuracy DAViT={a['accuracy']:.4f} ConvNeXt V2={b['accuracy']:.4f} Swin V2={c['accuracy']:.4f}")
    with (output/"three_model_classification_comparison.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f)
        w.writerow(["task","metric","davit_directml","convnextv2_directml","swinv2_cpu"])
        w.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--swin-dir",type=Path)
    p.add_argument("--convnext-audit-dir",type=Path)
    p.add_argument("--cpu-threads",type=int,default=6)
    args=p.parse_args()
    if args.cpu_threads<1:
        p.error("CPU thread count must be positive")
    root=args.root.resolve()
    torch.set_num_threads(args.cpu_threads)
    torch.set_num_interop_threads(1)
    swin_run=(args.swin_dir or latest(root,"swinv2_development_",["experiment_config.json","development_summary.json","split_manifest.csv","frozen_backbone.pt","detection_head_best.pt","type_head_best.pt"])).resolve()
    conv_audit=(args.convnext_audit_dir or latest(root,"convnextv2_test_audit_",["provenance.json","comparison_summary.json","candidate_efficiency.json"])).resolve()
    conv_prov=read_json(conv_audit/"provenance.json")
    conv_run=root/"execution_logs"/conv_prov["development_folder"]
    baseline=root/"execution_logs"/conv_prov["baseline_audit_folder"]
    base_eff_dir=root/"execution_logs"/conv_prov["baseline_efficiency_folder"]
    baseline_eff=read_json(base_eff_dir/"baseline_efficiency.json")
    conv_eff=read_json(conv_audit/"candidate_efficiency.json")
    if read_json(baseline/"detection_metrics.json")["checkpoint_sha256"]!=baseline_eff["checkpoint_sha256"]:
        raise RuntimeError("DAViT reference checkpoint mismatch")
    swin_cfg,conv_cfg=config_check(swin_run,conv_run)
    output=root/"execution_logs"/f"swinv2_test_cpu_audit_{datetime.now():%Y%m%d_%H%M%S_%f}"
    output.mkdir(parents=True)
    save_json(output/"provenance.json",{"swin_development_folder":swin_run.name,
       "convnext_development_folder":conv_run.name,"convnext_test_audit_folder":conv_audit.name,
       "baseline_audit_folder":baseline.name,"baseline_efficiency_folder":base_eff_dir.name,
       "cpu_threads":torch.get_num_threads(),"cpu_interop_threads":torch.get_num_interop_threads(),
       "torch":torch.__version__,"python":sys.version,"cpu":platform.processor(),
       "note":"Swin classification on CPU; existing DAViT/ConvNeXt classification on DirectML. All latency in this run measured exclusively on CPU. No model or threshold tuning based on test results."})
    print("Matched candidate split and training protocol: PASS")
    print("CPU benchmark threads:",torch.get_num_threads(),"interop:",torch.get_num_interop_threads())
    print("Outputs:",output,flush=True)
    print("\n=== SWIN V2 OFFICIAL TEST (CPU) ===",flush=True)
    swin_metrics,swin_model=verify_and_run_test(root,swin_run,baseline,conv_audit,output)
    classify_comparison(output,baseline,conv_audit,swin_metrics)
    x=cpu_inputs(root,baseline_eff)
    print("\n=== MATCHED CPU EFFICIENCY BENCHMARK ===",flush=True)
    cpu={}
    all_samples=[]
    compute=swin_macs(swin_model,x[:1],swin_model.model.backbone.config)
    cpu["swinv2"],raw=measure_cpu("swinv2",swin_model,x,baseline_eff,output,
                     [swin_run/"frozen_backbone.pt",swin_run/"detection_head_best.pt"],compute)
    all_samples.extend(raw)
    del swin_model
    gc.collect()
    cm=read_json(conv_audit/"detection_metrics.json")
    cp=[conv_run/"frozen_backbone.pt",conv_run/"detection_head_best.pt"]
    if [EVAL.digest(f) for f in cp]!=[cm["backbone_checkpoint_sha256"],cm["head_checkpoint_sha256"]]:
        raise RuntimeError("ConvNeXt fixed checkpoints differ from Step 20")
    model=EVAL.Probabilities(TRAIN.Candidate(load_backbone(conv_run,"convnextv2"),load_head(cp[1]))).eval()
    cpu["convnextv2"],raw=measure_cpu("convnextv2",model,x,baseline_eff,output,cp,conv_eff["compute"])
    all_samples.extend(raw)
    del model
    gc.collect()
    model,path=load_davit(root,baseline)
    cpu["davit"],raw=measure_cpu("davit",model,x,baseline_eff,output,[path],baseline_eff["compute"])
    all_samples.extend(raw)
    del model
    gc.collect()
    with (output/"cpu_latency_measurements.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f);w.writerow(["model","batch_size","iteration","batch_ms"]);w.writerows(all_samples)
    table=[]
    baseline_cpu=cpu["davit"]
    for key in ("davit","convnextv2","swinv2"):
        e=cpu[key]
        b1=next(v for v in e["latency"] if v["batch_size"]==1)
        b8=next(v for v in e["latency"] if v["batch_size"]==8)
        ref=next(v for v in baseline_cpu["latency"] if v["batch_size"]==1)
        table.append({"model":key,"parameters":e["parameters"],"checkpoint_file_mib":e["checkpoint_file_mib"],
                      "estimated_gmacs":e["compute"]["estimated_gmacs"],"batch1_mean_ms":b1["mean_batch_ms"],
                      "batch1_median_ms":b1["median_batch_ms"],"batch1_p95_ms":b1["p95_batch_ms"],
                      "batch8_mean_ms_per_image":b8["mean_ms_per_image"],"batch8_p95_batch_ms":b8["p95_batch_ms"],
                      "batch8_images_per_second":b8["throughput_images_per_second"],
                      "batch1_cpu_speedup_vs_davit":ref["mean_batch_ms"]/b1["mean_batch_ms"]})
    with (output/"matched_cpu_comparison.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(table[0]));w.writeheader();w.writerows(table)
    save_json(output/"matched_cpu_comparison.json",table)
    print("\n=== MATCHED CPU SUMMARY ===\n"+json.dumps(table,indent=2))
    print("\nSTEP 25 SWIN V2 TEST AND MATCHED CPU BENCHMARK COMPLETE")
    print("Results:",output)


if __name__=="__main__":
    main()
