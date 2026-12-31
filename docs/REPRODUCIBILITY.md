# Reproduction guide

## 1. Scope and tested configuration

The historical experiments were executed on Windows with Python 3.10.10, AMD Ryzen 9 5900HX, 16 GB RAM, AMD Radeon RX 6800M (12 GB), PyTorch 2.4.1, torchvision 0.19.1, transformers 4.46.3 and torch-directml 0.2.5.dev240914. See `../requirements.txt` for the reported direct dependency pins; they are not a complete transitive or wheel-level lock. A clean environment installation has not been validated.

Use the existing working environment for exact local reproduction. Do not upgrade packages before rerunning the historical experiments. The Swin V2 DirectML feature parity test failed; Swin feature extraction and evaluation were performed on CPU. The CPU efficiency protocol uses six intra-op threads, one inter-op thread, five warmups and 20 measurements per batch size. DirectML results are not a matched three-model GPU comparison.

## 2. Obtain external assets

Use a separate local clone of the [original DAViT replication package](https://github.com/awsm-research/DAViT). Follow its documented data and checkpoint acquisition steps and applicable source terms. Do not redistribute its implementation or checkpoints without checking permissions.

The project's external source directory must contain:

```text
<external DAViT source>/
  data/chest_xray/
    train/NORMAL/
    train/PNEUMONIA/
    val/NORMAL/
    val/PNEUMONIA/
    test/NORMAL/
    test/PNEUMONIA/
  davit/model_davit.py
  davit/saved_models/checkpoint-best-f1/
    davit_pneumonia_detection.bin
    davit_pneumonia_type.bin
  execution_logs/                       # created by experiments
```

Use the original ChestXRay2017 dataset arrangement from [Mendeley Data version 2](https://data.mendeley.com/datasets/rscbjbr9sj/2). Do not combine the train, val and test directories or rename individual image files, because pneumonia subtype and proxy-group checks use the original filenames.

Expected counts: original train 5,216 (1,341 normal, 2,530 bacterial, 1,345 viral), official val 16, official test 624 (234 normal, 242 bacterial, 148 viral). The candidate fit/development split is 4,171/1,045, with filename-group disjointness between those two partitions. These identifiers are not verified patient IDs.

Reference checkpoint SHA-256 from the historical run:

| Checkpoint | SHA-256 |
|---|---|
| Detection | `6cc285878aa5e664f26560c09239416881b0a776dabb6d329ba4aeaa5b258a77` |
| Subtype | `ff6657f2e695632c7f4e60a48eebd75961c4438475b2fc128d7ad22a586bfa1a` |

Candidate pretrained weights are accessed from Hugging Face:

| Model ID | Pinned revision |
|---|---|
| facebook/convnextv2-tiny-1k-224 | `73314131ce53733b5b67b83d2eff570edc0319b8` |
| microsoft/swinv2-tiny-patch4-window8-256 | `40213dad8563a5a916d434a1291443c0fa6358f0` |

The reference script uses the facebook/dinov2-large configuration/processor and the released task weights. The original DINOv2 config revision and upstream Git commit were not recorded in the provided logs; record them if known, rather than inventing them.

## 3. Run from the benchmark repository

PowerShell, with the benchmark repository as current directory:

```powershell
$root = (Resolve-Path ..\DAViT\source).Path
$py = Join-Path $root "dml_env\Scripts\python.exe"
& $py --version
& $py -m pip check
```

Adjust the root and environment path if installed elsewhere. A separate clean installation can be attempted with Python 3.10 and `pip install -r requirements.txt`, but wheel and platform compatibility must be validated. The core experiment scripts are Steps 16–31; Steps 01–15 are historical diagnostic scripts, some with implicit paths requiring the original repository layout.

## 4. Historical results

If all original execution logs are still in the external source tree, reproduce the evidence package without training or inference:

```powershell
& $py .\reproduction\31_final_evidence_and_three_class_statistics.py --root $root --run-manifest .\docs\historical_runs.json --omit-gradcam-images
```

All 15 referenced historical log directories are required, including the attribution summary runs. This command omits the eight illustrative radiograph panels from its output. The published aggregate subset is not sufficient to regenerate paired per-image statistics: the underlying locally retained prediction files and provenance records are required.

## 5. Fresh experimental run order

Run one step at a time. Each step prints its output directory. Record the exact basename in a copy of `historical_runs.json` (for example, `docs/new_runs.json`). Do not replace the historical manifest. The run names below are placeholders represented by properties of the mapping; fill each property with the actual printed folder name before running a dependent command. The following uses PowerShell with `$run` loaded from your mapping, and `$logs = Join-Path $root "execution_logs"`.

```powershell
$logs = Join-Path $root "execution_logs"
$run = Get-Content .\docs\new_runs.json -Raw | ConvertFrom-Json
```

Save and reload the mapping after each successful step. Use full paths when a script expects a path, and bare basenames for the options in Steps 26–30.

| Step | Mapping key for output |
|---|---|
| 16 | davit |
| 17 | davit_gradcam |
| 18 | baseline_efficiency |
| 19 | convnext_development |
| 20 | convnextv2 |
| 21 | integrity |
| 22 | overlap |
| 23 | convnext_gradcam |
| 24 | swin_development |
| 25 | swinv2 |
| 26 | binary_statistics |
| 27 | swin_gradcam |
| 28 | three_development |
| 29 | three_test |
| 30 | calibration |

Run commands in order individually, updating the mapping between commands. Do not run as one unedited block.

```powershell
# 16
& $py .\reproduction\16_standardized_baseline_audit.py --root $root

# 17
& $py .\reproduction\17_audited_gradcam.py --root $root --audit-dir (Join-Path $logs $run.davit)

# 18
& $py .\reproduction\18_baseline_efficiency_benchmark.py --root $root --audit-dir (Join-Path $logs $run.davit)

# 19
& $py .\reproduction\19_convnextv2_candidate_training.py --root $root --train

# 20
& $py .\reproduction\20_convnextv2_standardized_evaluation.py --root $root --development-dir (Join-Path $logs $run.convnext_development) --baseline-efficiency-dir (Join-Path $logs $run.baseline_efficiency)

# 21
& $py .\reproduction\21_paired_comparison_and_integrity_audit.py --root $root --candidate-dir (Join-Path $logs $run.convnextv2)

# 22
& $py .\reproduction\22_group_overlap_sensitivity_analysis.py --root $root --audit-dir (Join-Path $logs $run.integrity)

# 23
& $py .\reproduction\23_convnextv2_audited_gradcam.py --root $root --candidate-dir (Join-Path $logs $run.convnextv2) --gradcam-dir (Join-Path $logs $run.davit_gradcam)

# 24 -- CPU intentionally
& $py .\reproduction\24_swinv2_candidate_training.py --root $root --device cpu --train --reference-dir (Join-Path $logs $run.convnext_development)

# 25
& $py .\reproduction\25_swinv2_evaluation_and_cpu_benchmark.py --root $root --swin-dir (Join-Path $logs $run.swin_development) --convnext-audit-dir (Join-Path $logs $run.convnextv2)

# 26
& $py .\reproduction\26_three_model_paired_statistics.py --root $root --davit-dir $run.davit --convnext-dir $run.convnextv2 --swin-dir $run.swinv2 --overlap-dir $run.overlap

# 27
& $py .\reproduction\27_swinv2_three_model_gradcam.py --root $root --swin-audit $run.swinv2 --davit-gradcam $run.davit_gradcam --convnext-gradcam $run.convnext_gradcam

# 28
& $py .\reproduction\28_three_class_development_training.py --root $root --convnext-development $run.convnext_development --swin-development $run.swin_development

# 29
& $py .\reproduction\29_three_class_standardized_evaluation.py --root $root --development $run.three_development --swin-audit $run.swinv2 --overlap $run.overlap

# 30
& $py .\reproduction\30_development_temperature_calibration.py --root $root --development $run.three_development --test $run.three_test

# 31
& $py .\reproduction\31_final_evidence_and_three_class_statistics.py --root $root --run-manifest .\docs\new_runs.json --omit-gradcam-images
```

The procedure preserves the historical selection logic: candidates' heads are selected by development macro-F1; no test-based tuning is permitted. The official split was previously observed, so the three-class extension is exploratory. The original binary comparisons are not a new blinded prospective test. Keep image-level predictions, cached features, X-ray panels and full logs local.

## 6. Verify and interpret the curated release

Run `python .\docs\verify_release.py` from the benchmark root. It verifies the original evidence manifest and 25 selected payloads (15 aggregate files and 10 PDF figures) against the original hashes. It does not establish statistical validity or prove that the models can be run on another device.

`results/original_evidence_manifest.json` describes the full original evidence package, including omitted image panels and other figures. Its `gradcam_images_included` field describes that original package, not the repository subset. The original manifest is kept unmodified for provenance; the repository's flat figure directory does not preserve the original nested layout.

Step 31 has an optional run-manifest argument added for portability. The default names and numerical computations are unchanged. The new argument and validation were tested in isolation; complete inference and the full evidence assembly should be verified on the original machine.
