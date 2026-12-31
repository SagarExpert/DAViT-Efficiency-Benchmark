# DAViT Efficiency Benchmark

Research code and aggregate experimental evidence for **Accuracy–Efficiency Trade-offs in Explainable Pediatric Pneumonia Classification: A Comparative Evaluation of DAViT, ConvNeXt V2 and Swin Transformer V2**.

This research benchmark compares published medically adapted DAViT checkpoints with frozen ImageNet-pretrained ConvNeXt V2 Tiny and Swin Transformer V2 Tiny backbones using matched compact convolutional heads. It is not a clinical diagnostic tool.

## Results

All accuracy values refer to the official test split. Efficiency refers to a single detection model at 256 × 256, float32, on the same Ryzen 9 5900HX CPU (six threads, one interop thread).

| Metric | DAViT | ConvNeXt V2 Tiny | Swin V2 Tiny |
|---|---:|---:|---:|
| Detection accuracy (624 images) | 96.15% | 84.78% | 84.78% |
| Detection specificity | 93.16% | 59.83% | 59.83% |
| Subtype accuracy (390 pneumonia images) | 87.44% | 90.26% | 90.00% |
| Viral recall | 68.24% | 77.70% | 83.11% |
| Factorized three-class accuracy (624 images) | 88.62% | 79.97% | 79.17% |
| Parameters (millions) | 313.90 | 27.92 | 27.63 |
| Estimated GMACs | 105.96 | 5.82 | 5.94 |
| Mean batch-one CPU latency (ms) | 568.63 | 64.28 | 64.06 |
| Mean batch-one CPU speedup vs DAViT | 1.00× | 8.85× | 8.88× |

The smaller models reduce compute and latency but lose detection specificity and three-class accuracy. Numerical subtype improvements do not establish statistically significant superiority after Holm adjustment. Different pretraining and medical adaptation histories limit attribution of differences to the backbone alone.

[Binary accuracy and efficiency (PDF)](figures/binary_accuracy_cpu_efficiency.pdf) · [Three-class performance (PDF)](figures/three_class_performance.pdf) · [Aggregate test metrics](results/binary_test_metrics.csv)

## Repository contents

- `reproduction/`: numbered diagnostic and experimental scripts (01–31).
- `results/`: aggregate metrics, calibration and statistical evidence, plus the original experiment manifest.
- `figures/`: aggregate statistical PDF figures, without original radiograph images.
- `docs/`: [reproduction guide](docs/REPRODUCIBILITY.md), historical run mapping and file-integrity checker.
- `requirements.txt`: directly pinned packages from the reported Windows environment.

## Reproduction

See [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) for prerequisites, original upstream assets, device settings, exact run order and explicit log selection. The data, pretrained checkpoints, feature caches and per-image predictions are not bundled. Steps 16–31 accept an external project root.

To verify the distributed aggregate files from the repository root, run:

```powershell
python .\docs\verify_release.py
```

## Data and upstream sources

- Dataset: Kermany, Zhang and Goldbaum, *Labeled Optical Coherence Tomography (OCT) and Chest X-Ray Images for Classification*, version 2, Mendeley Data (2018): https://data.mendeley.com/datasets/rscbjbr9sj/2
- Reference model: Fu, Tantithamthavorn and Le, *DAViT: A Domain-Adapted Vision Transformer for Automated Pneumonia Detection and Explanation Using Chest X-Ray Images*, IEEE Access, 13, 103033–103044 (2025). Upstream code and checkpoint instructions: https://github.com/awsm-research/DAViT
- Backbone model sources: [DINOv2-large](https://huggingface.co/facebook/dinov2-large), [ConvNeXt V2 Tiny](https://huggingface.co/facebook/convnextv2-tiny-1k-224), [Swin V2 Tiny](https://huggingface.co/microsoft/swinv2-tiny-patch4-window8-256).

The project uses the public benchmark; no additional patient data were collected. No raw images, model weights, upstream implementation files or individual-image predictions are included in the curated release. Acquisition and any reuse remain subject to the respective source terms.

## Limitations

- No independent external test cohort or verified patient identifiers. Filename-derived clusters are only proxies; the overlap audit is post-hoc.
- The two smaller models share an internally defined development split. The reference uses previously published task-specific checkpoints, rather than retraining under an identical protocol.
- The three-class DAViT reference combines two binary heads; it is not an originally published three-class checkpoint.
- Temperature scaling uses the model-selection development set; test calibration results are mixed.
- Grad-CAM is illustrative relative attribution, not validated lesion localization.
- Timing reflects a particular laptop and runtime. MAC estimates omit several operations and are not interchangeable with other FLOP-counting conventions.

## Research disclosures

This study is self-funded, as reported by the researcher. The institutional ethics/consent determination and applicable release permissions must be confirmed before public release.

OpenAI ChatGPT assisted with experimental script development, evidence organization, and manuscript drafting and editing. The researchers are responsible for reviewing and validating the implementation, results, citations and manuscript.

## Citation and reuse

Please credit the original dataset, DAViT paper and the backbone authors when using this benchmark. Manuscript citation details will be added when available. Publication status is not yet established. A repository-wide license has not yet been selected; upstream materials are not relicensed by this repository.
