I2CWN study evidence package
============================
Fixed-checkpoint analysis of DAViT, ConvNeXt V2 Tiny and Swin V2 Tiny.
Binary test: 624 detection images; 390 pneumonia-only subtype images.
Three-class test: 624 images, exploratory extension; factorized DAViT is a constructed reference.
Accuracy and macro-F1 differences are reported in fractions; multiply by 100 for percentage points.
Exact McNemar tests assume independent image pairs; Holm adjusts 10 three-class tests separately from the 6 binary tests.
95% intervals are exploratory, using filename-derived proxy clusters, not verified patient IDs.
Overlap sensitivity is post-hoc; neither exact-byte/pixel equality nor filenames establish patient identity.
Original DAViT is medically domain-adapted, while lightweight candidates have ImageNet-pretrained frozen backbones.
CPU and GPU efficiency results are separately labeled and measured for one detection model, not full three-class pipelines.
Calibration reuses development data from model selection; no independent calibration or external test cohort.
Normalized NLL audit uses explicit probability row division and float64 epsilon clipping. No model or prediction changes.
Grad-CAM panels are illustrative relative attributions and contain benchmark chest radiographs; not validated lesion localization.
External dataset generalization, additional backbone families, and end-to-end medical fine-tuning remain untested.
