from pathlib import Path
import sys
import time
import csv
from types import SimpleNamespace

import torch
import torch_directml
from transformers import AutoImageProcessor, AutoModel
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)
from PIL import Image


# =========================================================
# PROJECT PATHS
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DAVIT_DIR = PROJECT_ROOT / "davit"

sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(DAVIT_DIR))

from davit.model_davit import Model


print("=" * 60)
print("DAViT BASELINE REPRODUCTION")
print("FULL TEST-SET EVALUATION")
print("=" * 60)


# =========================================================
# DEVICE
# =========================================================

device = torch_directml.device()

print("\nDirectML device :", device)
print("Expected GPU    : AMD Radeon RX 6800M")


# =========================================================
# PATHS
# =========================================================

test_dir = (
    PROJECT_ROOT
    / "data"
    / "chest_xray"
    / "test"
)

checkpoint_path = (
    DAVIT_DIR
    / "saved_models"
    / "checkpoint-best-f1"
    / "domain_adapted_davit.bin"
)

results_dir = (
    PROJECT_ROOT
    / "execution_logs"
)

predictions_path = (
    results_dir
    / "DAViT_baseline_test_predictions.csv"
)


# =========================================================
# VERIFY PATHS
# =========================================================

if not test_dir.exists():
    raise FileNotFoundError(
        f"Test directory not found:\n{test_dir}"
    )

if not checkpoint_path.exists():
    raise FileNotFoundError(
        f"Checkpoint not found:\n{checkpoint_path}"
    )


# =========================================================
# COLLECT TEST IMAGES
# =========================================================

print("\nCollecting test images...")

test_images = []

for class_name, label in [
    ("NORMAL", 0),
    ("PNEUMONIA", 1),
]:

    class_dir = test_dir / class_name

    for image_path in sorted(class_dir.glob("*.jpeg")):

        test_images.append(
            (
                image_path,
                label,
                class_name
            )
        )


print("Total test images:", len(test_images))

print(
    "NORMAL images    :",
    sum(1 for _, label, _ in test_images if label == 0)
)

print(
    "PNEUMONIA images :",
    sum(1 for _, label, _ in test_images if label == 1)
)


# =========================================================
# LOAD PROCESSOR
# =========================================================

print("\nLoading DINOv2 image processor...")

processor = AutoImageProcessor.from_pretrained(
    "facebook/dinov2-large"
)

# Match the exact DAViT preprocessing.
processor.size["shortest_edge"] = 256
processor.crop_size["height"] = 256
processor.crop_size["width"] = 256

print("Processor loaded successfully.")


# =========================================================
# LOAD DINOv2
# =========================================================

print("\nLoading DINOv2-large...")

vit = AutoModel.from_pretrained(
    "facebook/dinov2-large"
)

vit = vit.to(device)
vit.eval()

print("DINOv2-large loaded successfully.")


# =========================================================
# CREATE DAViT MODEL
# =========================================================

args = SimpleNamespace(
    classify_pneumonia_type=False
)

print("\nCreating DAViT model...")

model = Model(
    vit=vit,
    processor=processor,
    args=args,
    num_labels=2
)

model = model.to(device)
model.eval()

print("DAViT model created successfully.")


# =========================================================
# LOAD OFFICIAL CHECKPOINT
# =========================================================

print("\nLoading official domain-adapted checkpoint...")

checkpoint = torch.load(
    checkpoint_path,
    map_location="cpu"
)

model_state = model.state_dict()

compatible_state = {}

for key, checkpoint_tensor in checkpoint.items():

    if key in model_state:

        if checkpoint_tensor.shape == model_state[key].shape:

            compatible_state[key] = checkpoint_tensor


load_result = model.load_state_dict(
    compatible_state,
    strict=False
)

print(
    "Checkpoint entries:",
    len(checkpoint)
)

print(
    "Compatible parameters loaded:",
    len(compatible_state)
)

print(
    "Missing keys:",
    len(load_result.missing_keys)
)

print(
    "Unexpected keys:",
    len(load_result.unexpected_keys)
)


# =========================================================
# EVALUATION
# =========================================================

print("\n" + "=" * 60)
print("STARTING TEST-SET EVALUATION")
print("=" * 60)

all_labels = []
all_predictions = []
all_probabilities = []
prediction_records = []

start_total = time.perf_counter()


for index, (image_path, true_label, true_class) in enumerate(
    test_images,
    start=1
):

    # -----------------------------------------------------
    # Load image
    # -----------------------------------------------------

    image = Image.open(
        image_path
    ).convert("RGB")

    # -----------------------------------------------------
    # Preprocess
    # -----------------------------------------------------

    inputs = processor(
        images=image,
        return_tensors="pt"
    )

    pixel_values = inputs[
        "pixel_values"
    ].to(device)

    # -----------------------------------------------------
    # Inference
    # -----------------------------------------------------

    with torch.no_grad():

        probabilities = model(
            pixel_values=pixel_values
        )

    probabilities_cpu = (
        probabilities
        .detach()
        .cpu()
        .flatten()
        .tolist()
    )

    predicted_label = int(
        torch.argmax(
            probabilities,
            dim=1
        ).item()
    )

    # -----------------------------------------------------
    # Store results
    # -----------------------------------------------------

    all_labels.append(true_label)

    all_predictions.append(
        predicted_label
    )

    all_probabilities.append(
        probabilities_cpu[1]
    )

    prediction_records.append(
        [
            str(image_path),
            true_label,
            true_class,
            predicted_label,
            (
                "NORMAL"
                if predicted_label == 0
                else "PNEUMONIA"
            ),
            probabilities_cpu[0],
            probabilities_cpu[1],
        ]
    )

    # -----------------------------------------------------
    # Progress
    # -----------------------------------------------------

    if (
        index == 1
        or index % 25 == 0
        or index == len(test_images)
    ):

        elapsed = (
            time.perf_counter()
            - start_total
        )

        avg_time = elapsed / index

        remaining = (
            len(test_images) - index
        )

        eta = remaining * avg_time

        print(
            f"[{index:3d}/{len(test_images)}] "
            f"Elapsed: {elapsed:.1f}s | "
            f"Avg: {avg_time:.3f}s/image | "
            f"ETA: {eta:.1f}s"
        )


total_time = (
    time.perf_counter()
    - start_total
)


# =========================================================
# METRICS
# =========================================================

accuracy = accuracy_score(
    all_labels,
    all_predictions
)

precision = precision_score(
    all_labels,
    all_predictions,
    zero_division=0
)

recall = recall_score(
    all_labels,
    all_predictions,
    zero_division=0
)

f1 = f1_score(
    all_labels,
    all_predictions,
    zero_division=0
)

auc = roc_auc_score(
    all_labels,
    all_probabilities
)


# =========================================================
# CONFUSION MATRIX
# =========================================================

tn, fp, fn, tp = confusion_matrix(
    all_labels,
    all_predictions,
    labels=[0, 1]
).ravel()


specificity = (
    tn / (tn + fp)
    if (tn + fp) > 0
    else 0.0
)


# =========================================================
# RESULTS
# =========================================================

print("\n" + "=" * 60)
print("DAViT BASELINE RESULTS")
print("=" * 60)

print(
    f"Test samples : {len(all_labels)}"
)

print(
    f"Accuracy     : {accuracy:.6f}"
)

print(
    f"Precision    : {precision:.6f}"
)

print(
    f"Recall       : {recall:.6f}"
)

print(
    f"F1-score     : {f1:.6f}"
)

print(
    f"Specificity  : {specificity:.6f}"
)

print(
    f"AUC          : {auc:.6f}"
)

print("\nConfusion Matrix:")

print(
    f"TN = {tn}"
)

print(
    f"FP = {fp}"
)

print(
    f"FN = {fn}"
)

print(
    f"TP = {tp}"
)

print("\nTiming:")

print(
    f"Total inference time : {total_time:.2f} seconds"
)

print(
    f"Average per image    : "
    f"{total_time / len(test_images):.4f} seconds"
)


# =========================================================
# SAVE PREDICTIONS
# =========================================================

print("\nSaving prediction results...")

with open(
    predictions_path,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.writer(file)

    writer.writerow(
        [
            "image_path",
            "true_label",
            "true_class",
            "predicted_label",
            "predicted_class",
            "prob_normal",
            "prob_pneumonia",
        ]
    )

    writer.writerows(
        prediction_records
    )


print(
    "Prediction file saved:"
)

print(
    predictions_path
)


# =========================================================
# FINAL VERIFICATION
# =========================================================

print("\n" + "=" * 60)
print("FULL BASELINE EVALUATION")
print("=" * 60)

if len(test_images) == 624:

    print(
        "Test-set size verification: SUCCESS"
    )

else:

    print(
        "Test-set size verification: CHECK REQUIRED"
    )


print(
    "Full baseline evaluation: COMPLETE"
)

print("=" * 60)