
from pathlib import Path
import sys
import csv
import time
from types import SimpleNamespace

import torch
import torch_directml
import numpy as np

from torch.utils.data import DataLoader
from transformers import AutoImageProcessor, AutoModel
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
DAVIT_DIR = ROOT / "davit"

sys.path.insert(0, str(DAVIT_DIR))

from main import TextDataset
from model_davit import Model

MODEL_NAME = "facebook/dinov2-large"

CHECKPOINT_PATH = (
    DAVIT_DIR / "saved_models" /
    "checkpoint-best-f1" / "davit_pneumonia_type.bin"
)

TEST_DIR = ROOT / "data" / "chest_xray" / "test"

OUTPUT_DIR = ROOT / "execution_logs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CSV_PATH = OUTPUT_DIR / "DAViT_pneumonia_type_predictions.csv"

BATCH_SIZE = 8

# --------------------------------------------------
# 2. DEVICE
# --------------------------------------------------

DEVICE = torch_directml.device()

print("=" * 70)
print("DAViT PNEUMONIA TYPE BASELINE EVALUATION")
print("=" * 70)

print("Device:", DEVICE)
print("Checkpoint:", CHECKPOINT_PATH)

if not CHECKPOINT_PATH.exists():
    raise FileNotFoundError(
        f"Checkpoint not found: {CHECKPOINT_PATH}"
    )

# --------------------------------------------------
# 3. MODEL AND IMAGE PROCESSOR
# --------------------------------------------------

print("\nLoading image processor...")

processor = AutoImageProcessor.from_pretrained(MODEL_NAME)

print("Loading DINOv2-large...")

vit = AutoModel.from_pretrained(MODEL_NAME)

args = SimpleNamespace(
    classify_pneumonia_type=True
)

print("Building DAViT model...")

model = Model(vit, processor, args)

# --------------------------------------------------
# 4. LOAD OFFICIAL CHECKPOINT
# --------------------------------------------------

print("\nLoading official pneumonia-type checkpoint...")

state_dict = torch.load(
    CHECKPOINT_PATH,
    map_location="cpu",
    weights_only=True
)

load_result = model.load_state_dict(
    state_dict,
    strict=True
)

print("Checkpoint loaded successfully.")
print("Missing keys:", load_result.missing_keys)
print("Unexpected keys:", load_result.unexpected_keys)

model.to(DEVICE)
model.eval()

# --------------------------------------------------
# 5. LOAD OFFICIAL REPOSITORY TEST DATASET
# --------------------------------------------------

print("\nLoading pneumonia-type test dataset...")

dataset_args = SimpleNamespace(
    train_data_file=str(ROOT / "data" / "chest_xray" / "train"),
    eval_data_file=str(ROOT / "data" / "chest_xray" / "val"),
    test_data_file=str(TEST_DIR),
    classify_pneumonia_type=True
)

test_dataset = TextDataset(
    processor,
    dataset_args,
    file_type="test"
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

print("Test samples:", len(test_dataset))
print("Batch size:", BATCH_SIZE)

if len(test_dataset) != 390:
    raise ValueError(
        f"Expected 390 pneumonia images, found {len(test_dataset)}"
    )

# --------------------------------------------------
# 6. MODEL INFERENCE
# --------------------------------------------------

print("\nStarting inference...")

y_true = []
y_pred = []
y_prob = []

start_time = time.time()

with torch.no_grad():

    for batch_index, batch in enumerate(test_loader):

        pixel_values, labels = batch

        pixel_values = pixel_values.to(DEVICE)

        probabilities = model(
            pixel_values=pixel_values
        )

        predictions = torch.argmax(
            probabilities,
            dim=1
        )

        y_true.extend(labels.tolist())

        y_pred.extend(
            predictions.cpu().tolist()
        )

        # Class 1 represents VIRAL pneumonia
        y_prob.extend(
            probabilities[:, 1].cpu().tolist()
        )

        if (batch_index + 1) % 10 == 0:
            print(
                f"Processed "
                f"{min((batch_index + 1) * BATCH_SIZE, len(test_dataset))}"
                f"/{len(test_dataset)} images"
            )

total_time = time.time() - start_time

# --------------------------------------------------
# 7. CALCULATE METRICS
# --------------------------------------------------

y_true = np.asarray(y_true)
y_pred = np.asarray(y_pred)
y_prob = np.asarray(y_prob)

accuracy = accuracy_score(y_true, y_pred)

precision = precision_score(
    y_true,
    y_pred,
    zero_division=0
)

recall = recall_score(
    y_true,
    y_pred,
    zero_division=0
)

f1 = f1_score(
    y_true,
    y_pred,
    zero_division=0
)

# Original DAViT uses hard class predictions for AUC
official_auc = roc_auc_score(
    y_true,
    y_pred,
    multi_class="ovr",
    average="weighted"
)

# Additional probability-based AUC
probability_auc = roc_auc_score(
    y_true,
    y_prob
)

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=[0, 1]
)

tn, fp, fn, tp = cm.ravel()

specificity = tn / (tn + fp) if (tn + fp) else 0.0

# --------------------------------------------------
# 8. DISPLAY RESULTS
# --------------------------------------------------

print("\n" + "=" * 70)
print("DAViT PNEUMONIA TYPE BASELINE RESULTS")
print("=" * 70)

print("Test samples        :", len(y_true))

print(f"\nAccuracy             : {accuracy:.6f}")
print(f"Precision            : {precision:.6f}")
print(f"Recall / Sensitivity : {recall:.6f}")
print(f"Specificity          : {specificity:.6f}")
print(f"F1-score             : {f1:.6f}")

print(
    f"Original DAViT AUC  : {official_auc:.6f}"
)

print(
    f"Probability ROC-AUC : {probability_auc:.6f}"
)

print("\nConfusion Matrix:")
print(cm)

print("\nTN:", tn)
print("FP:", fp)
print("FN:", fn)
print("TP:", tp)

print(f"\nTotal inference time : {total_time:.2f} seconds")
print(
    f"Average/image         : "
    f"{total_time / len(test_dataset):.4f} seconds"
)

# --------------------------------------------------
# 9. SAVE PREDICTIONS
# --------------------------------------------------

print("\nSaving predictions...")

with open(
    CSV_PATH,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "sample_index",
        "actual_label",
        "predicted_label",
        "viral_probability",
        "correct"
    ])

    for index in range(len(y_true)):

        writer.writerow([
            index,
            int(y_true[index]),
            int(y_pred[index]),
            float(y_prob[index]),
            bool(y_true[index] == y_pred[index])
        ])

print("Prediction file:")
print(CSV_PATH)

# --------------------------------------------------
# 10. FINAL VERIFICATION
# --------------------------------------------------

print("\n" + "=" * 70)
print("PNEUMONIA TYPE BASELINE EVALUATION VERIFICATION")
print("=" * 70)

print("Test dataset size:", len(y_true))
print("Bacterial actual:", int(np.sum(y_true == 0)))
print("Viral actual:", int(np.sum(y_true == 1)))
print("Correct predictions:", int(np.sum(y_true == y_pred)))
print("Incorrect predictions:", int(np.sum(y_true != y_pred)))

print("\nEvaluation completed successfully.")
print("=" * 70)
