import os
import sys
import time
import csv
import random
import numpy as np
import torch
import torch_directml

from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
)

# ------------------------------------------------------------
# Repository paths
# ------------------------------------------------------------

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

DAVIT_DIR = os.path.join(PROJECT_ROOT, "davit")
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "chest_xray")
CHECKPOINT_PATH = os.path.join(
    DAVIT_DIR,
    "saved_models",
    "checkpoint-best-f1",
    "davit_pneumonia_detection.bin",
)

OUTPUT_DIR = os.path.join(PROJECT_ROOT, "execution_logs")
PREDICTION_FILE = os.path.join(
    OUTPUT_DIR,
    "DAViT_official_detection_predictions.csv",
)

sys.path.insert(0, DAVIT_DIR)

# ------------------------------------------------------------
# Repository imports
# ------------------------------------------------------------

from main import TextDataset
from model_davit import Model

from transformers import (
    AutoImageProcessor,
    Dinov2Model,
)

# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------

MODEL_NAME = "facebook/dinov2-large"

SEED = 123456

TEST_BATCH_SIZE = 8

DEVICE = torch_directml.device()

# ------------------------------------------------------------
# Reproducibility
# ------------------------------------------------------------

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# ------------------------------------------------------------
# Header
# ------------------------------------------------------------

print("=" * 70)
print("DAViT OFFICIAL BASELINE REPRODUCTION")
print("FULL DETECTION EVALUATION")
print("=" * 70)

print()
print("DirectML device :", DEVICE)
print("Expected GPU    : AMD Radeon RX 6800M")

print()
print("Checkpoint:")
print(CHECKPOINT_PATH)

if not os.path.exists(CHECKPOINT_PATH):
    raise FileNotFoundError(
        f"Detection checkpoint not found:\n{CHECKPOINT_PATH}"
    )

print("Checkpoint exists: YES")

# ------------------------------------------------------------
# Load processor
# ------------------------------------------------------------

print()
print("Loading DINOv2 image processor...")

processor = AutoImageProcessor.from_pretrained(MODEL_NAME)

# Exact DAViT preprocessing
processor.size["shortest_edge"] = 256
processor.crop_size["height"] = 256
processor.crop_size["width"] = 256

print("Processor loaded successfully.")
print("Shortest edge :", processor.size["shortest_edge"])
print("Crop size     :", processor.crop_size)

# ------------------------------------------------------------
# Load DINOv2
# ------------------------------------------------------------

print()
print("Loading DINOv2-large...")

vit = Dinov2Model.from_pretrained(MODEL_NAME)

print("DINOv2-large loaded successfully.")

# ------------------------------------------------------------
# Create DAViT model
# ------------------------------------------------------------

print()
print("Creating DAViT detection model...")

args = type("Args", (), {})()

args.classify_pneumonia_type = False

args.train_data_file = os.path.join(
    DATA_DIR,
    "train",
)

args.eval_data_file = os.path.join(
    DATA_DIR,
    "val",
)

args.test_data_file = os.path.join(
    DATA_DIR,
    "test",
)

model = Model(
    vit=vit,
    processor=processor,
    args=args,
    num_labels=2,
)

print("DAViT model created.")
print("Classifier classes:", model.classifier.out_features)

# ------------------------------------------------------------
# Load official detection checkpoint
# ------------------------------------------------------------

print()
print("Loading official detection checkpoint...")

load_start = time.time()

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location="cpu",
)

load_time = time.time() - load_start

print(f"Checkpoint load time: {load_time:.2f} seconds")

# Some repository checkpoints can contain a state_dict directly
# while others can contain additional information.
if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
    state_dict = checkpoint["state_dict"]
else:
    state_dict = checkpoint

print("Checkpoint entries:", len(state_dict))

# ------------------------------------------------------------
# Check compatibility
# ------------------------------------------------------------

model_state = model.state_dict()

compatible = {}
shape_mismatches = []
checkpoint_only = []

for key, value in state_dict.items():

    if key not in model_state:
        checkpoint_only.append(key)
        continue

    if model_state[key].shape != value.shape:
        shape_mismatches.append(
            (
                key,
                tuple(value.shape),
                tuple(model_state[key].shape),
            )
        )
        continue

    compatible[key] = value

missing_keys = [
    key for key in model_state
    if key not in compatible
]

print()
print("=" * 70)
print("CHECKPOINT COMPATIBILITY")
print("=" * 70)

print("Model entries       :", len(model_state))
print("Checkpoint entries  :", len(state_dict))
print("Compatible entries  :", len(compatible))
print("Shape mismatches    :", len(shape_mismatches))
print("Checkpoint-only keys:", len(checkpoint_only))
print("Missing model keys  :", len(missing_keys))

if shape_mismatches:
    print()
    print("Shape mismatches:")
    for item in shape_mismatches:
        print(item)

if checkpoint_only:
    print()
    print("Checkpoint-only keys:")
    for key in checkpoint_only:
        print(key)

if missing_keys:
    print()
    print("Missing model keys:")
    for key in missing_keys:
        print(key)

# ------------------------------------------------------------
# Load weights
# ------------------------------------------------------------

print()
print("Loading compatible detection weights...")

load_result = model.load_state_dict(
    compatible,
    strict=False,
)

print("Parameters loaded:", len(compatible))
print("Missing keys    :", len(load_result.missing_keys))
print("Unexpected keys :", len(load_result.unexpected_keys))

# ------------------------------------------------------------
# Classifier verification
# ------------------------------------------------------------

classifier_weight_shape = tuple(
    model.classifier.weight.shape
)

classifier_loaded = (
    "classifier.weight" in compatible
    and "classifier.bias" in compatible
)

print()
print("Classifier verification:")
print("Classifier shape :", classifier_weight_shape)
print("Classifier loaded:", classifier_loaded)

if classifier_weight_shape != (2, 1000):
    raise RuntimeError(
        "Unexpected classifier shape. "
        f"Expected (2, 1000), got {classifier_weight_shape}"
    )

if not classifier_loaded:
    raise RuntimeError(
        "Detection classifier weights were not loaded."
    )

# ------------------------------------------------------------
# Move model to DirectML
# ------------------------------------------------------------

print()
print("Moving model to DirectML...")

model = model.to(DEVICE)
model.eval()

print("Model device:", DEVICE)

# ------------------------------------------------------------
# Load repository test dataset
# ------------------------------------------------------------

print()
print("Loading repository TextDataset...")

dataset_start = time.time()

test_dataset = TextDataset(
    feature_processor=processor,
    args=args,
    file_type="test",
)

dataset_time = time.time() - dataset_start

print(f"Dataset load time: {dataset_time:.2f} seconds")
print("Test samples     :", len(test_dataset))

# ------------------------------------------------------------
# Verify expected dataset size
# ------------------------------------------------------------

if len(test_dataset) != 624:
    raise RuntimeError(
        f"Expected 624 test images, "
        f"but TextDataset returned {len(test_dataset)}."
    )

print("Expected test size: 624")
print("Dataset size verification: SUCCESS")

# ------------------------------------------------------------
# Manual batching
#
# We use the repository TextDataset directly so that the
# repository's image loading and preprocessing are preserved.
# ------------------------------------------------------------

print()
print("Starting full test evaluation...")
print("Batch size:", TEST_BATCH_SIZE)
print()

all_labels = []
all_predictions = []
all_probabilities = []
all_paths = []

total_start = time.time()

with torch.no_grad():

    for start_idx in range(
        0,
        len(test_dataset),
        TEST_BATCH_SIZE,
    ):

        end_idx = min(
            start_idx + TEST_BATCH_SIZE,
            len(test_dataset),
        )

        batch_items = [
            test_dataset[i]
            for i in range(start_idx, end_idx)
        ]

        pixel_values = torch.stack(
            [item[0] for item in batch_items]
        )

        labels = torch.stack(
            [item[1] for item in batch_items]
        )

        pixel_values = pixel_values.to(DEVICE)

        batch_start = time.time()

        probabilities = model(
            pixel_values=pixel_values
        )

        batch_time = time.time() - batch_start

        predictions = torch.argmax(
            probabilities,
            dim=1,
        )

        all_labels.extend(
            labels.cpu().numpy().tolist()
        )

        all_predictions.extend(
            predictions.cpu().numpy().tolist()
        )

        all_probabilities.extend(
            probabilities[:, 1]
            .detach()
            .cpu()
            .numpy()
            .tolist()
        )

        # TextDataset stores the examples internally.
        # Retrieve their paths where available.
        for idx in range(start_idx, end_idx):

            try:
                image_path = test_dataset.examples[idx][0]
            except Exception:
                image_path = ""

            all_paths.append(image_path)

        processed = end_idx

        print(
            f"Processed {processed:4d}/{len(test_dataset)} "
            f"({processed / len(test_dataset) * 100:6.2f}%) "
            f"| batch time: {batch_time:.3f}s"
        )

total_time = time.time() - total_start

# ------------------------------------------------------------
# Convert results
# ------------------------------------------------------------

y_true = np.array(all_labels)
y_pred = np.array(all_predictions)
y_prob = np.array(all_probabilities)

# ------------------------------------------------------------
# Metrics
# ------------------------------------------------------------

accuracy = accuracy_score(
    y_true,
    y_pred,
)

precision = precision_score(
    y_true,
    y_pred,
    zero_division=0,
)

recall = recall_score(
    y_true,
    y_pred,
    zero_division=0,
)

f1 = f1_score(
    y_true,
    y_pred,
    zero_division=0,
)

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=[0, 1],
)

tn, fp, fn, tp = cm.ravel()

specificity = (
    tn / (tn + fp)
    if (tn + fp) > 0
    else 0.0
)

# Original DAViT AUC calculation using hard predictions
official_auc = roc_auc_score(
    y_true,
    y_pred,
    multi_class='ovr',
    average='weighted'
)

# Additional AUC calculation using prediction probabilities
probability_auc = roc_auc_score(y_true, y_prob)

# ------------------------------------------------------------
# Results
# ------------------------------------------------------------

print()
print("=" * 70)
print("DAViT BASELINE RESULTS")
print("=" * 70)

print(f"Test samples       : {len(y_true)}")

print()
print("Accuracy            :", f"{accuracy:.6f}")
print("Precision           :", f"{precision:.6f}")
print("Recall              :", f"{recall:.6f}")
print("F1-score            :", f"{f1:.6f}")
print("Specificity         :", f"{specificity:.6f}")
print(f"Original DAViT AUC (hard predictions): {official_auc:.6f}")
print(f"Probability-based ROC-AUC: {probability_auc:.6f}")

print()
print("Confusion Matrix:")
print(cm)

print()
print("TN:", tn)
print("FP:", fp)
print("FN:", fn)
print("TP:", tp)

print()
print("Total inference time :", f"{total_time:.2f} seconds")
print(
    "Average/image         :",
    f"{total_time / len(y_true):.4f} seconds",
)

# ------------------------------------------------------------
# Save predictions
# ------------------------------------------------------------

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True,
)

print()
print("Saving predictions...")

with open(
    PREDICTION_FILE,
    "w",
    newline="",
    encoding="utf-8",
) as f:

    writer = csv.writer(f)

    writer.writerow(
        [
            "index",
            "image_path",
            "true_label",
            "predicted_label",
            "normal_probability",
            "pneumonia_probability",
        ]
    )

    for i in range(len(y_true)):

        normal_probability = (
            1.0 - y_prob[i]
        )

        writer.writerow(
            [
                i,
                all_paths[i],
                int(y_true[i]),
                int(y_pred[i]),
                normal_probability,
                y_prob[i],
            ]
        )

print("Prediction file:")
print(PREDICTION_FILE)

# ------------------------------------------------------------
# Final verification
# ------------------------------------------------------------

print()
print("=" * 70)
print("BASELINE EVALUATION VERIFICATION")
print("=" * 70)

success = (
    len(y_true) == 624
    and len(y_pred) == 624
    and len(y_prob) == 624
    and classifier_loaded
    and classifier_weight_shape == (2, 1000)
)

if success:
    print("Full 624-image baseline evaluation: SUCCESS")
else:
    print("Baseline evaluation: FAILED")

print("=" * 70)