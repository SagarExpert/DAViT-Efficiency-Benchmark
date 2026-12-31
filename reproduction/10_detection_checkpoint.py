from pathlib import Path
import sys
import time
from types import SimpleNamespace

import torch
import torch_directml
from transformers import AutoImageProcessor, AutoModel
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
print("DETECTION CHECKPOINT VERIFICATION")
print("=" * 60)


# =========================================================
# DEVICE
# =========================================================

device = torch_directml.device()

print("\nDirectML device :", device)
print("Expected GPU    : AMD Radeon RX 6800M")


# =========================================================
# CORRECT DETECTION CHECKPOINT
# =========================================================

checkpoint_path = (
    DAVIT_DIR
    / "saved_models"
    / "checkpoint-best-f1"
    / "davit_pneumonia_detection.bin"
)

print("\nDetection checkpoint:")
print(checkpoint_path)

if not checkpoint_path.exists():
    raise FileNotFoundError(
        f"Detection checkpoint not found:\n{checkpoint_path}"
    )

print(
    "Checkpoint size:",
    f"{checkpoint_path.stat().st_size / (1024 ** 3):.2f} GB"
)


# =========================================================
# PROCESSOR
# =========================================================

print("\nLoading DINOv2 image processor...")

processor = AutoImageProcessor.from_pretrained(
    "facebook/dinov2-large"
)

# Exact DAViT preprocessing
processor.size["shortest_edge"] = 256
processor.crop_size["height"] = 256
processor.crop_size["width"] = 256

print("Processor loaded successfully.")


# =========================================================
# DINOv2
# =========================================================

print("\nLoading DINOv2-large...")

vit = AutoModel.from_pretrained(
    "facebook/dinov2-large"
)

vit = vit.to(device)
vit.eval()

print("DINOv2-large loaded successfully.")


# =========================================================
# DAViT MODEL
# =========================================================

args = SimpleNamespace(
    classify_pneumonia_type=False
)

print("\nCreating 2-class DAViT detection model...")

model = Model(
    vit=vit,
    processor=processor,
    args=args,
    num_labels=2
)

model = model.to(device)
model.eval()

print("DAViT detection model created.")


print(
    "Classifier output classes:",
    model.classifier.out_features
)


# =========================================================
# LOAD CHECKPOINT
# =========================================================

print("\nLoading detection checkpoint...")

start_time = time.perf_counter()

checkpoint = torch.load(
    checkpoint_path,
    map_location="cpu"
)

load_time = time.perf_counter() - start_time

print(
    f"Checkpoint load time: {load_time:.2f} seconds"
)

print(
    "Checkpoint entries:",
    len(checkpoint)
)


# =========================================================
# CHECK COMPATIBILITY
# =========================================================

model_state = model.state_dict()

compatible_state = {}
shape_mismatches = []
checkpoint_only = []

for key, checkpoint_tensor in checkpoint.items():

    if key not in model_state:

        checkpoint_only.append(key)
        continue

    if checkpoint_tensor.shape == model_state[key].shape:

        compatible_state[key] = checkpoint_tensor

    else:

        shape_mismatches.append(
            (
                key,
                tuple(checkpoint_tensor.shape),
                tuple(model_state[key].shape)
            )
        )


print("\n" + "=" * 60)
print("DETECTION CHECKPOINT COMPATIBILITY")
print("=" * 60)

print(
    "Model entries            :",
    len(model_state)
)

print(
    "Checkpoint entries       :",
    len(checkpoint)
)

print(
    "Compatible entries       :",
    len(compatible_state)
)

print(
    "Shape mismatches         :",
    len(shape_mismatches)
)

print(
    "Checkpoint-only keys     :",
    len(checkpoint_only)
)


if shape_mismatches:

    print("\nShape mismatches:")

    for key, checkpoint_shape, model_shape in shape_mismatches:

        print(
            f"  {key}: "
            f"checkpoint={checkpoint_shape}, "
            f"model={model_shape}"
        )


# =========================================================
# LOAD COMPATIBLE WEIGHTS
# =========================================================

print("\nLoading compatible detection weights...")

load_result = model.load_state_dict(
    compatible_state,
    strict=False
)

print(
    "Parameters loaded:",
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
# CLASSIFIER VERIFICATION
# =========================================================

print("\nClassifier verification:")

classifier_weight = model.classifier.weight

print(
    "Classifier shape:",
    tuple(classifier_weight.shape)
)

classifier_loaded = (
    "classifier.weight" in compatible_state
    and "classifier.bias" in compatible_state
)

print(
    "Classifier loaded:",
    classifier_loaded
)


# =========================================================
# REAL TEST IMAGE
# =========================================================

image_path = (
    PROJECT_ROOT
    / "data"
    / "chest_xray"
    / "test"
    / "NORMAL"
    / "IM-0001-0001.jpeg"
)

print("\nTest image:")
print(image_path)

image = Image.open(
    image_path
).convert("RGB")


# =========================================================
# PREPROCESS
# =========================================================

inputs = processor(
    images=image,
    return_tensors="pt"
)

pixel_values = inputs[
    "pixel_values"
].to(device)

print(
    "Input shape:",
    pixel_values.shape
)


# =========================================================
# INFERENCE
# =========================================================

print("\nRunning trained detection model...")

with torch.no_grad():

    start_time = time.perf_counter()

    probabilities = model(
        pixel_values=pixel_values
    )

    inference_time = (
        time.perf_counter() - start_time
    )


# =========================================================
# RESULT
# =========================================================

prediction = torch.argmax(
    probabilities,
    dim=1
).item()

print("\nDetection output:")

print(
    "Probabilities:",
    probabilities
)

print(
    "Probability sum:",
    probabilities.sum(dim=1)
)

print(
    "Prediction:",
    prediction
)

print(
    "Predicted label:",
    "NORMAL"
    if prediction == 0
    else "PNEUMONIA"
)

print(
    "Inference time:",
    f"{inference_time:.3f} seconds"
)


# =========================================================
# FINAL CHECK
# =========================================================

print("\n" + "=" * 60)
print("DETECTION CHECKPOINT VERIFICATION")
print("=" * 60)

if (
    len(shape_mismatches) == 0
    and len(compatible_state) == len(model_state)
    and classifier_loaded
    and probabilities.shape == (1, 2)
):

    print(
        "Detection checkpoint verification: SUCCESS"
    )

else:

    print(
        "Detection checkpoint verification: CHECK REQUIRED"
    )

print("=" * 60)