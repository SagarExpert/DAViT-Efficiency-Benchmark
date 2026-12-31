from pathlib import Path
import sys
import time
from types import SimpleNamespace

import torch
import torch_directml
from transformers import AutoImageProcessor, AutoModel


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
print("COMPLETE DAViT MODEL VERIFICATION")
print("=" * 60)


# =========================================================
# DEVICE
# =========================================================

device = torch_directml.device()

print("\nDirectML device :", device)
print("Expected GPU    : AMD Radeon RX 6800M")


# =========================================================
# DINOv2 PROCESSOR
# =========================================================

print("\nLoading DINOv2 image processor...")

processor = AutoImageProcessor.from_pretrained(
    "facebook/dinov2-large"
)

# Match the preprocessing used by DAViT.
processor.size["shortest_edge"] = 256
processor.crop_size["height"] = 256
processor.crop_size["width"] = 256

print("Processor loaded successfully.")


# =========================================================
# DINOv2 MODEL
# =========================================================

print("\nLoading DINOv2-large...")

vit = AutoModel.from_pretrained(
    "facebook/dinov2-large"
)

vit = vit.to(device)
vit.eval()

print("DINOv2-large loaded successfully.")


# =========================================================
# DAViT ARGUMENTS
# =========================================================

args = SimpleNamespace(
    classify_pneumonia_type=False
)


# =========================================================
# CREATE DAViT MODEL
# =========================================================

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
# MODEL COMPONENTS
# =========================================================

print("\nDAViT model components:")

print("Vision Transformer :", type(model.vit).__name__)
print("CNN                 :", type(model.cnn).__name__)
print("Average Pool        :", type(model.avgpool).__name__)
print("FC                  :", type(model.fc).__name__)
print("Classifier          :", type(model.classifier).__name__)

print("\nClassifier output classes:", model.classifier.out_features)


# =========================================================
# LOAD REAL CHEST X-RAY
# =========================================================

image_path = (
    PROJECT_ROOT
    / "data"
    / "chest_xray"
    / "test"
    / "NORMAL"
    / "IM-0001-0001.jpeg"
)

print("\nInput image:")
print(image_path)

if not image_path.exists():
    raise FileNotFoundError(
        f"Input image not found: {image_path}"
    )


# =========================================================
# PREPROCESS IMAGE
# =========================================================

from PIL import Image

image = Image.open(image_path).convert("RGB")

inputs = processor(
    images=image,
    return_tensors="pt"
)

pixel_values = inputs["pixel_values"].to(device)

print("\nInput tensor:")
print("Shape :", pixel_values.shape)
print("Dtype :", pixel_values.dtype)
print("Device:", pixel_values.device)


# =========================================================
# DAViT FORWARD PASS
# =========================================================

print("\nRunning complete DAViT forward pass...")

with torch.no_grad():

    start_time = time.perf_counter()

    probabilities = model(
        pixel_values=pixel_values
    )

    forward_time = time.perf_counter() - start_time


# =========================================================
# OUTPUT
# =========================================================

print("\nDAViT output:")

print("Output shape :", probabilities.shape)
print("Output dtype :", probabilities.dtype)
print("Forward time :", f"{forward_time:.3f} seconds")

print("\nProbabilities:")
print(probabilities)

print(
    "Probability sum:",
    probabilities.sum(dim=1)
)


# =========================================================
# PREDICTION
# =========================================================

prediction = torch.argmax(
    probabilities,
    dim=1
)

print("\nPrediction:")
print("Predicted class:", prediction.item())

if prediction.item() == 0:
    print("Predicted label: NORMAL")
else:
    print("Predicted label: PNEUMONIA")


# =========================================================
# FINAL VERIFICATION
# =========================================================

print("\n" + "=" * 60)
print("DAViT MODEL VERIFICATION")
print("=" * 60)


if (
    probabilities.shape == (1, 2)
    and torch.allclose(
        probabilities.sum(dim=1),
        torch.ones(1, device=device),
        atol=1e-4
    )
):

    print("Complete DAViT forward pass: SUCCESS")

else:

    print("Complete DAViT forward pass: CHECK REQUIRED")


print("=" * 60)