from pathlib import Path
import sys
import time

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


print("=" * 60)
print("DAViT BASELINE REPRODUCTION")
print("DINOV2-LARGE VERIFICATION")
print("=" * 60)


# =========================================================
# DIRECTML DEVICE
# =========================================================

device = torch_directml.device()

print("\nDirectML device :", device)
print("Expected GPU    : AMD Radeon RX 6800M")


# =========================================================
# LOAD DINOv2 PROCESSOR
# =========================================================

print("\nLoading DINOv2 image processor...")

processor = AutoImageProcessor.from_pretrained(
    "facebook/dinov2-large"
)

# DAViT explicitly uses a 256 x 256 crop size.
processor.size["shortest_edge"] = 256
processor.crop_size["height"] = 256
processor.crop_size["width"] = 256

print("Processor loaded successfully.")


# =========================================================
# LOAD DINOv2-LARGE
# =========================================================

print("\nLoading DINOv2-large model...")

start_time = time.perf_counter()

model = AutoModel.from_pretrained(
    "facebook/dinov2-large"
)

model = model.to(device)
model.eval()

load_time = time.perf_counter() - start_time

print("DINOv2-large loaded successfully.")
print(f"Model loading time: {load_time:.2f} seconds")


# =========================================================
# MODEL INFORMATION
# =========================================================

print("\nDINOv2 model configuration:")

print("Hidden size :", model.config.hidden_size)
print("Image size  :", model.config.image_size)
print("Patch size  :", model.config.patch_size)


# =========================================================
# LOAD A REAL CHEST X-RAY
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

    print("\nSpecified image was not found.")

    # Find the first available JPEG as fallback
    candidates = list(
        (
            PROJECT_ROOT
            / "data"
            / "chest_xray"
            / "test"
        ).rglob("*.jpeg")
    )

    if not candidates:
        raise FileNotFoundError(
            "No JPEG images were found in the test dataset."
        )

    image_path = candidates[0]

    print("Using first available test image:")
    print(image_path)


image = Image.open(image_path).convert("RGB")

print("Original image size:", image.size)
print("Image mode         :", image.mode)


# =========================================================
# DINOv2 PREPROCESSING
# =========================================================

print("\nProcessing image...")

inputs = processor(
    images=image,
    return_tensors="pt"
)

pixel_values = inputs["pixel_values"].to(device)

print("Processed tensor shape :", pixel_values.shape)
print("Processed tensor dtype :", pixel_values.dtype)
print("Processed tensor device:", pixel_values.device)


# =========================================================
# DINOv2 FORWARD PASS
# =========================================================

print("\nRunning DINOv2 forward pass...")

with torch.no_grad():

    start_time = time.perf_counter()

    outputs = model(
        pixel_values=pixel_values
    )

    forward_time = time.perf_counter() - start_time


# =========================================================
# OUTPUT VERIFICATION
# =========================================================

last_hidden_state = outputs.last_hidden_state

print("\nDINOv2 output:")
print("Output shape :", last_hidden_state.shape)
print("Output dtype :", last_hidden_state.dtype)
print("Forward time :", f"{forward_time:.3f} seconds")


# =========================================================
# PATCH TOKEN ANALYSIS
# =========================================================

batch_size = last_hidden_state.shape[0]
number_of_tokens = last_hidden_state.shape[1]
hidden_size = last_hidden_state.shape[2]

number_of_patch_tokens = number_of_tokens - 1

patch_grid_size = int(
    number_of_patch_tokens ** 0.5
)

print("\nToken analysis:")
print("Batch size          :", batch_size)
print("Total tokens        :", number_of_tokens)
print("CLS token           :", 1)
print("Patch tokens        :", number_of_patch_tokens)
print("Patch grid          :", f"{patch_grid_size} × {patch_grid_size}")
print("Hidden dimension    :", hidden_size)


# =========================================================
# VERIFY DAViT INPUT REPRESENTATION
# =========================================================

patch_tokens = last_hidden_state[:, 1:, :]

print("\nDAViT patch-token representation:")
print("Before reshape :", patch_tokens.shape)


patch_feature_map = patch_tokens.reshape(
    batch_size,
    patch_grid_size,
    patch_grid_size,
    hidden_size
)

patch_feature_map = patch_feature_map.permute(
    0,
    3,
    1,
    2
)

print(
    "After CNN-format reshape :",
    patch_feature_map.shape
)


# =========================================================
# FINAL VERIFICATION
# =========================================================

print("\n" + "=" * 60)
print("DINOV2-LARGE VERIFICATION")
print("=" * 60)


expected_output = (
    batch_size == 1
    and number_of_tokens == 325
    and hidden_size == 1024
    and patch_feature_map.shape == (1, 1024, 18, 18)
)


if expected_output:
    print("DINOv2-large verification: SUCCESS")
    print("Expected DAViT feature map: [1, 1024, 18, 18]")
else:
    print("DINOv2-large verification: CHECK REQUIRED")


print("=" * 60)