
from pathlib import Path
import sys
import csv
import time

import torch
import torch_directml
import numpy as np
import matplotlib.pyplot as plt

from PIL import Image, ImageOps
from types import SimpleNamespace
from transformers import AutoImageProcessor, AutoModel
import torch.nn.functional as F

# --------------------------------------------------
# 1. PROJECT PATHS AND CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
DAVIT_DIR = ROOT / "davit"

sys.path.insert(0, str(DAVIT_DIR))

from model_davit import Model

MODEL_NAME = "facebook/dinov2-large"

CHECKPOINT_PATH = (
    DAVIT_DIR / "saved_models" /
    "checkpoint-best-f1" / "davit_pneumonia_type.bin"
)

TEST_PNEUMONIA_DIR = (
    ROOT / "data" / "chest_xray" / "test" / "PNEUMONIA"
)

OUTPUT_DIR = ROOT / "execution_logs" / "gradcam_type"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SUMMARY_CSV = OUTPUT_DIR / "gradcam_sample_summary.csv"

BATCH_SIZE = 8

CLASS_NAMES = {
    0: "Bacterial",
    1: "Viral"
}

# --------------------------------------------------
# 2. DEVICE
# --------------------------------------------------

DEVICE = torch_directml.device()

print("=" * 70)
print("DAViT PNEUMONIA TYPE GRAD-CAM GENERATION")
print("=" * 70)

print("Device:", DEVICE)
print("Checkpoint:", CHECKPOINT_PATH)
print("Test directory:", TEST_PNEUMONIA_DIR)
print("Output directory:", OUTPUT_DIR)

if not CHECKPOINT_PATH.exists():
    raise FileNotFoundError(CHECKPOINT_PATH)

if not TEST_PNEUMONIA_DIR.exists():
    raise FileNotFoundError(TEST_PNEUMONIA_DIR)

# --------------------------------------------------
# 3. COLLECT TEST IMAGE PATHS
# --------------------------------------------------

print("\nCollecting test images...")

valid_extensions = {".jpg", ".jpeg", ".png"}

image_paths = sorted([
    path
    for path in TEST_PNEUMONIA_DIR.iterdir()
    if path.is_file()
    and path.suffix.lower() in valid_extensions
])

def get_actual_label(path):

    filename = path.name.lower()

    if "bacteria" in filename:
        return 0

    if "virus" in filename:
        return 1

    raise ValueError(
        f"Unknown pneumonia type in filename: {path.name}"
    )

samples = []

for path in image_paths:

    samples.append({
        "path": path,
        "actual": get_actual_label(path)
    })

print("Total images:", len(samples))

if len(samples) != 390:
    raise ValueError(
        f"Expected 390 images, found {len(samples)}"
    )

# --------------------------------------------------
# 4. LOAD PROCESSOR AND DAViT MODEL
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
# 5. LOAD OFFICIAL CHECKPOINT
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
# 6. IDENTIFY LAST CONVOLUTIONAL LAYER
# --------------------------------------------------

print("\nIdentifying DAViT convolutional layers...")

conv_layers = [
    (name, module)
    for name, module in model.named_modules()
    if isinstance(module, torch.nn.Conv2d)
]

if not conv_layers:
    raise RuntimeError(
        "No Conv2d layers found in DAViT model."
    )

for name, layer in conv_layers:
    print(
        f"{name}: "
        f"{layer.in_channels} -> {layer.out_channels}"
    )

# Last convolutional layer in DAViT CNN block
TARGET_LAYER_NAME, TARGET_LAYER = conv_layers[-1]

print("\nSelected Grad-CAM target layer:")
print(TARGET_LAYER_NAME)

# --------------------------------------------------
# 7. GRAD-CAM HOOKS
# --------------------------------------------------

activations = {}
gradients = {}

def forward_hook(module, inputs, output):

    activations["value"] = output

    def save_gradient(gradient):
        gradients["value"] = gradient.detach()

    if output.requires_grad:
        output.register_hook(save_gradient)

hook_handle = TARGET_LAYER.register_forward_hook(
    forward_hook
)

# --------------------------------------------------
# 8. RUN FRESH INFERENCE
# --------------------------------------------------

print("\nRunning fresh inference to select representative cases...")

selected = {
    "correct_bacterial": None,
    "correct_viral": None,
    "bacterial_as_viral": None,
    "viral_as_bacterial": None
}

prediction_records = []

start_time = time.time()

with torch.no_grad():

    for start in range(0, len(samples), BATCH_SIZE):

        batch_samples = samples[
            start:start + BATCH_SIZE
        ]

        images = []

        for sample in batch_samples:

            image = Image.open(
                sample["path"]
            ).convert("RGB")

            images.append(image)

        processed = processor(
            images=images,
            return_tensors="pt"
        )

        pixel_values = processed["pixel_values"].to(DEVICE)

        probabilities = model(
            pixel_values=pixel_values
        )

        predictions = torch.argmax(
            probabilities,
            dim=1
        ).cpu().tolist()

        viral_probabilities = (
            probabilities[:, 1].cpu().tolist()
        )

        for index, sample in enumerate(batch_samples):

            actual = sample["actual"]
            predicted = int(predictions[index])

            record = {
                "path": sample["path"],
                "actual": actual,
                "predicted": predicted,
                "viral_probability": float(
                    viral_probabilities[index]
                )
            }

            prediction_records.append(record)

            if actual == 0 and predicted == 0:
                key = "correct_bacterial"

            elif actual == 1 and predicted == 1:
                key = "correct_viral"

            elif actual == 0 and predicted == 1:
                key = "bacterial_as_viral"

            else:
                key = "viral_as_bacterial"

            if selected[key] is None:
                selected[key] = record

        processed_count = min(
            start + BATCH_SIZE,
            len(samples)
        )

        if processed_count % 40 == 0 or processed_count == len(samples):
            print(
                f"Processed {processed_count}/{len(samples)} images"
            )

inference_time = time.time() - start_time

print("\nFresh inference completed.")
print(f"Inference time: {inference_time:.2f} seconds")

# --------------------------------------------------
# 9. VERIFY SELECTED CASES
# --------------------------------------------------

print("\nSelected Grad-CAM samples:")

for key, record in selected.items():

    if record is None:
        print(f"{key}: NOT FOUND")
        continue

    print(
        f"{key}: {record['path'].name} | "
        f"Actual: {CLASS_NAMES[record['actual']]} | "
        f"Predicted: {CLASS_NAMES[record['predicted']]}"
    )

if all(record is None for record in selected.values()):
    raise RuntimeError("No Grad-CAM samples selected.")

# --------------------------------------------------
# 10. GRAD-CAM GENERATION FUNCTION
# --------------------------------------------------

def generate_gradcam(record, output_name):

    image_path = record["path"]

    image = Image.open(
        image_path
    ).convert("RGB")

    processed = processor(
        images=image,
        return_tensors="pt"
    )

    pixel_values = processed["pixel_values"].to(DEVICE)

    model.zero_grad()

    activations.clear()
    gradients.clear()

    # Gradients must remain enabled for Grad-CAM
    probabilities = model(
        pixel_values=pixel_values
    )

    predicted_class = int(
        torch.argmax(probabilities, dim=1).item()
    )

    confidence = float(
        probabilities[0, predicted_class].item()
    )

    # Explain the model's predicted class
    score = probabilities[0, predicted_class]

    score.backward()

    if "value" not in activations:
        raise RuntimeError(
            "Grad-CAM activation was not captured."
        )

    if "value" not in gradients:
        raise RuntimeError(
            "Grad-CAM gradients were not captured. "
            "The current device may not support this backward hook."
        )

    activation = activations["value"].detach()
    gradient = gradients["value"].detach()

    # Global average pooling of gradients
    weights = torch.mean(
        gradient,
        dim=(2, 3),
        keepdim=True
    )

    # Weighted combination of feature maps
    cam = torch.sum(
        weights * activation,
        dim=1
    )

    cam = F.relu(cam)

    # Resize CAM to input image resolution
    cam = F.interpolate(
        cam.unsqueeze(1),
        size=(
            pixel_values.shape[-2],
            pixel_values.shape[-1]
        ),
        mode="bilinear",
        align_corners=False
    )

    cam = cam[0, 0].cpu().numpy()

    # Normalize CAM between 0 and 1
    cam_min = cam.min()
    cam_max = cam.max()

    if cam_max > cam_min:
        cam = (cam - cam_min) / (cam_max - cam_min)
    else:
        cam = np.zeros_like(cam)

    # Prepare original image for visualization
    height, width = cam.shape

    display_image = ImageOps.fit(
        image,
        (width, height),
        method=Image.Resampling.BICUBIC
    )

    display_image = np.asarray(display_image)

    actual_name = CLASS_NAMES[record["actual"]]
    predicted_name = CLASS_NAMES[predicted_class]

    # --------------------------------------------------
    # 11. SAVE ORIGINAL, HEATMAP AND OVERLAY
    # --------------------------------------------------

    fig, axes = plt.subplots(
        1, 3,
        figsize=(15, 5)
    )

    axes[0].imshow(display_image)
    axes[0].set_title("Original Chest X-Ray")
    axes[0].axis("off")

    axes[1].imshow(
        cam,
        cmap="jet",
        vmin=0,
        vmax=1
    )
    axes[1].set_title("Grad-CAM Heatmap")
    axes[1].axis("off")

    axes[2].imshow(display_image)
    axes[2].imshow(
        cam,
        cmap="jet",
        alpha=0.45,
        vmin=0,
        vmax=1
    )

    axes[2].set_title(
        "Grad-CAM Overlay"
    )
    axes[2].axis("off")

    fig.suptitle(
        f"Actual: {actual_name} | "
        f"Predicted: {predicted_name} | "
        f"Confidence: {confidence:.4f}",
        fontsize=13
    )

    plt.tight_layout()

    output_path = OUTPUT_DIR / output_name

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    model.zero_grad()

    return {
        "file": image_path.name,
        "actual": actual_name,
        "predicted": predicted_name,
        "confidence": confidence,
        "output": str(output_path)
    }

# --------------------------------------------------
# 12. GENERATE SELECTED GRAD-CAM IMAGES
# --------------------------------------------------

print("\n" + "=" * 70)
print("GENERATING GRAD-CAM VISUALIZATIONS")
print("=" * 70)

output_names = {
    "correct_bacterial":
        "01_correct_bacterial.png",

    "correct_viral":
        "02_correct_viral.png",

    "bacterial_as_viral":
        "03_bacterial_misclassified_as_viral.png",

    "viral_as_bacterial":
        "04_viral_misclassified_as_bacterial.png"
}

results = []

for key, record in selected.items():

    if record is None:
        print(f"\nSkipping {key}: no matching sample.")
        continue

    print(f"\nGenerating: {key}")

    result = generate_gradcam(
        record,
        output_names[key]
    )

    results.append(result)

    print("Saved:", result["output"])
    print("Actual:", result["actual"])
    print("Predicted:", result["predicted"])
    print("Confidence:", f"{result['confidence']:.4f}")

# --------------------------------------------------
# 13. SAVE SUMMARY CSV
# --------------------------------------------------

with open(
    SUMMARY_CSV,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "file",
            "actual",
            "predicted",
            "confidence",
            "output"
        ]
    )

    writer.writeheader()
    writer.writerows(results)

# Remove hook
hook_handle.remove()

# --------------------------------------------------
# 14. FINAL VERIFICATION
# --------------------------------------------------

print("\n" + "=" * 70)
print("GRAD-CAM GENERATION SUMMARY")
print("=" * 70)

print("Test images evaluated:", len(prediction_records))
print("Grad-CAM images generated:", len(results))

for result in results:
    print("\nImage:", result["file"])
    print("Actual:", result["actual"])
    print("Predicted:", result["predicted"])
    print("Output:", result["output"])

print("\nSummary CSV:", SUMMARY_CSV)

print("\nGrad-CAM generation completed.")
print("=" * 70)
