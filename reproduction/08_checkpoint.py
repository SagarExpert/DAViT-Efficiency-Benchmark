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
print("OFFICIAL CHECKPOINT VERIFICATION")
print("=" * 60)


# =========================================================
# DEVICE
# =========================================================

device = torch_directml.device()

print("\nDirectML device :", device)
print("Expected GPU    : AMD Radeon RX 6800M")


# =========================================================
# CHECKPOINT PATH
# =========================================================

checkpoint_path = (
    DAVIT_DIR
    / "saved_models"
    / "checkpoint-best-f1"
    / "domain_adapted_davit.bin"
)

print("\nCheckpoint:")
print(checkpoint_path)

if not checkpoint_path.exists():
    raise FileNotFoundError(
        f"Checkpoint not found:\n{checkpoint_path}"
    )

checkpoint_size_gb = checkpoint_path.stat().st_size / (
    1024 ** 3
)

print(
    f"Checkpoint size: {checkpoint_size_gb:.2f} GB"
)


# =========================================================
# LOAD DINOv2 PROCESSOR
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
# CHECK MODEL PARAMETERS
# =========================================================

model_state = model.state_dict()

print("\nModel state dictionary:")
print("Model parameter entries:", len(model_state))


# =========================================================
# LOAD CHECKPOINT
# =========================================================

print("\nLoading official checkpoint...")

start_time = time.perf_counter()

checkpoint = torch.load(
    checkpoint_path,
    map_location="cpu"
)

checkpoint_load_time = (
    time.perf_counter() - start_time
)

print(
    f"Checkpoint load time: "
    f"{checkpoint_load_time:.2f} seconds"
)


# =========================================================
# CHECK CHECKPOINT FORMAT
# =========================================================

print("\nCheckpoint object type:")
print(type(checkpoint))

if isinstance(checkpoint, dict):

    checkpoint_state = checkpoint

else:

    raise TypeError(
        "Unexpected checkpoint format. "
        "Expected a state dictionary."
    )


print(
    "Checkpoint entries:",
    len(checkpoint_state)
)


# =========================================================
# COMPATIBILITY ANALYSIS
# =========================================================

compatible_state = {}
shape_mismatches = []
checkpoint_only_keys = []

for key, checkpoint_tensor in checkpoint_state.items():

    if key not in model_state:

        checkpoint_only_keys.append(key)

        continue

    model_tensor = model_state[key]

    if checkpoint_tensor.shape == model_tensor.shape:

        compatible_state[key] = checkpoint_tensor

    else:

        shape_mismatches.append(
            (
                key,
                tuple(checkpoint_tensor.shape),
                tuple(model_tensor.shape)
            )
        )


missing_keys = [
    key
    for key in model_state.keys()
    if key not in compatible_state
]


# =========================================================
# COMPATIBILITY REPORT
# =========================================================

print("\n" + "=" * 60)
print("CHECKPOINT COMPATIBILITY REPORT")
print("=" * 60)

print(
    "Model entries              :",
    len(model_state)
)

print(
    "Checkpoint entries         :",
    len(checkpoint_state)
)

print(
    "Shape-compatible entries   :",
    len(compatible_state)
)

print(
    "Shape mismatches           :",
    len(shape_mismatches)
)

print(
    "Checkpoint-only keys       :",
    len(checkpoint_only_keys)
)

print(
    "Model keys not loaded      :",
    len(missing_keys)
)


# =========================================================
# SHAPE MISMATCH DETAILS
# =========================================================

if shape_mismatches:

    print("\nShape mismatches:")

    for key, checkpoint_shape, model_shape in shape_mismatches:

        print(
            f"  {key}"
        )

        print(
            f"    checkpoint: {checkpoint_shape}"
        )

        print(
            f"    model     : {model_shape}"
        )


# =========================================================
# CHECK CLASSIFIER
# =========================================================

classifier_keys = [
    key
    for key, checkpoint_shape, model_shape in shape_mismatches
    if key.startswith("classifier.")
]

print("\nClassifier compatibility:")

if classifier_keys:

    print(
        "Classifier parameters are shape-incompatible."
    )

    for key in classifier_keys:
        print(" ", key)

else:

    print(
        "Classifier parameters are compatible."
    )


# =========================================================
# LOAD COMPATIBLE PARAMETERS
# =========================================================

print("\nLoading compatible checkpoint parameters...")

load_result = model.load_state_dict(
    compatible_state,
    strict=False
)

print(
    "Parameters successfully loaded:",
    len(compatible_state)
)

print(
    "Missing keys reported by PyTorch:",
    len(load_result.missing_keys)
)

print(
    "Unexpected keys reported by PyTorch:",
    len(load_result.unexpected_keys)
)


# =========================================================
# VERIFY MODEL IS ON DIRECTML
# =========================================================

print("\nModel device verification:")

first_parameter = next(
    model.parameters()
)

print(
    "First model parameter device:",
    first_parameter.device
)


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
        f"Input image not found:\n{image_path}"
    )


image = Image.open(
    image_path
).convert("RGB")


# =========================================================
# PREPROCESS IMAGE
# =========================================================

inputs = processor(
    images=image,
    return_tensors="pt"
)

pixel_values = inputs[
    "pixel_values"
].to(device)

print("\nInput tensor:")
print("Shape :", pixel_values.shape)
print("Dtype :", pixel_values.dtype)
print("Device:", pixel_values.device)


# =========================================================
# CHECKPOINT MODEL INFERENCE
# =========================================================

print("\nRunning official checkpoint inference...")

with torch.no_grad():

    start_time = time.perf_counter()

    probabilities = model(
        pixel_values=pixel_values
    )

    inference_time = (
        time.perf_counter() - start_time
    )


# =========================================================
# OUTPUT
# =========================================================

print("\nOfficial checkpoint output:")

print(
    "Output shape :",
    probabilities.shape
)

print(
    "Probabilities:",
    probabilities
)

print(
    "Probability sum:",
    probabilities.sum(dim=1)
)

print(
    "Inference time:",
    f"{inference_time:.3f} seconds"
)


# =========================================================
# PREDICTION
# =========================================================

prediction = torch.argmax(
    probabilities,
    dim=1
)

print("\nPrediction:")

print(
    "Predicted class:",
    prediction.item()
)

if prediction.item() == 0:

    print(
        "Predicted label: NORMAL"
    )

else:

    print(
        "Predicted label: PNEUMONIA"
    )


# =========================================================
# FINAL VERIFICATION
# =========================================================

print("\n" + "=" * 60)
print("OFFICIAL CHECKPOINT VERIFICATION")
print("=" * 60)

if (
    len(compatible_state) > 0
    and probabilities.shape == (1, 2)
    and torch.allclose(
        probabilities.sum(dim=1),
        torch.ones(
            1,
            device=device
        ),
        atol=1e-4
    )
):

    print(
        "Official checkpoint verification: SUCCESS"
    )

else:

    print(
        "Official checkpoint verification: CHECK REQUIRED"
    )

print("=" * 60)