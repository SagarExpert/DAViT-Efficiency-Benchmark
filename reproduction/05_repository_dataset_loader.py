from pathlib import Path
import sys

import torch
from transformers import AutoImageProcessor


# =========================================================
# PROJECT PATHS
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DAVIT_DIR = PROJECT_ROOT / "davit"

# Make the original DAViT repository importable
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(DAVIT_DIR))

from davit.main import TextDataset


print("=" * 60)
print("DAViT BASELINE REPRODUCTION")
print("REPOSITORY DATASET LOADER VERIFICATION")
print("=" * 60)


# =========================================================
# DATASET PATHS
# =========================================================

train_path = str(
    PROJECT_ROOT / "data" / "chest_xray" / "train"
)

val_path = str(
    PROJECT_ROOT / "data" / "chest_xray" / "val"
)

test_path = str(
    PROJECT_ROOT / "data" / "chest_xray" / "test"
)


print("\nDataset paths:")
print("Train      :", train_path)
print("Validation :", val_path)
print("Test       :", test_path)


# =========================================================
# LOAD DINOv2 IMAGE PROCESSOR
# =========================================================

print("\nLoading DINOv2 image processor...")

processor = AutoImageProcessor.from_pretrained(
    "facebook/dinov2-large"
)

print("Processor loaded successfully.")


# =========================================================
# REPOSITORY ARGUMENTS
# =========================================================

# TextDataset expects an args object.
# These are the same dataset arguments used by the
# original DAViT training/evaluation configuration.

class Args:
    train_data_file = train_path
    eval_data_file = val_path
    test_data_file = test_path
    classify_pneumonia_type = False


args = Args()


print("\nRepository arguments:")
print(
    "classify_pneumonia_type:",
    args.classify_pneumonia_type
)


# =========================================================
# CREATE REPOSITORY DATASETS
# =========================================================

print("\nCreating repository TextDataset objects...")


# Original repository training dataset
train_dataset = TextDataset(
    processor,
    args,
    file_type="train"
)


# Original repository test dataset
test_dataset = TextDataset(
    processor,
    args,
    file_type="test"
)


print("Train and test datasets created successfully.")


# =========================================================
# DATASET SIZES
# =========================================================

print("\nDataset sizes:")

print("Train :", len(train_dataset))
print("Test  :", len(test_dataset))


# =========================================================
# INSPECT ONE TRAINING SAMPLE
# =========================================================

print("\nInspecting training sample...")


sample = train_dataset[0]

print("Sample type        :", type(sample))
print("Number of elements :", len(sample))


# The repository TextDataset returns:
# (pixel_values, label)

pixel_values, label = sample


print("Pixel values shape :", pixel_values.shape)
print("Pixel values dtype :", pixel_values.dtype)

print("Label              :", label)
print("Label dtype        :", label.dtype)


# =========================================================
# CREATE DATALOADER
# =========================================================

print("\nCreating training DataLoader...")


loader = torch.utils.data.DataLoader(
    train_dataset,
    batch_size=8,
    shuffle=False,
    num_workers=0
)


batch = next(iter(loader))


# Repository DataLoader output is a tuple:
# (batch_pixel_values, batch_labels)

batch_pixel_values, batch_labels = batch


print(
    "Batch pixel_values shape :",
    batch_pixel_values.shape
)

print(
    "Batch labels shape       :",
    batch_labels.shape
)

print(
    "Batch labels             :",
    batch_labels.tolist()
)


# =========================================================
# FINAL VERIFICATION
# =========================================================

print("\n" + "=" * 60)
print("REPOSITORY DATASET LOADER VERIFICATION")
print("=" * 60)


if (
    len(train_dataset) == 5216
    and len(test_dataset) == 624
    and batch_pixel_values.shape == (8, 3, 256, 256)
    and batch_labels.shape == (8,)
):

    print(
        "Repository TextDataset verification: SUCCESS"
    )

else:

    print(
        "Repository TextDataset verification: CHECK REQUIRED"
    )


print("=" * 60)