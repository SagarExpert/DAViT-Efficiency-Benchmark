
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "chest_xray"
CHECKPOINT = (
    ROOT / "davit" / "saved_models" /
    "checkpoint-best-f1" / "davit_pneumonia_type.bin"
)

SPLITS = ["train", "val", "test"]

print("=" * 65)
print("DAViT PNEUMONIA TYPE DATASET AND CHECKPOINT AUDIT")
print("=" * 65)

# --------------------------------------------------
# 1. Inspect bacterial and viral image labels
# --------------------------------------------------

total_bacteria = 0
total_virus = 0
total_unknown = 0

for split in SPLITS:
    pneumonia_dir = DATA_DIR / split / "PNEUMONIA"

    bacteria = 0
    virus = 0
    unknown = []

    if not pneumonia_dir.exists():
        print(f"\n{split.upper()}: MISSING DIRECTORY")
        continue

    for image_path in pneumonia_dir.rglob("*"):
        if not image_path.is_file():
            continue

        if image_path.suffix.lower() != ".jpeg":
            continue

        filename = image_path.name.lower()

        if "bacteria" in filename:
            bacteria += 1
        elif "virus" in filename:
            virus += 1
        else:
            unknown.append(image_path.name)

    total = bacteria + virus + len(unknown)

    total_bacteria += bacteria
    total_virus += virus
    total_unknown += len(unknown)

    print(f"\n{split.upper()} SET")
    print("-" * 40)
    print(f"Bacterial images : {bacteria}")
    print(f"Viral images     : {virus}")
    print(f"Unknown labels   : {len(unknown)}")
    print(f"Total pneumonia  : {total}")

    if unknown:
        print("Unknown filename examples:")
        for name in unknown[:5]:
            print("  ", name)

print("\nOVERALL DATASET COUNTS")
print("-" * 40)
print(f"Total bacterial : {total_bacteria}")
print(f"Total viral     : {total_virus}")
print(f"Total unknown   : {total_unknown}")
print(f"Total pneumonia : {total_bacteria + total_virus + total_unknown}")

# --------------------------------------------------
# 2. Check official pneumonia-type checkpoint
# --------------------------------------------------

print("\nCHECKPOINT VERIFICATION")
print("-" * 40)
print("Checkpoint path:", CHECKPOINT)
print("Exists:", CHECKPOINT.exists())

if CHECKPOINT.exists():
    print(f"Checkpoint size: {CHECKPOINT.stat().st_size / (1024**3):.3f} GB")

    state_dict = torch.load(
        CHECKPOINT,
        map_location="cpu",
        weights_only=True
    )

    if isinstance(state_dict, dict) and "state_dict" in state_dict:
        state_dict = state_dict["state_dict"]

    print("Checkpoint entries:", len(state_dict))

    print("\nClassifier-related parameters:")
    for key, value in state_dict.items():
        if "classifier" in key.lower():
            if hasattr(value, "shape"):
                print(f"{key}: {tuple(value.shape)}")

    print("\nCheckpoint inspection completed.")
else:
    print("ERROR: Pneumonia-type checkpoint not found.")

# --------------------------------------------------
# 3. Compare test counts with paper
# --------------------------------------------------

print("\nPAPER TEST SET COMPARISON")
print("-" * 40)
print("Expected bacterial : 242")
print("Expected viral     : 148")
print("Expected total     : 390")

test_dir = DATA_DIR / "test" / "PNEUMONIA"

if test_dir.exists():
    test_bacteria = sum(
        1 for p in test_dir.rglob("*.jpeg")
        if "bacteria" in p.name.lower()
    )

    test_virus = sum(
        1 for p in test_dir.rglob("*.jpeg")
        if "virus" in p.name.lower()
    )

    print("\nOur test split:")
    print("Bacterial:", test_bacteria)
    print("Viral    :", test_virus)
    print("Total    :", test_bacteria + test_virus)

print("\n" + "=" * 65)
print("AUDIT COMPLETED")
print("=" * 65)
