from pathlib import Path


print("=" * 60)
print("DAViT BASELINE REPRODUCTION")
print("DATASET STRUCTURE VERIFICATION")
print("=" * 60)

# Repository root
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Dataset directories
train_dir = PROJECT_ROOT / "data" / "chest_xray" / "train"
val_dir = PROJECT_ROOT / "data" / "chest_xray" / "val"
test_dir = PROJECT_ROOT / "data" / "chest_xray" / "test"


def count_images(directory):
    """Count JPEG/PNG images recursively."""
    if not directory.exists():
        return 0

    return sum(
        1
        for file in directory.rglob("*")
        if file.is_file()
        and file.suffix.lower() in {".jpeg", ".jpg", ".png"}
    )


print("\nDataset root:")
print(PROJECT_ROOT / "data" / "chest_xray")

print("\nDirectory existence:")
print("Train:", train_dir.exists())
print("Validation:", val_dir.exists())
print("Test:", test_dir.exists())


print("\nImage counts:")

for name, directory in [
    ("Train", train_dir),
    ("Validation", val_dir),
    ("Test", test_dir),
]:
    print(f"\n{name}")

    for class_name in ["NORMAL", "PNEUMONIA"]:
        class_dir = directory / class_name
        count = count_images(class_dir)

        print(f"  {class_name:10s}: {count}")

    print(f"  {'TOTAL':10s}: {count_images(directory)}")


total_train = count_images(train_dir)
total_val = count_images(val_dir)
total_test = count_images(test_dir)
total_dataset = total_train + total_val + total_test


print("\n" + "=" * 60)
print("DATASET SUMMARY")
print("=" * 60)

print("Train samples     :", total_train)
print("Validation samples:", total_val)
print("Test samples      :", total_test)
print("Total samples     :", total_dataset)

print("=" * 60)

if (
    total_train == 5216
    and total_val == 16
    and total_test == 624
    and total_dataset == 5856
):
    print("Dataset verification: SUCCESS")
else:
    print("Dataset verification: CHECK REQUIRED")

print("=" * 60)