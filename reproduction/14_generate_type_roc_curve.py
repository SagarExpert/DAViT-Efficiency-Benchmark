
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    roc_curve,
    roc_auc_score
)

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

CSV_PATH = (
    ROOT / "execution_logs" /
    "DAViT_pneumonia_type_predictions.csv"
)

OUTPUT_PATH = (
    ROOT / "execution_logs" /
    "DAViT_pneumonia_type_ROC_curve.png"
)

print("=" * 65)
print("DAViT PNEUMONIA TYPE ROC CURVE GENERATION")
print("=" * 65)

# --------------------------------------------------
# 2. LOAD SAVED PREDICTIONS
# --------------------------------------------------

if not CSV_PATH.exists():
    raise FileNotFoundError(
        f"Prediction CSV not found: {CSV_PATH}"
    )

df = pd.read_csv(CSV_PATH)

required_columns = [
    "actual_label",
    "viral_probability"
]

for column in required_columns:
    if column not in df.columns:
        raise ValueError(
            f"Missing required column: {column}"
        )

y_true = df["actual_label"].to_numpy()
y_score = df["viral_probability"].to_numpy()

print("Loaded predictions:", len(df))
print("Bacterial samples:", sum(y_true == 0))
print("Viral samples:", sum(y_true == 1))

# --------------------------------------------------
# 3. CALCULATE ROC CURVE
# --------------------------------------------------

fpr, tpr, thresholds = roc_curve(
    y_true,
    y_score,
    pos_label=1
)

auc_value = roc_auc_score(
    y_true,
    y_score
)

print(f"\nProbability-based ROC-AUC: {auc_value:.6f}")

# --------------------------------------------------
# 4. PLOT ROC CURVE
# --------------------------------------------------

plt.figure(figsize=(8, 7))

plt.plot(
    fpr,
    tpr,
    linewidth=2.5,
    label=f"DAViT (AUC = {auc_value:.4f})"
)

# Random classifier reference
plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    linewidth=1.5,
    label="Random Classifier (AUC = 0.50)"
)

plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])

plt.xlabel(
    "False Positive Rate",
    fontsize=12
)

plt.ylabel(
    "True Positive Rate",
    fontsize=12
)

plt.title(
    "ROC Curve - DAViT Pneumonia Type Classification",
    fontsize=14,
    fontweight="bold"
)

plt.legend(
    loc="lower right",
    fontsize=10
)

plt.grid(
    True,
    linestyle=":",
    alpha=0.5
)

plt.tight_layout()

# --------------------------------------------------
# 5. SAVE HIGH-RESOLUTION IMAGE
# --------------------------------------------------

plt.savefig(
    OUTPUT_PATH,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nROC curve successfully generated.")
print("Saved at:")
print(OUTPUT_PATH)

print("\n" + "=" * 65)
print("ROC CURVE GENERATION COMPLETED")
print("=" * 65)
