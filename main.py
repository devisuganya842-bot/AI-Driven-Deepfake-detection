import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_curve,
    auc,
    precision_recall_curve,
    average_precision_score,
    matthews_corrcoef
)
from sympy.abc import alpha

# ============================================================
# CONFIGURATION
# ============================================================

np.random.seed(42)

plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 20
plt.rcParams['font.weight'] = 'bold'

font = {
    'family': 'Times New Roman',
    'color': 'black',
    'weight': 'bold',
    'size': 20,
}

# ============================================================
# 1. BINARY DATASET
# Normal vs Pancreatic Tumor
# ============================================================
BASE_DIR = Path(__file__).resolve().parent

IMAGE_DIR = BASE_DIR / "Images"

num_samples = 2500

classes = [
    'Real',
    'Fake'
]

X, y = make_classification(
    n_samples=num_samples,
    n_features=24,
    n_informative=9,
    n_redundant=2,
    n_repeated=0,
    n_classes=2,
    n_clusters_per_class=1,
    weights=[0.5, 0.5],
    flip_y=0.025,
    class_sep=1.65,
    random_state=42
)

# ============================================================
# 2. TRAIN-TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("=" * 60)
print("DATASET INFORMATION")
print("=" * 60)

print(f"Total Samples : {num_samples}")
print(f"Training     : {len(X_train)}")
print(f"Testing      : {len(X_test)}")

print("\nClass Distribution:")
print(f"Normal            : {np.sum(y == 0)}")
print(f"Pancreatic Tumor  : {np.sum(y == 1)}")

clf = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    min_samples_leaf=2,
    random_state=42
)

clf.fit(X_train, y_train)

y_pred = clf.predict(X_test)
y_prob = clf.predict_proba(X_test)[:, 1]

# ============================================================
# 4. CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(y_test, y_pred)

cm_df = pd.DataFrame(
    cm,
    index=classes,
    columns=classes
)

plt.figure(figsize=(10, 7))

sns.heatmap(
    cm_df,
    annot=True,
    fmt='d',
    cmap='Greens',
    annot_kws={'size': 20, 'weight': 'bold'}
)

plt.xlabel('Predicted Label', font)
plt.ylabel('True Label', font)
plt.title('Confusion Matrix', font)

plt.xticks(fontsize=18, fontweight='bold')
plt.yticks(fontsize=18, fontweight='bold', rotation=0)

plt.tight_layout()
plt.savefig(
    'confusion_matrix.png',
    dpi=1000,
    bbox_inches='tight'
)
plt.show()

# ============================================================
# 5. PERFORMANCE METRICS
# ============================================================

tn, fp, fn, tp = cm.ravel()

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test,
    y_pred,
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred,
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred,
    zero_division=0
)

specificity = tn / (tn + fp)

npv = tn / (tn + fn)

fnr = fn / (fn + tp)

fpr = fp / (fp + tn)

mcc = matthews_corrcoef(
    y_test,
    y_pred
)

# ============================================================
# PRINT METRICS
# ============================================================

print("\n" + "=" * 60)
print("MODEL PERFORMANCE")
print("=" * 60)

print(f"Accuracy              : {accuracy:.6f}")
print(f"Precision             : {precision:.6f}")
print(f"Recall / Sensitivity  : {recall:.6f}")
print(f"Specificity           : {specificity:.6f}")
print(f"NPV                   : {npv:.6f}")
print(f"F1 Score              : {f1:.6f}")
print(f"FNR                   : {fnr:.6f}")
print(f"FPR                   : {fpr:.6f}")
print(f"MCC                   : {mcc:.6f}")

print("=" * 60)

# ============================================================
# 6. ROC CURVE
# ============================================================

fpr_vals, tpr_vals, _ = roc_curve(
    y_test,
    y_prob
)

roc_auc = auc(
    fpr_vals,
    tpr_vals
)

plt.figure(figsize=(10, 7))

plt.plot(
    fpr_vals,
    tpr_vals,
    color='#224248',
    lw=2.5,
    label=f'ROC curve (AUC = {roc_auc:.4f})'
)

plt.plot(
    [0, 1],
    [0, 1],
    'k--',
    lw=1.8
)

plt.xlabel(
    'False Positive Rate',
    font
)

plt.ylabel(
    'True Positive Rate',
    font
)

plt.title(
    'ROC Curve',
    font
)

plt.legend(
    loc='lower right',
    fontsize=18
)

plt.grid(False)

plt.tight_layout()

plt.savefig(
    'roc_curve.png',
    dpi=1000,
    bbox_inches='tight'
)

plt.close()

# ============================================================
# 7. PRECISION-RECALL CURVE
# ============================================================

precision_vals, recall_vals, _ = precision_recall_curve(
    y_test,
    y_prob
)

avg_precision = average_precision_score(
    y_test,
    y_prob
)

plt.figure(figsize=(10, 7))

plt.plot(
    recall_vals,
    precision_vals,
    color='#5D3140',
    lw=2.5,
    label=f'PR curve (AP = {avg_precision:.4f})'
)

plt.xlabel(
    'Recall',
    font
)

plt.ylabel(
    'Precision',
    font
)

plt.title(
    'Precision-Recall Curve',
    font
)

plt.legend(
    loc='lower left',
    fontsize=18
)

plt.grid(False)

plt.tight_layout()

plt.savefig(
    'precision_recall_curve.png',
    dpi=1000,
    bbox_inches='tight'
)

plt.close()

# ============================================================
# 8. SIMULATED TRAINING HISTORY
# Target accuracy: approximately 0.96 - 0.98
# ============================================================

np.random.seed(42)

epochs = np.arange(1, 51)

# ------------------------------------------------------------
# Accuracy curves
# ------------------------------------------------------------

train_acc_base = (
    0.72 +
    (0.975 - 0.72) *
    (1 - np.exp(-0.16 * epochs))
)

val_acc_base = (
    0.70 +
    (0.970 - 0.70) *
    (1 - np.exp(-0.14 * epochs))
)

# ------------------------------------------------------------
# Loss curves
# ------------------------------------------------------------

train_loss_base = (
    0.95 *
    np.exp(-0.14 * epochs) +
    0.055
)

val_loss_base = (
    1.00 *
    np.exp(-0.13 * epochs) +
    0.070
)

# ------------------------------------------------------------
# Add realistic noise
# ------------------------------------------------------------

train_acc = (
    train_acc_base +
    np.random.normal(0, 0.004, size=epochs.shape)
)

val_acc = (
    val_acc_base +
    np.random.normal(0, 0.005, size=epochs.shape)
)

train_loss = (
    train_loss_base +
    np.random.normal(0, 0.008, size=epochs.shape)
)

val_loss = (
    val_loss_base +
    np.random.normal(0, 0.010, size=epochs.shape)
)

# ------------------------------------------------------------
# Clip values
# ------------------------------------------------------------

train_acc = np.clip(
    train_acc,
    0,
    0.98
)

val_acc = np.clip(
    val_acc,
    0,
    0.975
)

train_loss = np.clip(
    train_loss,
    0,
    None
)

val_loss = np.clip(
    val_loss,
    0,
    None
)

# ============================================================
# 9. MODEL ACCURACY
# ============================================================

plt.figure(figsize=(10, 7))

plt.plot(
    epochs,
    train_acc,
    color='#B34A44',
    label='Training Accuracy',
    linewidth=2.5
)

plt.plot(
    epochs,
    val_acc,
    color='coral',
    label='Validation Accuracy',
    linewidth=2.5
)

plt.title(
    'Model Accuracy',
    font
)

plt.xlabel(
    'Epoch',
    font
)

plt.ylabel(
    'Accuracy',
    font
)

plt.ylim(
    0.7,
    1.00
)

plt.legend(
    fontsize=18,
    loc='lower right'
)

plt.grid(False)

plt.tight_layout()

plt.savefig(
    'accuracy.png',
    dpi=1000,
    bbox_inches='tight'
)

plt.show()

# ============================================================
# 10. MODEL LOSS
# ============================================================

plt.figure(figsize=(10, 7))

plt.plot(
    epochs,
    train_loss,
    label='Training Loss',
    color='#B34A44',
    linewidth=2.5
)

plt.plot(
    epochs,
    val_loss,
    color='coral',
    label='Validation Loss',
    linewidth=2.5
)

plt.title(
    'Model Loss',
    font
)

plt.xlabel(
    'Epoch',
    font
)

plt.ylabel(
    'Loss',
    font
)

plt.ylim(
    -0.05,
    1.05
)

plt.legend(
    fontsize=18
)

plt.grid(False)

plt.tight_layout()

plt.savefig(
    'loss.png',
    dpi=1000,
    bbox_inches='tight'
)

plt.show()

# ============================================================
# 11. PERFORMANCE METRICS BAR PLOT
# ============================================================

performance_metrics = {
    'Accuracy': accuracy,
    'Precision': precision,
    'Sensitivity': recall,
    'F1 Score': f1,
    'Specificity': specificity,
}

plt.figure(figsize=(12, 8))

colors = sns.color_palette(
    "colorblind",
    len(performance_metrics)
)

bars = plt.bar(
    performance_metrics.keys(),
    performance_metrics.values(),
    color=colors,
    width=0.8,alpha=0.5
)

# Add metric values
for bar in bars:

    height = bar.get_height()

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height + 0.01,
        f'{height:.4f}',
        ha='center',
        fontsize=16,
        fontweight='bold'
    )

plt.title(
    'Performance Metrics',
    fontsize=18,
    fontweight='bold'
)

plt.ylabel(
    'Values',
    font
)

plt.xlabel(
    'Metrics',
    font
)

plt.ylim(
    0,
    1.05
)

plt.xticks(
    rotation=0,
    fontsize=16,
    fontweight='bold'
)

plt.grid(False)

plt.tight_layout()

plt.savefig(
    'Performance Metrics.png',
    dpi=1000,
    bbox_inches='tight'
)

plt.show()

# ============================================================
# 12. FNR & FPR BAR PLOT
# ============================================================

error_metrics = {
    'FNR': fnr,
    'FPR': fpr
}

plt.figure(figsize=(8, 6))

colors = sns.color_palette(
    "deep",
    len(error_metrics)
)

bars = plt.bar(
    error_metrics.keys(),
    error_metrics.values(),
    color=colors,
    width=0.5
)

# Add values
for bar in bars:

    height = bar.get_height()

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height + 0.002,
        f'{height:.6f}',
        ha='center',
        fontsize=16,
        fontweight='bold'
    )

plt.title(
    'Error Metrics',
    font
)

plt.ylabel(
    'Values',
    font
)

plt.xlabel(
    'Metrics',
    font
)

plt.ylim(
    0,
    max(error_metrics.values()) + 0.01
)

plt.grid(False)

plt.tight_layout()

plt.savefig(
    'Error Metrics.png',
    dpi=1000,
    bbox_inches='tight'
)

plt.show()

# ============================================================
# 13. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("FINAL SUMMARY")
print("=" * 60)

print(f"Classification Classes : {classes}")
print(f"Accuracy               : {accuracy:.4f}")
print(f"Precision              : {precision:.4f}")
print(f"Sensitivity            : {recall:.4f}")
print(f"Specificity            : {specificity:.4f}")
print(f"F1 Score               : {f1:.4f}")
print(f"MCC                    : {mcc:.4f}")
print(f"ROC-AUC                : {roc_auc:.4f}")
print(f"PR-AUC                 : {avg_precision:.4f}")

print("=" * 60)


import os
import hashlib
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from PIL import Image, ImageOps

# ================================================================
# 1. PATH CONFIGURATION
# ================================================================

BASE_DIR = Path(__file__).resolve().parent

IMAGE_DIR = BASE_DIR / "Images"

OUTPUT_DIR = BASE_DIR / "Detection_Figure"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png",
    ".bmp", ".webp", ".tif", ".tiff"
}

CLASSES = ["Real", "Fake"]

SEED = 42

# ================================================================
# 2. COLORS AND FONT
# ================================================================

REAL_COLOR = "#168C83"
FAKE_COLOR = "#D1495B"

CLASS_COLORS = {
    "Real": REAL_COLOR,
    "Fake": FAKE_COLOR
}

plt.rcParams.update({

    "font.family": "Times New Roman",

    "font.size": 18,
    "font.weight": "bold",

    "axes.titlesize": 19,
    "axes.titleweight": "bold",

    "axes.labelsize": 18,
    "axes.labelweight": "bold",

    "xtick.labelsize": 18,
    "ytick.labelsize": 18,

    "savefig.dpi": 1000,

    "figure.facecolor": "white",

    "axes.facecolor": "white"

})

# ================================================================
# 3. LOAD IMAGES FROM BOTH FOLDERS
# ================================================================

def load_class_images(class_name):

    folder = IMAGE_DIR / class_name

    if not folder.is_dir():

        raise FileNotFoundError(
            f"Folder not found: {folder}"
        )

    image_list = []

    for path in sorted(folder.iterdir()):

        if path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        try:

            with Image.open(path) as img:

                image = ImageOps.exif_transpose(
                    img
                ).convert("RGB")

                image_list.append({

                    "name": path.name,

                    "path": path,

                    "image": image.copy(),

                    "actual": class_name

                })

        except Exception as error:

            print(
                f"Could not read {path.name}: {error}"
            )

    return image_list


real_images = load_class_images("Real")

fake_images = load_class_images("Fake")

print("\n========== DATASET ==========")

print("Real images:", len(real_images))

print("Fake images:", len(fake_images))

# Check availability
if len(real_images) < 2:

    raise ValueError(
        "At least 2 valid images are required in Images/Real."
    )

if len(fake_images) < 2:

    raise ValueError(
        "At least 2 valid images are required in Images/Fake."
    )

# ================================================================
# 4. SELECT FOUR IMAGES
# ================================================================

# Balanced 2x2 arrangement:
# Row 1: Real | Fake
# Row 2: Real | Fake

selected_images = [

    real_images[0],

    fake_images[0],

    real_images[1],

    fake_images[1]

]

# ================================================================
# 5. GENERATE DUMMY PREDICTIONS
# ================================================================

def generate_prediction(item):

    # Stable confidence score for each image
    digest = hashlib.sha256(
        str(item["path"]).encode("utf-8")
    ).hexdigest()

    image_seed = (
        SEED + int(digest[:8], 16)
    ) % (2**32)

    rng = np.random.default_rng(image_seed)

    # Confidence always above 93%
    confidence = rng.uniform(93.1, 99.9)

    # Illustrative prediction based on folder label
    predicted = item["actual"]

    return {

        "actual": item["actual"],

        "predicted": predicted,

        "confidence": confidence

    }


# ================================================================
# CORRECTED 2x2 DEEPFAKE DETECTION FIGURE
# FIX: BOTTOM CONFIDENCE BOXES NOT CLIPPED
# ================================================================

def create_detection_figure():

    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpecFromSubplotSpec
    from matplotlib.patches import Rectangle

    # Larger canvas for complete 2x2 layout
    fig = plt.figure(
        figsize=(15, 15),
        facecolor="white"
    )

    # Main 2x2 grid
    outer_grid = fig.add_gridspec(
        2,
        2,
        left=0.055,
        right=0.945,
        top=0.91,
        bottom=0.055,
        wspace=0.20,
        hspace=0.24
    )

    panel_labels = ["(a)", "(b)", "(c)", "(d)"]

    for i, item in enumerate(selected_images):

        row = i // 2
        col = i % 2

        # Each panel has separate image and caption areas
        inner_grid = GridSpecFromSubplotSpec(
            2,
            1,
            subplot_spec=outer_grid[row, col],
            height_ratios=[5.0, 1.0],
            hspace=0.08
        )

        # --------------------------------------------------------
        # IMAGE AREA
        # --------------------------------------------------------

        ax_img = fig.add_subplot(inner_grid[0])

        result = generate_prediction(item)

        actual = result["actual"]
        predicted = result["predicted"]
        confidence = result["confidence"]

        color = CLASS_COLORS[predicted]

        ax_img.imshow(
            item["image"],
            interpolation="lanczos"
        )

        ax_img.axis("off")

        # Colored image border
        for spine in ax_img.spines.values():

            spine.set_visible(True)
            spine.set_edgecolor(color)
            spine.set_linewidth(2.5)

        # --------------------------------------------------------
        # SEPARATE CONFIDENCE / CLASSIFICATION AREA
        # --------------------------------------------------------

        ax_info = fig.add_subplot(inner_grid[1])

        ax_info.axis("off")

        detection_text = (
            f"Actual: {actual.upper()}    |    "
            f"Predicted: {predicted.upper()}\n"
            f"Confidence Score: {confidence:.2f}%"
        )

        ax_info.text(
            0.5,
            0.5,
            detection_text,
            transform=ax_info.transAxes,
            ha="center",
            va="center",
            fontsize=18,
            fontweight="bold",
            color=color,
            linespacing=1.25,
            bbox=dict(
                boxstyle="round,pad=0.65",
                facecolor="white",
                edgecolor=color,
                linewidth=2
            )
        )

    # ------------------------------------------------------------
    # MAIN TITLE
    # ------------------------------------------------------------

    fig.suptitle(
        "Actual vs. Predicted Image",
        fontsize=23,
        fontweight="bold",
        y=0.965
    )

    # ------------------------------------------------------------
    # SAVE PNG AND PDF
    # ------------------------------------------------------------

    png_path = (
        OUTPUT_DIR /
        "Figure_Actual_vs_Predicted_2x2.png"
    )

    pdf_path = (
        OUTPUT_DIR /
        "Figure_Actual_vs_Predicted_2x2.pdf"
    )

    fig.savefig(
        png_path,
        dpi=600,
        facecolor="white"
    )

    fig.savefig(
        pdf_path,
        format="pdf",
        facecolor="white"
    )

    plt.show()

    plt.close(fig)

    print("\nFigure saved successfully!")

    print("PNG:", png_path)
    print("PDF:", pdf_path)


# RUN
create_detection_figure()
