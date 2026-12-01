
import os
import random
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf

from sklearn.metrics import (
    confusion_matrix, accuracy_score, precision_score, recall_score,
    f1_score, roc_curve, auc, precision_recall_curve,
    average_precision_score, matthews_corrcoef
)

# ============================================================
# 1. CONFIGURATION
# ============================================================

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

BASE_DIR = Path(__file__).resolve().parent
IMAGE_DIR = BASE_DIR / "Images"
OUTPUT_DIR = BASE_DIR / "NIOF_LDCNN_SICNN_Results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CLASSES = ["Real", "Fake"]
CLASS_TO_INDEX = {"Real": 0, "Fake": 1}
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 30
LEARNING_RATE = 1e-4

plt.rcParams.update({
    "font.family": "Times New Roman",
    "font.size": 14,
    "font.weight": "bold",
    "axes.titleweight": "bold",
    "axes.labelweight": "bold",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.dpi": 600
})

# ============================================================
# 2. DATASET VALIDATION
# ============================================================

SPLIT_DIRS = {
    "train": IMAGE_DIR / "train",
    "validation": IMAGE_DIR / "validation",
    "test": IMAGE_DIR / "test",
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

def get_image_records(split_dir):
    records = []
    for class_name in CLASSES:
        class_dir = split_dir / class_name
        if not class_dir.is_dir():
            raise FileNotFoundError(
                f"Missing folder: {class_dir}\n"
                "Required structure: Images/train/Real, Images/train/Fake, "
                "Images/validation/Real, Images/validation/Fake, "
                "Images/test/Real, Images/test/Fake"
            )
        for path in sorted(class_dir.rglob("*")):
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                records.append((str(path), CLASS_TO_INDEX[class_name]))
    if not records:
        raise ValueError(f"No supported images found in {split_dir}")
    return records

records = {name: get_image_records(path) for name, path in SPLIT_DIRS.items()}

print("=" * 65)
print("DEEPFAKE DATASET INFORMATION")
print("=" * 65)
for split_name, split_records in records.items():
    labels = [label for _, label in split_records]
    print(
        f"{split_name:12s}: {len(split_records):7d} images | "
        f"Real={labels.count(0)} | Fake={labels.count(1)}"
    )

# ============================================================
# 3. NIOF: IMAGE PREPROCESSING
# ============================================================

def niof_preprocess(image_path, label):
    """
    Practical NIOF-style preprocessing:
      1. Read RGB image.
      2. Apply non-local-means denoising.
      3. Resize to a fixed input size.
      4. Convert to float32 [0, 1].

    This is an implementable preprocessing approximation, not a claim to
    reproduce a separately published NIOF algorithm.
    """
    image_path = image_path.numpy().decode("utf-8")
    image = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Unable to read image: {image_path}")

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.fastNlMeansDenoisingColored(
        image, None, h=5, hColor=5, templateWindowSize=7, searchWindowSize=21
    )
    image = cv2.resize(image, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
    image = image.astype(np.float32) / 255.0
    return image, np.int32(label)

def tf_niof_preprocess(path, label):
    image, label = tf.py_function(
        niof_preprocess, [path, label], [tf.float32, tf.int32]
    )
    image.set_shape((IMAGE_SIZE[1], IMAGE_SIZE[0], 3))
    label.set_shape(())
    return image, label

def make_dataset(split_records, training=False):
    paths = [item[0] for item in split_records]
    labels = [item[1] for item in split_records]
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        ds = ds.shuffle(
            buffer_size=min(len(paths), 10000), seed=SEED,
            reshuffle_each_iteration=True
        )
    ds = ds.map(tf_niof_preprocess, num_parallel_calls=tf.data.AUTOTUNE)
    if training:
        augmentation = tf.keras.Sequential([
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.04),
            tf.keras.layers.RandomZoom(0.08),
        ])
        ds = ds.map(
            lambda x, y: (augmentation(x, training=True), y),
            num_parallel_calls=tf.data.AUTOTUNE
        )
    return ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

train_ds = make_dataset(records["train"], training=True)
val_ds = make_dataset(records["validation"])
test_ds = make_dataset(records["test"])

# ============================================================
# 4. LDCNN + SICNN MODEL
# ============================================================

def conv_feature_block(x, filters, block_name):
    x = tf.keras.layers.Conv2D(
        filters, 3, padding="same", use_bias=False,
        name=f"{block_name}_conv1"
    )(x)
    x = tf.keras.layers.BatchNormalization(name=f"{block_name}_bn1")(x)
    x = tf.keras.layers.Activation("relu", name=f"{block_name}_relu1")(x)

    x = tf.keras.layers.Conv2D(
        filters, 3, padding="same", use_bias=False,
        name=f"{block_name}_conv2"
    )(x)
    x = tf.keras.layers.BatchNormalization(name=f"{block_name}_bn2")(x)
    x = tf.keras.layers.Activation("relu", name=f"{block_name}_relu2")(x)
    x = tf.keras.layers.MaxPooling2D(2, name=f"{block_name}_pool")(x)
    return x

def build_niof_ldcnn_sicnn():
    inputs = tf.keras.Input(
        shape=(IMAGE_SIZE[1], IMAGE_SIZE[0], 3), name="input_face_image"
    )

    # LDCNN: hierarchical spatial and textural feature extraction
    x = conv_feature_block(inputs, 32, "ldcnn_block1")
    x = tf.keras.layers.Dropout(0.15)(x)
    x = conv_feature_block(x, 64, "ldcnn_block2")
    x = tf.keras.layers.Dropout(0.20)(x)
    x = conv_feature_block(x, 128, "ldcnn_block3")
    x = conv_feature_block(x, 256, "ldcnn_block4")

    x = tf.keras.layers.GlobalAveragePooling2D(name="feature_pooling")(x)
    x = tf.keras.layers.Dense(256, activation="relu", name="sicnn_dense")(x)
    x = tf.keras.layers.Dropout(0.40)(x)

    # SICNN output follows the source dataset's two available labels.
    outputs = tf.keras.layers.Dense(
        1, activation="sigmoid", name="real_fake_output"
    )(x)

    model = tf.keras.Model(inputs, outputs, name="NIOF_LDCNN_SICNN")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="binary_crossentropy",
        metrics=[
            tf.keras.metrics.BinaryAccuracy(name="accuracy"),
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
            tf.keras.metrics.AUC(name="auc")
        ]
    )
    return model

model = build_niof_ldcnn_sicnn()
model.summary()

callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        OUTPUT_DIR / "best_niof_ldcnn_sicnn.keras",
        monitor="val_auc", mode="max", save_best_only=True, verbose=1
    ),
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=6, restore_best_weights=True, verbose=1
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss", factor=0.5, patience=3, min_lr=1e-7, verbose=1
    )
]

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks,
    verbose=1
)

# Use the best validation checkpoint for all final evaluations.
best_model_path = OUTPUT_DIR / "best_niof_ldcnn_sicnn.keras"
if best_model_path.exists():
    model = tf.keras.models.load_model(best_model_path)

# ============================================================
# 5. PREDICTIONS AND PERFORMANCE METRICS
# ============================================================

def collect_predictions(dataset):
    y_true, y_prob = [], []
    for images, labels in dataset:
        probabilities = model.predict(images, verbose=0).reshape(-1)
        y_true.extend(labels.numpy().astype(int).tolist())
        y_prob.extend(probabilities.tolist())
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= 0.5).astype(int)
    return y_true, y_pred, y_prob

y_val, val_pred, val_prob = collect_predictions(val_ds)
y_test, y_pred, y_prob = collect_predictions(test_ds)

def calculate_metrics(y_true, y_hat, y_score):
    cm = confusion_matrix(y_true, y_hat, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    npv = tn / (tn + fn) if (tn + fn) else 0.0
    fnr = fn / (fn + tp) if (fn + tp) else 0.0
    fpr_value = fp / (fp + tn) if (fp + tn) else 0.0

    fpr_curve, tpr_curve, _ = roc_curve(y_true, y_score)
    roc_auc = auc(fpr_curve, tpr_curve)
    pr_precision, pr_recall, _ = precision_recall_curve(y_true, y_score)
    ap = average_precision_score(y_true, y_score)

    return {
        "Accuracy": accuracy_score(y_true, y_hat),
        "Precision": precision_score(y_true, y_hat, zero_division=0),
        "Recall": recall_score(y_true, y_hat, zero_division=0),
        "F1-score": f1_score(y_true, y_hat, zero_division=0),
        "Specificity": specificity,
        "NPV": npv,
        "FNR": fnr,
        "FPR": fpr_value,
        "MCC": matthews_corrcoef(y_true, y_hat),
        "ROC-AUC": roc_auc,
        "PR-AUC": ap,
        "confusion_matrix": cm,
        "roc": (fpr_curve, tpr_curve),
        "pr": (pr_recall, pr_precision)
    }

val_results = calculate_metrics(y_val, val_pred, val_prob)
test_results = calculate_metrics(y_test, y_pred, y_prob)

print("\\n" + "=" * 65)
print("TEST SET PERFORMANCE — NIOF-LDCNN-SICNN")
print("=" * 65)
for metric in [
    "Accuracy", "Precision", "Recall", "Specificity", "NPV",
    "F1-score", "FNR", "FPR", "MCC", "ROC-AUC", "PR-AUC"
]:
    print(f"{metric:18s}: {test_results[metric]:.6f}")
print("=" * 65)

# Save numerical results
metric_names = [
    "Accuracy", "Precision", "Recall", "F1-score",
    "Specificity", "NPV", "FNR", "FPR", "MCC", "ROC-AUC", "PR-AUC"
]
metrics_df = pd.DataFrame({
    "Metric": metric_names,
    "Validation": [val_results[m] for m in metric_names],
    "Testing": [test_results[m] for m in metric_names]
})
metrics_df.to_csv(OUTPUT_DIR / "performance_metrics.csv", index=False)

# ============================================================
# 6. GRAPH 1 & 2: TRAINING / VALIDATION ACCURACY AND LOSS
# ============================================================

def save_history_plot(key, val_key, title, ylabel, filename):
    plt.figure(figsize=(10, 7))
    plt.plot(history.history[key], linewidth=2.5, label="Training")
    plt.plot(history.history[val_key], linewidth=2.5, label="Validation")
    plt.title(title)
    plt.xlabel("Epoch")
    plt.ylabel(ylabel)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / filename, bbox_inches="tight")
    plt.close()

save_history_plot(
    "accuracy", "val_accuracy", "Training and Validation Accuracy",
    "Accuracy", "01_accuracy.png"
)
save_history_plot(
    "loss", "val_loss", "Training and Validation Loss",
    "Loss", "02_loss.png"
)

# ============================================================
# 7. GRAPH 3: TEST CONFUSION MATRIX
# ============================================================

cm = test_results["confusion_matrix"]
cm_df = pd.DataFrame(cm, index=CLASSES, columns=CLASSES)

plt.figure(figsize=(8, 6))
sns.heatmap(
    cm_df, annot=True, fmt="d", cmap="Greens",
    annot_kws={"size": 18, "weight": "bold"}
)
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Confusion Matrix — Test Set")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "03_confusion_matrix.png", bbox_inches="tight")
plt.close()

# ============================================================
# 8. GRAPH 4: ROC CURVE
# ============================================================

fpr_curve, tpr_curve = test_results["roc"]
plt.figure(figsize=(8, 6))
plt.plot(
    fpr_curve, tpr_curve, linewidth=2.5,
    label=f"ROC-AUC = {test_results['ROC-AUC']:.4f}"
)
plt.plot([0, 1], [0, 1], "k--", linewidth=1.5)
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve — Test Set")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "04_roc_curve.png", bbox_inches="tight")
plt.close()

# ============================================================
# 9. GRAPH 5: PRECISION-RECALL CURVE
# ============================================================

pr_recall, pr_precision = test_results["pr"]
plt.figure(figsize=(8, 6))
plt.plot(
    pr_recall, pr_precision, linewidth=2.5,
    label=f"Average Precision = {test_results['PR-AUC']:.4f}"
)
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision–Recall Curve — Test Set")
plt.legend(loc="lower left")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "05_precision_recall_curve.png", bbox_inches="tight")
plt.close()

# ============================================================
# 10. GRAPHS 6–10: VALIDATION VS TEST METRIC COMPARISONS
# ============================================================

comparison_metrics = [
    ("Accuracy", "06_accuracy_comparison.png"),
    ("Precision", "07_precision_comparison.png"),
    ("Recall", "08_recall_comparison.png"),
    ("F1-score", "09_f1_score_comparison.png"),
    ("Specificity", "10_specificity_comparison.png")
]

for metric, filename in comparison_metrics:
    values = [val_results[metric], test_results[metric]]
    plt.figure(figsize=(7, 6))
    bars = plt.bar(
        ["Validation", "Testing"], values,
        color=["#4C78A8", "#F58518"], alpha=0.8, width=0.55
    )
    for bar, value in zip(bars, values):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.015, f"{value:.4f}",
            ha="center", va="bottom", fontweight="bold"
        )
    plt.ylim(0, 1.08)
    plt.ylabel(metric)
    plt.title(f"{metric} Comparison")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / filename, bbox_inches="tight")
    plt.close()

# ============================================================
# 11. OPTIONAL SUMMARY BAR CHART AND ERROR METRICS
# ============================================================

main_metrics = {
    "Accuracy": test_results["Accuracy"],
    "Precision": test_results["Precision"],
    "Recall": test_results["Recall"],
    "F1-score": test_results["F1-score"],
    "Specificity": test_results["Specificity"]
}
plt.figure(figsize=(10, 6))
bars = plt.bar(
    list(main_metrics.keys()), list(main_metrics.values()),
    color=sns.color_palette("colorblind", len(main_metrics)), alpha=0.8
)
for bar in bars:
    h = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width() / 2, h + 0.01,
        f"{h:.4f}", ha="center", fontweight="bold"
    )
plt.ylim(0, 1.08)
plt.ylabel("Score")
plt.title("Test Set Performance Metrics")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "11_test_performance_summary.png", bbox_inches="tight")
plt.close()

plt.figure(figsize=(7, 6))
error_values = [test_results["FNR"], test_results["FPR"]]
bars = plt.bar(["FNR", "FPR"], error_values, color=["#D1495B", "#168C83"])
for bar, value in zip(bars, error_values):
    plt.text(
        bar.get_x() + bar.get_width() / 2, value + 0.002,
        f"{value:.5f}", ha="center", fontweight="bold"
    )
plt.ylabel("Error Rate")
plt.title("False Negative and False Positive Rates")
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "12_error_metrics.png", bbox_inches="tight")
plt.close()

# ============================================================
# 12. FOUR-IMAGE ACTUAL VS PREDICTED FIGURE
# ============================================================

def load_and_preprocess_single(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Unable to read image: {path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.fastNlMeansDenoisingColored(
        image, None, h=5, hColor=5, templateWindowSize=7, searchWindowSize=21
    )
    image = cv2.resize(image, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
    return image.astype(np.float32) / 255.0

test_records = records["test"]
chosen_records = []
for target_label in [0, 1]:
    matches = [record for record in test_records if record[1] == target_label]
    chosen_records.extend(matches[:2])

if len(chosen_records) == 4:
    fig, axes = plt.subplots(2, 2, figsize=(13, 13))
    axes = axes.ravel()
    for ax, (path, actual_label) in zip(axes, chosen_records):
        image = load_and_preprocess_single(path)
        probability_fake = float(model.predict(image[None, ...], verbose=0)[0][0])
        predicted_label = int(probability_fake >= 0.5)
        confidence = (
            probability_fake if predicted_label == 1
            else 1.0 - probability_fake
        ) * 100.0

        actual_name = CLASSES[actual_label]
        predicted_name = CLASSES[predicted_label]
        color = "#168C83" if predicted_label == 0 else "#D1495B"

        ax.imshow(image)
        ax.set_title(
            f"Actual: {actual_name} | Predicted: {predicted_name}\\n"
            f"Confidence: {confidence:.2f}%",
            color=color, fontsize=13, pad=10
        )
        ax.axis("off")
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_edgecolor(color)
            spine.set_linewidth(2.5)

    fig.suptitle(
        "Actual vs. Predicted Deepfake Images",
        fontsize=20, fontweight="bold"
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(
        OUTPUT_DIR / "13_actual_vs_predicted_2x2.png",
        dpi=600, bbox_inches="tight"
    )
    fig.savefig(
        OUTPUT_DIR / "13_actual_vs_predicted_2x2.pdf",
        bbox_inches="tight"
    )
    plt.close(fig)
else:
    print("Four-image panel skipped: test set needs at least 2 images per class.")

# ============================================================
# 13. FINAL SUMMARY
# ============================================================

print("\\n" + "=" * 65)
print("FINAL NIOF-LDCNN-SICNN SUMMARY")
print("=" * 65)
print("Dataset classes       :", CLASSES)
print("Training images       :", len(records["train"]))
print("Validation images     :", len(records["validation"]))
print("Testing images        :", len(records["test"]))
for metric in metric_names:
    print(f"{metric:20s}: {test_results[metric]:.4f}")
print("Saved results folder  :", OUTPUT_DIR)
print("=" * 65)
