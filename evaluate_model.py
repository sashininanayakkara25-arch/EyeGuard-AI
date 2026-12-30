import os
import cv2
import joblib
import numpy as np
import matplotlib.pyplot as plt

from skimage.feature import hog
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)
from sklearn.model_selection import train_test_split

# ---------------- SETTINGS ----------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "balanced_dataset")
MODEL_PATH = os.path.join(BASE_DIR, "eyeguard_model.pkl")

IMAGE_SIZE = (64, 64)

# ---------------- LOAD DATASET ----------------

print("Loading EyeGuard AI dataset...")

features = []
labels = []

classes = [
    ("OPEN", 0),
    ("CLOSED", 1)
]

for folder_name, label in classes:

    folder_path = os.path.join(DATASET_DIR, folder_name)

    if not os.path.isdir(folder_path):
        raise FileNotFoundError(f"Missing folder: {folder_path}")

    for filename in sorted(os.listdir(folder_path)):

        image_path = os.path.join(folder_path, filename)

        image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

        if image is None:
            continue

        image = cv2.resize(image, IMAGE_SIZE)

        feature = hog(
            image,
            orientations=9,
            pixels_per_cell=(8, 8),
            cells_per_block=(2, 2),
            block_norm="L2-Hys"
        )

        features.append(feature)
        labels.append(label)

X = np.array(features)
y = np.array(labels)

print("Total images:", len(X))
print("OPEN images:", np.sum(y == 0))
print("CLOSED images:", np.sum(y == 1))

if len(X) == 0 or len(np.unique(y)) != 2:
    raise ValueError("Dataset is empty or missing a class!")

# ---------------- LOAD TRAINED MODEL ----------------

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError("EyeGuard AI model not found!")

model = joblib.load(MODEL_PATH)

print("\nExisting EyeGuard AI model loaded!")

# ---------------- TEST SPLIT ----------------

_, X_test, _, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Testing images:", len(X_test))

# ---------------- PREDICTIONS ----------------

predictions = model.predict(X_test)

# ---------------- METRICS ----------------

accuracy = accuracy_score(y_test, predictions)

precision = precision_score(
    y_test, predictions, zero_division=0
)

recall = recall_score(
    y_test, predictions, zero_division=0
)

f1 = f1_score(
    y_test, predictions, zero_division=0
)

print("\n========== EYEGUARD AI EVALUATION ==========")

print(f"Accuracy : {accuracy * 100:.2f}%")
print(f"Precision: {precision * 100:.2f}%")
print(f"Recall   : {recall * 100:.2f}%")
print(f"F1 Score : {f1 * 100:.2f}%")

print("\nClassification Report:")

print(classification_report(
    y_test,
    predictions,
    labels=[0, 1],
    target_names=["OPEN", "CLOSED"],
    zero_division=0
))

# ---------------- CONFUSION MATRIX ----------------

cm = confusion_matrix(
    y_test,
    predictions,
    labels=[0, 1]
)

print("\nConfusion Matrix:")
print(cm)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["OPEN", "CLOSED"]
)

display.plot(cmap="Blues", values_format="d")

plt.title("EyeGuard AI - Confusion Matrix")
plt.tight_layout()

# ---------------- SAVE GRAPH ----------------

GRAPH_PATH = os.path.join(
    BASE_DIR,
    "eyeguard_confusion_matrix.png"
)

plt.savefig(GRAPH_PATH, dpi=300)
print("\nConfusion matrix saved:", GRAPH_PATH)

plt.show()

print("\nEvaluation completed successfully!")