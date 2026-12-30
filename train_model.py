import os
import cv2
import numpy as np
import joblib

from skimage.feature import hog
from sklearn.svm import LinearSVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "balanced_dataset")

IMAGE_SIZE = (64, 64)

def extract_features():
    features = []
    labels = []

    classes = [
        ("OPEN", 0),
        ("CLOSED", 1)
    ]

    for folder_name, label in classes:
        folder_path = os.path.join(DATASET_DIR, folder_name)

        if not os.path.isdir(folder_path):
            raise FileNotFoundError(
                f"Folder not found: {folder_path}"
            )

        for filename in os.listdir(folder_path):
            image_path = os.path.join(folder_path, filename)

            image = cv2.imread(
                image_path,
                cv2.IMREAD_GRAYSCALE
            )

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

    return np.array(features), np.array(labels)


print("Loading webcam dataset...")

X, y = extract_features()

print("Total images:", len(X))
print("Feature shape:", X.shape)
print("OPEN:", np.sum(y == 0))
print("CLOSED:", np.sum(y == 1))

if len(X) == 0 or len(np.unique(y)) != 2:
    raise ValueError("Dataset is empty or missing a class!")

print("\nSplitting dataset...")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training images:", len(X_train))
print("Testing images:", len(X_test))

print("\nTraining EyeGuard AI model...")

model = LinearSVC(
    C=1.0,
    max_iter=5000,
    random_state=42
)

model.fit(X_train, y_train)

print("\nTraining completed!")

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\nTest Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")

print(classification_report(
    y_test,
    predictions,
    labels=[0, 1],
    target_names=["OPEN", "CLOSED"],
    zero_division=0
))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "eyeguard_model.pkl"
)

joblib.dump(model, MODEL_PATH)

print("\nEyeGuard AI model saved successfully!")