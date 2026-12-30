import os
import cv2
import numpy as np
from skimage.feature import hog
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report
import joblib


def extract_features(folder):
    features = []
    labels = []

    for label_name, label_value in [("awake", 0), ("sleepy", 1)]:
        path = os.path.join(folder, label_name)

        for filename in os.listdir(path):
            image_path = os.path.join(path, filename)
            image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

            if image is None:
                continue

            image = cv2.resize(image, (64, 64))

            feature = hog(
                image,
                orientations=9,
                pixels_per_cell=(8, 8),
                cells_per_block=(2, 2),
                block_norm="L2-Hys"
            )

            features.append(feature)
            labels.append(label_value)

    return np.array(features), np.array(labels)


if _name_ == "_main_":

    print("Loading training images...")

    X_train, y_train = extract_features("dataset/train")

    print("Training AI model...")

    model = LinearSVC(
        C=1.0,
        max_iter=3000,
        random_state=42
    )

    model.fit(X_train, y_train)

    print("Training completed!")

    X_val, y_val = extract_features("dataset/val")

    predictions = model.predict(X_val)

    print("Validation Accuracy:",
          round(accuracy_score(y_val, predictions) * 100, 2), "%")

    print(classification_report(
        y_val,
        predictions,
        target_names=["Awake", "Sleepy"]
    ))

    joblib.dump(model, "eyeguard_model.pkl")

    print("Model saved successfully!")