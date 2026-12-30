import cv2
import mediapipe as mp
import numpy as np
import joblib
import csv
import os
import time

from datetime import datetime
from collections import deque
from skimage.feature import hog


# -----------------------------
# FILE PATHS
# -----------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "eyeguard_model.pkl")
CSV_FILE = os.path.join(BASE_DIR, "eyeguard_data.csv")


# -----------------------------
# LOAD AI MODEL
# -----------------------------

model = joblib.load(MODEL_PATH)

print("EyeGuard AI Model Loaded Successfully!")


# -----------------------------
# MEDIAPIPE SETTINGS
# -----------------------------

mp_face_mesh = mp.solutions.face_mesh

LEFT_EYE = [33, 133, 160, 159, 158, 144, 145, 153]
RIGHT_EYE = [362, 263, 387, 386, 385, 373, 374, 380]

EAR_LEFT = [33, 160, 158, 133, 153, 144]
EAR_RIGHT = [362, 385, 387, 263, 373, 380]


# -----------------------------
# SETTINGS
# -----------------------------

EAR_THRESHOLD = 0.20
CONSECUTIVE_FRAMES = 2
WARNING_SECONDS = 2.0

prediction_history = {
    "left": deque(maxlen=15),
    "right": deque(maxlen=15)
}


# -----------------------------
# GET EYE CROP
# -----------------------------

def get_eye_crop(frame, face_landmarks, eye_indices):

    height, width = frame.shape[:2]

    points = []

    for index in eye_indices:
        landmark = face_landmarks.landmark[index]

        x = int(landmark.x * width)
        y = int(landmark.y * height)

        points.append((x, y))

    x_values = [p[0] for p in points]
    y_values = [p[1] for p in points]

    min_x = min(x_values)
    max_x = max(x_values)

    min_y = min(y_values)
    max_y = max(y_values)

    eye_width = max_x - min_x
    eye_height = max_y - min_y

    padding_x = int(eye_width * 0.35)
    padding_y = int(eye_height * 0.80)

    x1 = max(0, min_x - padding_x)
    x2 = min(width, max_x + padding_x)

    y1 = max(0, min_y - padding_y)
    y2 = min(height, max_y + padding_y)

    crop = frame[y1:y2, x1:x2]

    if crop.size == 0:
        return None

    return crop


# -----------------------------
# AI EYE PREDICTION
# -----------------------------

def predict_eye(eye_image):

    if eye_image is None:
        return "COLLECTING"

    gray = cv2.cvtColor(
        eye_image,
        cv2.COLOR_BGR2GRAY
    )

    resized = cv2.resize(gray, (64, 64))

    features = hog(
        resized,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys"
    )

    prediction = model.predict([features])[0]

    if prediction == 1:
        return "CLOSED"

    return "OPEN"


# -----------------------------
# STABLE AI PREDICTION
# -----------------------------

def stable_prediction(history):

    if len(history) < 5:
        return "COLLECTING"

    closed_count = sum(
        value == "CLOSED" for value in history
    )

    open_count = sum(
        value == "OPEN" for value in history
    )

    if closed_count > open_count:
        return "CLOSED"

    return "OPEN"


# -----------------------------
# EYE ASPECT RATIO
# -----------------------------

def calculate_ear(face_landmarks, indices, width, height):

    points = []

    for index in indices:

        landmark = face_landmarks.landmark[index]

        points.append((
            landmark.x * width,
            landmark.y * height
        ))

    p0, p1, p2, p3, p4, p5 = points

    vertical_1 = np.linalg.norm(
        np.array(p1) - np.array(p5)
    )

    vertical_2 = np.linalg.norm(
        np.array(p2) - np.array(p4)
    )

    horizontal = np.linalg.norm(
        np.array(p0) - np.array(p3)
    )

    if horizontal == 0:
        return 0

    return (
        vertical_1 + vertical_2
    ) / (2.0 * horizontal)


# -----------------------------
# SAVE CSV DATA
# -----------------------------

def save_data(
    blinks,
    rate,
    status,
    risk,
    left_ai,
    right_ai
):

    file_exists = os.path.isfile(CSV_FILE)

    with open(
        CSV_FILE,
        "a",
        newline=""
    ) as file:

        writer = csv.writer(file)

        if (
            not file_exists
            or os.path.getsize(CSV_FILE) == 0
        ):

            writer.writerow([
                "time",
                "blink count",
                "blink rate",
                "eye status",
                "risk level",
                "left ai",
                "right ai"
            ])

        writer.writerow([
            datetime.now().strftime(
                "%Y-%m-%d %H:%M:%S"
            ),
            blinks,
            rate,
            status,
            risk,
            left_ai,
            right_ai
        ])


# -----------------------------
# START WEBCAM
# -----------------------------

cap = cv2.VideoCapture(0)

if not cap.isOpened():

    print("ERROR: Webcam could not be opened.")

    raise SystemExit


blink_count = 0

blink_times = deque()

eye_closed = False
closed_frames = 0

eye_closed_start = None

last_save_time = time.time()


# -----------------------------
# MAIN PROGRAM
# -----------------------------

face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

print("EyeGuard AI Started.")
print("Press Q to stop monitoring.")


try:

    while cap.isOpened():

        success, frame = cap.read()

        if not success:
            print("Camera frame could not be read.")
            break

        frame = cv2.flip(frame, 1)

        height, width = frame.shape[:2]

        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        results = face_mesh.process(rgb_frame)

        now = time.time()

        if results.multi_face_landmarks:

            face_landmarks = results.multi_face_landmarks[0]

            # Get eye images

            left_crop = get_eye_crop(
                frame,
                face_landmarks,
                LEFT_EYE
            )

            right_crop = get_eye_crop(
                frame,
                face_landmarks,
                RIGHT_EYE
            )

            # AI predictions

            left_prediction = predict_eye(left_crop)

            right_prediction = predict_eye(right_crop)

            prediction_history["left"].append(
                left_prediction
            )

            prediction_history["right"].append(
                right_prediction
            )

            left_ai = stable_prediction(
                prediction_history["left"]
            )

            right_ai = stable_prediction(
                prediction_history["right"]
            )

            # Calculate EAR

            left_ear = calculate_ear(
                face_landmarks,
                EAR_LEFT,
                width,
                height
            )

            right_ear = calculate_ear(
                face_landmarks,
                EAR_RIGHT,
                width,
                height
            )

            average_ear = (
                left_ear + right_ear
            ) / 2.0

            # Blink detection

            if average_ear < EAR_THRESHOLD:

                closed_frames += 1

                if (
                    closed_frames >= CONSECUTIVE_FRAMES
                    and not eye_closed
                ):

                    eye_closed = True
                    eye_closed_start = now

            else:

                if eye_closed:

                    blink_count += 1
                    blink_times.append(now)

                eye_closed = False
                eye_closed_start = None
                closed_frames = 0

            # Keep last 60 seconds of blink data

            while (
                blink_times
                and now - blink_times[0] > 60
            ):

                blink_times.popleft()

            blink_rate = len(blink_times)

            # Eye status

            if eye_closed:

                eye_status = "EYES CLOSED"

            else:

                eye_status = "EYES OPEN"

            # Risk level

            if (
                eye_closed
                and eye_closed_start is not None
                and now - eye_closed_start >= WARNING_SECONDS
            ):

                risk_level = "HIGH"

            elif len(blink_times) < 3:

                risk_level = "COLLECTING DATA"

            elif blink_rate < 5:

                risk_level = "HIGH"

            elif blink_rate < 10:

                risk_level = "MODERATE"

            else:

                risk_level = "LOW"

            # Display information

            cv2.putText(
                frame,
                f"Left AI: {left_ai}",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Right AI: {right_ai}",
                (20, 65),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Eye Condition: {eye_status}",
                (20, 95),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"Blink Count: {blink_count}",
                (20, 125),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2
            )

            cv2.putText(
                frame,
                f"Blink Rate: {blink_rate}/min",
                (20, 155),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2
            )

            cv2.putText(
                frame,
                f"Risk Level: {risk_level}",
                (20, 185),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 0, 255),
                2
            )

            cv2.putText(
                frame,
                f"Left EAR: {left_ear:.2f}",
                (20, 215),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2
            )

            cv2.putText(
                frame,
                f"Right EAR: {right_ear:.2f}",
                (20, 245),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2
            )

            # Long closure warning

            if (
                eye_closed
                and eye_closed_start is not None
                and now - eye_closed_start >= WARNING_SECONDS
            ):

                cv2.putText(
                    frame,
                    "WARNING: LONG EYE CLOSURE!",
                    (20, 285),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2
                )

            # Save CSV every 5 seconds

            if now - last_save_time >= 5:

                save_data(
                    blink_count,
                    blink_rate,
                    eye_status,
                    risk_level,
                    left_ai,
                    right_ai
                )

                last_save_time = now

        else:

            cv2.putText(
                frame,
                "Face not detected",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2
            )

        # Show webcam window

        cv2.imshow(
            "EyeGuard AI",
            frame
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break


finally:

    cap.release()
    face_mesh.close()
    cv2.destroyAllWindows()

    print("EyeGuard AI Stopped.")