import cv2
import mediapipe as mp
import os
from datetime import datetime

PROJECT_DIR = r"C:\Users\Dell\Desktop\EyeGUARD_AI"

OPEN_DIR = os.path.join(PROJECT_DIR, "webcam_dataset", "OPEN")
CLOSED_DIR = os.path.join(PROJECT_DIR, "webcam_dataset", "CLOSED")

os.makedirs(OPEN_DIR, exist_ok=True)
os.makedirs(CLOSED_DIR, exist_ok=True)

mp_face_mesh = mp.solutions.face_mesh

LEFT_EYE = [33, 133, 160, 159, 158, 157, 173, 144, 145, 153, 154, 155]
RIGHT_EYE = [362, 263, 387, 386, 385, 384, 398, 373, 374, 380, 381, 382]

def crop_eye(frame, landmarks, eye_points):
    height, width = frame.shape[:2]

    points = [
        (int(landmarks[i].x * width),
         int(landmarks[i].y * height))
        for i in eye_points
    ]

    x1 = max(0, min(p[0] for p in points) - 15)
    x2 = min(width, max(p[0] for p in points) + 15)
    y1 = max(0, min(p[1] for p in points) - 15)
    y2 = min(height, max(p[1] for p in points) + 15)

    eye = frame[y1:y2, x1:x2]

    if eye.size == 0:
        return None

    return cv2.resize(eye, (64, 64))


def save_images(folder, left, right):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

    cv2.imwrite(os.path.join(folder, timestamp + "_left.jpg"), left)
    cv2.imwrite(os.path.join(folder, timestamp + "_right.jpg"), right)

    print("2 images saved successfully!")


camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("ERROR: Webcam could not be opened.")
    exit()

print("EyeGuard OPEN/CLOSED Dataset Collector Started!")

with mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
) as face_mesh:

    while True:
        success, frame = camera.read()

        if not success:
            print("Cannot read webcam.")
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb)

        left = None
        right = None

        if results.multi_face_landmarks:
            landmarks = results.multi_face_landmarks[0].landmark

            left = crop_eye(frame, landmarks, LEFT_EYE)
            right = crop_eye(frame, landmarks, RIGHT_EYE)

            cv2.putText(frame, "FACE DETECTED", (20, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        else:
            cv2.putText(frame, "NO FACE DETECTED", (20, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        cv2.putText(frame, "O = Save OPEN", (20, 75),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        cv2.putText(frame, "C = Save CLOSED", (20, 110),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        cv2.putText(frame, "Q = Quit", (20, 145),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.imshow("EyeGuard Dataset Collector", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("o"):
            if left is not None and right is not None:
                save_images(OPEN_DIR, left, right)
            else:
                print("Face not detected!")

        elif key == ord("c"):
            if left is not None and right is not None:
                save_images(CLOSED_DIR, left, right)
            else:
                print("Face not detected!")

        elif key == ord("q"):
            break

camera.release()
cv2.destroyAllWindows()

print("Dataset collection stopped.")