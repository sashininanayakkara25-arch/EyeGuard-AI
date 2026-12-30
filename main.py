import cv2
import mediapipe as mp
import numpy as np
import time
from collections import deque

mp_face_mesh = mp.solutions.face_mesh

LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]

def calculate_ear(points):
    p1, p2, p3, p4, p5, p6 = points
    vertical_1 = np.linalg.norm(p2 - p6)
    vertical_2 = np.linalg.norm(p3 - p5)
    horizontal = np.linalg.norm(p1 - p4)
    return (vertical_1 + vertical_2) / (2.0 * horizontal)

cap = cv2.VideoCapture(0)

EAR_THRESHOLD = 0.21
eye_closed = False
closure_start = None
blink_count = 0
blink_times = deque()
session_start = time.time()

with mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
) as face_mesh:

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        h, w, _ = frame.shape
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb_frame)

        current_time = time.time()
        closure_duration = 0

        if results.multi_face_landmarks:
            face = results.multi_face_landmarks[0]

            left_points = np.array([
                [int(face.landmark[i].x * w),
                 int(face.landmark[i].y * h)]
                for i in LEFT_EYE
            ])

            right_points = np.array([
                [int(face.landmark[i].x * w),
                 int(face.landmark[i].y * h)]
                for i in RIGHT_EYE
            ])

            ear = (
                calculate_ear(left_points) +
                calculate_ear(right_points)
            ) / 2

            if ear < EAR_THRESHOLD:
                if not eye_closed:
                    closure_start = current_time
                    eye_closed = True

                closure_duration = current_time - closure_start

            else:
                if eye_closed:
                    blink_count += 1
                    blink_times.append(current_time)

                eye_closed = False
                closure_start = None

            while blink_times and current_time - blink_times[0] > 60:
                blink_times.popleft()

            blink_rate = len(blink_times)
            session_minutes = (current_time - session_start) / 60

            if closure_duration >= 2 or blink_rate < 5:
                risk = "HIGH"
            elif blink_rate < 10:
                risk = "MEDIUM"
            else:
                risk = "LOW"

            status = "Eyes Closed" if ear < EAR_THRESHOLD else "Eyes Open"

            cv2.putText(frame, status, (30, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (0, 255, 0), 2)

            cv2.putText(frame, f"Total Blinks: {blink_count}", (30, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (255, 255, 0), 2)

            cv2.putText(frame, f"Blink Rate: {blink_rate}/min", (30, 120),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (255, 255, 255), 2)

            cv2.putText(frame, f"Closure: {closure_duration:.2f}s", (30, 160),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (255, 255, 255), 2)

            cv2.putText(frame, f"Session: {session_minutes:.1f} min", (30, 200),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (255, 255, 255), 2)

            cv2.putText(frame, f"Eye Strain Risk: {risk}", (30, 250),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                        (0, 0, 255) if risk == "HIGH" else (0, 255, 0), 2)

        cv2.imshow("EyeGuard AI - Risk Analysis", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()