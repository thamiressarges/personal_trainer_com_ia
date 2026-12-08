import cv2
import mediapipe as mp
from mediapipe.tasks import python
import numpy as np


file_name = 'flexoes.mp4'
model_path = 'pose_landmarker_full.task'

POSE_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 7),
    (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10),
    (11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (27, 29), (27, 31), (29, 31),
    (24, 26), (26, 28), (28, 30), (28, 32), (30, 32),
]


def draw_landmarks_on_image(rgb_image, detection_result):
    pose_landmarks_list = detection_result.pose_landmarks
    annotated_image = np.copy(rgb_image)
    h, w, _ = annotated_image.shape

    for pose_landmarks in pose_landmarks_list:
        for start_idx, end_idx in POSE_CONNECTIONS:
            if start_idx < len(pose_landmarks) and end_idx < len(pose_landmarks):
                p1 = pose_landmarks[start_idx]
                p2 = pose_landmarks[end_idx]
                x1, y1 = int(p1.x * w), int(p1.y * h)
                x2, y2 = int(p2.x * w), int(p2.y * h)
                cv2.line(annotated_image, (x1, y1), (x2, y2), (255, 255, 255), 2)

        for landmark in pose_landmarks:
            cx, cy = int(landmark.x * w), int(landmark.y * h)
            cv2.circle(annotated_image, (cx, cy), 4, (0, 255, 0), -1)

    return annotated_image


cap = cv2.VideoCapture(filename=file_name)

options = python.vision.PoseLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path=model_path),
    running_mode=python.vision.RunningMode.VIDEO
)

with python.vision.PoseLandmarker.create_from_options(options) as landmarker:

    fps = cap.get(cv2.CAP_PROP_FPS)
    calc_ts = 0

    while cap.isOpened():
        ret, frame = cap.read()

        if not ret:
            break

        frame = cv2.resize(frame, None, fx=0.3, fy=0.3)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        )

        calc_ts += int(1000 / fps)

        detection_result = landmarker.detect_for_video(mp_image, calc_ts)

        annotated_image = draw_landmarks_on_image(
            mp_image.numpy_view(),
            detection_result
        )

        frame = draw_landmarks_on_image(frame, detection_result)

        cv2.imshow('Video', cv2.cvtColor(annotated_image, cv2.COLOR_RGB2BGR))

        if cv2.waitKey(25) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()