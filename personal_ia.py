
import cv2
import mediapipe as mp
import numpy as np
import queue
import threading
import math
from pathlib import Path
from mediapipe.tasks import python


POSE_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 7),
    (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10),
    (11, 12), (11, 13), (13, 15), (15, 17),
    (15, 19), (15, 21), (17, 19),
    (12, 14), (14, 16), (16, 18),
    (16, 20), (16, 22), (18, 20),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (27, 29),
    (27, 31), (29, 31),
    (24, 26), (26, 28), (28, 30),
    (28, 32), (30, 32)
]


class PersonalAI:

    def __init__(
        self,
        file_name="flexoes.mp4",
        model_path="pose_landmarker_full.task"
    ):
        base_dir = Path(__file__).resolve().parent

        self.file_name = base_dir / file_name
        self.model_path = base_dir / model_path

        self.image_q = queue.Queue(maxsize=2)
        self.thread = None
        self.finished = threading.Event()
        self.error = None

        self.count = 0
        self.status = "Aguardando posição inicial"
        self.phase = "waiting"

        self.options = python.vision.PoseLandmarkerOptions(
            base_options=python.BaseOptions(
                model_asset_path=str(self.model_path)
            ),
            running_mode=python.vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5
        )

    def put_latest(self, item):
        try:
            self.image_q.put_nowait(item)
        except queue.Full:
            try:
                self.image_q.get_nowait()
            except queue.Empty:
                pass

            try:
                self.image_q.put_nowait(item)
            except queue.Full:
                pass

    def find_angle(self, landmarks, p1, p2, p3):
        a = landmarks[p1]
        b = landmarks[p2]
        c = landmarks[p3]

        ax, ay = a.x, a.y
        bx, by = b.x, b.y
        cx, cy = c.x, c.y

        v1 = (ax - bx, ay - by)
        v2 = (cx - bx, cy - by)

        dot = v1[0] * v2[0] + v1[1] * v2[1]
        cross = v1[0] * v2[1] - v1[1] * v2[0]

        angle = math.degrees(math.atan2(abs(cross), dot))

        return angle

    def get_angles(self, detection_result):
        if not detection_result.pose_landmarks:
            return None, None

        landmarks = detection_result.pose_landmarks[0]

        right_ids = (12, 14, 16, 24, 26)
        left_ids = (11, 13, 15, 23, 25)

        right_score = min(
            landmarks[i].visibility for i in right_ids
        )

        left_score = min(
            landmarks[i].visibility for i in left_ids
        )

        if max(right_score, left_score) < 0.35:
            return None, None

        if right_score >= left_score:
            shoulder, elbow, wrist = 12, 14, 16
            hip, knee = 24, 26
        else:
            shoulder, elbow, wrist = 11, 13, 15
            hip, knee = 23, 25

        elbow_angle = self.find_angle(
            landmarks,
            shoulder,
            elbow,
            wrist
        )

        hip_angle = self.find_angle(
            landmarks,
            shoulder,
            hip,
            knee
        )

        return elbow_angle, hip_angle

    def draw_landmarks_on_image(self, rgb_image, detection_result):
        annotated_image = np.copy(rgb_image)
        h, w, _ = annotated_image.shape

        for pose_landmarks in detection_result.pose_landmarks:

            for start_idx, end_idx in POSE_CONNECTIONS:
                p1 = pose_landmarks[start_idx]
                p2 = pose_landmarks[end_idx]

                x1 = int(p1.x * w)
                y1 = int(p1.y * h)
                x2 = int(p2.x * w)
                y2 = int(p2.y * h)

                cv2.line(
                    annotated_image,
                    (x1, y1),
                    (x2, y2),
                    (255, 255, 255),
                    2
                )

            for landmark in pose_landmarks:
                cx = int(landmark.x * w)
                cy = int(landmark.y * h)

                cv2.circle(
                    annotated_image,
                    (cx, cy),
                    4,
                    (0, 255, 0),
                    -1
                )

        return annotated_image

    def update_repetitions(self, elbow_angle, hip_angle):
        if elbow_angle is None or hip_angle is None:
            return

        if self.phase == "waiting":
            if elbow_angle > 150 and hip_angle > 150:
                self.phase = "top"
                self.status = "Pronto"

        elif self.phase == "top":
            self.status = "Descendo"

            if elbow_angle < 90:
                self.phase = "bottom"
                self.status = "Subindo"

        elif self.phase == "bottom":
            if elbow_angle > 150:
                self.count += 1
                self.phase = "top"
                self.status = "Pronto"

    def process_video(self):
        cap = None

        try:
            if not self.file_name.exists():
                raise FileNotFoundError(
                    f"Vídeo não encontrado: {self.file_name}"
                )

            if not self.model_path.exists():
                raise FileNotFoundError(
                    f"Modelo não encontrado: {self.model_path}"
                )

            cap = cv2.VideoCapture(str(self.file_name))

            if not cap.isOpened():
                raise RuntimeError("Não foi possível abrir o vídeo.")

            fps = cap.get(cv2.CAP_PROP_FPS)

            if not fps or fps <= 0:
                fps = 30.0

            frame_index = 0

            with python.vision.PoseLandmarker.create_from_options(
                self.options
            ) as landmarker:

                while True:
                    ret, frame = cap.read()

                    if not ret:
                        break

                    height, width = frame.shape[:2]

                    scale = min(1.0, 720 / width)

                    if scale < 1.0:
                        frame = cv2.resize(
                            frame,
                            (
                                int(width * scale),
                                int(height * scale)
                            )
                        )

                    rgb_frame = cv2.cvtColor(
                        frame,
                        cv2.COLOR_BGR2RGB
                    )

                    mp_image = mp.Image(
                        image_format=mp.ImageFormat.SRGB,
                        data=rgb_frame
                    )

                    timestamp = int(frame_index * 1000 / fps)
                    frame_index += 1

                    detection_result = landmarker.detect_for_video(
                        mp_image,
                        timestamp
                    )

                    elbow_angle, hip_angle = self.get_angles(
                        detection_result
                    )

                    self.update_repetitions(
                        elbow_angle,
                        hip_angle
                    )

                    annotated_image = self.draw_landmarks_on_image(
                        rgb_frame,
                        detection_result
                    )

                    if elbow_angle is not None:
                        cv2.putText(
                            annotated_image,
                            f"Elbow: {int(elbow_angle)}",
                            (20, 35),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (255, 255, 255),
                            2
                        )

                    self.put_latest(
                        (
                            np.ascontiguousarray(annotated_image),
                            self.count,
                            self.status
                        )
                    )

        except Exception as e:
            self.error = str(e)

        finally:
            if cap is not None:
                cap.release()

            self.finished.set()

    def run(self):
        if self.thread is not None and self.thread.is_alive():
            return self.thread

        self.thread = threading.Thread(
            target=self.process_video,
            daemon=True
        )

        self.thread.start()

        return self.thread
