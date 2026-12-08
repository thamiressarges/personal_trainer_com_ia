import os
import math
import subprocess
import cv2
import imageio_ffmpeg
import mediapipe as mp
from mediapipe.tasks import python
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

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


class PersonalAI:
    def __init__(self, file_name='flexoes.mp4', model_name='pose_landmarker_full.task', scale=0.4):
        self.file_name = os.path.join(BASE_DIR, file_name)
        self.model_path = os.path.join(BASE_DIR, model_name)
        self.scale = scale
        self.fps = 30.0

    def build_options(self):
        return python.vision.PoseLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=self.model_path),
            running_mode=python.vision.RunningMode.VIDEO,
        )

    def find_angle(self, frame, landmarks, p1, p2, p3, draw):
        land = landmarks.pose_landmarks[0]
        h, w, _ = frame.shape

        x1, y1 = land[p1].x, land[p1].y
        x2, y2 = land[p2].x, land[p2].y
        x3, y3 = land[p3].x, land[p3].y

        angle = abs(math.degrees(
            math.atan2(y3 - y2, x3 - x2) - math.atan2(y1 - y2, x1 - x2)
        ))
        if angle > 180:
            angle = 360 - angle

        if draw:
            position = (int(x2 * w + 10), int(y2 * h + 10))
            cv2.putText(
                frame,
                str(int(angle)),
                position,
                cv2.FONT_HERSHEY_PLAIN,
                1.5,
                (255, 255, 0),
                2,
            )
        return frame, angle

    def draw_landmarks_on_image(self, rgb_image, detection_result):
        annotated_image = np.ascontiguousarray(np.copy(rgb_image))
        h, w, _ = annotated_image.shape

        for pose_landmarks in detection_result.pose_landmarks:
            for start_idx, end_idx in POSE_CONNECTIONS:
                if start_idx < len(pose_landmarks) and end_idx < len(pose_landmarks):
                    p1 = pose_landmarks[start_idx]
                    p2 = pose_landmarks[end_idx]
                    cv2.line(
                        annotated_image,
                        (int(p1.x * w), int(p1.y * h)),
                        (int(p2.x * w), int(p2.y * h)),
                        (255, 255, 255),
                        2,
                    )

            for landmark in pose_landmarks:
                cv2.circle(
                    annotated_image,
                    (int(landmark.x * w), int(landmark.y * h)),
                    4,
                    (0, 255, 0),
                    -1,
                )

        return annotated_image

    def process_video(self, output_path):
        cap = cv2.VideoCapture(self.file_name)
        fps = cap.get(cv2.CAP_PROP_FPS)
        self.fps = fps if fps and fps > 0 else 30.0
        step = int(1000 / self.fps)
        calc_ts = 0

        count = 0.0
        status = 'relaxed'
        direction = 'down'
        ffmpeg_proc = None

        try:
            with python.vision.PoseLandmarker.create_from_options(self.build_options()) as landmarker:
                while cap.isOpened():
                    ret, frame = cap.read()
                    if not ret:
                        break

                    frame = cv2.resize(frame, None, fx=self.scale, fy=self.scale)
                    h, w = frame.shape[:2]
                    h -= h % 2
                    w -= w % 2
                    frame = frame[:h, :w]

                    rgb_frame = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

                    calc_ts += step
                    detection_result = landmarker.detect_for_video(mp_image, calc_ts)

                    out_frame = self.draw_landmarks_on_image(rgb_frame, detection_result)

                    if detection_result.pose_landmarks:
                        out_frame, elbow_angle = self.find_angle(out_frame, detection_result, 12, 14, 16, True)
                        out_frame, hip_angle = self.find_angle(out_frame, detection_result, 11, 23, 25, True)

                        if status == 'relaxed' and elbow_angle > 150 and hip_angle > 150:
                            status = 'ready'
                            direction = 'down'

                        if status == 'ready':
                            if direction == 'down' and elbow_angle < 90:
                                direction = 'up'
                                count += 0.5
                            elif direction == 'up' and elbow_angle > 150:
                                direction = 'down'
                                count += 0.5

                    cv2.rectangle(out_frame, (0, 0), (w, 60), (0, 0, 0), -1)
                    cv2.putText(out_frame, f'Status: {status}', (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                    cv2.putText(out_frame, f'Count: {int(count)}', (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

                    bgr_out = cv2.cvtColor(out_frame, cv2.COLOR_RGB2BGR)

                    if ffmpeg_proc is None:
                        ffmpeg_proc = subprocess.Popen(
                            [
                                imageio_ffmpeg.get_ffmpeg_exe(),
                                '-y',
                                '-f', 'rawvideo',
                                '-pix_fmt', 'bgr24',
                                '-s', f'{w}x{h}',
                                '-r', str(self.fps),
                                '-i', '-',
                                '-an',
                                '-vcodec', 'libx264',
                                '-pix_fmt', 'yuv420p',
                                '-preset', 'veryfast',
                                '-movflags', '+faststart',
                                output_path,
                            ],
                            stdin=subprocess.PIPE,
                            stderr=subprocess.DEVNULL,
                        )

                    ffmpeg_proc.stdin.write(bgr_out.tobytes())
        finally:
            cap.release()
            if ffmpeg_proc is not None:
                ffmpeg_proc.stdin.close()
                ffmpeg_proc.wait()

        return count