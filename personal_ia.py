import queue
import threading
import cv2
import mediapipe as mp
from mediapipe.framework.formats import landmark_pb2
from mediapipe.tasks import python
import numpy as np
from mediapipe import solutions
import math


class PersonalAI:
    def __init__(self, file_name='flexoes.mp4'):
        self.file_name = file_name
        self.image_q = queue.Queue()
        model_path = 'pose_landmarker_full.task'

        self.options = python.vision.PoseLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=model_path),
            running_mode=python.vision.RunningMode.VIDEO,
        )

    def find_angle(self, frame, landmarks, p1, p2, p3, draw):
        land = landmarks.pose_landmarks[0]
        h, w, c = frame.shape

        x1, y1 = (land[p1].x, land[p1].y)
        x2, y2 = (land[p2].x, land[p2].y)
        x3, y3 = (land[p3].x, land[p3].y)

        angle = math.degrees(
            math.atan2(y3 - y2, x3 - x2) - math.atan2(y1 - y2, x1 - x2)
        )

        position = (int(x2 * w + 10), int(y2 * h + 10))

        if draw:
            frame = cv2.putText(
                frame,
                str(int(angle)),
                position,
                cv2.FONT_HERSHEY_PLAIN,
                2,
                (0, 0, 0),
                2,
            )
        return frame, angle

    def draw_landmarks_on_image(self, rgb_image, detection_result):
        pose_landmarks_list = detection_result.pose_landmarks
        annotated_image = np.copy(rgb_image)

        for idx in range(len(pose_landmarks_list)):
            pose_landmarks = pose_landmarks_list[idx]

            pose_landmarks_proto = landmark_pb2.NormalizedLandmarkList()
            pose_landmarks_proto.landmark.extend([
                landmark_pb2.NormalizedLandmark(
                    x=landmark.x,
                    y=landmark.y,
                    z=landmark.z,
                )
                for landmark in pose_landmarks
            ])

            solutions.drawing_utils.draw_landmarks(
                annotated_image,
                pose_landmarks_proto,
                solutions.pose.POSE_CONNECTIONS,
                solutions.drawing_styles.get_default_pose_landmarks_style(),
            )

        return annotated_image

    def process_video(self, draw, display):
        with python.vision.PoseLandmarker.create_from_options(self.options) as landmarker:
            cap = cv2.VideoCapture(filename=self.file_name)
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            calc_ts = 0

            while cap.isOpened():
                ret, frame = cap.read()

                if not ret:
                    break

                frame = cv2.resize(frame, None, fx=0.3, fy=0.3)
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb_frame,
                )

                calc_ts += int(1000 / fps)

                detection_result = landmarker.detect_for_video(mp_image, calc_ts)

                annotated_image = self.draw_landmarks_on_image(
                    rgb_frame,
                    detection_result,
                )

                if draw:
                    frame_to_send = annotated_image
                else:
                    frame_to_send = rgb_frame

                if display:
                    cv2.imshow('Video', cv2.cvtColor(annotated_image, cv2.COLOR_RGB2BGR))
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break

                self.image_q.put((frame_to_send, detection_result, calc_ts))

        self.image_q.put((None, None, 'done'))
        cap.release()
        if display:
            cv2.destroyAllWindows()

    def run(self, draw, display=False):
        t1 = threading.Thread(target=self.process_video, args=(draw, display), daemon=True)
        t1.start()
        return t1