import cv2
import mediapipe as mp
from mediapipe.tasks import python
import numpy as np

from mediapipe import solutions
from mediapipe.framework.formats import landmark_pb2

file_name = 'flexoes.mp4'
model_path = 'pose_landmarker_full.task'

def draw_landmarks_on_image(rgb_image, detection_result):
    
    pose_landmarks_list = detection_result.pose_landmarks
    annotated_image = np.copy(rgb_image)

    # Loop através das poses detectadas para desenhar
    for idx in range(len(pose_landmarks_list)):
        pose_landmarks = pose_landmarks_list[idx]

        # Converte os landmarks para o formato protobuf esperado pelo drawing_utils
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

cap = cv2.VideoCapture(filename=file_name)

options = python.vision.PoseLandmarkerOptions(
    base_option = python.BaseOptions(model_asset_path=model_path),
    running_model= python.vision.RunningMode.VIDEO
)

with python.vision.PoseLandmarker.create_from_options(options) as landmarker:

    while (cap.isOpened()):
        ret, frame = cap.read()
        fps = cap.get(cv2.CAP_PROP_FPS)
        calc_ts = [0,0]

        if ret:
            frame = cv2.resize(frame, None, fx=0.3, fy=0.3)

            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
            calc_ts.append(int(calc_ts[-1] + 1000/fps))

            detection_result = landmarker.detect_for_video(mp_image, calc_ts[-1])
            cv2.imshow('Video', frame)

            if cv2.waitKey(25) & 0xFF == ord('q'):
                break
        else:
            break

cap.release()
cv2.destroyAllWindows()