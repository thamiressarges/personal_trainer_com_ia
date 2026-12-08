import time
import streamlit as st
from personal_ia import PersonalAI

st.set_page_config(layout='wide')

col1, col2 = st.columns([0.4, 0.6])
video_placeholder = col1.empty()
status_placeholder = col2.empty()
count_placeholder = col2.empty()

status_placeholder.markdown('### **Status:** relaxed')
count_placeholder.markdown('### Count: 0')

personal_ai = PersonalAI('flexoes.mp4')

count = 0.0
status = 'relaxed'
direction = 'down'
last_time = time.time()

for frame, landmarks, ts in personal_ai.frames(draw=True):
    if landmarks and len(landmarks.pose_landmarks) > 0:
        frame, elbow_angle = personal_ai.find_angle(frame, landmarks, 12, 14, 16, True)
        frame, hip_angle = personal_ai.find_angle(frame, landmarks, 11, 23, 25, True)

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

    video_placeholder.image(frame, channels='RGB', use_container_width=True)
    status_placeholder.markdown('### **Status:** ' + status)
    count_placeholder.markdown(f'### Count: {int(count)}')

    elapsed = time.time() - last_time
    wait = (1.0 / personal_ai.fps) - elapsed
    if wait > 0:
        time.sleep(wait)
    last_time = time.time()

status_placeholder.markdown('### **Status:** finalizado')
count_placeholder.markdown(f'### Count: {int(count)}')