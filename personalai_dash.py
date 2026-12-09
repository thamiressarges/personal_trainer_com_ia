import streamlit as st
from personal_ia import *

st.set_page_config(
    layout='wide'
)

personalAI = PersonalAI('flexoes.mp4')
personalAI.run(True)

placeholder = st.empty()

count = 0
status = 'relaxed'
dir = 'down'

while True:
    frame, landmarks, ts = personalAI.image_q.get()
    if frame is None:
        break

    if landmarks and len(landmarks.pose_landmarks) > 0:
        frame, elbow_angle = personalAI.find_angle(frame, landmarks, 12, 14, 16, True)
        frame, hip_angle = personalAI.find_angle(frame, landmarks, 11, 23, 25, True)

        elbow_angle = abs(elbow_angle)
        hip_angle = abs(hip_angle)

        if status == 'relaxed' and elbow_angle > 150 and hip_angle > 150:
            status = 'ready'
            dir = 'down'

        if status == 'ready':
            if dir == 'down' and elbow_angle < 90:
                dir = 'up'
                count += 0.5
            elif dir == 'up' and elbow_angle > 150:
                dir = 'down'
                count += 0.5

    with placeholder.container():
        col1, col2 = st.columns([0.4, 0.6])

        col1.image(frame)

        col2.markdown('### **Status:** ' + status)
        col2.markdown(f'### Count: {int(count)}')