import queue
import time
import numpy as np
import streamlit as st
from personal_ia import *

st.set_page_config(layout='wide')

if 'personal_ai' not in st.session_state:
    st.session_state.personal_ai = PersonalAI('flexoes.mp4')
    st.session_state.thread = st.session_state.personal_ai.run(True)
    st.session_state.count = 0.0
    st.session_state.status = 'relaxed'
    st.session_state.dir = 'down'
    st.session_state.finished = False
    st.session_state.last_frame = None

personalAI = st.session_state.personal_ai

col1, col2 = st.columns([0.4, 0.6])
video_placeholder = col1.empty()
status_placeholder = col2.empty()
count_placeholder = col2.empty()

if not st.session_state.finished:
    try:
        frame, landmarks, ts = personalAI.image_q.get_nowait()

        if frame is None:
            st.session_state.finished = True
        else:
            if landmarks and len(landmarks.pose_landmarks) > 0:
                frame, elbow_angle = personalAI.find_angle(frame, landmarks, 12, 14, 16, True)
                frame, hip_angle = personalAI.find_angle(frame, landmarks, 11, 23, 25, True)

                elbow_angle = abs(elbow_angle)
                hip_angle = abs(hip_angle)

                if st.session_state.status == 'relaxed' and elbow_angle > 150 and hip_angle > 150:
                    st.session_state.status = 'ready'
                    st.session_state.dir = 'down'

                if st.session_state.status == 'ready':
                    if st.session_state.dir == 'down' and elbow_angle < 90:
                        st.session_state.dir = 'up'
                        st.session_state.count += 0.5
                    elif st.session_state.dir == 'up' and elbow_angle > 150:
                        st.session_state.dir = 'down'
                        st.session_state.count += 0.5

            st.session_state.last_frame = np.ascontiguousarray(frame, dtype=np.uint8)

        if st.session_state.last_frame is not None:
            video_placeholder.image(st.session_state.last_frame, channels='RGB', clamp=True)
        status_placeholder.markdown('### **Status:** ' + st.session_state.status)
        count_placeholder.markdown(f'### Count: {int(st.session_state.count)}')

        if not st.session_state.finished:
            st.rerun()

    except queue.Empty:
        if st.session_state.last_frame is not None:
            video_placeholder.image(st.session_state.last_frame, channels='RGB', clamp=True)
        status_placeholder.markdown('### **Status:** ' + st.session_state.status)
        count_placeholder.markdown(f'### Count: {int(st.session_state.count)}')
        time.sleep(0.05)
        st.rerun()
else:
    if st.session_state.last_frame is not None:
        video_placeholder.image(st.session_state.last_frame, channels='RGB', clamp=True)
    status_placeholder.markdown('### **Status:** finalizado')
    count_placeholder.markdown(f'### Count: {int(st.session_state.count)}')