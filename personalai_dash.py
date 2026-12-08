import time
import cv2
import streamlit as st
from personal_ia import PersonalAI


@st.cache_data(show_spinner=False)
def processar(file_name):
    cap = cv2.VideoCapture(file_name)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()

    ai = PersonalAI(file_name)
    ai.run(draw=True, display=False)

    frames = []
    dados = []
    repeticoes = 0
    status = 'subindo'
    angulo = 0

    while True:
        frame, result, ts = ai.image_q.get()
        if frame is None:
            break

        if result.pose_landmarks:
            _, angulo = ai.find_angle(frame, result, 11, 13, 15, draw=False)
            angulo = abs(angulo)
            if angulo > 180:
                angulo = 360 - angulo

            if angulo < 90 and status == 'subindo':
                status = 'descendo'
            elif angulo > 160 and status == 'descendo':
                status = 'subindo'
                repeticoes += 1

        ok, jpg = cv2.imencode('.jpg', cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 80])
        frames.append(jpg.tobytes())
        dados.append({'reps': repeticoes, 'status': status, 'angle': int(angulo)})

    return frames, dados, fps


with st.spinner('Processando vídeo...'):
    frames, dados, fps = processar('flexoes.mp4')

col_video, col_info = st.columns([2, 1])

with col_video:
    video_box = st.empty()

with col_info:
    reps_box = st.empty()
    status_box = st.empty()
    angle_box = st.empty()

if st.button('Iniciar'):
    passo = 2
    atraso = passo / fps

    for i in range(0, len(frames), passo):
        inicio = time.time()

        video_box.image(frames[i], use_container_width=True)
        reps_box.metric('Repetições', dados[i]['reps'])
        status_box.metric('Status', dados[i]['status'])
        angle_box.metric('Ângulo', f"{dados[i]['angle']}°")

        restante = atraso - (time.time() - inicio)
        if restante > 0:
            time.sleep(restante)