import os
import tempfile
import streamlit as st
from personal_ia import PersonalAI

st.set_page_config(layout='wide')


@st.cache_resource(show_spinner=False)
def process():
    output_path = os.path.join(tempfile.gettempdir(), 'flexoes_saida.mp4')
    personal_ai = PersonalAI('flexoes.mp4')
    count = personal_ai.process_video(output_path)
    with open(output_path, 'rb') as f:
        video_bytes = f.read()
    return video_bytes, int(count)


col1, col2 = st.columns([0.4, 0.6])

with st.spinner('Processando vídeo...'):
    video_bytes, count = process()

col1.video(video_bytes, format='video/mp4', autoplay=True, muted=True, loop=True)
col2.markdown('### **Status:** finalizado')
col2.markdown(f'### Count: {count}')