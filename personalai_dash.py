import streamlit as st
from personal_ia import *

st.set_page_config(
    layout='wide'
)

if 'personalAI' not in st.session_state:
    st.session_state.personalAI = PersonalAI('flexoes.mp4')
    st.session_state.personalAI.run(True)

placeholder = st.empty()

while True:
    frame = st.session_state.personalAI.image_q.get()
    if frame is None:
        break
    placeholder.image(frame, channels='RGB')