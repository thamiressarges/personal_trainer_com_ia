
import streamlit as st
import numpy as np
from personal_ia import PersonalAI


st.set_page_config(
    page_title="Personal AI",
    page_icon="💪",
    layout="wide"
)


if "personal_ai" not in st.session_state:

    st.session_state.personal_ai = PersonalAI(
        file_name="flexoes.mp4",
        model_path="pose_landmarker_full.task"
    )

    st.session_state.personal_ai.run()

    st.session_state.last_frame = None
    st.session_state.finished = False


personal_ai = st.session_state.personal_ai


st.title("Personal AI")
st.subheader("Contador de flexões")


video_col, info_col = st.columns([0.65, 0.35])

with video_col:
    video_placeholder = st.empty()

with info_col:
    status_placeholder = st.empty()
    count_placeholder = st.empty()
    progress_placeholder = st.empty()


@st.fragment(run_every=0.05)
def update_interface():

    while True:
        try:
            frame, count, status = personal_ai.image_q.get_nowait()

            st.session_state.last_frame = frame
            st.session_state.count = count
            st.session_state.status = status

        except Exception:
            break

    if st.session_state.last_frame is not None:

        video_placeholder.image(
            st.session_state.last_frame,
            channels="RGB",
            use_container_width=True
        )

    status = getattr(
        st.session_state,
        "status",
        personal_ai.status
    )

    count = getattr(
        st.session_state,
        "count",
        personal_ai.count
    )

    status_placeholder.markdown(
        f"### Status: {status}"
    )

    count_placeholder.metric(
        "Flexões realizadas",
        int(count)
    )

    if personal_ai.error is not None:
        st.error(personal_ai.error)

    if personal_ai.finished:
        st.session_state.finished = True

        status_placeholder.markdown(
            "### Status: Finalizado"
        )

        return


update_interface()
