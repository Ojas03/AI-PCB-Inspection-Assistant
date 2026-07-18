import streamlit as st
from PIL import Image
import os

from ai_engine import inspect_pcb

st.set_page_config(
    page_title="AI PCB Inspection Assistant",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 AI PCB Inspection Assistant")

left, right = st.columns([1, 1])

with left:

    uploaded = st.file_uploader(
        "Upload PCB Image",
        type=["png", "jpg", "jpeg"]
    )

    if uploaded:

        image = Image.open(uploaded)

        st.image(image, use_container_width=True)

        os.makedirs("temp", exist_ok=True)

        image_path = os.path.join(
            "temp",
            uploaded.name
        )

        image.save(image_path)

        if st.button("Analyze PCB"):

            with st.spinner("Analyzing PCB..."):

                result = inspect_pcb(image_path)

            st.session_state["result"] = result

with right:

    st.subheader("Inspection Result")

    if "result" in st.session_state:

        st.markdown("### Vision Analysis")

        st.write(st.session_state["result"]["vision"])

        st.markdown("---")

        st.markdown("### Repair Guide")

        st.write(st.session_state["result"]["repair"])

    else:

        st.info("Upload an image and click Analyze PCB.")