"""Stage 4 environment landing page, not the ChequeGuard application."""

from importlib.metadata import version
import os
import platform

import streamlit as st


st.set_page_config(page_title="ChequeGuard — Environment", layout="centered")
st.title("ChequeGuard — Docker environment")
st.write("Stage 4 environment only. Document analysis and model acquisition are not implemented.")
st.json({
    "python": platform.python_version(),
    "device": "cpu",
    "cpu_threads": os.environ.get("CPU_THREADS", "2"),
    "torch": version("torch"),
    "streamlit": version("streamlit"),
    "offline": os.environ.get("HF_HUB_OFFLINE") == "1",
    "pretrained_inference_verified": False,
})
st.info("Run the documented container environment check. Installed OCR packages do not establish Persian OCR accuracy or model readiness.")
