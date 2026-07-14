import streamlit as st
import os

from rag.loader import load_pdf


st.set_page_config(
    page_title="AI Research Copilot",
    layout="wide"
)


st.title("📚 AI Research Copilot")

st.write(
    "Upload a research paper and extract its text."
)


uploaded_file = st.file_uploader(
    "Upload PDF",
    type=["pdf"]
)


if uploaded_file:

    save_path = os.path.join(
        "data",
        "papers",
        uploaded_file.name
    )


    with open(save_path, "wb") as f:
        f.write(uploaded_file.getbuffer())


    st.success("PDF uploaded successfully")


    text = load_pdf(save_path)


    st.subheader("Extracted Text")

    st.text_area(
        "Content",
        text,
        height=500
    )