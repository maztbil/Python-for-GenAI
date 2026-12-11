import runpy
from pathlib import Path

import streamlit as st

MODULE = Path(__file__).resolve().parents[2]


def home():
    st.title("GenAI Apps")
    st.write("Pilih Chat atau RAG di sidebar.")


def chat():
    runpy.run_path(str(MODULE / "poin_18_2_minimal_chat_app" / "chat_app.py"))


def rag():
    runpy.run_path(str(MODULE / "poin_18_3_rag_chat_app_with_file_upload" / "rag_chat_app.py"))


st.navigation([st.Page(home), st.Page(chat, title="Chat"), st.Page(rag, title="RAG")]).run()
