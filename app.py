import os

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

import rag

load_dotenv()


def setting(name, default):
    try:
        return st.secrets[name]
    except Exception:
        return os.getenv(name, default)


@st.cache_resource
def get_embedder():
    return rag.load_embedder()


@st.cache_data(show_spinner="Indexing documents...")
def index_files(files):
    chunks = [c for f in files for c in rag.chunk_pdf(f, f.name)]
    index = rag.build_index(get_embedder(), chunks) if chunks else None
    return chunks, index


st.title("Thai-English Document Assistant")
files = st.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)
question = st.text_input("Ask in Thai or English")

if files and question:
    chunks, index = index_files(files)
    if not chunks:
        st.error("No text found. Scanned PDFs need OCR first.")
        st.stop()
    hits = rag.retrieve(get_embedder(), index, chunks, question)
    client = OpenAI(
        base_url=setting("LLM_BASE_URL", "http://localhost:11434/v1"),
        api_key=setting("LLM_API_KEY", "ollama"),
    )
    try:
        st.write(rag.answer(client, setting("LLM_MODEL", "qwen2.5:7b"), question, hits))
    except Exception as e:
        st.error(f"LLM call failed: {e}")
        st.stop()
    for i, h in enumerate(hits, start=1):
        with st.expander(f"[{i}] {h['source']}, page {h['page']}"):
            st.write(h["text"])