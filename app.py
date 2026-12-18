import hashlib
import os
import tempfile
import tomllib

import streamlit as st
from dotenv import load_dotenv
from langchain_classic.chains import RetrievalQA
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq  # ✅ Use Groq instead of Gemini
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

st.set_page_config(page_title="Make It Asaan", layout="centered")

SUMMARY_SECTIONS = [
    ("🧩 Problem Statement", "What problem does this paper solve? Explain simply."),
    ("🛠️ Methodology", "Explain the methodology in simple terms."),
    ("🌟 Key Takeaways", "Summarize the results in 3-5 bullet points."),
    ("🧠 Conclusion", "Summarize the conclusion in a blog-style."),
]


def get_groq_api_key() -> str:
    """Resolve the Groq API key from backend environment variables or Streamlit secrets."""
    env_key = os.environ.get("GROQ_API_KEY", "").strip()
    if env_key:
        return env_key
    try:
        secret_key = st.secrets["GROQ_API_KEY"]
        if secret_key:
            return str(secret_key).strip()
    except Exception:
        pass
    secrets_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".streamlit", "secrets.toml")
    if os.path.exists(secrets_path):
        try:
            with open(secrets_path, "rb") as f:
                secret_key = tomllib.load(f).get("GROQ_API_KEY", "")
            if secret_key:
                return str(secret_key).strip()
        except Exception:
            pass
    return ""


@st.cache_resource(show_spinner="Loading embedding model (one-time setup)...")
def load_embeddings() -> HuggingFaceEmbeddings:
    """Load and cache the HuggingFace embedding model across reruns."""
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


def build_vector_store(pdf_bytes: bytes) -> FAISS:
    """Extract text from PDF bytes, split into chunks, and build a FAISS vector store."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(pdf_bytes)
        pdf_path = tmp_file.name

    try:
        docs = PyPDFLoader(pdf_path).load()
        chunks = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200).split_documents(docs)
        if not chunks:
            raise ValueError("No selectable text found in this PDF (it may be scanned or image-only).")
        return FAISS.from_documents(chunks, load_embeddings())
    finally:
        if os.path.exists(pdf_path):
            os.remove(pdf_path)


groq_api_key = get_groq_api_key()
if groq_api_key:
    os.environ["GROQ_API_KEY"] = groq_api_key

st.markdown("<h1 style='text-align: center; color: #4A90E2;'>📘 Make It Asaan</h1>", unsafe_allow_html=True)
st.markdown("<h4 style='text-align: center; color: gray;'>✨ Simplifying research papers and PDF'S using AI ✨</h4>", unsafe_allow_html=True)

uploaded_file = st.file_uploader("Upload your research paper (PDF)", type=["pdf"])

if uploaded_file:
    if not groq_api_key:
        st.error("❌ Backend `GROQ_API_KEY` is not set. Add it to `.streamlit/secrets.toml` or your environment and reload.")
        st.stop()

    pdf_bytes = uploaded_file.getvalue()
    file_hash = hashlib.sha256(pdf_bytes).hexdigest()

    if st.session_state.get("processed_hash") != file_hash:
        try:
            with st.spinner("⏳ Processing document..."):
                st.session_state["vector_db"] = build_vector_store(pdf_bytes)
                st.session_state["processed_hash"] = file_hash
                st.session_state.pop("summary_sections", None)
        except Exception as e:
            st.error("❌ Failed to process the PDF.")
            st.exception(e)
            st.stop()

    st.success("✅ Paper processed!")

    if st.button("Generate Blog Summary"):
        try:
            llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0.3)
            retriever = st.session_state["vector_db"].as_retriever(search_kwargs={"k": 5})
            qa = RetrievalQA.from_chain_type(llm=llm, retriever=retriever)

            with st.spinner("✍️ Generating blog summary..."):
                results = []
                for heading, prompt in SUMMARY_SECTIONS:
                    answer = qa.invoke({"query": prompt})["result"]
                    results.append((heading, answer))
                st.session_state["summary_sections"] = results
        except Exception as e:
            st.error("❌ Something went wrong while generating the summary.")
            st.exception(e)

    for heading, answer in st.session_state.get("summary_sections", []):
        st.subheader(heading)
        st.write(answer)