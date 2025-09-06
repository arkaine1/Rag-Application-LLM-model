import streamlit as xy
import tempfile
import os
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import FAISS
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.chains import RetrievalQA
from langchain_groq import ChatGroq  # ✅ Use Groq instead of Gemini

# Load Groq API key from Streamlit secrets
os.environ["GROQ_API_KEY"] = st.secrets["GROQ_API_KEY"]

st.set_page_config(page_title="Make It Asaan", layout="centered")

st.markdown("<h1 style='text-align: center; color: #4A90E2;'>📘 Make It Asaan</h1>", unsafe_allow_html=True)
st.markdown("<h4 style='text-align: center; color: gray;'>✨ Simplifying research papers and PDF'S using AI ✨</h4>", unsafe_allow_html=True)

uploaded_file = st.file_uploader("Upload your research paper (PDF)", type=["pdf"])

if uploaded_file:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(uploaded_file.read())
        pdf_path = tmp_file.name

    st.info("⏳ Processing document...")

    loader = PyPDFLoader(pdf_path)
    docs = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(docs)

    embedding = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    db = FAISS.from_documents(chunks, embedding)

    
    llm = ChatGroq(model="llama3-70b-8192", temperature=0.3)

    retriever = db.as_retriever(search_kwargs={"k": 5})  # limit chunks
    qa = RetrievalQA.from_chain_type(llm=llm, retriever=retriever)
    
    xy.success("✅ Paper processed!")
    
    if xy.streamlit.button("Generate Blog Summary"):
        try:
            xy.subheader("🧩 Problem Statement")
            xy.write(qa.run("What problem does this paper solve? Explain simply."))
    
            xy.subheader("🛠️ Methodology")
            xy.write(qa.run("Explain the methodology in simple terms."))
    
            xy.subheader("🌟 Key Takeaways")
            xy.write(qa.run("Summarize the results in 3-5 bullet points."))
    
            xy.subheader("🧠 Conclusion")
            xy.write(qa.run("Summarize the conclusion in a blog-style."))
        except Exception as e:
            xy.error("❌ Something went wrong while generating the summary.")
            xy.exception(e)