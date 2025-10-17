import streamlit as st
import fitz  # PyMuPDF
import os
import tempfile
import faiss
import torch

from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

# -----------------------------
# Configuration
# -----------------------------
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "ibm/ibm-3.2b-instruct-v1"  # Replace with exact HuggingFace model ID

# -----------------------------
# Page Config
# -----------------------------
st.set_page_config(page_title="📘 StudyMate", layout="wide")
st.title("📘 StudyMate – AI Academic Assistant")
st.markdown("Upload your textbooks, notes, or papers and ask anything about them!")

# -----------------------------
# Sidebar for File Upload
# -----------------------------
with st.sidebar:
    st.header("📂 Upload PDFs")
    uploaded_files = st.file_uploader("Select one or more PDF files", type="pdf", accept_multiple_files=True)

# -----------------------------
# Session Initialization
# -----------------------------
if "chunks" not in st.session_state:
    st.session_state.chunks = []

if "index" not in st.session_state:
    st.session_state.index = None

if "embed_model" not in st.session_state:
    st.session_state.embed_model = None

# -----------------------------
# Load Models
# -----------------------------
@st.cache_resource(show_spinner=False)
def load_models():
    embedder = SentenceTransformer(EMBEDDING_MODEL)
    tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        LLM_MODEL,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto"
    )
    generator = pipeline("text-generation", model=model, tokenizer=tokenizer, device=0 if torch.cuda.is_available() else -1)
    return embedder, generator

embed_model, qa_pipeline = load_models()

# -----------------------------
# PDF Processing
# -----------------------------
def extract_text_from_pdfs(pdf_files):
    full_text = ""
    for file in pdf_files:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
            tmp_file.write(file.read())
            tmp_path = tmp_file.name
        doc = fitz.open(tmp_path)
        for page in doc:
            full_text += page.get_text()
        doc.close()
        os.remove(tmp_path)
    return full_text

def chunk_text(text, chunk_size=500, overlap=50):
    chunks = []
    start = 0
    while start < len(text):
        end = min(len(text), start + chunk_size)
        chunk = text[start:end]
        chunks.append(chunk)
        start += chunk_size - overlap
    return chunks

def build_faiss_index(chunks, embedder):
    vectors = embedder.encode(chunks, show_progress_bar=False)
    dimension = vectors.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(vectors)
    return index, vectors

# -----------------------------
# Process PDFs and Build Index
# -----------------------------
if uploaded_files:
    with st.spinner("🔍 Processing documents..."):
        full_text = extract_text_from_pdfs(uploaded_files)
        chunks = chunk_text(full_text)
        faiss_index, _ = build_faiss_index(chunks, embed_model)

        st.session_state.chunks = chunks
        st.session_state.index = faiss_index

    st.success("✅ Documents processed and indexed!")

# -----------------------------
# Ask a Question
# -----------------------------
st.markdown("## 🤔 Ask a Question")
question = st.text_input("What would you like to know?", placeholder="e.g. What is the definition of quantum entanglement?")

if st.button("💡 Get Answer") and question:
    if not st.session_state.index:
        st.warning("Please upload PDFs first.")
    else:
        with st.spinner("🔎 Retrieving relevant context..."):
            q_embed = embed_model.encode([question])
            D, I = st.session_state.index.search(q_embed, k=5)
            top_chunks = [st.session_state.chunks[i] for i in I[0]]

            context = "\n\n".join(top_chunks)

        with st.spinner("🧠 Generating answer..."):
            prompt = f"""You are an academic assistant. Based on the following context, answer the question clearly.

Context:
{context}

Question:
{question}

Answer:"""

            response = qa_pipeline(prompt, max_new_tokens=300, temperature=0.7)
            answer = response[0]["generated_text"].split("Answer:")[-1].strip()

        st.markdown("### 📖 Answer")
        st.success(answer)

        with st.expander("📄 Show Retrieved Context"):
            st.text(context)

# -----------------------------
# Footer
# -----------------------------
st.markdown("---")
st.markdown("🔬 Built with **Streamlit**, **FAISS**, **PyMuPDF**, and **Hugging Face Transformers**")

