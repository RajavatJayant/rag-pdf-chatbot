import streamlit as st
from utils import load_pdf, split_text, create_vector_store, get_answer
import os

# --- Page Config ---
st.set_page_config(
    page_title="DocuMind AI",
    page_icon="🧠",
    layout="centered"
)

# --- Custom CSS ---
st.markdown("""
    <style>
    .main { background-color: #0f1117; }
    .stTextInput > div > div > input {
        background-color: #1e1e2e;
        color: white;
        border-radius: 10px;
    }
    button {
        background-color: #238636 !important;
        color: white !important;
        border: none !important;
        border-radius: 10px !important;
        padding: 12px 20px !important;
        font-weight: bold !important;
        cursor: pointer !important;
    }
    button:hover {
        background-color: #2ea043 !important;
    }
    .stFileUploader {
        color: white;
    }
    [data-testid="fileUploadDropzone"] {
        background-color: #1e1e2e !important;
        border: 2px dashed #238636 !important;
        border-radius: 10px !important;
    }
    .chat-message {
        padding: 1rem;
        border-radius: 10px;
        margin-bottom: 10px;
    }
    </style>
""", unsafe_allow_html=True)

# --- Header ---
st.title("🧠 DocuMind AI")
st.markdown("*Ask anything from your PDF documents using RAG + Gemini*")
st.divider()

# --- Session State ---
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "doc_processed" not in st.session_state:
    st.session_state.doc_processed = False

# --- Sidebar ---
with st.sidebar:
    st.header("⚙️ Configuration")
    api_key = st.text_input("🔑 HuggingFace API Key", type="password", placeholder="Enter your HuggingFace API key")
    st.markdown("[Get free HuggingFace API key →](https://huggingface.co/settings/tokens)")
    st.divider()

    st.header("📄 Upload Document")
    uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])

    if uploaded_file and api_key:
        if st.button("🚀 Process Document", use_container_width=True):
            with st.spinner("Reading and indexing your document..."):
                try:
                    # Save temp file
                    with open("temp.pdf", "wb") as f:
                        f.write(uploaded_file.read())

                    raw_text = load_pdf("temp.pdf")
                    chunks = split_text(raw_text)
                    st.session_state.vector_store = create_vector_store(chunks, api_key)
                    st.session_state.doc_processed = True
                    st.session_state.chat_history = []
                    os.remove("temp.pdf")
                    st.success(f"✅ Processed {len(chunks)} chunks!")
                except Exception as e:
                    st.error(f"Error: {str(e)}")
    elif uploaded_file and not api_key:
        st.warning("⚠️ Please enter your API key first")

    if st.session_state.doc_processed:
        if st.button("🗑️ Clear & Reset", use_container_width=True):
            st.session_state.chat_history = []
            st.session_state.vector_store = None
            st.session_state.doc_processed = False
            st.rerun()

    st.divider()
    st.markdown("**Built with:**")
    st.markdown("🔗 LangChain · 🔍 FAISS · 🤖 Gemini · 🎈 Streamlit")

# --- Main Chat Area ---
if not st.session_state.doc_processed:
    st.info("👈 Upload a PDF and enter your Gemini API key in the sidebar to get started.")
    st.markdown("""
    ### 💡 What you can do:
    - 📚 Upload any PDF (research paper, book, notes, resume)
    - 💬 Ask questions in natural language
    - 🎯 Get precise answers with context from your document
    """)
else:
    st.success("✅ Document ready! Ask your questions below.")

    # Display chat history
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Chat input
    if prompt := st.chat_input("Ask something about your document..."):
        # Add user message
        st.session_state.chat_history.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Get AI response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    response = get_answer(
                        prompt,
                        st.session_state.vector_store,
                        api_key,
                        st.session_state.chat_history
                    )
                    st.markdown(response)
                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": response
                    })
                except Exception as e:
                    st.error(f"Error generating response: {str(e)}")
