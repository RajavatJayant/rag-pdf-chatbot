import os
from PyPDF2 import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEndpoint
from langchain_community.vectorstores import FAISS
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from langchain.embeddings.base import Embeddings
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np


def load_pdf(file_path: str) -> str:
    """Extract raw text from a PDF file."""
    reader = PdfReader(file_path)
    text = ""
    for page in reader.pages:
        extracted = page.extract_text()
        if extracted:
            text += extracted + "\n"
    if not text.strip():
        raise ValueError("Could not extract text from PDF. It may be scanned/image-based.")
    return text


class SimpleEmbeddings(Embeddings):
    """Simple embeddings using TF-IDF vectorization."""
    
    def __init__(self, texts):
        self.vectorizer = TfidfVectorizer(max_features=384, stop_words='english')
        self.vectorizer.fit(texts)
    
    def embed_documents(self, texts):
        """Embed documents."""
        return self.vectorizer.transform(texts).toarray().tolist()
    
    def embed_query(self, text):
        """Embed a query."""
        return self.vectorizer.transform([text]).toarray()[0].tolist()


def split_text(text: str) -> list:
    """Split text into overlapping chunks for better retrieval."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", ".", "!", "?", " ", ""]
    )
    chunks = splitter.split_text(text)
    return chunks


def create_vector_store(chunks: list, api_key: str):
    """Create a FAISS vector store from text chunks using TF-IDF embeddings."""
    # Use simple TF-IDF embeddings (no external dependencies needed)
    embeddings = SimpleEmbeddings(chunks)
    vector_store = FAISS.from_texts(chunks, embedding=embeddings)
    return vector_store


def get_answer(question: str, vector_store, api_key: str, chat_history: list) -> str:
    """Retrieve relevant chunks and generate an answer using HuggingFace."""
    # Use HuggingFace's free inference API
    llm = HuggingFaceEndpoint(
        repo_id="mistralai/Mistral-7B-Instruct-v0.1",
        huggingfacehub_api_token=api_key,
        temperature=0.3,
        max_new_tokens=500
    )

    # Convert chat history to LangChain format
    formatted_history = []
    history_pairs = []
    for i in range(0, len(chat_history) - 1, 2):
        if i + 1 < len(chat_history):
            human = chat_history[i]["content"]
            ai = chat_history[i + 1]["content"]
            history_pairs.append((human, ai))

    memory = ConversationBufferMemory(
        memory_key="chat_history",
        return_messages=True,
        output_key="answer"
    )

    # Load previous history into memory
    for human_msg, ai_msg in history_pairs:
        memory.save_context({"input": human_msg}, {"answer": ai_msg})

    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 4}
        ),
        memory=memory,
        return_source_documents=False,
        verbose=False
    )

    result = chain.invoke({"question": question})
    return result["answer"]
