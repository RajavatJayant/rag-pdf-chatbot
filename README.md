# 🧠 DocuMind AI — RAG-Based Document Q&A Chatbot

An intelligent document Q&A chatbot built using **Retrieval-Augmented Generation (RAG)**.  
Upload any PDF and ask questions in natural language — powered by **Google Gemini + LangChain + FAISS**.

---

## 🚀 Live Demo
> Deploy on Streamlit Cloud — [See deployment steps below](#deployment)

---

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| Language | Python 3.10+ |
| Framework | Streamlit |
| LLM | Google Gemini 1.5 Flash |
| Embeddings | Google Generative AI Embeddings |
| Vector Store | FAISS (Facebook AI Similarity Search) |
| RAG Pipeline | LangChain |
| PDF Parsing | PyPDF2 |

---

## 🧩 Architecture

```
PDF Upload
    ↓
Text Extraction (PyPDF2)
    ↓
Text Chunking (LangChain RecursiveCharacterTextSplitter)
    ↓
Embedding Generation (Gemini Embeddings)
    ↓
Vector Storage (FAISS)
    ↓
User Query → Similarity Search → Top-K Chunks Retrieved
    ↓
Gemini LLM generates answer from retrieved context
    ↓
Response displayed in Chat UI (Streamlit)
```

---

## ⚙️ Local Setup

### 1. Clone the repository
```bash
git clone https://github.com/your-username/rag-document-chatbot.git
cd rag-document-chatbot
```

### 2. Create a virtual environment
```bash
python -m venv venv
source venv/bin/activate        # Mac/Linux
venv\Scripts\activate           # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Add your API key
```bash
cp .env.example .env
# Open .env and add your Gemini API key
```
Get a free key at: https://aistudio.google.com/app/apikey

### 5. Run the app
```bash
streamlit run app.py
```

---

## 🌐 Deployment

### Deploy on Streamlit Cloud (Free)
1. Push your code to GitHub
2. Go to [streamlit.io/cloud](https://streamlit.io/cloud)
3. Click **New App** → select your repo
4. Set `app.py` as the main file
5. Add `GOOGLE_API_KEY` in **Secrets** settings
6. Click **Deploy**

---

## 📁 Project Structure

```
rag-document-chatbot/
│
├── app.py              # Main Streamlit application
├── utils.py            # RAG pipeline (load, chunk, embed, retrieve, answer)
├── requirements.txt    # Python dependencies
├── .env.example        # Environment variable template
├── .gitignore
└── README.md
```

---

## 💡 Features

- 📄 Upload any PDF document
- 💬 Conversational Q&A with memory (multi-turn)
- 🔍 Semantic similarity search via FAISS
- 🤖 Powered by Gemini 1.5 Flash LLM
- 🎨 Clean chat UI built with Streamlit
- 🔒 API key entered at runtime (no hardcoding)

---

## 📌 Future Improvements

- [ ] Support multiple PDF uploads
- [ ] Add source citation with page numbers
- [ ] Export chat history as PDF
- [ ] Support DOCX and TXT file formats
- [ ] Add local LLM support (Ollama)

---

## 👤 Author

**Jayant Rajavat**  
B.Tech CSE (AI/ML) — Ajay Kumar Garg Engineering College  
[LinkedIn](https://linkedin.com/in/jayant-rajavat) · [GitHub](https://github.com/RajavatJayant)

---

## 📜 License

MIT License — feel free to use and modify.
