# TafsirAI — تفسير 📄

A local RAG (Retrieval Augmented Generation) system for Egyptian company annual reports. Upload any PDF — ask questions in English or Arabic — get accurate answers grounded in the document with page citations.

![Python](https://img.shields.io/badge/Python-3.9+-blue) ![LangChain](https://img.shields.io/badge/LangChain-RAG-green) ![ChromaDB](https://img.shields.io/badge/ChromaDB-VectorDB-orange) ![Groq](https://img.shields.io/badge/Groq-Llama3.1-purple) ![License](https://img.shields.io/badge/license-MIT-green)

---

## What it does

TafsirAI lets you have a conversation with any Egyptian company annual report. Upload a PDF, ask financial questions, and get precise answers that cite the exact page they came from — no hallucination, no guessing.

```
User: "What was CIB's net profit in 2024?"
TafsirAI: "EGP 28.4 billion (Page 2)"
Sources: Page 2, Page 3, Page 7
```

---

## Why this is different from ChatGPT

| | ChatGPT | TafsirAI |
|---|---|---|
| Knowledge source | Training data (may be outdated) | Your specific document |
| Hallucination risk | High for specific figures | Minimal — answers grounded in text |
| Data privacy | Sent to OpenAI servers | 100% local embeddings |
| Citations | None | Exact page numbers |
| Cost | Subscription | Free (Groq free tier) |
| Arabic documents | Limited | Supported |

---

## How RAG works

```
INDEXING (once per document):
  PDF → PyMuPDF extracts text → LangChain splits into 500-char chunks
  → sentence-transformers converts to 384-dim vectors
  → ChromaDB stores vectors + text + metadata on disk

QUERYING (per question):
  Question → embed → cosine similarity search in ChromaDB
  → retrieve top 5 most relevant chunks
  → Groq (Llama 3.1) answers using only those chunks
  → return answer + page citations
```

---

## Project structure

```
tafsir_ai/
├── data/
│   ├── documents/          # uploaded PDFs stored here
│   └── vectorstore/        # ChromaDB persistent storage
├── notebooks/
│   └── 01_exploration.ipynb  # pipeline development and testing
├── src/
│   └── app.py              # Streamlit web application
├── .env                    # API keys (never commit this)
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Tech stack

| Tool | Purpose | Cost |
|---|---|---|
| `PyMuPDF` | PDF text extraction | Free |
| `LangChain` | RAG orchestration + text splitting | Free |
| `sentence-transformers` | Local embeddings (all-MiniLM-L6-v2) | Free, runs offline |
| `ChromaDB` | Persistent vector database | Free, local |
| `Groq` | LLM inference (Llama 3.1 8B) | Free tier |
| `Streamlit` | Web UI | Free |

**Total cost to run: $0**

---

## Setup

**1. Clone the repo**
```bash
git clone https://github.com/yourusername/tafsir_ai.git
cd tafsir_ai
```

**2. Create virtual environment**
```bash
python -m venv venv
source venv/bin/activate   # Mac/Linux
venv\Scripts\activate      # Windows
```

**3. Install dependencies**
```bash
pip install -r requirements.txt
```

**4. Get a free Groq API key**
- Sign up at `console.groq.com` (free, no credit card)
- Create an API key

**5. Create `.env` file**
```
GROQ_API_KEY=your_groq_key_here
```

**6. Run the app**
```bash
streamlit run src/app.py
```

Open `http://localhost:8501` in your browser.

---

## Usage

1. Upload any Egyptian company annual report PDF using the sidebar
2. Wait for indexing to complete (a few seconds)
3. Ask questions in the chat input
4. Get answers with page citations

**Example questions:**
- "What was the net profit in 2024?"
- "What is the capital adequacy ratio?"
- "What is management guidance for 2025?"
- "How much was invested in technology?"
- "What was the return on equity?"
- "What is the non-performing loans ratio?"

---

## Pipeline details

### Text extraction
PyMuPDF (`fitz`) reads each PDF page and extracts raw text. Each page is tagged with its page number and source filename for citation purposes.

### Chunking
LangChain's `RecursiveCharacterTextSplitter` splits text into 500-character chunks with 50-character overlap. The overlap ensures sentences aren't cut mid-thought and context is preserved across chunk boundaries.

### Embeddings
`all-MiniLM-L6-v2` from sentence-transformers runs entirely locally — no internet required after the initial model download (~90MB). It produces 384-dimension vectors that capture semantic meaning.

### Vector storage
ChromaDB stores embeddings on disk using cosine similarity. Collections persist between sessions — a document only needs to be indexed once.

### Retrieval
At query time the question is embedded and the top 5 most semantically similar chunks are retrieved. Using 5 chunks (vs 3) improves recall for answers spread across multiple sections.

### Generation
Groq's API serves Llama 3.1 8B with a structured prompt that instructs the model to answer only from the provided context and always cite page numbers. Temperature is set to 0.1 for factual precision.

---

## Limitations

- **Table extraction** — PDF tables extract as raw text without structure, which can make numeric comparisons harder to parse
- **Scanned PDFs** — image-based PDFs require OCR (not currently supported)
- **Very large documents** — documents over 200 pages may be slow to index on first upload
- **Arabic text** — Arabic PDFs may extract with right-to-left text ordering issues depending on PDF structure

---

## Potential improvements

- Add OCR support for scanned PDFs using `pytesseract`
- Support Arabic question answering with AraBERT embeddings
- Add document comparison mode (ask questions across multiple reports)
- Deploy to Streamlit Cloud for public access
- Add a reranking step using cross-encoders for better retrieval precision
- Export chat history as PDF report

---

## Requirements

```
pymupdf
langchain
langchain-community
langchain-text-splitters
chromadb
streamlit
sentence-transformers
groq
python-dotenv
```

---

## License

MIT — free to use, modify, and distribute.

---

Built by [Adham](https://github.com/adhamkhaled787) — Computer Engineering student at Alexandria University.

