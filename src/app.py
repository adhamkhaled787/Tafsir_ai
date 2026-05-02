import streamlit as st
import chromadb
import fitz
import os
from pathlib import Path
from groq import Groq
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv

# ── Paths ─────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent.parent
DOCS_DIR = BASE_DIR / "data" / "documents"
VEC_DIR  = BASE_DIR / "data" / "vectorstore"
DOCS_DIR.mkdir(parents=True, exist_ok=True)
VEC_DIR.mkdir(parents=True, exist_ok=True)

# ── Environment ───────────────────────────────────────────
load_dotenv(BASE_DIR / ".env")

# ── Page config ───────────────────────────────────────────
st.set_page_config(
    page_title="TafsirAI",
    page_icon="📄",
    layout="wide"
)

# ── Header ────────────────────────────────────────────────
st.title("TafsirAI — تفسير 📄")
st.caption("Ask questions about any Egyptian company annual report")
st.divider()

# ── Load models (cached) ──────────────────────────────────
@st.cache_resource
def load_models():
    embedder = SentenceTransformer('all-MiniLM-L6-v2')
    gc       = Groq(api_key=os.getenv("GROQ_API_KEY"))
    return embedder, gc

@st.cache_resource
def load_chroma():
    return chromadb.PersistentClient(path=str(VEC_DIR))

embedder, gc  = load_models()
chroma_client = load_chroma()

# ── Session state ─────────────────────────────────────────
if "messages"   not in st.session_state:
    st.session_state.messages   = []
if "collection" not in st.session_state:
    st.session_state.collection = None
if "doc_name"   not in st.session_state:
    st.session_state.doc_name   = None

# ── Helper functions ──────────────────────────────────────
def extract_pdf(pdf_path, filename):
    doc   = fitz.open(pdf_path)
    pages = []
    for i in range(len(doc)):
        text = doc[i].get_text().strip()
        if text:
            pages.append({
                'text':   text,
                'page':   i + 1,
                'source': filename
            })
    doc.close()
    return pages

def chunk_pages(pages):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    chunks = []
    for page in pages:
        for i, chunk in enumerate(splitter.split_text(page['text'])):
            chunks.append({
                'text':   chunk,
                'page':   page['page'],
                'source': page['source'],
                'chunk':  i + 1
            })
    return chunks

def index_document(uploaded_file):
    # Save to disk
    tmp_path = str(DOCS_DIR / uploaded_file.name)
    with open(tmp_path, "wb") as f:
        f.write(uploaded_file.read())

    # Extract + chunk
    pages  = extract_pdf(tmp_path, uploaded_file.name)
    chunks = chunk_pages(pages)

    # Create ChromaDB collection
    col_name = uploaded_file.name\
        .replace(".pdf", "")\
        .replace(" ", "_")\
        .lower()[:50]

    try:
        chroma_client.delete_collection(col_name)
    except:
        pass

    collection = chroma_client.create_collection(
        name=col_name,
        metadata={"hnsw:space": "cosine"}
    )

    texts      = [c['text'] for c in chunks]
    embeddings = embedder.encode(texts).tolist()
    metadatas  = [{'page': c['page'], 'source': c['source'],
                   'chunk': c['chunk']} for c in chunks]
    ids        = [f"chunk_{i}" for i in range(len(chunks))]

    collection.add(
        documents=texts,
        embeddings=embeddings,
        metadatas=metadatas,
        ids=ids
    )

    return collection, len(chunks)

def retrieve(question, collection, n_results=5):
    q_emb   = embedder.encode([question]).tolist()[0]
    results = collection.query(
        query_embeddings=[q_emb],
        n_results=n_results
    )
    chunks_found = []
    for i in range(len(results['documents'][0])):
        chunks_found.append({
            'text': results['documents'][0][i],
            'page': results['metadatas'][0][i]['page']
        })
    return chunks_found

def generate_answer(question, chunks_found):
    context = ""
    for c in chunks_found:
        context += f"[Page {c['page']}]\n{c['text']}\n\n"

    prompt = f"""You are TafsirAI, a financial document analyst \
specializing in Egyptian company reports.

Answer using ONLY the context provided below.
If the answer is not in the context, say \
"I cannot find this information in the document."
Always cite the page number where you found the answer.
Be concise and precise with financial figures.

CONTEXT:
{context}

QUESTION: {question}

ANSWER:"""

    response = gc.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=500,
        temperature=0.1
    )

    answer    = response.choices[0].message.content
    citations = sorted(list(set(
        f"Page {c['page']}" for c in chunks_found)))

    return answer, citations

# ── Sidebar ───────────────────────────────────────────────
with st.sidebar:
    st.header("📂 Document")
    uploaded = st.file_uploader(
        "Upload an annual report PDF",
        type=["pdf"]
    )

    if uploaded:
        if st.session_state.doc_name != uploaded.name:
            with st.spinner("Indexing document..."):
                collection, n_chunks = index_document(uploaded)
                st.session_state.collection = collection
                st.session_state.doc_name   = uploaded.name
                st.session_state.messages   = []
            st.success(f"Indexed {n_chunks} chunks ✓")

    if st.session_state.doc_name:
        st.info(f"Active: {st.session_state.doc_name}")

    st.divider()
    st.markdown("**How it works:**")
    st.markdown("1. Upload a PDF")
    st.markdown("2. Ask any question")
    st.markdown("3. Get answers with page citations")
    st.divider()
    st.caption("TafsirAI · Built with LangChain · ChromaDB · Groq · sentence-transformers")

# ── Main chat ─────────────────────────────────────────────
if st.session_state.collection is None:
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown("### Get started")
        st.markdown("Upload an Egyptian company annual report PDF in the sidebar to begin asking questions.")
        st.markdown("**Example questions you can ask:**")
        st.markdown("- What was the net profit in 2024?")
        st.markdown("- What is the capital adequacy ratio?")
        st.markdown("- What is management guidance for 2025?")
        st.markdown("- What was the return on equity?")
    st.stop()

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])
        if "citations" in msg and msg["citations"]:
            st.caption(f"Sources: {', '.join(msg['citations'])}")

# Chat input
if question := st.chat_input("Ask a question about the document..."):
    # User message
    st.session_state.messages.append({
        "role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)

    # Assistant response
    with st.chat_message("assistant"):
        with st.spinner("Searching document..."):
            chunks_found        = retrieve(
                question, st.session_state.collection)
            answer, citations   = generate_answer(
                question, chunks_found)

        st.write(answer)
        if citations:
            st.caption(f"Sources: {', '.join(citations)}")

        st.session_state.messages.append({
            "role":      "assistant",
            "content":   answer,
            "citations": citations
        })