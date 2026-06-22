"""
rag_setup.py — Modul untuk memuat dokumen PDF, melakukan chunking,
menghitung embeddings, dan menyimpannya ke FAISS Vector Store.
"""

import os
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# ──────────────────────────────────────────────
# Konfigurasi
# ──────────────────────────────────────────────
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
VECTORSTORE_DIR = Path(__file__).resolve().parent.parent / "vectorstore"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# ──────────────────────────────────────────────
# Fungsi Utama
# ──────────────────────────────────────────────

def get_embeddings():
    """Mengembalikan model embedding HuggingFace."""
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def load_pdfs(data_dir: Path = DATA_DIR):
    """Memuat semua file PDF dari direktori data."""
    documents = []
    pdf_files = list(data_dir.glob("*.pdf"))

    if not pdf_files:
        print(f"[WARNING] Tidak ada file PDF ditemukan di '{data_dir}'.")
        print("   Silakan tambahkan file PDF tentang moderasi beragama ke folder 'data/'.")
        return documents

    for pdf_path in pdf_files:
        print(f"[LOAD] Memuat: {pdf_path.name}")
        loader = PyPDFLoader(str(pdf_path))
        documents.extend(loader.load())

    print(f"[OK] Total halaman dimuat: {len(documents)}")
    return documents


def split_documents(documents, chunk_size=800, chunk_overlap=200):
    """Memotong dokumen menjadi chunks yang lebih kecil."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = text_splitter.split_documents(documents)
    print(f"[OK] Total chunks setelah splitting: {len(chunks)}")
    return chunks


def create_vectorstore(chunks, embeddings, save_dir: Path = VECTORSTORE_DIR):
    """Membuat FAISS vector store dari chunks dan menyimpannya ke disk."""
    print("[PROCESS] Menghitung embeddings dan membangun vector store...")
    vectorstore = FAISS.from_documents(chunks, embeddings)

    save_dir.mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(str(save_dir))
    print(f"[OK] Vector store disimpan di: {save_dir}")
    return vectorstore


def load_vectorstore(embeddings, load_dir: Path = VECTORSTORE_DIR):
    """Memuat FAISS vector store dari disk."""
    if not load_dir.exists():
        return None
    return FAISS.load_local(
        str(load_dir), embeddings, allow_dangerous_deserialization=True
    )


def get_retriever(k: int = 4):
    """
    Mengembalikan retriever dari vector store yang sudah ada.
    Jika vector store belum ada, mengembalikan None.
    """
    embeddings = get_embeddings()
    vectorstore = load_vectorstore(embeddings)
    if vectorstore is None:
        return None
    return vectorstore.as_retriever(search_kwargs={"k": k})


# ──────────────────────────────────────────────
# Entry point: jalankan untuk ingest PDF
# ──────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 50)
    print("[START] RAG Ingestion - Chatbot Moderasi Agama")
    print("=" * 50)

    # 1. Pastikan folder data ada
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # 2. Muat PDF
    docs = load_pdfs()
    if not docs:
        print("\n[ERROR] Proses dihentikan. Tambahkan file PDF ke folder 'data/' terlebih dahulu.")
        exit(1)

    # 3. Chunking
    chunks = split_documents(docs)

    # 4. Buat & simpan vector store
    emb = get_embeddings()
    create_vectorstore(chunks, emb)

    print("\n[DONE] Ingestion selesai! Vector store siap digunakan.")

