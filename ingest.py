"""
Document ingestion pipeline for Reliance Financial Reports RAG system.
Discovers PDFs under data/, extracts page text with 1-indexed page numbers,
splits into text chunks, embeds using configured provider (Ollama / OpenAI),
and persists to ChromaDB.
"""

import os
from pathlib import Path
import chromadb
from dotenv import load_dotenv
from pypdf import PdfReader

load_dotenv()

DATA_DIR = Path(os.getenv("DATA_DIR", "data"))
CHROMA_DIR = os.getenv("CHROMA_DB_DIR", "./chroma_db")
COLLECTION_NAME = os.getenv("CHROMA_COLLECTION_NAME", "reliance_financial_reports")


class RecursiveCharacterTextSplitter:
    """Clean, robust RecursiveCharacterTextSplitter implementation."""

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 150, separators: list = None):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or ["\n\n", "\n", ". ", " ", ""]

    def split_text(self, text: str) -> list:
        if not text or not text.strip():
            return []

        separator = ""
        for s in self.separators:
            if s == "":
                separator = ""
                break
            if s in text:
                separator = s
                break

        splits = text.split(separator) if separator != "" else list(text)

        final_chunks = []
        good_splits = []

        for s in splits:
            if len(s) < self.chunk_size:
                good_splits.append(s)
            else:
                if good_splits:
                    final_chunks.extend(self._merge_splits(good_splits, separator))
                    good_splits = []
                remaining_seps = [sep for sep in self.separators if sep != separator] if separator != "" else [""]
                sub_splitter = RecursiveCharacterTextSplitter(
                    chunk_size=self.chunk_size,
                    chunk_overlap=self.chunk_overlap,
                    separators=remaining_seps,
                )
                final_chunks.extend(sub_splitter.split_text(s))

        if good_splits:
            final_chunks.extend(self._merge_splits(good_splits, separator))

        return [c for c in final_chunks if c.strip()]

    def _merge_splits(self, splits: list, separator: str) -> list:
        docs = []
        current_doc = []
        total = 0
        for s in splits:
            len_s = len(s)
            sep_len = len(separator) if current_doc else 0
            if total + len_s + sep_len > self.chunk_size:
                if total > 0:
                    doc = separator.join(current_doc).strip()
                    if doc:
                        docs.append(doc)
                    while current_doc and total > self.chunk_overlap:
                        removed = current_doc.pop(0)
                        total -= (len(removed) + len(separator))
            current_doc.append(s)
            total += len_s + (len(separator) if len(current_doc) > 1 else 0)

        if current_doc:
            doc = separator.join(current_doc).strip()
            if doc:
                docs.append(doc)
        return docs


def discover_pdfs(data_dir: Path = DATA_DIR):
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory '{data_dir}' does not exist.")
    pdfs = sorted(data_dir.glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(f"No PDF documents found in '{data_dir}'.")
    return pdfs


def extract_pages_from_pdf(pdf_path: Path):
    reader = PdfReader(str(pdf_path))
    pages = []
    for page_no, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            pages.append({
                "text": text.strip(),
                "page": page_no,
                "file": pdf_path.name,
            })
    return pages


def get_embeddings_ollama(texts):
    import requests
    base_url = os.getenv("OLLAMA_BASE_URL", os.getenv("OLLAMA_URL", "http://localhost:11434")).rstrip("/")
    embed_model = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
    try:
        response = requests.post(
            f"{base_url}/api/embed",
            json={"model": embed_model, "input": texts},
            timeout=180,
        )
        response.raise_for_status()
        return response.json()["embeddings"]
    except requests.exceptions.RequestException as e:
        raise RuntimeError(
            f"Ollama embedding failed for model '{embed_model}' at '{base_url}'. "
            f"Please verify Ollama is running and '{embed_model}' model is pulled. Error: {e}"
        ) from e


def get_embeddings_openai(texts):
    from openai import OpenAI
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY is required when RAG_PROVIDER=openai.")
    client = OpenAI(api_key=api_key)
    model = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
    response = client.embeddings.create(model=model, input=texts)
    return [item.embedding for item in response.data]


def get_embeddings_chroma_default(texts):
    from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
    ef = DefaultEmbeddingFunction()
    return ef(texts)


def generate_embeddings(texts):
    provider = os.getenv("RAG_PROVIDER", "ollama").lower()
    if provider == "openai":
        return get_embeddings_openai(texts)
    elif provider == "chroma_default":
        return get_embeddings_chroma_default(texts)
    else:
        return get_embeddings_ollama(texts)


def run_ingestion(data_dir: Path = DATA_DIR, chroma_dir: str = CHROMA_DIR, collection_name: str = COLLECTION_NAME):
    pdfs = discover_pdfs(data_dir)
    print(f"Discovered {len(pdfs)} Reliance financial report PDF(s) under '{data_dir}':")
    for pdf in pdfs:
        print(f" - {pdf.name}")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
    )

    all_pages = []
    chunks = []

    for pdf in pdfs:
        pages = extract_pages_from_pdf(pdf)
        all_pages.extend(pages)
        for page in pages:
            split_texts = splitter.split_text(page["text"])
            for idx, text in enumerate(split_texts):
                chunks.append({
                    "text": text,
                    "file": page["file"],
                    "page": page["page"],
                })

    provider = os.getenv("RAG_PROVIDER", "ollama")
    print(f"\nProcessing Summary:")
    print(f" - Total PDFs processed: {len(pdfs)}")
    print(f" - Total pages extracted: {len(all_pages)}")
    print(f" - Total chunks created: {len(chunks)}")
    print(f" - Embedding provider: {provider}")

    batch_size = 32
    embeddings = []
    for start in range(0, len(chunks), batch_size):
        batch_texts = [c["text"] for c in chunks[start:start + batch_size]]
        batch_embeds = generate_embeddings(batch_texts)
        embeddings.extend(batch_embeds)
        print(f"  Embedded {min(start + batch_size, len(chunks))}/{len(chunks)} chunks...")

    db = chromadb.PersistentClient(path=chroma_dir)
    try:
        db.delete_collection(collection_name)
    except Exception:
        pass

    collection = db.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )

    collection.add(
        ids=[f"chunk-{i}" for i in range(len(chunks))],
        documents=[c["text"] for c in chunks],
        embeddings=embeddings,
        metadatas=[{"file": c["file"], "page": c["page"]} for c in chunks],
    )

    print("\nIngestion successfully completed!")
    print(f" - Collection Name: {collection_name}")
    print(f" - Stored Chunks: {len(chunks)}")
    print(f" - Database Directory: {Path(chroma_dir).resolve()}")

    return {
        "status": "success",
        "pdf_count": len(pdfs),
        "page_count": len(all_pages),
        "chunk_count": len(chunks),
        "collection_name": collection_name,
        "chroma_dir": str(Path(chroma_dir).resolve()),
    }


if __name__ == "__main__":
    run_ingestion()
