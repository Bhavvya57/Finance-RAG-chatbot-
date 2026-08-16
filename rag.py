"""
Retrieval-Augmented Generation (RAG) module for Reliance Financial Reports.
Embeds user queries, queries ChromaDB, retrieves top-k passages, and invokes
the configured LLM with strict grounding instructions.
"""

import os
from pathlib import Path
import chromadb
from dotenv import load_dotenv

load_dotenv()

CHROMA_DIR = os.getenv("CHROMA_DB_DIR", "./chroma_db")
COLLECTION_NAME = os.getenv("CHROMA_COLLECTION_NAME", "reliance_financial_reports")
RAG_PROVIDER = os.getenv("RAG_PROVIDER", "ollama").lower()
DEFAULT_TOP_K = int(os.getenv("RAG_TOP_K", "6"))


def embed_query(text: str):
    provider = os.getenv("RAG_PROVIDER", "ollama").lower()
    if provider == "openai":
        from openai import OpenAI
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY is required when RAG_PROVIDER=openai.")
        client = OpenAI(api_key=api_key)
        model = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
        response = client.embeddings.create(model=model, input=text)
        return response.data[0].embedding
    elif provider == "chroma_default":
        from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
        ef = DefaultEmbeddingFunction()
        return ef([text])[0]
    else:
        import requests
        base_url = os.getenv("OLLAMA_BASE_URL", os.getenv("OLLAMA_URL", "http://localhost:11434")).rstrip("/")
        embed_model = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
        try:
            response = requests.post(
                f"{base_url}/api/embed",
                json={"model": embed_model, "input": text},
                timeout=120,
            )
            response.raise_for_status()
            embeddings = response.json().get("embeddings")
            if not embeddings:
                raise ValueError("Ollama returned empty embeddings.")
            return embeddings[0]
        except requests.exceptions.RequestException as e:
            raise RuntimeError(
                f"Ollama query embedding failed for model '{embed_model}' at '{base_url}'. "
                f"Ensure Ollama is running. Error: {e}"
            ) from e


def retrieve(question: str, top_k: int = DEFAULT_TOP_K):
    chroma_path = Path(CHROMA_DIR)
    if not chroma_path.exists():
        raise FileNotFoundError(
            f"ChromaDB directory '{chroma_path.resolve()}' does not exist. "
            "Please run 'python ingest.py' to index the Reliance financial reports first."
        )

    db = chromadb.PersistentClient(path=str(chroma_path))
    try:
        collection = db.get_collection(COLLECTION_NAME)
    except Exception as exc:
        raise RuntimeError(
            f"Collection '{COLLECTION_NAME}' not found in ChromaDB. "
            "Please run 'python ingest.py' first."
        ) from exc

    if collection.count() == 0:
        return []

    query_vector = embed_query(question)
    results = collection.query(
        query_embeddings=[query_vector],
        n_results=min(top_k, collection.count()),
    )

    sources = []
    if results and results.get("documents") and results["documents"][0]:
        for i, text in enumerate(results["documents"][0]):
            metadata = results["metadatas"][0][i]
            sources.append({
                "text": text,
                "file": metadata.get("file", "Unknown"),
                "page": metadata.get("page", 0),
            })
    return sources


def generate_answer(question: str, sources: list) -> str:
    if not sources:
        return "The requested information is not available in the uploaded documents."

    formatted_context_blocks = []
    for i, s in enumerate(sources, start=1):
        formatted_context_blocks.append(
            f"[Source {i}]\nSource File: {s['file']}\nPage Number: {s['page']}\nPassage Content:\n{s['text']}"
        )
    context_str = "\n\n".join(formatted_context_blocks)

    system_prompt = (
        "You are an expert financial research assistant analyzing Reliance Industries Financial Reports.\n"
        "Your task is to answer user questions accurately based ONLY on the supplied document context.\n"
        "Do NOT use outside knowledge, external web search, or invent unsupported financial facts.\n\n"
        "FINANCIAL DATA & TABLE INTERPRETATION GUIDANCE:\n"
        "1. Extracted PDF text flattens table headers and numeric rows across separate lines. In Reliance quarterly financial results tables:\n"
        "   Header line: '30th Jun’25  31st Mar’25  30th Jun’24  31st Mar’25'\n"
        "   - Column 1 (30th Jun’25 / June 2025): 1st numeric value in row (e.g., Revenue from Operations = 248,660 | Total Income = 263,779 | PAT = 17,445)\n"
        "   - Column 2 (31st Mar’25 / March 2025): 2nd numeric value in row (e.g., Revenue from Operations = 264,573 | Total Income = 269,478 | PAT = 19,407)\n"
        "   - Column 3 (30th Jun’24 / June 2024): 3rd numeric value in row (e.g., Revenue from Operations = 236,217 | Total Income = 240,200 | PAT = 17,448)\n"
        "   - Column 4 (31st Mar’25 Full Year): 4th numeric value in row (e.g., Revenue from Operations = 980,136 | Total Income = 998,114 | PAT = 79,020)\n"
        "   BE VERY CAREFUL to pick the exact matching column index for the requested date!\n\n"
        "2. Reliance reports distinct financial metrics:\n"
        "   - 'Value of Sales & Services (Revenue)': Gross revenue before GST deduction.\n"
        "   - 'Revenue from Operations': Net revenue after GST deduction.\n"
        "   - 'Total Income': Revenue from Operations plus Other Income.\n"
        "   - 'Profit for the Period' / 'Profit After Tax': Net profit after taxes.\n\n"
        "3. When answering queries, state the exact numeric figure (in ₹ crore), the date/quarter, and cite the source filename and page number.\n"
        "4. When comparing figures across quarters (e.g. June 2025 vs June 2024), report both numeric values and state the difference or percentage change cleanly.\n"
        "5. STRICT REFUSAL RULE: If the requested information is genuinely NOT supported by or present in the supplied context, reply EXACTLY with this refusal string and nothing else:\n"
        "\"The requested information is not available in the uploaded documents.\""
    )

    user_prompt = (
        f"QUESTION:\n{question}\n\n"
        f"RETRIEVED DOCUMENT CONTEXT:\n{context_str}\n\n"
        "INSTRUCTIONS:\n"
        "1. Provide a direct, concise, factual answer using ONLY the retrieved context above.\n"
        "2. Always match the requested date/quarter with its exact column value.\n"
        "3. Include the exact numeric figure (in ₹ crore), date/quarter, source filename, and page number.\n"
        "4. If comparing quarters, state the figures for both periods clearly.\n"
        "5. If the information is not present in the context, reply EXACTLY: 'The requested information is not available in the uploaded documents.'"
    )

    provider = os.getenv("RAG_PROVIDER", "ollama").lower()
    if provider == "openai":
        from openai import OpenAI
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY is required when RAG_PROVIDER=openai.")
        client = OpenAI(api_key=api_key)
        model = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o")
        response = client.chat.completions.create(
            model=model,
            temperature=0.0,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        return response.choices[0].message.content.strip()
    else:
        import requests
        base_url = os.getenv("OLLAMA_BASE_URL", os.getenv("OLLAMA_URL", "http://localhost:11434")).rstrip("/")
        llm_model = os.getenv("OLLAMA_LLM_MODEL", "llama3.2:3b")

        # Attempt structured chat API first
        try:
            chat_res = requests.post(
                f"{base_url}/api/chat",
                json={
                    "model": llm_model,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "stream": False,
                    "options": {
                        "temperature": 0.0,
                        "num_predict": 512,
                        "num_ctx": 4096,
                    },
                },
                timeout=300,
            )
            if chat_res.status_code == 200:
                answer = chat_res.json().get("message", {}).get("content", "").strip()
                if answer:
                    return answer
        except requests.exceptions.RequestException:
            pass

        # Fallback to generate API
        full_prompt = f"{system_prompt}\n\n{user_prompt}"
        try:
            response = requests.post(
                f"{base_url}/api/generate",
                json={
                    "model": llm_model,
                    "prompt": full_prompt,
                    "stream": False,
                    "options": {
                        "temperature": 0.0,
                        "num_predict": 512,
                        "num_ctx": 4096,
                    },
                },
                timeout=300,
            )
            response.raise_for_status()
            answer = response.json().get("response", "").strip()
            if not answer:
                raise ValueError("Ollama returned an empty response.")
            return answer
        except requests.exceptions.RequestException as e:
            raise RuntimeError(
                f"Ollama LLM generation failed for model '{llm_model}' at '{base_url}'. "
                f"Please verify Ollama service is running and model '{llm_model}' is pulled. Error: {e}"
            ) from e


def ask(question: str, top_k: int = DEFAULT_TOP_K):
    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")
    sources = retrieve(question.strip(), top_k=top_k)
    answer = generate_answer(question.strip(), sources)
    return answer, sources


def get_stats():
    chroma_path = Path(CHROMA_DIR)
    provider = os.getenv("RAG_PROVIDER", "ollama").lower()

    if provider == "openai":
        embed_model = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
        llm_model = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o")
    else:
        embed_model = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
        llm_model = os.getenv("OLLAMA_LLM_MODEL", "llama3.2:3b")

    stats = {
        "status": "not_indexed",
        "document_count": 0,
        "chunk_count": 0,
        "collection_name": COLLECTION_NAME,
        "embedding_provider": provider,
        "embedding_model": embed_model,
        "llm_model": llm_model,
        "database_location": str(chroma_path.resolve()),
    }

    if chroma_path.exists():
        try:
            db = chromadb.PersistentClient(path=str(chroma_path))
            collection = db.get_collection(COLLECTION_NAME)
            chunk_count = collection.count()

            metas = collection.get(include=["metadatas"])["metadatas"]
            unique_files = set(m.get("file") for m in metas if m and "file" in m)

            stats.update({
                "status": "ready",
                "document_count": len(unique_files),
                "chunk_count": chunk_count,
                "indexed_files": sorted(list(unique_files)),
            })
        except Exception:
            pass

    return stats


if __name__ == "__main__":
    import sys
    test_q = sys.argv[1] if len(sys.argv) > 1 else "What was Reliance Industries consolidated revenue for Q4 FY2025-26?"
    print(f"Testing Question: {test_q}\n")
    try:
        ans, srcs = ask(test_q)
        print("ANSWER:\n", ans)
        print("\nSOURCES:")
        for s in srcs:
            print(f"- {s['file']} (Page {s['page']})")
    except Exception as err:
        print("Error during RAG execution:", err)
