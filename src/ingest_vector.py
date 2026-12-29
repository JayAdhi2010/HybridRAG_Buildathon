import hashlib
from pathlib import Path
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_community.vectorstores import FAISS
import re

from src.config import settings


def load_and_chunk_markdown(md_path: str = settings.md_path) -> list[Document]:
    text = Path(md_path).read_text(encoding="utf-8")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=900,
        chunk_overlap=150,
        separators=["\n## ", "\n### ", "\n\n", "\n", " "],
    )
    raw_docs = splitter.create_documents([text], metadatas=[{"source": Path(md_path).name}])

    chunks: list[Document] = []
    for idx, doc in enumerate(raw_docs):
        chunk_id = "chk-" + hashlib.sha256(f"{idx}:{doc.page_content}".encode("utf-8")).hexdigest()[:16]
        doc.metadata["chunk_id"] = chunk_id
        doc.metadata["chunk_index"] = idx
        chunks.append(doc)
    return chunks


def build_vector_store(backend: str | None = None) -> None:
    backend = (backend or settings.vector_backend).lower()
    chunks = load_and_chunk_markdown(...)  # <-- your existing line

    # Track section headers and prepend to each chunk
    current_section = "General"
    enriched_chunks = []
    for doc in chunks:
        text = doc.page_content.strip()
        if "central schemes" in text.lower():
            current_section = "Central Schemes"
        elif "state level schemes" in text.lower():
            current_section = "State Level Schemes"

        # Skip short/header-only chunks after updating current_section
        if len(re.sub(r"[|#\-:\s]+", " ", text).strip()) < 120:
            continue

        doc.metadata["section"] = current_section
        doc.page_content = f"Section: {current_section}\n{text}"
        enriched_chunks.append(doc)

    chunks = enriched_chunks

    embeddings = OpenAIEmbeddings(model=settings.embed_model, api_key=settings.openai_api_key)

    if backend == "faiss":
        store = FAISS.from_documents(chunks, embeddings)
        Path(settings.faiss_dir).mkdir(parents=True, exist_ok=True)
        store.save_local(settings.faiss_dir)
        print(f"Indexed {len(chunks)} chunks into FAISS at {settings.faiss_dir}")
    else:
        ids = [d.metadata["chunk_id"] for d in chunks]
        def _is_useful_chunk(text: str) -> bool:
            stripped = re.sub(r"[|#\-:\s]+", " ", text).strip()
            return len(stripped) >= 120

        chunks = [d for d in chunks if _is_useful_chunk(d.page_content)]
        store = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            ids=ids,
            collection_name="tn_agri_schemes",
            persist_directory=settings.chroma_dir,
        )
        print(f"Indexed {len(chunks)} chunks into ChromaDB at {settings.chroma_dir}")


if __name__ == "__main__":
    build_vector_store()
