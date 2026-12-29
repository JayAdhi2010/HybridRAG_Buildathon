import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    chat_model: str = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")
    embed_model: str = os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small")

    vector_backend: str = os.getenv("VECTOR_BACKEND", "chroma").lower()
    chroma_dir: str = os.getenv("CHROMA_DIR", "data/chroma_tn_schemes")
    faiss_dir: str = os.getenv("FAISS_DIR", "data/faiss_tn_schemes")
    md_path: str = os.getenv("MD_PATH", "data/tn_paddy_schemes.md")

    neo4j_uri: str = os.getenv("NEO4J_URI", "")
    neo4j_username: str = os.getenv("NEO4J_USERNAME", "neo4j")
    neo4j_password: str = os.getenv("NEO4J_PASSWORD", "")
    neo4j_database: str = os.getenv("NEO4J_DATABASE", "neo4j")


settings = Settings()
