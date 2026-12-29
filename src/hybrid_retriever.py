import re
from collections import defaultdict
from dataclasses import dataclass
from neo4j import GraphDatabase
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_community.vectorstores import FAISS

from src.config import settings


@dataclass
class RetrievedChunk:
    chunk_id: str
    source: str
    excerpt: str
    retrieval_source: str  # "vector", "graph", or "hybrid"
    score: float


@dataclass
class HybridContext:
    chunks: list[RetrievedChunk]
    graph_triples: list[str]
    context_text: str


def _load_vector_store(backend: str):
    embeddings = OpenAIEmbeddings(model=settings.embed_model, api_key=settings.openai_api_key)
    if backend == "faiss":
        return FAISS.load_local(settings.faiss_dir, embeddings, allow_dangerous_deserialization=True)
    return Chroma(
        collection_name="tn_agri_schemes",
        embedding_function=embeddings,
        persist_directory=settings.chroma_dir,
    )


def search_vector(question: str, top_k: int = 8, backend: str | None = None) -> list[RetrievedChunk]:
    store = _load_vector_store((backend or settings.vector_backend).lower())
    results = store.similarity_search_with_relevance_scores(question, k=top_k)
    out: list[RetrievedChunk] = []
    for idx, (doc, score) in enumerate(results, start=1):
        meta = doc.metadata or {}
        out.append(
            RetrievedChunk(
                chunk_id=meta.get("chunk_id") or f"vec-{idx}",
                source=meta.get("source") or "tn_paddy_schemes.md",
                excerpt=doc.page_content[:450],
                retrieval_source="vector",
                score=float(score) if score is not None else 0.0,
            )
        )
    return out


GRAPH_QUERY_CYPHER = """
MATCH (s:Scheme)
WHERE any(kw IN $keywords WHERE toLower(s.name) CONTAINS kw)
   OR size($keywords) = 0
OPTIONAL MATCH (s)-[:OFFERS]->(b:Benefit)
OPTIONAL MATCH (s)-[:REQUIRES]->(r:EligibilityRule)
OPTIONAL MATCH (s)-[:MANAGED_BY]->(o:Officer)
OPTIONAL MATCH (c:Chunk)-[:MENTIONS]->(s)
RETURN s.name AS scheme,
       collect(DISTINCT b.name) AS benefits,
       collect(DISTINCT r.name) AS rules,
       collect(DISTINCT o.role) AS officers,
       collect(DISTINCT c.chunk_id) AS chunk_ids
LIMIT $limit
"""


def search_graph(question: str, limit: int = 8) -> tuple[list[str], list[RetrievedChunk]]:
    stopwords = {"what", "which", "who", "how", "for", "the", "and", "are", "is", "in", "of", "to", "paddy", "scheme", "schemes"}
    keywords = [
        tok.lower()
        for tok in re.findall(r"[A-Za-z0-9_-]{3,}", question)
        if tok.lower() not in stopwords
    ][:6]

    driver = GraphDatabase.driver(
        settings.neo4j_uri,
        auth=(settings.neo4j_username, settings.neo4j_password),
    )
    triples: list[str] = []
    chunk_hits: list[RetrievedChunk] = []

    try:
        with driver.session(database=settings.neo4j_database) as session:
            rows = list(session.run(GRAPH_QUERY_CYPHER, keywords=keywords, limit=limit))
            for rank, row in enumerate(rows, start=1):
                scheme = row["scheme"]
                for b in row["benefits"] or []:
                    triples.append(f"{scheme} -[OFFERS]-> {b}")
                for r in row["rules"] or []:
                    triples.append(f"{scheme} -[REQUIRES]-> {r}")
                for o in row["officers"] or []:
                    triples.append(f"{scheme} -[MANAGED_BY]-> {o}")

                for cid in (row["chunk_ids"] or [])[:2]:
                    if cid:
                        chunk_hits.append(
                            RetrievedChunk(
                                chunk_id=cid,
                                source="tn_paddy_schemes.md",
                                excerpt=f"Graph-linked scheme: {scheme}",
                                retrieval_source="graph",
                                score=1.0 / (60 + rank),
                            )
                        )
    finally:
        driver.close()

    return triples, chunk_hits


def fuse_rrf(
    vector_hits: list[RetrievedChunk],
    graph_hits: list[RetrievedChunk],
    top_k: int = 5,
    rrf_k: int = 60,
) -> list[RetrievedChunk]:
    rrf_scores: dict[str, float] = defaultdict(float)
    best: dict[str, RetrievedChunk] = {}
    in_vec: set[str] = set()
    in_grp: set[str] = set()

    for rank, hit in enumerate(vector_hits, start=1):
        rrf_scores[hit.chunk_id] += 1.0 / (rrf_k + rank)
        in_vec.add(hit.chunk_id)
        if hit.chunk_id not in best:
            best[hit.chunk_id] = hit

    for rank, hit in enumerate(graph_hits, start=1):
        rrf_scores[hit.chunk_id] += 1.0 / (rrf_k + rank)
        in_grp.add(hit.chunk_id)
        if hit.chunk_id not in best:
            best[hit.chunk_id] = hit

    ranked_ids = sorted(rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True)[:top_k]
    fused: list[RetrievedChunk] = []
    for cid in ranked_ids:
        item = best[cid]
        label = "hybrid" if (cid in in_vec and cid in in_grp) else item.retrieval_source
        fused.append(
            RetrievedChunk(
                chunk_id=item.chunk_id,
                source=item.source,
                excerpt=item.excerpt,
                retrieval_source=label,
                score=round(rrf_scores[cid], 6),
            )
        )
    return fused


def retrieve_hybrid(
    question: str,
    use_vector: bool = True,
    use_graph: bool = True,
    top_k: int = 5,
    backend: str | None = None,
) -> HybridContext:
    vector_hits = search_vector(question, top_k=top_k * 2, backend=backend) if use_vector else []
    graph_triples, graph_hits = search_graph(question, limit=top_k * 2) if use_graph else ([], [])

    fused = fuse_rrf(vector_hits, graph_hits, top_k=top_k)

    sections: list[str] = []
    if fused:
        sections.append("RETRIEVED DOCUMENT CHUNKS:")
        for c in fused:
            sections.append(f"[{c.chunk_id} | {c.retrieval_source} | score={c.score}] {c.excerpt}")
    if graph_triples:
        sections.append("\nKNOWLEDGE GRAPH RELATIONSHIPS:")
        for t in graph_triples[:25]:
            sections.append(f"- {t}")

    return HybridContext(
        chunks=fused,
        graph_triples=graph_triples,
        context_text="\n".join(sections) if sections else "No evidence retrieved.",
    )
