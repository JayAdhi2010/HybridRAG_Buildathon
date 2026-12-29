from pydantic import BaseModel, Field
from neo4j import GraphDatabase
from langchain_openai import ChatOpenAI
from concurrent.futures import ThreadPoolExecutor, as_completed

from src.config import settings
from src.ingest_vector import load_and_chunk_markdown


class SchemeRecord(BaseModel):
    name: str
    benefits: list[str] = Field(default_factory=list)
    eligibility_rules: list[str] = Field(default_factory=list)
    officers: list[str] = Field(default_factory=list)
    districts: list[str] = Field(default_factory=list)


class ExtractionOutput(BaseModel):
    schemes: list[SchemeRecord] = Field(default_factory=list)


CONSTRAINTS_CYPHER = [
    "CREATE CONSTRAINT scheme_name IF NOT EXISTS FOR (s:Scheme) REQUIRE s.name IS UNIQUE",
    "CREATE CONSTRAINT benefit_name IF NOT EXISTS FOR (b:Benefit) REQUIRE b.name IS UNIQUE",
    "CREATE CONSTRAINT rule_name IF NOT EXISTS FOR (r:EligibilityRule) REQUIRE r.name IS UNIQUE",
    "CREATE CONSTRAINT officer_role IF NOT EXISTS FOR (o:Officer) REQUIRE o.role IS UNIQUE",
    "CREATE CONSTRAINT district_name IF NOT EXISTS FOR (d:District) REQUIRE d.name IS UNIQUE",
    "CREATE CONSTRAINT chunk_id IF NOT EXISTS FOR (c:Chunk) REQUIRE c.chunk_id IS UNIQUE",
]

UPSERT_CYPHER = """
UNWIND $schemes AS sc
MERGE (s:Scheme {name: sc.name})
MERGE (c:Chunk {chunk_id: $chunk_id})
SET c.source = $source
MERGE (c)-[:MENTIONS]->(s)

FOREACH (b_name IN sc.benefits |
    MERGE (b:Benefit {name: b_name})
    MERGE (s)-[:OFFERS]->(b)
)
FOREACH (r_name IN sc.eligibility_rules |
    MERGE (r:EligibilityRule {name: r_name})
    MERGE (s)-[:REQUIRES]->(r)
)
FOREACH (o_role IN sc.officers |
    MERGE (o:Officer {role: o_role})
    MERGE (s)-[:MANAGED_BY]->(o)
)
FOREACH (d_name IN sc.districts |
    MERGE (d:District {name: d_name})
    MERGE (s)-[:APPLIES_IN]->(d)
)
"""


def ingest_graph(limit_chunks: int | None = None) -> None:
    chunks = load_and_chunk_markdown()
    if limit_chunks is not None:
        chunks = chunks[:limit_chunks]

    llm = ChatOpenAI(model=settings.chat_model, temperature=0, api_key=settings.openai_api_key)
    extractor = llm.with_structured_output(ExtractionOutput)

    driver = GraphDatabase.driver(
        settings.neo4j_uri,
        auth=(settings.neo4j_username, settings.neo4j_password),
    )

    try:
        with driver.session(database=settings.neo4j_database) as session:
            for cypher in CONSTRAINTS_CYPHER:
                session.run(cypher)

            total_schemes = 0
            for doc in chunks:
                chunk_id = doc.metadata["chunk_id"]
                source = doc.metadata.get("source", "tn_paddy_schemes.md")

                extracted: ExtractionOutput = extractor.invoke(
                    "Extract Tamil Nadu paddy agriculture schemes, subsidies/benefits, "
                    "eligibility rules, implementing officials, and districts from this text. "
                    "Normalize names concisely and omit empty items.\n\n"
                    f"{doc.page_content}"
                )
                payload = [
                    {
                        "name": s.name.strip(),
                        "benefits": [x.strip() for x in s.benefits if x.strip()],
                        "eligibility_rules": [x.strip() for x in s.eligibility_rules if x.strip()],
                        "officers": [x.strip() for x in s.officers if x.strip()],
                        "districts": [x.strip() for x in s.districts if x.strip()],
                    }
                    for s in extracted.schemes
                    if s.name.strip()
                ]
                if not payload:
                    continue

                session.run(UPSERT_CYPHER, schemes=payload, chunk_id=chunk_id, source=source)
                total_schemes += len(payload)

            print(f"Upserted {total_schemes} scheme records across {len(chunks)} chunks into Neo4j.")
    finally:
        driver.close()


if __name__ == "__main__":
    ingest_graph()
