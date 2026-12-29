import streamlit as st
from langchain_openai import ChatOpenAI

from src.config import settings
from src.hybrid_retriever import retrieve_hybrid

st.set_page_config(page_title="TN Agri Schemes — Hybrid RAG", layout="wide")
st.title("Tamil Nadu Paddy Schemes — Hybrid RAG Chatbot")
st.caption("Vector DB (ChromaDB / FAISS) + Neo4j Knowledge Graph + OpenAI LLM")

with st.sidebar:
    st.header("Retrieval Controls")
    backend = st.selectbox("Vector Store", options=["chroma", "faiss"], index=0 if settings.vector_backend == "chroma" else 1)
    use_vector = st.toggle("Enable Vector Search (RAG)", value=True)
    use_graph = st.toggle("Enable Knowledge Graph (Neo4j)", value=True)
    top_k = st.slider("Top-K Fused Sources", min_value=1, max_value=10, value=5)
    show_debug = st.toggle("Show Retrieved Context & Triples", value=True)

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("chunks") and show_debug:
            with st.expander("Retrieved Sources (RRF)"):
                st.json([c.__dict__ for c in msg["chunks"]])
        if msg.get("triples") and show_debug:
            with st.expander("Neo4j Graph Triples"):
                st.write(msg["triples"])

prompt = st.chat_input("Ask about TN paddy schemes, subsidies, eligibility, or officers...")
if prompt:
    if not use_vector and not use_graph:
        st.warning("Enable at least one retrieval toggle (Vector Search or Knowledge Graph).")
        st.stop()

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving hybrid context..."):
            ctx = retrieve_hybrid(
                question=prompt,
                use_vector=use_vector,
                use_graph=use_graph,
                top_k=top_k,
                backend=backend,
            )

        llm = ChatOpenAI(model=settings.chat_model, temperature=0.1, api_key=settings.openai_api_key)
        response = llm.invoke(
            [
                (
                    "system",
                    "You are a Tamil Nadu agriculture schemes assistant grounded strictly in the provided context. "
                    "Cite chunk IDs like [chk-...] when stating facts or eligibility rules. "
                    "If the context does not contain the answer, say so clearly.",
                ),
                ("human", f"Context:\n{ctx.context_text}\n\nQuestion: {prompt}"),
            ]
        )
        answer = response.content
        st.markdown(answer)

        if ctx.chunks and show_debug:
            with st.expander("Retrieved Sources (RRF)"):
                st.json([c.__dict__ for c in ctx.chunks])
        if ctx.graph_triples and show_debug:
            with st.expander("Neo4j Graph Triples"):
                st.write(ctx.graph_triples)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
            "chunks": ctx.chunks,
            "triples": ctx.graph_triples,
        }
    )
