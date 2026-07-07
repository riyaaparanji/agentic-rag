import os
import streamlit as st
from rag import agent, answer, multi_doc_answer, vectorstore

st.set_page_config(page_title="Agentic RAG", page_icon="📄", layout="wide")

st.title("📄 Agentic RAG — Multi-Document Q&A")
st.caption(
    "Ask questions over a local PDF knowledge base. Runs fully offline: "
    "MiniLM embeddings + FAISS for retrieval, Flan-T5 for generation — no API key needed."
)

# ---------------- SIDEBAR: indexed documents ----------------
with st.sidebar:
    st.header("Indexed Documents")
    data_dir = "data/"
    if os.path.isdir(data_dir):
        pdfs = [f for f in os.listdir(data_dir) if f.endswith(".pdf")]
        if pdfs:
            for f in pdfs:
                st.markdown(f"- {f}")
        else:
            st.write("No PDFs found in `data/`.")
    else:
        st.write("`data/` folder not found.")

    st.divider()
    st.header("Mode")
    mode = st.radio(
        "How should the query be answered?",
        ["Auto (agent decides)", "Simple retrieval", "Multi-document (compare/analyze)"],
        index=0,
    )
    st.caption(
        "Auto mode routes to multi-document synthesis if your question contains "
        "words like 'compare' or 'analyze'; otherwise it does simple retrieval."
    )

    st.divider()
    st.caption(
        "⚠️ First run downloads the embedding model and Flan-T5-base "
        "(~1GB total) — this can take a few minutes."
    )

# ---------------- MAIN: query box ----------------
query = st.text_input("Ask a question about your documents:", placeholder="e.g. What does the healthcare paper say about AI ethics?")
ask = st.button("Ask", type="primary")

if ask and query.strip():
    with st.spinner("Retrieving relevant chunks and generating an answer..."):
        # Retrieve source chunks up front so we can show them regardless of mode
        source_docs = vectorstore.similarity_search(query, k=4)

        if mode == "Simple retrieval":
            result = answer(query)
            mode_used = "Simple retrieval"
        elif mode == "Multi-document (compare/analyze)":
            result = multi_doc_answer(query)
            mode_used = "Multi-document synthesis"
        else:
            result = agent(query)
            mode_used = (
                "Multi-document synthesis"
                if any(w in query.lower() for w in ["compare", "analyze"])
                else "Simple retrieval"
            )

    st.subheader("Answer")
    st.info(f"Mode used: **{mode_used}**")
    st.write(result)

    with st.expander("Show retrieved source chunks"):
        for i, doc in enumerate(source_docs, start=1):
            source = doc.metadata.get("source", "unknown")
            page = doc.metadata.get("page", "?")
            st.markdown(f"**Chunk {i}** — `{source}` (page {page})")
            st.write(doc.page_content)
            st.divider()

elif ask:
    st.warning("Please enter a question first.")
