from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFacePipeline
from transformers import pipeline

# ---------------- LOAD EMBEDDINGS ----------------
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# ---------------- LOAD FAISS ----------------
vectorstore = FAISS.load_local(
    "faiss_index",
    embeddings,
    allow_dangerous_deserialization=True
)

# ---------------- LOAD LOCAL LLM ----------------
hf_pipeline = pipeline(
    "text2text-generation",
    model="google/flan-t5-base",
    max_new_tokens=256
)

llm = HuggingFacePipeline(pipeline=hf_pipeline)

# ---------------- BASIC RAG ----------------
def answer(query: str):
    docs = vectorstore.similarity_search(query, k=4)
    context = "\n\n".join(doc.page_content for doc in docs)

    prompt = f"""
Answer the question using ONLY the context below.

Context:
{context}

Question:
{query}

Answer:
"""
    return llm.invoke(prompt)

# ---------------- MULTI-DOCUMENT AGENTIC ----------------
def multi_doc_answer(query: str):
    docs = vectorstore.similarity_search(query, k=4)

    summaries = []
    for doc in docs:
        summaries.append(
            llm.invoke(f"Summarize the following text:\n{doc.page_content}")
        )

    final_prompt = f"""
Using the summaries below, answer the question.

Question:
{query}

Summaries:
{summaries}

Final Answer:
"""
    return llm.invoke(final_prompt)

# ---------------- AGENT ROUTER ----------------
def agent(query: str):
    if "compare" in query.lower() or "analyze" in query.lower():
        return multi_doc_answer(query)
    else:
        return answer(query)
