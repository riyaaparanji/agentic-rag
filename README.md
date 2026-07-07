# Agentic RAG — Multi-Document Q&A

A Retrieval-Augmented Generation system with a lightweight **agentic routing layer**: instead of
always doing a single retrieve-then-generate pass, the system decides *how* to answer based on the
question — a plain lookup for factual questions, or a multi-document synthesis pass (retrieve →
summarize each source → combine) when the question asks to compare or analyze across documents.

Runs **fully offline** after the first model download — no OpenAI/API key required. Embeddings and
generation both run on local open-source models (MiniLM + Flan-T5-base).

## How It Works

```
PDFs (data/) → chunk & embed (MiniLM) → FAISS vector index
                                              |
User query ------------------------------------
                                              v
                                      Agent Router
                              ------------------------------
                     "compare"/"analyze"?              otherwise
                              |                              |
                              v                              v
                  Multi-document synthesis:         Simple retrieval:
                  retrieve top-k -> summarize         retrieve top-k ->
                  each chunk -> combine into           answer directly
                  one final answer                     from context
                              |                              |
                              --------------------------------
                                              v
                                      Flan-T5-base generates
                                         the final answer
```

- **Ingestion** (`ingest.py`): loads all PDFs in `data/`, splits them into ~1000-character chunks
  (200-character overlap), embeds them with `sentence-transformers/all-MiniLM-L6-v2`, and saves a
  FAISS index to `faiss_index/`.
- **Retrieval + generation** (`rag.py`): loads the FAISS index and a local `google/flan-t5-base`
  text-generation pipeline. `answer()` does single-pass retrieval + generation. `multi_doc_answer()`
  retrieves top-k chunks, summarizes each individually, then asks the model to synthesize a final
  answer from the summaries. `agent()` is the router: it inspects the query for keywords like
  "compare" or "analyze" and picks one of the two paths above.
- **UI** (`app.py`): a Streamlit front end — enter a question, optionally force a mode instead of
  letting the agent decide, see the answer, and expand to inspect exactly which source chunks (with
  filename + page number) were used to generate it.

## Included Sample Data

`data/` ships with 3 sample PDFs (public research papers/documents) so the repo is runnable
out-of-the-box without you needing to supply your own files first. Swap in your own PDFs and
re-run `ingest.py` to build a fresh index over your own documents.

## Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. (Optional) Re-index your own documents
A pre-built FAISS index is already included in `faiss_index/` for the sample PDFs. To index your
own documents instead:
```bash
# Replace the PDFs in data/ with your own, then:
python ingest.py
```

### 3. Run the app
```bash
streamlit run app.py
```
This opens the UI in your browser (default `http://localhost:8501`).

**Note:** the first run downloads `all-MiniLM-L6-v2` and `google/flan-t5-base` from Hugging Face
(~1GB total) — this can take a few minutes depending on your connection. Subsequent runs use the
locally cached models and start instantly.

## Project Structure
```
.
├── app.py              # Streamlit UI
├── rag.py              # Retrieval + generation + agent routing logic
├── ingest.py            # PDF -> chunks -> embeddings -> FAISS index pipeline
├── data/               # Source PDFs (sample docs included)
├── faiss_index/        # Pre-built vector index (index.faiss + index.pkl)
└── requirements.txt
```

## Known Limitations
- **Flan-T5-base is a small (~250M parameter) model** — answers are serviceable for direct factual
  lookups but noticeably weaker than a large hosted LLM on multi-step reasoning or nuanced
  comparisons. This is a deliberate trade-off to keep the whole system runnable with no API key
  and no GPU.
- **Routing is keyword-based**, not learned — the agent only checks for "compare"/"analyze" in the
  query text. A question that implies comparison without using those words (e.g. "which paper's
  approach is stronger?") won't trigger multi-document mode.
- **No chat memory** — each query is answered independently; there's no conversational follow-up
  context carried between questions.
- **Retrieval quality depends on chunking** — the current fixed 1000-character chunking with no
  document-structure awareness (headers, sections) can occasionally split relevant context across
  chunk boundaries.

## Future Work
- Swap the keyword router for a small classifier (or a single LLM call) that decides the query type
  more robustly
- Add conversational memory so follow-up questions can reference prior answers
- Try a larger/faster local model (e.g. via Ollama) as a drop-in alternative to Flan-T5-base
- Add re-ranking (e.g. cross-encoder) on top of FAISS similarity search to improve retrieval
  precision before generation
