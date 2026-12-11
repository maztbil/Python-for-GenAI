# Project 01 — AI Research Assistant

Extract and merge this directory into the existing project. Keep your existing .env (do not overwrite it with .env.example). Install requirements in the existing virtual environment. From the GenAI root run:

```powershell
python -m streamlit run "Phase 6 - Portfolio Projects\p01_research_assistant\app.py"
```

The project uses Voyage AI for document/query embeddings and Claude via LLMSRelay. The new Chroma collection is named by embedding model, so legacy OpenAI vectors are not mixed or deleted. The database path is relative to this project. Upload documents again into the new collection.

PDF text extraction does not include OCR. Retrieval ranks cosine similarity, without a separate reranker. The database is shared among sessions and suitable for local single-user testing, not public multi-tenant deployment.

Test with knowledge.txt, enable Show retrieved chunks, ask what SEGO is and a question not covered by the document. Check [Source N] and the displayed references.
