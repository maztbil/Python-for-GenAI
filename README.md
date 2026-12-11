# Modul Python GenAI

Contoh Phase 3–6 mengikuti [Python for Gen AI](Python-for-Gen-AI---Guide-2026-01-05-10-23-4.pdf).

| Phase | Isi |
|---|---|
| [3](Phase%203%20-%20GenAI%20Libraries) | Modul 09–14. LangChain, LlamaIndex, vector database, Transformers, LangGraph, dan CrewAI. |
| [4](Phase%204%20-%20RAG%20%26%20Memory%20Systems) | Modul 15–17. RAG, retrieval lanjutan, dan memory. |
| [5](Phase%205%20-%20Deployment%20%26%20Production) | Modul 18–20. Streamlit, FastAPI, evaluasi, dan observability. |
| [6](Phase%206%20-%20Portfolio%20Projects) | AI Research Assistant, Autonomous AI Agent, dan Multi-Agent Content Studio. |

## Setup

Jalankan dari root repo di PowerShell. Contoh umum memakai virtual environment `.venv`. Modul 14 dan Project 03 memakai Python 3.13 dengan environment terpisah untuk CrewAI.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-phase-3-6.txt
py -3.13 -m venv .venv\guide_crewai
.\.venv\guide_crewai\Scripts\python.exe -m pip install -r requirements-crewai.txt
```

Simpan `OPENAI_API_KEY` dan `ANTHROPIC_API_KEY` di `.env`. Contoh Anthropic di Phase 3–6 memakai `https://api.llmsrelay.com` dengan model default `claude-opus-5`, sama seperti Phase 2. Jika kunci OpenAI berasal dari LLMSRelay, gunakan `OPENAI_BASE_URL=https://api.llmsrelay.com/v1`. Contoh Pinecone membutuhkan `PINECONE_API_KEY`. Weaviate memakai `WEAVIATE_URL` dan `WEAVIATE_API_KEY`, atau `WEAVIATE_LOCAL=1` untuk server lokal.

## Menjalankan contoh

Buat referensi ke kedua interpreter sebelum berpindah folder.

```powershell
$repo = (Get-Location).Path
$python = Join-Path $repo '.venv\Scripts\python.exe'
$crewPython = Join-Path $repo '.venv\guide_crewai\Scripts\python.exe'
```

Phase 3 dan Phase 4 bisa dijalankan dari folder phase menggunakan nama modul Python. Contoh Phase 4 berikut mendemonstrasikan chunking tanpa API.

```powershell
Set-Location (Join-Path $repo 'Phase 3 - GenAI Libraries')
& $python -m module_09_langchain.poin_9_3_prompt_templates.prompt_templates
& $crewPython .\module_14_crewai\sequential_crew.py

Set-Location (Join-Path $repo 'Phase 4 - RAG & Memory Systems')
& $python -m module_15_rag_fundamentals.recursive_chunking
```

Contoh Streamlit, FastAPI, dan dashboard di Phase 5. Jalankan tiap server di terminalnya sendiri.

```powershell
Set-Location (Join-Path $repo 'Phase 5 - Deployment & Production')
& $python -m streamlit run .\module_18_building_ai_apps_with_streamlit\poin_18_2_minimal_chat_app\chat_app.py
& $python -m streamlit run .\module_20_evaluation_observability\poin_20_6_metrics_dashboard\metrics_dashboard.py

Set-Location .\module_19_fastapi_for_genai_backends
& $python -m uvicorn src.main:app --port 8000
```

Buka `/docs` pada port 8000 untuk mencoba endpoint FastAPI. Header `X-API-Key` untuk contoh lokal memakai `dev-key-123`. Atur `API_KEYS` untuk memakai kunci lain.

Untuk Project 01, masuk ke `Phase 6 - Portfolio Projects\p01_research_assistant` dan jalankan `& $python -m streamlit run app.py`. Untuk Project 02 atau 03, masuk ke folder proyek dan jalankan perintahnya di dua terminal. Pakai port backend 8000 untuk satu proyek pada satu waktu.

| Proyek | Terminal backend | Terminal frontend |
|---|---|---|
| Project 02 | `& $python -m uvicorn backend.main:app --port 8000` | `& $python -m streamlit run frontend/app.py` |
| Project 03 | `& $crewPython -m uvicorn backend.main:app --port 8000` | `& $crewPython -m streamlit run frontend/app.py` |

Di Project 02, `python_repl` menerima ekspresi aritmetika Python. `web_search` membaca katalog dokumentasi contoh. Riwayat percakapan dipisah per sesi selama proses backend aktif.
