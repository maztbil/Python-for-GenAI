# Python for GenAI

Repository ini berisi kumpulan implementasi, latihan, dan proyek portofolio Generative AI menggunakan Python—mulai dari dasar Python untuk AI hingga sistem RAG, agen otonom, dan deployment aplikasi.

## Daftar Materi

| Phase | Materi & Modul |
|---|---|
| [Phase 1 - Python Core for AI](Phase%201%20-%20Python%20Core%20for%20AI) | Modul 01–05. Dasar Python, struktur data, OOP, File I/O & Async API, NumPy, dan Pandas. |
| [Phase 2 - LLM APIs & Prompting](Phase%202%20-%20LLM%20APIs%20%26%20Prompting) | Modul 06–08. OpenAI & Anthropic SDK, tool calling, vision, prompt engineering, embeddings, dan semantic search. |
| [Phase 3 - GenAI Libraries](Phase%203%20-%20GenAI%20Libraries) | Modul 09–14. LangChain, LlamaIndex, vector database, Transformers, LangGraph, dan CrewAI. |
| [Phase 4 - RAG & Memory Systems](Phase%204%20-%20RAG%20%26%20Memory%20Systems) | Modul 15–17. Fundamental RAG, retrieval lanjutan, dan manajemen memory. |
| [Phase 5 - Deployment & Production](Phase%205%20-%20Deployment%20%26%20Production) | Modul 18–20. Streamlit, FastAPI, evaluasi, dan observability. |
| [Phase 6 - Portfolio Projects](Phase%206%20-%20Portfolio%20Projects) | AI Research Assistant, Autonomous AI Agent, dan Multi-Agent Content Studio. |

---

## Penjelasan Setiap Phase

### Phase 1 - Python Core for AI (Modul 01–05)
Fondasi pemrograman Python yang difokuskan untuk kebutuhan pengembangan AI. Mencakup dasar sintaks, struktur data dan comprehensions, Object-Oriented Programming (OOP), pengelolaan file (CSV/JSON/TXT) serta pemanggilan API secara asinkron (`async/await`), hingga manipulasi data numerik dan tabular menggunakan **NumPy** dan **Pandas**.

### Phase 2 - LLM APIs & Prompting (Modul 06–08)
Pengenalan interaksi langsung dengan model bahasa besar melalui **OpenAI SDK** dan **Anthropic SDK**. Materi meliputi streaming respons, manajemen token, *tool calling*, pemrosesan gambar (*vision*), teknik *prompt engineering* (system prompt, few-shot, Chain-of-Thought, structured output JSON), serta dasar **embeddings** dan **semantic search** menggunakan *cosine similarity*.

### Phase 3 - GenAI Libraries (Modul 09–14)
Eksplorasi ekosistem library dan framework populer untuk membangun aplikasi GenAI yang lebih terstruktur. Mencakup orkestrasi workflow dengan **LangChain** dan **LlamaIndex**, penyimpanan vektor di **Vector Database** (seperti Pinecone/Weaviate), penggunaan model open-source dengan **Hugging Face Transformers**, serta pembangunan sistem berbasis agen menggunakan **LangGraph** dan **CrewAI**.

### Phase 4 - RAG & Memory Systems (Modul 15–17)
Pendalaman arsitektur **Retrieval-Augmented Generation (RAG)** untuk menghubungkan LLM dengan data eksternal. Membahas teknik *chunking*, *indexing*, strategi *retrieval* lanjutan (seperti hybrid search dan reranking), serta manajemen **memory & state** (window memory, summary memory) agar percakapan AI tetap kontekstual.

### Phase 5 - Deployment & Production (Modul 18–20)
Tahap mengubah skrip AI menjadi aplikasi yang siap digunakan dan dipantau. Mencakup pembuatan antarmuka interaktif dengan **Streamlit**, pembangunan backend REST API menggunakan **FastAPI**, serta penerapan **evaluasi performa model** dan **observability** (logging, metrik, dan dashboard pemantauan).

### Phase 6 - Portfolio Projects
Implementasi end-to-end dari seluruh materi sebelumnya ke dalam tiga proyek portofolio utama:
* **AI Research Assistant (`p01_research_assistant`):** Aplikasi asisten riset berbasis RAG dengan antarmuka Streamlit untuk menelusuri dan merangkum dokumen.
* **Autonomous AI Agent (`p02_autonomous_agent`):** Agen AI otonom berbasis FastAPI dan Streamlit yang dilengkapi kemampuan eksekusi tool (`python_repl`, `web_search`) dan manajemen sesi percakapan.
* **Multi-Agent Content Studio (`p03_content_studio`):** Sistem kolaborasi multi-agen menggunakan CrewAI dengan backend FastAPI dan frontend Streamlit untuk memproduksi konten secara terstruktur.

---

Dokumentasi hasil eksekusi dari setiap tahap tersimpan di folder `gambar hasil Phase 1` sampai `gambar hasil Phase 6`.