# Project 03 — Multi-Agent Content Studio (fixed)

Local demo based on supplied teaching material. Four sequential CrewAI agents, custom tools, FastAPI job manager, SSE status and Streamlit UI. The model is discovered from the configured provider and forwarded unchanged from the frontend to the crew. The provider adapter uses `openai/` plus the selected model ID. This is not a claim that every listed model supports tools. Research is mock planning only, not live web search. SEO scores are heuristic, not verified ranking predictions.

## Setup on Windows
Back up existing project. Copy the contents of this folder into `p03_content_studio` without overwriting your real `.env`. Existing parent `.env` files are read. Add settings from `.env.example`; use a rotated, valid key in `OPENAI_API_KEY` (or `CONTENT_LLM_API_KEY`).

From the GenAI root with `.venv` active:

```powershell
python -m pip install -r "Phase 6 - Portfolio Projects\p03_content_studio\requirements.txt"
cd "Phase 6 - Portfolio Projects\p03_content_studio"
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8003
```

Second terminal, same virtual environment, from GenAI root:

```powershell
python -m streamlit run "Phase 6 - Portfolio Projects\p03_content_studio\frontend\app.py" --server.port 8502
```

Backend: http://127.0.0.1:8003/docs and http://127.0.0.1:8003/models. Frontend: http://127.0.0.1:8502. If port 8502 is occupied, stop the old frontend or use another port. If using a different backend port, change CONTENT_BACKEND_URL to match. Use a single backend worker; jobs are in memory and lost on restart. No backend authentication; bind only to loopback for local practice.

Select a model returned by the provider. Test with 400 words first to limit token use. Four agents and tool calls can incur multiple API charges. The callbacks mark tasks complete when CrewAI reports completion; the next task is shown as awaiting completion, not as an independently observed start. The UI receives snapshots over SSE and can resume a disconnected stream. The final Markdown includes SEO report and meta description, so count the article body separately.

## Verification
`python -m compileall backend frontend` checks syntax. `python -m unittest discover -s tests -v` runs mocked flow tests; these do not call external APIs. Live CrewAI execution, native/LiteLLM adapter compatibility, model tool calling, and actual Streamlit rendering need local verification. If model listing works but tool calls fail, select another supported chat model and check CrewAI/relay compatibility rather than assuming listing guarantees generation.
