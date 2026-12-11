# frontend/app.py
import json
import os
import subprocess
import sys
from pathlib import Path

import requests
import streamlit as st
from streamlit import runtime

if __name__ == "__main__" and not runtime.exists():
    # Running this file directly still needs a Streamlit server.
    command = [sys.executable, "-m", "streamlit", "run", str(Path(__file__).resolve())]
    raise SystemExit(subprocess.call([*command, *sys.argv[1:]]))

st.set_page_config(page_title="AI Agent", page_icon="🤖", layout="wide")
st.title("🤖 Autonomous AI Agent")

BACKEND = os.environ.get("AGENT_BACKEND_URL", "http://localhost:8000")

if "messages" not in st.session_state:
    st.session_state.messages = []
if "session_id" not in st.session_state:
    import uuid

    st.session_state.session_id = str(uuid.uuid4())[:8]

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Session")
    st.caption(f"Session ID: `{st.session_state.session_id}`")

    if st.button("New session"):
        import uuid

        st.session_state.session_id = str(uuid.uuid4())[:8]
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.header("Example Tasks")
    examples = [
        "What is 15% of 47,832? Verify the answer using a Python arithmetic expression.",
        "Look up LangGraph in the sample documentation and summarize the result.",
        "Calculate the compound interest on $10,000 at 7% annual rate for 20 years, then save a note with the result.",
        "What are today's date and day of the week?",
    ]
    for ex in examples:
        if st.button(ex[:60] + "…", use_container_width=True):
            st.session_state.pending_query = ex

# ── Render message history ────────────────────────────────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "tool_calls" in msg and msg["tool_calls"]:
            with st.expander(f"🔧{len(msg['tool_calls'])} tool call(s)"):
                for tc in msg["tool_calls"]:
                    st.markdown(f"**{tc['tool']}**")
                    st.json(tc["input"])
# ── Handle pending query from sidebar ────────────────────────────────────────
query = st.chat_input("Ask the agent anything…")
if not query and hasattr(st.session_state, "pending_query"):
    query = st.session_state.pending_query
    del st.session_state.pending_query

if query:
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        status = st.empty()
        tools_log = st.container()
        answer_ph = st.empty()

        tool_calls_seen: list[dict] = []
        final_answer = ""

        try:
            with requests.post(
                f"{BACKEND}/agent/query/stream",
                json={"query": query, "session_id": st.session_state.session_id},
                stream=True,
                timeout=120,
            ) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if not line:
                        continue
                    line = line.decode("utf-8") if isinstance(line, bytes) else line
                    if not line.startswith("data: "):
                        continue
                    data = json.loads(line[6:])
                    event_type = data.get("type")

                    if event_type == "assistant_text":
                        status.caption(f"💭 Thinking:{data.get('text', '')[:80]}…")

                    elif event_type == "tool_call":
                        tool_name = data.get("tool", "unknown")
                        status.caption(f"🔧 Using tool: `{tool_name}`")
                        tool_calls_seen.append({"tool": tool_name, "input": data.get("input", {})})
                        with tools_log.expander(f"🔧{tool_name}", expanded=False):
                            st.json(data.get("input", {}))

                    elif event_type == "tool_result":
                        status.caption("✓ Tool completed")

                    elif event_type == "done":
                        final_answer = data.get("answer", "")
                        status.empty()
                        answer_ph.markdown(final_answer)
                        break

                    elif event_type == "error":
                        final_answer = data["message"]
                        status.empty()
                        answer_ph.error(final_answer)
                        break
                else:
                    final_answer = "The backend closed the stream before returning an answer."
                    status.empty()
                    answer_ph.error(final_answer)

        except requests.exceptions.ConnectionError:
            final_answer = "❌ Cannot connect to agent backend. Start it with: `uvicorn backend.main:app --reload`"
            answer_ph.error(final_answer)
        except Exception as e:
            final_answer = f"❌ Error:{e}"
            answer_ph.error(final_answer)
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": final_answer,
            "tool_calls": tool_calls_seen,
        }
    )
