"""
app.py
Streamlit chat interface – Engineering College Recommender (RAG edition).

Architecture:
  User query → FAISS chunk search (all-MiniLM-L6-v2) → top-k PDF excerpts
             → OpenAI gpt-4o-mini (with conversation history) → grounded answer

Run: streamlit run app.py
"""

import torch
torch.classes.__path__ = []  # fix: suppress Streamlit watcher crash on torch._classes

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from embeddings_store import build_chunk_index, search_chunks
from llm_utils import chat_response_safe

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Engineering College Counsellor",
    page_icon="🎓",
    layout="wide",
)

# ── Session state ─────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages: list[dict] = []

if "msg_sources" not in st.session_state:
    # Maps assistant message index → list of retrieved chunks
    st.session_state.msg_sources: dict[int, list[dict]] = {}


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🎓 College Counsellor")
    st.caption("NIRF 2025 · RAG · OpenAI gpt-4o-mini")
    st.divider()

    st.markdown("**💡 Sample questions**")
    sample_questions = [
        "Compare IIT Madras and IIT Delhi on placements",
        "Best colleges in Tamil Nadu",
        "Which college has the highest median salary?",
        "Tell me about NIT Tiruchirappalli",
        "Best private engineering colleges",
        "Colleges in Rajasthan",
        "How many faculty does IIT Bombay have?",
        "Colleges with strong industry connections",
    ]
    for q in sample_questions:
        if st.button(q, use_container_width=True, key=f"sq_{hash(q)}"):
            st.session_state["_pending"] = q

    st.divider()
    top_k = st.slider(
        "Chunks retrieved per query", min_value=4, max_value=16, value=8,
        help="More chunks = richer context but slower response",
    )
    st.session_state["top_k"] = top_k

    st.divider()
    if st.button("🗑️ Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.msg_sources = {}
        st.rerun()


# ── Load FAISS index once (cached across reruns) ──────────────────────────────
@st.cache_resource(show_spinner="Building knowledge base from NIRF reports…")
def get_index():
    return build_chunk_index()

get_index()


# ── Helpers ───────────────────────────────────────────────────────────────────
def _render_sources(chunks: list[dict]):
    """Render a collapsible expander listing the source college reports."""
    unique: dict[str, dict] = {}
    for c in chunks:
        if c["ir_id"] not in unique:
            unique[c["ir_id"]] = c

    with st.expander(
        f"📚 Retrieved from {len(unique)} NIRF report(s) — click to see sources",
        expanded=False,
    ):
        cols = st.columns(2)
        for j, college in enumerate(unique.values()):
            rank  = college.get("nirf_rank", "N/A")
            name  = college.get("name", college["ir_id"])
            city  = college.get("city", "")
            state = college.get("state", "")
            score = college.get("total_score", "N/A")
            sim   = college.get("similarity_score", 0)
            loc   = ", ".join(filter(None, [city, state]))
            with cols[j % 2]:
                st.markdown(
                    f"**{name}**  \n"
                    f"🏆 NIRF #{rank} &nbsp; 📍 {loc}  \n"
                    f"Score: **{score}**/100 &nbsp; Match: {sim:.0%}"
                )


def handle_query(query: str):
    """Retrieve context, call LLM, update session state."""
    # Append and immediately display user message
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user", avatar="🧑‍🎓"):
        st.markdown(query)

    # Retrieve relevant PDF chunks from FAISS
    k = st.session_state.get("top_k", 8)
    chunks = search_chunks(query, top_k=k, max_per_college=2)

    # Generate LLM response (with conversation history for follow-up context)
    history = st.session_state.messages[:-1]  # everything before this user message
    with st.chat_message("assistant", avatar="🎓"):
        with st.spinner("Searching NIRF reports and generating answer…"):
            reply = chat_response_safe(query, chunks, history)
        st.markdown(reply)
        _render_sources(chunks)

    # Persist assistant message and its sources
    msg_idx = len(st.session_state.messages)
    st.session_state.messages.append({"role": "assistant", "content": reply})
    st.session_state.msg_sources[msg_idx] = chunks


# ── Main area ─────────────────────────────────────────────────────────────────
st.title("🎓 Engineering College Recommender")
st.caption(
    "Ask me anything about NIRF-ranked engineering colleges. "
    "Answers are grounded in the actual NIRF report data retrieved from the vector database."
)

# Render existing conversation from session state
for i, msg in enumerate(st.session_state.messages):
    avatar = "🧑‍🎓" if msg["role"] == "user" else "🎓"
    with st.chat_message(msg["role"], avatar=avatar):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and i in st.session_state.msg_sources:
            _render_sources(st.session_state.msg_sources[i])

# Handle sidebar quick-question button (set on previous rerun)
if "_pending" in st.session_state:
    pending = st.session_state.pop("_pending")
    handle_query(pending)

# Handle typed chat input
if prompt := st.chat_input(
    "Ask about engineering colleges (e.g. 'Which NIT has the best placements?')"
):
    handle_query(prompt)
