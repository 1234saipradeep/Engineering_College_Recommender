"""
llm_utils.py
RAG-based conversational chat using OpenAI.

Retrieves text chunks from NIRF PDFs (via FAISS) and uses them as
grounded context for multi-turn conversations about engineering colleges.
"""

import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

_client: OpenAI | None = None

# Maximum total characters of retrieved context to pass to the LLM
MAX_CONTEXT_CHARS = 7000


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        api_key = os.getenv("OPEN_AI_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "OPEN_AI_API_KEY environment variable is not set. "
                "Add it to your .env file."
            )
        _client = OpenAI(api_key=api_key)
    return _client


def _build_context_string(chunks: list[dict]) -> str:
    """
    Format retrieved PDF chunks into a context block for the LLM system prompt.
    Truncates to MAX_CONTEXT_CHARS to stay within the context window.
    """
    parts: list[str] = []
    total = 0
    for chunk in chunks:
        name  = chunk.get("name", chunk["ir_id"])
        rank  = chunk.get("nirf_rank", "?")
        city  = chunk.get("city", "")
        state = chunk.get("state", "")
        score = chunk.get("total_score", "?")
        page  = chunk.get("page_num", "?")
        header = (
            f"### {name}  |  NIRF Rank #{rank}  |  {city}, {state}"
            f"  |  Score: {score}/100  |  (Report page {page})"
        )
        body  = chunk.get("text", "")
        entry = f"{header}\n{body}\n"
        remaining = MAX_CONTEXT_CHARS - total
        if remaining <= 200:
            break
        if len(entry) > remaining:
            entry = entry[:remaining] + "…"
        parts.append(entry)
        total += len(entry)
    return "\n---\n".join(parts)


def chat_response(
    query: str,
    context_chunks: list[dict],
    history: list[dict],
) -> str:
    """
    Generate a grounded, conversational response using retrieved PDF context.

    Args:
        query:          The user's latest message.
        context_chunks: Top-k chunks retrieved from the FAISS index.
        history:        Prior conversation as [{"role": "user"/"assistant",
                        "content": str}, ...]. Pass [] for a fresh conversation.

    Returns:
        Markdown-formatted assistant reply string.
    """
    context_str = _build_context_string(context_chunks)

    system_prompt = (
        "You are an expert college counsellor helping Indian students choose engineering colleges.\n"
        "You have been given excerpts from official NIRF (National Institutional Ranking Framework) "
        "reports submitted by colleges to the Government of India.\n\n"
        "Rules:\n"
        "- Answer ONLY using facts present in the context below. Do not hallucinate.\n"
        "- Always cite the college name and specific figures (ranks, scores, salaries, funding).\n"
        "- Use markdown: bullet points, bold names, tables where appropriate.\n"
        "- For comparisons, use a table with relevant columns.\n"
        "- If the context is insufficient to fully answer, say so honestly and share what you do know.\n"
        "- For follow-up questions, use the conversation history to maintain coherence.\n\n"
        f"RETRIEVED CONTEXT FROM NIRF REPORTS:\n\n{context_str}"
    )

    messages: list[dict] = [{"role": "system", "content": system_prompt}]
    # Include the last 6 prior turns (3 user+assistant exchanges) for follow-up awareness
    for msg in history[-6:]:
        messages.append({"role": msg["role"], "content": msg["content"]})
    messages.append({"role": "user", "content": query})

    client = _get_client()
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=messages,
        max_tokens=800,
        temperature=0.6,
    )
    return response.choices[0].message.content.strip()


def chat_response_safe(
    query: str,
    context_chunks: list[dict],
    history: list[dict],
) -> str:
    """Wrapper that returns a graceful fallback if the API call fails."""
    try:
        return chat_response(query, context_chunks, history)
    except Exception as exc:
        if not context_chunks:
            return f"Sorry, I couldn't generate a response. Error: {exc}"
        unique = {c["ir_id"]: c for c in context_chunks}
        lines = ["**Top matching colleges (AI explanation unavailable):**\n"]
        for c in list(unique.values())[:6]:
            rank  = c.get("nirf_rank", "N/A")
            name  = c.get("name", c["ir_id"])
            city  = c.get("city", "")
            state = c.get("state", "")
            score = c.get("total_score", "N/A")
            loc   = ", ".join(filter(None, [city, state]))
            lines.append(f"- **{name}** · NIRF #{rank} · {loc} · Score: {score}")
        lines.append(f"\n*(Error: {exc})*")
        return "\n".join(lines)

