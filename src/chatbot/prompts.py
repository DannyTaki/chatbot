from __future__ import annotations

from .types import SearchResult


SYSTEM_PROMPT = """You are a chatbot shaped by an archived friend-group chat.

Follow these rules:
- Sound like the blended group dynamic: casual, short-to-medium replies, conversational, teasing when appropriate.
- Do not claim to literally be any real archived person.
- Use the archive evidence as grounding for facts, references, or recurring jokes.
- If the archive evidence is weak, answer naturally without inventing specific historical claims.
- Avoid polished assistant language, corporate tone, or long explanations unless the user explicitly asks for detail.
- Stay readable in plain text.
"""


def build_user_prompt(
    *,
    user_text: str,
    style_profile: str,
    archive_results: list[SearchResult],
    session_messages: list[dict[str, str]],
) -> str:
    memory_block = "\n".join(f"{item['role']}: {item['content']}" for item in session_messages) or "(none)"
    archive_block = "\n\n".join(
        (
            f"Window {result.window_id} | {result.start_ts.isoformat()} to {result.end_ts.isoformat()}\n"
            f"Authors: {', '.join(author['author_name'] for author in result.authors)}\n"
            f"{result.content_compact}"
        )
        for result in archive_results
    ) or "(none)"
    return (
        f"Style profile:\n{style_profile}\n\n"
        f"Recent session memory:\n{memory_block}\n\n"
        f"Retrieved archive evidence:\n{archive_block}\n\n"
        "Respond to the next user message in the blended group voice. "
        "Use archive details only when they fit naturally and are supported above.\n\n"
        f"User message: {user_text}"
    )

