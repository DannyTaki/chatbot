from __future__ import annotations

from collections import Counter
from datetime import timedelta
import json
import re

from .types import ConversationWindow, MessageRow


URL_RE = re.compile(r"https?://\S+")
MENTION_RE = re.compile(r"<@!?\d+>")
TOKEN_RE = re.compile(r"[a-zA-Z']{3,}")
STOPWORDS = {
    "the", "and", "you", "that", "this", "with", "have", "for", "not", "are", "was",
    "but", "just", "its", "they", "your", "what", "about", "like", "dont", "i'll",
    "ill", "cant", "aint", "from", "been", "there", "would", "could", "should",
}


def normalize_content(content: str | None) -> str:
    if not content:
        return ""
    text = content.replace("\r\n", "\n").strip()
    text = URL_RE.sub("[link]", text)
    text = MENTION_RE.sub("@user", text)
    return text


def describe_payload(label: str, payload: object) -> str:
    if payload in (None, [], {}):
        return ""
    if isinstance(payload, str):
        return f"[{label}]"
    if isinstance(payload, list):
        if not payload:
            return ""
        return f"[{label}:{len(payload)}]"
    if isinstance(payload, dict):
        return f"[{label}]"
    return f"[{label}]"


def message_to_line(message: MessageRow) -> str | None:
    content = normalize_content(message.content)
    attachment_marker = describe_payload("attachments", message.attachments)
    embed_marker = describe_payload("embeds", message.embeds)
    suffix = " ".join(part for part in [attachment_marker, embed_marker] if part).strip()
    body = content
    if suffix:
        body = f"{body} {suffix}".strip()
    if not body:
        return None
    ts = message.timestamp.isoformat()
    return f"[{ts}] {message.author_name}: {body}"


def summarize_tokens(text: str, limit: int = 12) -> list[str]:
    tokens = [token.lower() for token in TOKEN_RE.findall(text)]
    tokens = [token for token in tokens if token not in STOPWORDS]
    return [token for token, _ in Counter(tokens).most_common(limit)]


def build_style_features(lines: list[str], author_counts: Counter[str]) -> dict[str, object]:
    joined = "\n".join(lines)
    lengths = [len(line) for line in lines] or [0]
    lower = joined.lower()
    return {
        "top_authors": author_counts.most_common(),
        "message_length_avg": round(sum(lengths) / len(lengths), 2),
        "has_caps_energy": "!!!" in joined or "???" in joined or any(chunk.isupper() and len(chunk) > 4 for chunk in joined.split()),
        "uses_lol": any(marker in lower for marker in ["lol", "lmao", "lmfao"]),
        "top_terms": summarize_tokens(joined),
    }


def build_windows(
    messages: list[MessageRow],
    *,
    max_messages: int,
    max_gap_minutes: int,
) -> list[ConversationWindow]:
    if not messages:
        return []

    max_gap = timedelta(minutes=max_gap_minutes)
    windows: list[ConversationWindow] = []
    chunk: list[MessageRow] = []

    def flush() -> None:
        if not chunk:
            return
        lines: list[str] = []
        author_counts: Counter[str] = Counter()
        authors_seen: dict[int, str] = {}
        for row in chunk:
            line = message_to_line(row)
            if line:
                lines.append(line)
                author_counts[row.author_name] += 1
                authors_seen[row.author_id] = row.author_name
        if not lines:
            chunk.clear()
            return
        authors = [
            {"author_id": author_id, "author_name": author_name}
            for author_id, author_name in authors_seen.items()
        ]
        windows.append(
            ConversationWindow(
                channel_id=chunk[0].channel_id,
                start_ts=chunk[0].timestamp,
                end_ts=chunk[-1].timestamp,
                message_count=len(chunk),
                authors=authors,
                content_compact="\n".join(lines),
                style_features=build_style_features(lines, author_counts),
            )
        )
        chunk.clear()

    for row in messages:
        if chunk:
            gap = row.timestamp - chunk[-1].timestamp
            if gap > max_gap or len(chunk) >= max_messages:
                flush()
        chunk.append(row)
    flush()
    return windows


def style_profile_text(
    *,
    total_messages: int,
    avg_length: float,
    top_authors: list[tuple[str, int]],
    top_terms: list[str],
    sample_windows: list[str],
) -> str:
    author_text = ", ".join(f"{name} ({count})" for name, count in top_authors[:5])
    term_text = ", ".join(top_terms[:10]) or "none"
    exemplars = "\n\n".join(sample_windows[:3])
    return (
        "Blended group voice profile\n"
        f"- Total source messages: {total_messages}\n"
        f"- Average message length: {avg_length:.2f} chars\n"
        f"- Most active authors: {author_text}\n"
        f"- Recurring terms: {term_text}\n"
        "- Style rules: keep replies casual, compact, and banter-heavy; prefer short back-and-forth phrasing; "
        "sound like a group chat, not a polished assistant; do not claim to be a real archived participant.\n"
        "- Exemplar windows:\n"
        f"{exemplars}"
    )


def json_dumps(data: object) -> str:
    return json.dumps(data, ensure_ascii=True)

