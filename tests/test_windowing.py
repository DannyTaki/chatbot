from __future__ import annotations

from datetime import datetime, timedelta, timezone

from chatbot.types import MessageRow
from chatbot.windowing import build_windows, message_to_line, normalize_content


def make_message(index: int, *, author_id: int = 1, author_name: str = "alice", minutes: int = 0, content: str = "hello") -> MessageRow:
    base = datetime(2025, 1, 1, tzinfo=timezone.utc)
    return MessageRow(
        id=index,
        channel_id=1,
        author_id=author_id,
        author_name=author_name,
        content=content,
        timestamp=base + timedelta(minutes=minutes),
        attachments=None,
        embeds=None,
    )


def test_normalize_content_replaces_mentions_and_urls() -> None:
    text = "hey <@123> look https://example.com"
    assert normalize_content(text) == "hey @user look [link]"


def test_message_to_line_drops_empty_messages() -> None:
    message = make_message(1, content="")
    assert message_to_line(message) is None


def test_build_windows_splits_on_gap() -> None:
    messages = [
        make_message(1, minutes=0, content="a"),
        make_message(2, minutes=1, content="b"),
        make_message(3, minutes=25, content="c"),
    ]
    windows = build_windows(messages, max_messages=40, max_gap_minutes=20)
    assert len(windows) == 2
    assert windows[0].message_count == 2
    assert windows[1].message_count == 1


def test_build_windows_splits_on_max_messages() -> None:
    messages = [make_message(i, minutes=0, content=f"m{i}") for i in range(1, 6)]
    windows = build_windows(messages, max_messages=2, max_gap_minutes=20)
    assert [window.message_count for window in windows] == [2, 2, 1]

