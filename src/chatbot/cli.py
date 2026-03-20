from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Optional

import typer

from .claude_client import ClaudeClient
from .config import get_settings
from .db import Database
from .embeddings import VoyageEmbedder, batched
from .prompts import build_user_prompt
from .retrieval import Retriever
from .windowing import build_windows, style_profile_text


app = typer.Typer(help="Group-chat persona chatbot over Neon/Postgres.")


def services() -> tuple[Database, VoyageEmbedder, Retriever, ClaudeClient]:
    settings = get_settings()
    db = Database(settings)
    embedder = VoyageEmbedder(settings)
    retriever = Retriever(db, embedder)
    claude = ClaudeClient(settings)
    return db, embedder, retriever, claude


@app.command("init-db")
def init_db() -> None:
    db, _, _, _ = services()
    db.init_db()
    typer.echo("Initialized derived schema.")


@app.command("build-windows")
def build_windows_command() -> None:
    db, _, _, _ = services()
    settings = get_settings()
    messages = db.fetch_source_messages()
    windows = build_windows(
        messages,
        max_messages=settings.window_max_messages,
        max_gap_minutes=settings.window_max_gap_minutes,
    )
    count = db.replace_windows(windows)
    typer.echo(f"Built {count} conversation windows.")


@app.command("embed-windows")
def embed_windows_command(limit: Optional[int] = typer.Option(None, help="Only embed this many pending windows.")) -> None:
    db, embedder, _, _ = services()
    if not embedder.enabled:
        raise typer.BadParameter("VOYAGE_API_KEY is required for `chatbot embed-windows`.")
    pending = db.fetch_windows_without_embeddings(limit=limit)
    if not pending:
        typer.echo("No windows need embeddings.")
        return
    embedded = 0
    for batch in batched(pending, 64):
        vectors = embedder.embed_documents([text for _, text in batch])
        db.update_window_embeddings([(window_id, vector) for (window_id, _), vector in zip(batch, vectors)])
        embedded += len(batch)
        typer.echo(f"Embedded {embedded}/{len(pending)} windows...")
    typer.echo(f"Embedded {embedded} windows.")


@app.command("rebuild-style-profile")
def rebuild_style_profile_command() -> None:
    db, _, _, _ = services()
    stats = db.fetch_style_profile_inputs()
    counter = Counter(stats["top_terms"])
    top_terms = [token for token, _ in counter.most_common(15)]
    profile = style_profile_text(
        total_messages=stats["total_messages"],
        avg_length=stats["avg_length"],
        top_authors=stats["top_authors"],
        top_terms=top_terms,
        sample_windows=stats["sample_windows"],
    )
    metadata = {
        "top_authors": stats["top_authors"],
        "top_terms": top_terms,
        "sample_window_count": len(stats["sample_windows"]),
    }
    db.upsert_style_profile("blended_group", profile, metadata)
    typer.echo("Updated blended group style profile.")


@app.command("search")
def search_command(query: str, limit: int = typer.Option(5, help="Number of windows to show.")) -> None:
    db, _, retriever, _ = services()
    if not db.fetch_style_profile():
        typer.echo("Warning: no style profile found yet. Run `chatbot rebuild-style-profile`.")
    if not get_settings().voyage_api_key:
        typer.echo("VOYAGE_API_KEY is unset. Using lexical retrieval only.")
    results = retriever.search(query, limit=limit)
    if not results:
        typer.echo("No results.")
        return
    for result in results:
        typer.echo(
            f"\n[{result.window_id}] {result.start_ts.isoformat()} -> {result.end_ts.isoformat()} "
            f"(score={result.fused_score:.4f})"
        )
        typer.echo(", ".join(author["author_name"] for author in result.authors))
        typer.echo(result.content_compact[:1200])


@app.command("chat")
def chat_command(
    session_id: Optional[int] = typer.Option(None, help="Resume an existing chat session."),
) -> None:
    db, _, retriever, claude = services()
    settings = get_settings()
    profile = db.fetch_style_profile()
    if not profile:
        raise typer.BadParameter("No style profile found. Run `chatbot rebuild-style-profile` first.")
    if session_id is None:
        session_id = db.create_session(title="CLI session")
        typer.echo(f"Started session {session_id}. Type /exit to stop.")
    else:
        typer.echo(f"Resuming session {session_id}. Type /exit to stop.")
    if not settings.voyage_api_key:
        typer.echo("VOYAGE_API_KEY is unset. Chat will use lexical archive retrieval only.")

    while True:
        try:
            user_text = typer.prompt("you")
        except (EOFError, KeyboardInterrupt):
            typer.echo("")
            break
        if user_text.strip().lower() in {"/exit", "exit", "quit"}:
            break
        db.append_session_message(session_id, "user", user_text)
        memory = db.fetch_session_messages(session_id, limit=settings.session_memory_turns * 2)
        archive_results = retriever.search(user_text, limit=settings.max_context_windows)
        prompt = build_user_prompt(
            user_text=user_text,
            style_profile=profile,
            archive_results=archive_results,
            session_messages=memory,
        )
        reply = claude.reply(prompt)
        db.append_session_message(session_id, "assistant", reply)
        typer.echo(f"\nbot: {reply}\n")


def main() -> None:
    app()


if __name__ == "__main__":
    main()
