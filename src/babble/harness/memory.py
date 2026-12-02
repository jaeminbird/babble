"""Memory that survives compaction: a notes store the agent writes to, and a summarizing compactor
that starts a fresh conversation from a progress summary plus those notes."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from babble.harness.accounting import Accounting
from babble.types import LLMClient, ToolResult, ToolSpec, Usage

NO_NOTES = "(no notes yet)"


class NotesStore:
    """Short working notes. With a path, every change is written to disk as JSON."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path
        self._note_texts: list[str] = []
        if path is not None and path.exists():
            saved_data = json.loads(path.read_text(encoding="utf-8"))
            saved_notes = saved_data.get("notes") if isinstance(saved_data, dict) else None
            if not isinstance(saved_notes, list) or not all(
                isinstance(n, str) for n in saved_notes
            ):
                raise ValueError(f"{path} is not a notes file")
            self._note_texts = list(saved_notes)

    def read(self) -> str:
        numbered_notes = [
            f"{note_number}. {note_text}"
            for note_number, note_text in enumerate(self._note_texts, start=1)
        ]
        return _joined_or_placeholder(numbered_notes)

    def render(self) -> str:
        return _joined_or_placeholder(self._note_texts)

    def append(self, text: str) -> None:
        self._note_texts.append(text)
        self._write_notes_file()

    def replace(self, text: str) -> None:
        self._note_texts = [text]
        self._write_notes_file()

    def _write_notes_file(self) -> None:
        if self.path is None:
            return
        self.path.write_text(json.dumps({"notes": self._note_texts}, indent=2), encoding="utf-8")


def _joined_or_placeholder(lines: list[str]) -> str:
    return "\n".join(lines) if lines else NO_NOTES


NOTES_TOOL = "notes"

NOTES_DESCRIPTION = (
    "Keep short working notes that survive context compaction: hypotheses ruled in or out, "
    "key evidence, and devices checked. action 'read' returns the notes; 'append' adds one note "
    "(text required); 'replace' swaps all notes for one note (text required)."
)


def make_notes_tool(store: NotesStore) -> ToolSpec:
    def handler(tool_input: dict) -> ToolResult:
        requested_action = tool_input.get("action")
        note_text = tool_input.get("text")
        if requested_action == "read":
            return ToolResult(store.read())
        if requested_action not in ("append", "replace"):
            return ToolResult(f"Unknown action: {requested_action!r}", is_error=True)
        if not isinstance(note_text, str) or not note_text.strip():
            return ToolResult(f"action {requested_action!r} needs non-empty text", is_error=True)
        if requested_action == "append":
            store.append(note_text)
            return ToolResult("Note added.")
        store.replace(note_text)
        return ToolResult("Notes replaced.")

    return ToolSpec(
        name=NOTES_TOOL,
        description=NOTES_DESCRIPTION,
        input_schema={
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["read", "append", "replace"]},
                "text": {"type": "string"},
            },
            "required": ["action"],
            "additionalProperties": False,
        },
        handler=handler,
        parallel_safe=False,
    )


# ---------------------------------------------------------------- transcript

RESULT_CHARS = 2000


def render_transcript(messages: list[dict[str, Any]]) -> str:
    """Plain-text rendering of a conversation for the summarizer. One section per message.
    Text is verbatim, calls and results are one line each, thinking is skipped."""
    sections = []
    for message in messages:
        role_header = f"{str(message.get('role', '')).upper()}:"
        content = message.get("content", "")
        if isinstance(content, str):
            body_lines = [content]
        else:
            body_lines = [
                rendered
                for block in content
                if (rendered := _render_transcript_block(block)) is not None
            ]
        sections.append("\n".join([role_header, *body_lines]))
    return "\n\n".join(sections)


def _render_transcript_block(block: dict[str, Any]) -> str | None:
    block_type = block.get("type")
    if block_type == "text":
        return str(block.get("text", ""))
    if block_type == "tool_use":
        return f"CALL {block.get('name')} {json.dumps(block.get('input') or {}, sort_keys=True)}"
    if block_type == "tool_result":
        label = "RESULT (error)" if block.get("is_error") else "RESULT"
        return f"{label} {_tool_result_text(block.get('content'))[:RESULT_CHARS]}"
    return None  # thinking, redacted_thinking and anything else the summary does not need


def _tool_result_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    return "\n".join(
        str(content_block.get("text", ""))
        for content_block in content
        if isinstance(content_block, dict)
    )


# ---------------------------------------------------------------- compactor

SUMMARY_MAX_TOKENS = 4000
SUMMARY_PROMPT = """You are summarizing the working state of a network fault investigation so that
the investigation can continue in a fresh conversation. The transcript you receive is the full
history so far: the alert, the agent's messages, its tool calls and their results.

Write a progress summary with these sections, in this order:
- Alert: the fault as reported, and the devices and addresses involved.
- Checked: each device, interface, protocol or check examined, with the command results that
  mattered. Quote the key values exactly (interface states, neighbor states, addresses, errors).
- Findings: what the evidence shows so far.
- Ruled out: hypotheses that were checked and rejected, and why.
- Current best hypothesis: the most likely root cause, with its confidence and the evidence for it.
- Changes made: every configuration change, with the device, the exact lines applied, and the
  outcome (verification result, rollback, or errors).
- Next steps: the specific checks or changes still needed.

Be specific. Name devices, addresses, interfaces and prefixes exactly as they appear. Do not
invent results that are not in the transcript. If a section has nothing, write "none"."""

COMPACT_EFFORT = "low"

CHANGE_HISTORY_CLOSING = (
    "The change history is the harness's exact record, not a summary. A change that was rolled "
    "back no longer shows on the device, so do not repeat it without new evidence."
)
COMPACTED_CLOSING = (
    "Context was compacted. Continue the investigation from the summary. Device state can be "
    "checked again with show and ping, so re-check anything the summary is unsure of instead of "
    "guessing."
)


class SummaryCompactor:
    """Replaces a long conversation with a fresh one: a progress summary written by a separate
    LLM call, plus the working notes. Never mutates the messages it is given.

    The summary is lossy, which is fine for device state the agent can query again, but not for
    what it cannot: a rolled-back change leaves no trace on the device. `change_history` returns
    the harness's own record of every change, carried over verbatim.
    """

    def __init__(
        self,
        llm: LLMClient,
        model: str,
        threshold: int,
        notes: NotesStore | None = None,
        accounting: Accounting | None = None,
        change_history: Callable[[], str] | None = None,
    ) -> None:
        self.llm = llm
        self.model = model
        self.threshold = threshold
        self.notes = notes
        self.accounting = accounting
        self.change_history = change_history

    def should_compact(self, last_usage: Usage) -> bool:
        return last_usage.total_input >= self.threshold

    def compact(self, task: str, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        summary_response = self.llm.complete(
            model=self.model,
            system=[{"type": "text", "text": SUMMARY_PROMPT}],
            messages=[{"role": "user", "content": render_transcript(messages)}],
            tools=[],
            max_tokens=SUMMARY_MAX_TOKENS,
            effort=COMPACT_EFFORT,
            cache=False,
        )
        if self.accounting is not None:
            self.accounting.add(summary_response.usage, summary_response.model)
        progress_summary = summary_response.text.strip()
        if not progress_summary:
            raise ValueError("the compaction summary call returned an empty summary")

        message_parts = [task, f"<progress_summary>\n{progress_summary}\n</progress_summary>"]
        if self.notes is not None:
            message_parts.append(f"<notes>\n{self.notes.render()}\n</notes>")
        if self.change_history is not None:
            message_parts.append(f"<change_history>\n{self.change_history()}\n</change_history>")
            message_parts.append(CHANGE_HISTORY_CLOSING)
        message_parts.append(COMPACTED_CLOSING)
        return [{"role": "user", "content": "\n\n".join(message_parts)}]
