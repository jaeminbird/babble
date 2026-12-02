import re

from babble.harness.prompts import (
    NOTES_INVITATION,
    SUBAGENT_PROMPT,
    SYSTEM_PROMPT,
    system_prompt_for,
)


def test_prompt_is_short_and_plain():
    assert len(SYSTEM_PROMPT.split()) < 350


def test_prompt_names_the_tools_and_the_submit_rule():
    for name in ("list_devices", "show", "ping", "propose_change", "submit_diagnosis"):
        assert name in SYSTEM_PROMPT
    assert "exactly once" in SYSTEM_PROMPT


def test_prompt_has_no_dates_or_numbers_that_could_drift():
    assert not re.search(r"\b(19|20)\d{2}\b", SYSTEM_PROMPT)
    assert SYSTEM_PROMPT == SYSTEM_PROMPT.strip() + "\n"


def test_subagent_prompt_is_short_and_names_its_finish_tool():
    assert len(SUBAGENT_PROMPT.split()) < 200
    assert "submit_findings" in SUBAGENT_PROMPT
    assert "exactly once" in SUBAGENT_PROMPT
    assert "cannot change configuration" in SUBAGENT_PROMPT


def test_notes_invitation_is_added_only_when_the_notes_tool_exists():
    assert system_prompt_for(memory_notes=False) == SYSTEM_PROMPT
    with_notes = system_prompt_for(memory_notes=True)
    assert with_notes.startswith(SYSTEM_PROMPT)
    assert with_notes.endswith(NOTES_INVITATION)
    assert "notes" in NOTES_INVITATION
    assert len(with_notes.split()) < 400
    assert not re.search(r"\b(19|20)\d{2}\b", NOTES_INVITATION)
