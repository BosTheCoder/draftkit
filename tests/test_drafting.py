"""The two entry points, against a fake client. No network."""
import pytest

from draftkit import Draft, draft_options, refine

TYPES = {"book_call": "Move to scheduling.", "ask_comp": "Ask for the range."}
FRAMING = "You help someone reply to recruiters."


class FakeClient:
    """Records what it was asked and returns a canned completion."""

    def __init__(self, reply=""):
        self.reply = reply
        self.calls = []

    def create_chat_completion(self, model, messages):
        self.calls.append((model, list(messages)))
        return self.reply


def test_it_returns_parsed_drafts():
    orc = FakeClient('[{"type":"book_call","text":"Thursday work?"}]')
    out = draft_options(orc, "m", "Them: hi", framing=FRAMING, types=TYPES)
    assert out == [Draft(type="book_call", text="Thursday work?")]


def test_an_empty_transcript_never_calls_the_model():
    """A row with nothing in it is a bug upstream, not a prompt. Spending a call
    on it would also produce a confidently invented reply."""
    orc = FakeClient("[]")
    assert draft_options(orc, "m", "   ", framing=FRAMING, types=TYPES) == []
    assert orc.calls == []


def test_the_fallback_type_defaults_to_the_first_declared_type():
    """The caller declares its vocabulary in priority order, so the first entry
    is the safest landing place for an invented type."""
    orc = FakeClient('[{"type":"nonsense","text":"hello"}]')
    out = draft_options(orc, "m", "Them: hi", framing=FRAMING, types=TYPES)
    assert out[0].type == "book_call"


def test_an_explicit_fallback_wins():
    orc = FakeClient('[{"type":"nonsense","text":"hello"}]')
    out = draft_options(
        orc, "m", "Them: hi", framing=FRAMING, types=TYPES, fallback="ask_comp"
    )
    assert out[0].type == "ask_comp"


def test_it_passes_the_model_through():
    orc = FakeClient("[]")
    draft_options(orc, "anthropic/claude-haiku-4.5", "Them: hi",
                  framing=FRAMING, types=TYPES)
    assert orc.calls[0][0] == "anthropic/claude-haiku-4.5"


def test_it_honours_count():
    orc = FakeClient(
        '[{"type":"book_call","text":"a"},{"type":"book_call","text":"b"},'
        '{"type":"book_call","text":"c"}]'
    )
    out = draft_options(orc, "m", "Them: hi", framing=FRAMING, types=TYPES, count=2)
    assert len(out) == 2


def test_types_must_not_be_empty():
    """A vocabulary of nothing means every draft falls back to a type that does
    not exist. Fail loudly at the call rather than quietly in the output."""
    with pytest.raises(ValueError):
        draft_options(FakeClient("[]"), "m", "Them: hi", framing=FRAMING, types={})


def test_refine_returns_the_stripped_text():
    orc = FakeClient("  Shorter version.  ")
    assert refine(orc, "m", "A long draft.", "shorter") == "Shorter version."


def test_refine_sends_instruction_and_draft():
    orc = FakeClient("out")
    refine(orc, "m", "A long draft.", "make it warmer")
    user = orc.calls[0][1][1].content
    assert "make it warmer" in user and "A long draft." in user


def test_refine_carries_the_callers_hard_rules():
    """`draft_options` takes `rules` and `refine` did not, so a rewrite could
    legitimately hand back what the first draft was forbidden to write."""
    orc = FakeClient("out")
    refine(orc, "m", "A long draft.", "make it warmer", rules="Never use an em-dash.")
    system = orc.calls[0][1][0].content
    assert "Never use an em-dash." in system
