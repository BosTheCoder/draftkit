"""Model output is not reliably JSON. Every branch here exists because a real
model produced that shape and the user would otherwise have seen raw JSON in a
reply box. These came across from beeper-triage with the code."""
from draftkit import Draft, parse_drafts

TYPES = {"going": "keep it flowing", "schedule": "arrange a time"}


def parse(raw, count=5):
    return parse_drafts(raw, count=count, valid_types=TYPES, fallback="going")


def test_a_clean_array_parses():
    out = parse('[{"type":"going","text":"sure"},{"type":"schedule","text":"thursday?"}]')
    assert out == [Draft(type="going", text="sure"), Draft(type="schedule", text="thursday?")]


def test_a_json_fence_is_stripped():
    out = parse('```json\n[{"type":"going","text":"sure"}]\n```')
    assert out == [Draft(type="going", text="sure")]


def test_prose_around_the_array_is_ignored():
    out = parse('Here you go!\n[{"type":"going","text":"sure"}]\nHope that helps.')
    assert out == [Draft(type="going", text="sure")]


def test_raw_newlines_inside_a_string_survive():
    """Strict JSON rejects these, and multi-line replies are the normal case."""
    out = parse('[{"type":"going","text":"line one\nline two"}]')
    assert out == [Draft(type="going", text="line one\nline two")]


def test_a_trailing_comma_falls_back_to_plucking_objects():
    out = parse('[{"type":"going","text":"sure"},]')
    assert out == [Draft(type="going", text="sure")]


def test_an_unknown_type_becomes_the_fallback():
    out = parse('[{"type":"flirty","text":"hey you"}]')
    assert out == [Draft(type="going", text="hey you")]


def test_duplicate_text_is_dropped_case_insensitively():
    out = parse('[{"type":"going","text":"Sure"},{"type":"schedule","text":"sure"}]')
    assert out == [Draft(type="going", text="Sure")]


def test_empty_text_is_dropped():
    out = parse('[{"type":"going","text":"   "},{"type":"going","text":"ok"}]')
    assert out == [Draft(type="going", text="ok")]


def test_it_never_returns_more_than_count():
    raw = '[{"type":"going","text":"a"},{"type":"going","text":"b"},{"type":"going","text":"c"}]'
    assert len(parse(raw, count=2)) == 2


def test_plain_prose_becomes_one_draft():
    """The model ignored the contract entirely. Better one usable draft than
    nothing."""
    out = parse("Sounds good, Thursday works for me.")
    assert out == [Draft(type="going", text="Sounds good, Thursday works for me.")]


def test_broken_json_never_leaks_into_a_draft():
    """The one thing that must never happen: raw JSON in the reply box."""
    out = parse('[{"type":"going","text":')
    assert out == []


def test_empty_input_is_empty_output():
    assert parse("") == []


def test_draft_serialises():
    assert Draft(type="going", text="ok").to_dict() == {"type": "going", "text": "ok"}
