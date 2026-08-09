"""What the package guarantees about a prompt regardless of domain: the JSON
contract is stated, the caller's vocabulary is rendered into it, and the cache
breakpoint lands on the stable prefix rather than the transcript."""
from draftkit import build_options_prompt, build_refine_prompt
from draftkit.prompting import _RULES_PREFIX

TYPES = {"book_call": "Move to scheduling.", "ask_comp": "Ask for the range."}


def build(**kw):
    kw.setdefault("framing", "You help someone reply to recruiters.")
    kw.setdefault("types", TYPES)
    return build_options_prompt("Them: hello", **kw)


def test_it_is_a_system_then_user_pair():
    msgs = build()
    assert [m.role for m in msgs] == ["system", "user"]


def test_the_framing_opens_the_system_message():
    msgs = build(framing="You help someone reply to recruiters.")
    assert msgs[0].content.startswith("You help someone reply to recruiters.")


def test_every_type_is_rendered_with_its_description():
    system = build()[0].content
    assert '"book_call": Move to scheduling.' in system
    assert '"ask_comp": Ask for the range.' in system


def test_the_json_contract_is_stated():
    system = build()[0].content
    assert "JSON array" in system
    assert '"type"' in system and '"text"' in system


def test_variety_is_demanded():
    assert "SUBSTANCE" in build()[0].content


def test_the_cache_breakpoint_is_on_the_system_message_only():
    """The system prefix is identical across calls; the transcript is not.
    Marking the wrong one wastes the cache silently."""
    msgs = build()
    assert msgs[0].cache is True
    assert msgs[1].cache is False


def test_rules_go_in_the_cached_prefix():
    """Hard rules are as stable as the framing, so they belong in the cached
    half rather than being re-sent with every transcript."""
    msgs = build(rules="Never use an em-dash.")
    assert "Never use an em-dash." in msgs[0].content
    assert "Never use an em-dash." not in msgs[1].content


def test_style_goes_in_the_cached_prefix():
    msgs = build(style="He writes in short sentences.")
    assert "He writes in short sentences." in msgs[0].content


def test_the_transcript_is_in_the_user_message():
    assert "Them: hello" in build()[1].content


def test_context_is_a_per_call_steer_in_the_user_message():
    """Context varies per row (their stated range, his floor), so it must NOT
    land in the cached prefix."""
    msgs = build(context="They named £250k.")
    assert "They named £250k." in msgs[1].content
    assert "They named £250k." not in msgs[0].content


def test_the_count_is_requested():
    assert "3" in build(count=3)[1].content


def test_empty_optional_arguments_add_nothing():
    plain = build()
    blanks = build(style="  ", rules="", context="   ")
    assert plain[0].content == blanks[0].content
    assert plain[1].content == blanks[1].content


def test_refine_prompt_carries_instruction_and_draft():
    msgs = build_refine_prompt("Hi there.", "make it shorter")
    assert [m.role for m in msgs] == ["system", "user"]
    assert "make it shorter" in msgs[1].content
    assert "Hi there." in msgs[1].content


def test_refine_prompt_caches_only_when_there_is_a_stable_prefix():
    """Below ~1024 tokens the marker is ignored anyway, so only mark it when a
    style profile makes the prefix substantial."""
    assert build_refine_prompt("Hi.", "shorter")[0].cache is False
    assert build_refine_prompt("Hi.", "shorter", style="Short sentences.")[0].cache is True


def test_refine_demands_only_the_text_back():
    assert "ONLY" in build_refine_prompt("Hi.", "shorter")[0].content


def test_refine_carries_hard_rules():
    """A rewrite is finished text a user sends, so the constraints that bound
    the first draft have to bind the rewrite too. 'warmer' is exactly the
    instruction that invites a banned em-dash back in."""
    system = build_refine_prompt("Hi.", "warmer", rules="Never use an em-dash.")[0].content
    assert _RULES_PREFIX in system
    assert "Never use an em-dash." in system


def test_refine_rules_are_in_the_system_message_not_the_user_one():
    msgs = build_refine_prompt("Hi.", "warmer", rules="Never use an em-dash.")
    assert "Never use an em-dash." not in msgs[1].content


def test_refine_empty_optional_arguments_add_nothing():
    plain = build_refine_prompt("Hi.", "shorter")
    blanks = build_refine_prompt("Hi.", "shorter", framing="", style="  ", rules="   ")
    assert plain[0].content == blanks[0].content
    assert plain[1].content == blanks[1].content


def test_output_rules_are_in_the_system_message():
    """Every draft must have no preamble, no labels inside the text, and no emoji
    unless the thread already uses them — this prevents the model from emitting
    'Option 1:' style labels into text a user is about to send."""
    system = build()[0].content
    assert "no preamble" in system
    assert "no labels inside the text" in system


def test_recency_includes_the_light_nod_clause():
    """a light nod is plenty if it still matters — this prevents over-verbose
    replies to older threads with just a gap marker."""
    system = build()[0].content
    assert "a light nod is plenty if it still matters" in system


def test_variety_includes_the_concrete_spread_guidance():
    """a brief version, a warmer version, and one that also asks a question is
    a good default spread — this gives the model a concrete anchor for what
    'different in substance' means."""
    system = build()[0].content
    assert "a brief version, a warmer version, and one that also asks a question" in system
