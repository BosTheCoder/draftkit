"""The two entry points: one call in, parsed drafts out."""

from __future__ import annotations

from .parsing import Draft, parse_drafts
from .prompting import build_options_prompt, build_refine_prompt


def draft_options(
    orc,
    model: str,
    transcript: str,
    *,
    framing: str,
    types: dict[str, str],
    count: int = 5,
    style: str = "",
    rules: str = "",
    context: str = "",
    fallback: str | None = None,
) -> list[Draft]:
    """One OpenRouter call -> up to `count` type-tagged drafts.

    `fallback` is the type an invented one lands on; it defaults to the first
    entry in `types`, on the reasoning that a caller declares its vocabulary in
    priority order.
    """
    if not types:
        raise ValueError("draft_options needs a non-empty `types` vocabulary")
    if not transcript.strip():
        return []
    messages = build_options_prompt(
        transcript,
        framing=framing,
        types=types,
        count=count,
        style=style,
        rules=rules,
        context=context,
    )
    raw = orc.create_chat_completion(model, messages)
    return parse_drafts(
        raw,
        count=count,
        valid_types=types,
        fallback=fallback or next(iter(types)),
    )


def refine(
    orc,
    model: str,
    text: str,
    instruction: str,
    *,
    framing: str = "",
    style: str = "",
    rules: str = "",
) -> str:
    """One OpenRouter call -> `text` rewritten per `instruction`.

    `rules` are the caller's hard constraints, the same ones `draft_options`
    takes. Pass them here too: a rewrite is send-ready text, so a rule the first
    draft had to obey is not one the rewrite may break.
    """
    messages = build_refine_prompt(
        text, instruction, framing=framing, style=style, rules=rules
    )
    return orc.create_chat_completion(model, messages).strip()
