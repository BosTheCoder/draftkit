"""The invariant shape of a draft-options prompt.

The wording below is beeper-triage's, kept because ten rounds of real use
sanded it down: the variety demand and the anti-padding clause are both there
because the model produced five reworded copies of the same reply without them.

What changed in the move is the split. The framing, the type vocabulary and the
hard rules are now the caller's, so a texting app and a job-search app can share
this without either one's language leaking into the other.
"""

from __future__ import annotations

from .client import OpenRouterMessage

_OUTPUT_RULES = (
    "Every draft must have no preamble, no labels inside the text, and no emoji "
    "unless the thread already uses them."
)

_CONTRACT = (
    "Return ONLY a JSON array (no markdown fence, no prose) of objects with keys "
    '"type" and "text". Use only these types:\n'
)

_VARIETY = (
    "VARIETY IS THE POINT. The user wants a genuine spread of options to choose "
    "from, so the drafts must differ in SUBSTANCE and ANGLE — not just wording. "
    "Ways to make two drafts genuinely different: a different tone, a different "
    "length (one-liner vs. a couple of lines), a different move (just reply / "
    "reply + ask a question back / propose something concrete / gently defer), or "
    "a different type entirely.\n\n"
    "Order the array best-fit first. Do not invent types. A type may repeat ONLY "
    "when the two drafts are genuinely different in substance — never repeat a "
    "type just to reword the same message. Two drafts that a person would read as "
    "'the same reply' are a failure; drop one and offer a real alternative "
    "instead.\n\n"
    "NEVER pad with near-identical or irrelevant replies. But DO reach for the "
    "requested count by offering real alternatives the user would actually weigh "
    "up — a brief version, a warmer version, and one that also asks a question is "
    "a good default spread. Only fall short of the count if you truly cannot write "
    "another distinct, useful, on-topic reply."
)

_RECENCY = (
    "WEIGHT RECENCY. Messages are in time order and a line like '[2 weeks later]' "
    "marks a big gap. Focus your reply on the most RECENT message(s). If an older "
    "cluster sits before a large gap, treat it as likely stale — don't force a "
    "point-by-point reply to it; a light nod is plenty if it still matters. The "
    "fresh message is usually the one the user actually wants to answer."
)

_STYLE_PREFIX = "Here is how the user writes — match this voice exactly:\n"
_RULES_PREFIX = "HARD RULES. Follow every one of these without exception:\n"

_REFINE_SYSTEM = (
    "You rewrite a single draft message according to an instruction. Keep the "
    "user's voice and the message's intent; change only what the instruction "
    "asks for. Output ONLY the rewritten message text — no preamble, quotes, "
    "labels, or commentary."
)


def build_options_prompt(
    transcript: str,
    *,
    framing: str,
    types: dict[str, str],
    count: int = 5,
    style: str = "",
    rules: str = "",
    context: str = "",
) -> list[OpenRouterMessage]:
    """Messages for one draft-options call.

    ``framing`` is the caller's one-or-two-sentence description of the assistant
    and the domain. ``types`` is the vocabulary the model may choose from, keyed
    by the id the caller wants back. ``rules`` are hard constraints and ``style``
    is a voice profile — both stable across calls, so both ride the cached
    prefix. ``context`` is per-call and deliberately does not.
    """
    system = "\n\n".join(
        part
        for part in (
            framing.strip(),
            _OUTPUT_RULES,
            _RECENCY,
            _CONTRACT + "\n".join(f'- "{k}": {v}' for k, v in types.items()),
            _VARIETY,
            f"{_RULES_PREFIX}{rules.strip()}" if rules.strip() else "",
            f"{_STYLE_PREFIX}{style.strip()}" if style.strip() else "",
        )
        if part
    )

    user = (
        f"Draft {count} distinct reply options for the conversation below, ordered "
        "best-fit first. Each must be send-ready and meaningfully different from "
        "the others (different angle/tone/length, not a reworded duplicate). Aim "
        f"for all {count}; only give fewer if you genuinely cannot add another "
        "useful, on-topic option.\n"
    )
    if context.strip():
        user += f"\nContext for this conversation:\n{context.strip()}\n"
    user += f"\n{transcript}"

    return [
        # The system half is identical across every call for a given caller, so
        # cache it: repeat calls read it at ~0.1x cost. The transcript and the
        # per-conversation context stay in the uncached user message.
        OpenRouterMessage(role="system", content=system, cache=True),
        OpenRouterMessage(role="user", content=user),
    ]


def build_refine_prompt(
    text: str, instruction: str, *, framing: str = "", style: str = "", rules: str = ""
) -> list[OpenRouterMessage]:
    """Messages for one refine call: rewrite `text` per `instruction`.

    ``rules`` gets the same `_RULES_PREFIX` treatment as in
    `build_options_prompt`, and for the same reason: a rewrite is finished text
    the user sends, so whatever bound the first draft has to bind this too. An
    instruction like "warmer" is precisely the one that reaches for a banned
    construction.
    """
    system = _REFINE_SYSTEM
    if framing.strip():
        system = f"{framing.strip()}\n\n{system}"
    if rules.strip():
        system = f"{system}\n\n{_RULES_PREFIX}{rules.strip()}"
    if style.strip():
        system = f"{system}\n\n{_STYLE_PREFIX}{style.strip()}"
    return [
        # Only worth a cache marker when a style profile makes the prefix big
        # enough for OpenRouter to honour it.
        OpenRouterMessage(role="system", content=system, cache=bool(style.strip())),
        OpenRouterMessage(
            role="user", content=f"Instruction: {instruction}\n\nDraft:\n{text}"
        ),
    ]
