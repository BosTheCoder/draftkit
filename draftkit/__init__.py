"""draftkit — one LLM call, a spread of typed draft replies.

The package owns what is invariant about that job: the JSON contract, the type
vocabulary rendering, the demand for genuinely different options, best-fit-first
ordering, and prompt-cache placement. The caller owns the domain: framing, the
vocabulary itself, hard rules, and the user's voice.
"""

from .client import OpenRouterClient, OpenRouterError, OpenRouterMessage
from .drafting import draft_options, refine
from .parsing import Draft, parse_drafts
from .prompting import build_options_prompt, build_refine_prompt

__all__ = [
    "Draft",
    "OpenRouterClient",
    "OpenRouterError",
    "OpenRouterMessage",
    "build_options_prompt",
    "build_refine_prompt",
    "draft_options",
    "parse_drafts",
    "refine",
]
