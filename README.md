# draftkit

One LLM call turns a conversation transcript into a spread of typed, send-ready
draft replies the user picks from.

Extracted from [beeper-triage](https://github.com/BosTheCoder/beeper-triage),
where the pattern was proven across ~10 rounds of real use, so that job-tracker
could reuse it for recruiter conversations.

**The package owns the invariants:** the JSON contract, rendering a type
vocabulary into it, the demand that drafts differ in substance rather than
wording, best-fit-first ordering, and where the prompt-cache breakpoint goes.

**The caller owns the domain:** the framing, the type vocabulary, the hard
rules, and the user's voice.

```python
from draftkit import OpenRouterClient, draft_options

drafts = draft_options(
    OpenRouterClient(api_key), "anthropic/claude-haiku-4.5", transcript,
    framing="You are a job-search assistant helping someone reply to recruiters.",
    types={"book_call": "Move to scheduling.", "ask_comp": "Ask for the range."},
    rules="Never use an em-dash. Currency as £, never GBP.",
)
```
