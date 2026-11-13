"""The HTTP layer. The only thing with real behaviour here is how a message
becomes a payload — the prompt-cache marking is what makes repeat calls cheap,
and getting it wrong is silent (you just pay full price forever)."""
import pytest

from draftkit import OpenRouterError, OpenRouterMessage


def test_a_plain_message_is_a_plain_payload():
    msg = OpenRouterMessage(role="user", content="hello")
    assert msg.to_payload() == {"role": "user", "content": "hello"}


def test_a_cached_message_carries_an_ephemeral_breakpoint():
    msg = OpenRouterMessage(role="system", content="stable prefix", cache=True)
    assert msg.to_payload() == {
        "role": "system",
        "content": [
            {
                "type": "text",
                "text": "stable prefix",
                "cache_control": {"type": "ephemeral"},
            }
        ],
    }


def test_a_transport_failure_becomes_an_openrouter_error(monkeypatch):
    import requests

    from draftkit import client as client_mod

    def boom(*a, **kw):
        raise requests.RequestException("no network")

    monkeypatch.setattr(client_mod.requests, "post", boom)
    with pytest.raises(OpenRouterError):
        client_mod.OpenRouterClient("k").create_chat_completion(
            "m", [OpenRouterMessage(role="user", content="hi")]
        )


def test_an_error_status_becomes_an_openrouter_error(monkeypatch):
    from draftkit import client as client_mod

    class Resp:
        status_code = 429
        text = "rate limited"

    monkeypatch.setattr(client_mod.requests, "post", lambda *a, **kw: Resp())
    with pytest.raises(OpenRouterError) as exc:
        client_mod.OpenRouterClient("k").create_chat_completion(
            "m", [OpenRouterMessage(role="user", content="hi")]
        )
    assert "429" in str(exc.value)


def test_it_returns_the_stripped_message_content(monkeypatch):
    from draftkit import client as client_mod

    class Resp:
        status_code = 200

        def json(self):
            return {"choices": [{"message": {"content": "  hi  "}}]}

    monkeypatch.setattr(client_mod.requests, "post", lambda *a, **kw: Resp())
    out = client_mod.OpenRouterClient("k").create_chat_completion(
        "m", [OpenRouterMessage(role="user", content="hi")]
    )
    assert out == "hi"


def test_an_effort_suffix_becomes_openrouter_reasoning(monkeypatch):
    """`model@effort` is how callers pick reasoning effort; sending the suffix
    as part of the model id would be a 400, dropping it silently runs the
    model at whatever default the provider picks."""
    from draftkit import client as client_mod

    sent = []

    class Resp:
        status_code = 200

        def json(self):
            return {"choices": [{"message": {"content": "ok"}}]}

    monkeypatch.setattr(client_mod.requests, "post", lambda *a, **kw: sent.append(kw["json"]) or Resp())
    c = client_mod.OpenRouterClient("k")
    c.create_chat_completion("google/gemini-4-hydrogen@high", [OpenRouterMessage(role="user", content="hi")])
    c.create_chat_completion("anthropic/claude-haiku-5.5", [OpenRouterMessage(role="user", content="hi")])
    assert sent[0]["model"] == "google/gemini-4-hydrogen"
    assert sent[0]["reasoning"] == {"effort": "high"}
    assert sent[1]["model"] == "anthropic/claude-haiku-5.5"
    assert "reasoning" not in sent[1]
