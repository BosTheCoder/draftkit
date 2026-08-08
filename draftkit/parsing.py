"""Model output -> typed drafts, defensively.

Every fallback here exists because a real model produced that shape. The
invariant worth protecting is the last one: raw JSON must never reach a reply
box, so a parse that fails completely returns nothing rather than something
that looks like a message.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass

_OBJ_RE = re.compile(r"\{[^{}]*\}")


@dataclass
class Draft:
    """One send-ready option. `type` is a key from the caller's vocabulary."""

    type: str
    text: str

    def to_dict(self) -> dict:
        return asdict(self)


def parse_drafts(
    raw: str, *, count: int, valid_types: dict, fallback: str
) -> list[Draft]:
    """Robustly pull a JSON array of {type,text} out of the model output.

    Tolerates a ```json fence and raw newlines inside string values (the model
    often emits multi-line reply text, which strict JSON rejects). Falls back to
    plucking individual {type,text} objects, then — only if the output is clearly
    NOT JSON — to treating the whole thing as one draft. Never surfaces raw JSON.
    """
    payload = extract_json_array(raw)
    items = payload if isinstance(payload, list) else salvage_objects(raw)

    drafts: list[Draft] = []
    seen: set[str] = set()
    for item in items:
        if not isinstance(item, dict):
            continue
        text = str(item.get("text", "")).strip()
        if not text:
            continue
        t = str(item.get("type", "")).strip().lower()
        if t not in valid_types:
            t = fallback
        key = text.lower()
        if key in seen:
            continue
        seen.add(key)
        drafts.append(Draft(type=t, text=text))

    if not drafts and raw.strip() and not looks_like_json(raw):
        # Model wrote plain prose instead of JSON — use it as a single draft.
        drafts.append(Draft(type=fallback, text=raw.strip()))
    return drafts[:count]


def looks_like_json(raw: str) -> bool:
    s = raw.strip().lstrip("`").lstrip("json").strip()
    return s.startswith("[") or s.startswith("{")


def salvage_objects(raw: str) -> list:
    """Pluck individual {type,text} objects when the whole-array parse fails
    (trailing comma, stray text, etc.). Each is parsed leniently."""
    out = []
    for chunk in _OBJ_RE.findall(raw):
        try:
            obj = json.loads(chunk, strict=False)
        except (json.JSONDecodeError, ValueError):
            continue
        if isinstance(obj, dict):
            out.append(obj)
    return out


def extract_json_array(raw: str):
    cleaned = _strip_fence(raw)
    start, end = cleaned.find("["), cleaned.rfind("]")
    if start != -1 and end != -1 and end > start:
        cleaned = cleaned[start : end + 1]
    try:
        # strict=False: allow raw newlines/tabs inside strings (multi-line replies)
        return json.loads(cleaned, strict=False)
    except (json.JSONDecodeError, ValueError):
        return None


def extract_json_object(raw: str):
    cleaned = _strip_fence(raw)
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        cleaned = cleaned[start : end + 1]
    try:
        return json.loads(cleaned, strict=False)
    except (json.JSONDecodeError, ValueError):
        return None


def _strip_fence(raw: str) -> str:
    return re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.MULTILINE).strip()
