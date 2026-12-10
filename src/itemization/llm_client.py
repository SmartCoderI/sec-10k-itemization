"""Minimal LLM client for V3 fallback.

Lazy-imports anthropic (preferred) or openai. Install with:
    uv sync --extra llm

Environment variables:
    LLM_MODEL     — model ID override (default: claude-haiku-3-5)
    ANTHROPIC_API_KEY / OPENAI_API_KEY
"""
from __future__ import annotations
import json
import os
import re
from typing import Optional

from .models import ITEM_NAMES

_ITEM_LIST = " ".join(ITEM_NAMES) + " null"

_SYSTEM = (
    "You are a classifier for SEC 10-K annual report filings. "
    "Map each entry to a canonical 10-K item name or null. "
    f"Valid names (use exactly): {_ITEM_LIST}. "
    "Respond with ONLY valid JSON. No explanation."
)

_CLASSIFY_TMPL = (
    "Classify each entry as one 10-K item name (or null). "
    'Return ONLY a JSON object: {{"<id>": "<item_name_or_null>", ...}}\n\n'
    "Entries:\n{entries}"
)

_FIND_TMPL = (
    "Below is plain text from a SEC 10-K filing (may be truncated).\n"
    "Identify where each item section begins. For each item found, provide its "
    "canonical name and the EXACT first 10-15 words of that section's heading or "
    "opening sentence (copy verbatim from the text below).\n\n"
    'Return ONLY a JSON array: [{{"item_name": "item7", "start_text": "exact text"}}, ...]\n'
    "Only include items you are confident about.\n\n"
    "Text:\n{text}"
)


def _get_client() -> tuple[str, object]:
    """Try anthropic first, then openai. Raise ImportError if neither available."""
    try:
        import anthropic
        return "anthropic", anthropic.Anthropic()
    except ImportError:
        pass
    try:
        import openai
        return "openai", openai.OpenAI()
    except ImportError:
        raise ImportError(
            "LLM dependencies not installed. Run: uv sync --extra llm"
        ) from None


def _call(prompt: str, max_tokens: int = 512, retries: int = 2) -> Optional[str]:
    model = os.environ.get("LLM_MODEL", "claude-haiku-3-5")
    try:
        client_type, client = _get_client()
    except ImportError:
        return None

    for attempt in range(retries + 1):
        try:
            if client_type == "anthropic":
                import anthropic
                resp = client.messages.create(
                    model=model,
                    max_tokens=max_tokens,
                    system=_SYSTEM,
                    messages=[{"role": "user", "content": prompt}],
                )
                return resp.content[0].text
            else:
                resp = client.chat.completions.create(
                    model=model,
                    max_tokens=max_tokens,
                    temperature=0,
                    messages=[
                        {"role": "system", "content": _SYSTEM},
                        {"role": "user", "content": prompt},
                    ],
                )
                return resp.choices[0].message.content
        except Exception:  # noqa: BLE001
            if attempt == retries:
                return None
    return None


def _extract_json_object(text: str) -> Optional[dict]:
    m = re.search(r'\{[\s\S]*\}', text)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def _extract_json_array(text: str) -> Optional[list]:
    m = re.search(r'\[[\s\S]*\]', text)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def classify_candidates(
    entries: list[dict],  # [{"id": str, "toc_label": str, "section_text": str}, ...]
    max_prompt_chars: int = 6000,
) -> dict[str, str]:
    """Ask LLM to map candidate anchor IDs to item names.

    Returns {anchor_id: item_name_or_null}.
    """
    # Trim entries to fit budget
    trimmed: list[dict] = []
    budget = max_prompt_chars
    for e in entries:
        snippet = json.dumps(e)
        if budget - len(snippet) < 200:
            break
        trimmed.append(e)
        budget -= len(snippet)

    if not trimmed:
        return {}

    prompt = _CLASSIFY_TMPL.format(entries=json.dumps(trimmed, indent=2))
    raw = _call(prompt)
    if not raw:
        return {}

    result = _extract_json_object(raw)
    if not result:
        return {}

    valid = set(ITEM_NAMES) | {"null"}
    return {
        str(k): str(v)
        for k, v in result.items()
        if str(v) in valid
    }


def find_items_in_text(
    text: str,
    max_chars: int = 5000,
) -> list[dict]:
    """Ask LLM to identify item section starts in a plain-text chunk.

    Returns [{"item_name": str, "start_text": str}, ...].
    """
    prompt = _FIND_TMPL.format(text=text[:max_chars])
    raw = _call(prompt, max_tokens=800)
    if not raw:
        return []

    items = _extract_json_array(raw)
    if not items:
        return []

    valid = set(ITEM_NAMES)
    return [
        x for x in items
        if isinstance(x, dict)
        and x.get("item_name") in valid
        and isinstance(x.get("start_text"), str)
        and len(x["start_text"].strip()) >= 5
    ]
