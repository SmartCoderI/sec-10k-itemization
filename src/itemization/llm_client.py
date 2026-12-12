"""Minimal LLM client for V3 fallback.

LLM tasks (identification only — LLM never generates filing content):
  classify_headings       — non-standard heading text → canonical item label
  disambiguate_candidates — competing heading candidates → selected anchor ID
  find_block_boundary     — numbered document blocks → boundary block ID
  locate_items            — item section starts in plain text (non-s32 filings)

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

# Task-specific system prompts — LLM only identifies locations and labels;
# the backend extracts actual text from the original HTML.

_SYS_CLASSIFY = (
    "You are a classifier for SEC 10-K annual report filings. "
    "Given heading text found in a filing, map each entry to the canonical 10-K item "
    "name it represents, or null if unrelated. "
    f"Valid names (use exactly): {_ITEM_LIST}. "
    "Respond with ONLY valid JSON. No explanation."
)

_SYS_DISAMBIGUATE = (
    "You are a structure analyzer for SEC 10-K annual report filings. "
    "Given competing heading candidates for the same 10-K item, select the ID of the "
    "candidate that is the actual section heading in the document body, not a table of "
    "contents entry. Prefer text appearing later in the document and containing specific "
    "substantive content rather than just an item number. "
    "Respond with ONLY valid JSON. No explanation."
)

_SYS_BOUNDARY = (
    "You are a structure analyzer for SEC 10-K annual report filings. "
    "Given numbered text blocks from a section, identify where this section ends and "
    "unrelated content begins (e.g. the start of a later Part or Item, signatures, exhibits). "
    "If the entire section appears to belong to the same item, return null. "
    "Respond with ONLY valid JSON. No explanation."
)

_SYS_LOCATE = (
    "You are a structure parser for SEC 10-K annual report filings. "
    "Given plain text from a filing, locate where specific item sections begin. "
    "Copy start text verbatim from the document — do not paraphrase or invent content. "
    "Respond with ONLY valid JSON. No explanation."
)

_CLASSIFY_TMPL = (
    "Classify each heading as one 10-K item name, or null if it is not an item heading.\n"
    'Return ONLY: {{"<id>": "<item_name_or_null>", ...}}\n\n'
    "Entries:\n{entries}"
)

_DISAMBIGUATE_TMPL = (
    "For each item, select the candidate ID of the actual section heading "
    "(not a TOC entry). Prefer the candidate with more substantive text.\n"
    'Return ONLY: {{"<item_name>": "<selected_id>", ...}}\n\n'
    "Groups:\n{groups}"
)

_BOUNDARY_TMPL = (
    "The following numbered blocks are from a {item_name} section of a 10-K filing.\n"
    "Find the block ID where content shifts away from {item_name} "
    "(e.g. a later Part or Item heading, exhibits, signatures).\n"
    "If no boundary is visible in these blocks, set boundary_block_id to null.\n"
    'Return ONLY: {{"boundary_block_id": <integer_or_null>}}\n\n'
    "Blocks:\n{blocks}"
)

_LOCATE_TMPL = (
    "Plain text from a SEC 10-K filing follows.\n"
    "Find where these items begin: {target_items}.\n"
    "For each item found, copy the EXACT first 10-15 words of its heading or first "
    "line verbatim from the text below.\n"
    'Return ONLY: [{{"item_name": "item7", "start_text": "exact text here"}}, ...]\n'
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


def _call(prompt: str, system: str, max_tokens: int = 512, retries: int = 2) -> Optional[str]:
    model = os.environ.get("LLM_MODEL", "claude-haiku-3-5")
    try:
        client_type, client = _get_client()
    except ImportError:
        return None

    for attempt in range(retries + 1):
        try:
            if client_type == "anthropic":
                resp = client.messages.create(
                    model=model,
                    max_tokens=max_tokens,
                    system=system,
                    messages=[{"role": "user", "content": prompt}],
                )
                return resp.content[0].text
            else:
                resp = client.chat.completions.create(
                    model=model,
                    max_tokens=max_tokens,
                    temperature=0,
                    messages=[
                        {"role": "system", "content": system},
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


def classify_headings(
    entries: list[dict],  # [{"id": str, "heading_text": str}, ...]
    max_prompt_chars: int = 6000,
) -> dict[str, str]:
    """Map heading text to canonical item names.

    Returns {anchor_id: item_name_or_null}.
    """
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
    raw = _call(prompt, system=_SYS_CLASSIFY)
    if not raw:
        return {}

    result = _extract_json_object(raw)
    if not result:
        return {}

    valid = set(ITEM_NAMES) | {"null"}
    return {str(k): str(v) for k, v in result.items() if str(v) in valid}


def disambiguate_candidates(
    groups: list[dict],
    # [{"item_name": str, "candidates": [{"id": str, "heading_text": str, "score": float}]}, ...]
) -> dict[str, str]:
    """Select the best candidate anchor ID for each ambiguous item.

    Returns {item_name: selected_anchor_id}.
    """
    if not groups:
        return {}

    prompt = _DISAMBIGUATE_TMPL.format(groups=json.dumps(groups, indent=2))
    raw = _call(prompt, system=_SYS_DISAMBIGUATE)
    if not raw:
        return {}

    result = _extract_json_object(raw)
    if not result:
        return {}

    valid_items = set(ITEM_NAMES)
    return {
        str(k): str(v)
        for k, v in result.items()
        if k in valid_items and isinstance(v, str) and v
    }


def find_block_boundary(
    item_name: str,
    blocks: list[dict],  # [{"id": int, "text": str}, ...]
) -> Optional[int]:
    """Identify the block ID where a section ends.

    Returns the boundary block ID, or None if the section appears complete.
    """
    if not blocks:
        return None

    prompt = _BOUNDARY_TMPL.format(
        item_name=item_name,
        blocks=json.dumps(blocks, indent=2),
    )
    raw = _call(prompt, system=_SYS_BOUNDARY, max_tokens=100)
    if not raw:
        return None

    result = _extract_json_object(raw)
    if not result:
        return None

    bid = result.get("boundary_block_id")
    if not isinstance(bid, int):
        return None
    return bid


def locate_items(
    text: str,
    target_items: list[str],
    max_chars: int = 5000,
) -> list[dict]:
    """Find where target item sections begin in plain text.

    Returns [{"item_name": str, "start_text": str}, ...].
    """
    if not target_items:
        return []

    prompt = _LOCATE_TMPL.format(
        target_items=", ".join(target_items),
        text=text[:max_chars],
    )
    raw = _call(prompt, system=_SYS_LOCATE, max_tokens=800)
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
