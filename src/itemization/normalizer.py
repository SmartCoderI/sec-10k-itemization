"""HTML normalizer: strip iXBRL namespace tags, decode entities, clean whitespace.

The raw 10-K HTML is inline XBRL (iXBRL): standard HTML decorated with
ix:* namespace elements that carry XBRL tagging.  For text extraction we
strip those namespace tags (keeping their text content) but leave all
standard HTML structure intact.

The reference (ground truth) was scraped from the EDGAR viewer, which
decoded HTML entities in the process.  We replicate that normalization so
that extracted content is comparable.
"""
from __future__ import annotations
import re
from html import unescape

# iXBRL inline tags to unwrap (replace with their inner content)
_IX_TAG = re.compile(
    r'<(/?)ix:[a-zA-Z][a-zA-Z0-9]*(?:\s[^>]*)?>',
    re.IGNORECASE,
)

# Whitespace normalization in plain text
_MULTI_WS = re.compile(r'[ \t]+')
_MULTI_NL = re.compile(r'\n{3,}')

# Strip all HTML tags (for plain-text extraction)
_ALL_TAGS = re.compile(r'<[^>]+>')


def strip_ix_tags(html: str) -> str:
    """Remove iXBRL ix:* namespace tags, preserving their text content."""
    return _IX_TAG.sub("", html)


def decode_html_entities(text: str) -> str:
    """Decode HTML character references (&#160; → \xa0, &amp; → &, etc.)."""
    return unescape(text)


def to_plain_text(html: str) -> str:
    """Strip all HTML markup and decode entities; return plain text."""
    text = _ALL_TAGS.sub(" ", html)
    text = decode_html_entities(text)
    text = _MULTI_WS.sub(" ", text)
    text = _MULTI_NL.sub("\n\n", text)
    return text.strip()


def normalize_for_comparison(html: str) -> str:
    """Produce a normalized plain-text string suitable for evaluation metrics.

    Both predictions and references should pass through this function before
    comparison so that entity-encoding differences do not affect scores.
    """
    text = strip_ix_tags(html)
    text = to_plain_text(text)
    # Collapse all whitespace to single spaces for robust comparison
    return re.sub(r'\s+', ' ', text).strip()
